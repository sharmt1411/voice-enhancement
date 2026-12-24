"""
Software Artificial Larynx v4 Trainer:
    16.54h Universal Whisper-to-Clean-WavLM (SuperCausalMemF0Net)
    + Curated High-UTMOS Studio Target Codebooks (F0-Coherent Soft-kNN)

Steps on Colab GPU (~10 minutes total reusing /content/v3_cache/):
  1. Extract full-utterance clean WavLM-base+ L6 features (`clean_wlbp6`) from cached
     `*_wav.i16` memmaps (~90s on T4).
  2. Build clean single-speaker studio target codebooks (`tw_male`, `tw_female`, `SSB0623`,
     `SSB0394`, `expr_ex01`, `aidataset_male`) with exact fp16 normalized clean SSL, Vocos Mel,
     log-F0, UV, and speaker F0 stats.
  3. Stage 1 (Universal Pretraining, 16 epochs): Train SuperCausalMemF0Net on ALL 16.54h
     pseudo_whisper_v1 + 14% real aidataset pairs using Cosine + L1 + In-Batch InfoNCE +
     F0 (SmoothL1 + Pearson + Delta) + UV + Energy.
  4. Stage 2 (Differentiable F0-Coherent Soft-kNN Polish, 8 epochs): End-to-end differentiable
     Soft-kNN Mel/FreqGrad/Delta refinement on real aidataset + studio utterances while retaining
     65% universal multi-lingual replay so English & dialects stay rock-solid.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
from torch.utils.data import DataLoader, Dataset
from transformers import WavLMModel

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from larynx_models import SuperCausalMemF0Net

SR = 24000
HOP = 256
SR_SSL = 16000

TARGET_CODEBOOKS = {
    "studio_male_warm": ("train", "tw_male", 2),         # ~73k -> ~36.5k frames (UTMOS 3.59!)
    "studio_female_warm": ("train", "tw_female", 2),     # ~84k -> ~42k frames
    "studio_male_young": ("train", "SSB0623", 1),        # ~41k frames (UTMOS 2.92)
    "studio_male_cn": ("train", "SSB0394", 1),           # ~38k frames
    "studio_male_en": ("train", "expr_ex01", 3),         # ~148k -> ~49k frames (UTMOS 4.07!)
    "aidataset_male": ("real_train", "aidataset_male", 1),  # ~47k frames
}


def pearson_loss(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask > 0.5
    if m.sum() < 16:
        return pred.sum() * 0.0
    p = pred[m] - pred[m].mean()
    t = tgt[m] - tgt[m].mean()
    return 1.0 - (p * t).sum() / (torch.sqrt((p * p).sum() * (t * t).sum()) + 1e-6)


@torch.no_grad()
def ensure_clean_wlbp6(cache_dir: Path, meta: dict, device: str):
    """Extract full-utterance clean WavLM-base+ L6 for all splits from cached *_wav.i16 (~90s on T4)."""
    needed = [sp for sp in ["train", "val", "real_train", "real_val"] if not (cache_dir / f"{sp}_clean_wlbp6.f16").exists()]
    if not needed:
        print("All *_clean_wlbp6.f16 files already cached!", flush=True)
        return

    print(f"Extracting clean full-utterance wlbp6 for splits: {needed}...", flush=True)
    t0 = time.time()
    model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device)
    model.encoder.layers = model.encoder.layers[:6]
    model.eval()
    resampler = torchaudio.transforms.Resample(SR, SR_SSL).to(device)

    for sp_name in needed:
        sp = meta["splits"][sp_name]
        utts = sp["utts"]
        N = sp["total_frames"]
        wav_mm = np.memmap(cache_dir / f"{sp_name}_wav.i16", dtype=np.int16, mode="r", shape=(N * HOP,))
        out_path = cache_dir / f"{sp_name}_clean_wlbp6.f16"
        out_mm = np.memmap(out_path, dtype=np.float16, mode="w+", shape=(N, 768))

        # Sort indices by length for efficient GPU batching with minimal padding
        order = sorted(range(len(utts)), key=lambda i: utts[i]["length"])
        bs = 24
        for b0 in range(0, len(order), bs):
            idxs = order[b0 : b0 + bs]
            lens_f = [utts[i]["length"] for i in idxs]
            max_s = max(max(lens_f) * HOP, 640)
            buf = np.zeros((len(idxs), max_s), dtype=np.float32)
            for j, idx in enumerate(idxs):
                u = utts[idx]
                s0 = u["offset"] * HOP
                sl = u["length"] * HOP
                buf[j, :sl] = np.array(wav_mm[s0 : s0 + sl], dtype=np.float32) / 32767.0

            t16 = resampler(torch.from_numpy(buf).to(device))
            L16 = t16.shape[1]
            lens_16k = [max(400, min(L16, int(round(lf * HOP * SR_SSL / SR)))) for lf in lens_f]
            attn = torch.zeros((len(idxs), L16), dtype=torch.long, device=device)
            for j, l16 in enumerate(lens_16k):
                attn[j, :l16] = 1

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                h = model(t16, attention_mask=attn, output_hidden_states=True).hidden_states[6]
            h_f = h.float()
            max_nw = h_f.shape[1]

            for j, idx in enumerate(idxs):
                u = utts[idx]
                T = u["length"]
                n_w = min(max_nw, max(1, (lens_16k[j] - 80) // 320))
                t_out = (torch.arange(T, device=device).float() + 0.5) * HOP / SR * SR_SSL
                pos = ((t_out - 200.0) / 320.0).clamp(0.0, max(0.0, float(n_w) - 1.0001))
                pl = pos.long()
                pw = (pos - pl.float()).unsqueeze(-1)
                pr = (pl + 1).clamp(max=n_w - 1)
                feat = h_f[j, pl, :] * (1.0 - pw) + h_f[j, pr, :] * pw
                out_mm[u["offset"] : u["offset"] + T] = feat.half().cpu().numpy()

            if (b0 // bs) % 100 == 0 and b0 > 0:
                print(f"  [{sp_name}] {b0}/{len(order)} utts ({time.time()-t0:.1f}s)", flush=True)

        out_mm.flush()
        del out_mm
        print(f"  [{sp_name}] clean_wlbp6 DONE ({N:,} frames, {time.time()-t0:.1f}s)", flush=True)

    del model, resampler
    torch.cuda.empty_cache()


def build_studio_codebooks(cache_dir: Path, meta: dict, out_dir: Path):
    """Build single-speaker clean studio codebooks for fast F0-coherent Soft-kNN retrieval."""
    cb_dir = out_dir / "codebooks"
    cb_dir.mkdir(parents=True, exist_ok=True)
    built = {}

    split_mms = {}
    for sp_name in ["train", "real_train"]:
        N = meta["splits"][sp_name]["total_frames"]
        split_mms[sp_name] = {
            "c_ssl": np.memmap(cache_dir / f"{sp_name}_clean_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768)),
            "mel": np.memmap(cache_dir / f"{sp_name}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100)),
            "f0": np.memmap(cache_dir / f"{sp_name}_f0.f16", dtype=np.float16, mode="r", shape=(N,)),
            "uv": np.memmap(cache_dir / f"{sp_name}_uv.u8", dtype=np.uint8, mode="r", shape=(N,)),
        }

    for preset, (sp_name, spk_id, stride) in TARGET_CODEBOOKS.items():
        utts = [u for u in meta["splits"][sp_name]["utts"] if u["speaker_id"] == spk_id]
        if not utts:
            print(f"  [WARN] No utts for {preset} ({spk_id})", flush=True)
            continue
        mm = split_mms[sp_name]
        feats_l, mels_l, f0_l, uv_l = [], [], [], []
        for u in utts:
            s, e = u["offset"], u["offset"] + u["length"]
            feats_l.append(np.array(mm["c_ssl"][s:e], dtype=np.float32))
            mels_l.append(np.array(mm["mel"][s:e], dtype=np.float32))
            f0_l.append(np.array(mm["f0"][s:e], dtype=np.float32))
            uv_l.append(np.array(mm["uv"][s:e], dtype=np.float32))

        feats = torch.from_numpy(np.concatenate(feats_l, 0)[::stride])
        feats = F.normalize(feats, p=2, dim=-1).half()
        mels = torch.from_numpy(np.concatenate(mels_l, 0)[::stride]).half()
        f0 = np.concatenate(f0_l, 0)[::stride]
        uv = np.concatenate(uv_l, 0)[::stride]
        lf0 = torch.log(torch.clamp(torch.from_numpy(f0).float(), min=45.0, max=450.0)).half()
        uv_t = torch.from_numpy(uv).half()

        vf0 = f0[uv > 0.5]
        if len(vf0) >= 20:
            lv = np.log(np.clip(vf0, 45.0, 450.0))
            f0_mu, f0_sd = float(lv.mean()), float(np.clip(lv.std(), 0.10, 0.45))
        else:
            f0_mu, f0_sd = 4.8, 0.22

        cb_obj = {
            "preset": preset,
            "speaker_id": spk_id,
            "encoder": "wlbp6",
            "feats": feats,
            "mels": mels,
            "lf0": lf0,
            "uv": uv_t,
            "f0_mu": f0_mu,
            "f0_sd": f0_sd,
        }
        cb_path = cb_dir / f"cb_v4_{preset}_wlbp6.pt"
        torch.save(cb_obj, cb_path)
        built[preset] = cb_path
        print(
            f"  Built codebook '{preset}' ({spk_id}): {feats.shape[0]:,} frames, "
            f"F0_mu={np.exp(f0_mu):.1f}Hz (sd={f0_sd:.3f}) -> {cb_path.name}",
            flush=True,
        )
    return built


class SSLPairSplit:
    def __init__(self, cache_dir: Path, split_name: str, meta: dict):
        sp = meta["splits"][split_name]
        self.utts = [u for u in sp["utts"] if u["length"] >= 48]
        N = sp["total_frames"]
        self.w_ssl = np.memmap(cache_dir / f"{split_name}_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.c_ssl = np.memmap(cache_dir / f"{split_name}_clean_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.mel = np.memmap(cache_dir / f"{split_name}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))
        self.f0 = np.memmap(cache_dir / f"{split_name}_f0.f16", dtype=np.float16, mode="r", shape=(N,))
        self.uv = np.memmap(cache_dir / f"{split_name}_uv.u8", dtype=np.uint8, mode="r", shape=(N,))
        self.tw_male_utts = [u for u in self.utts if u["speaker_id"] == "tw_male"]


class SSLPairDataset(Dataset):
    def __init__(
        self,
        synth: SSLPairSplit,
        real: SSLPairSplit | None,
        spk_f0: dict,
        seg_len: int = 128,
        steps_per_epoch: int = 16000,
        real_ratio: float = 0.14,
        is_train: bool = True,
    ):
        self.synth = synth
        self.real = real
        self.spk_f0 = spk_f0
        self.seg_len = seg_len
        self.steps_per_epoch = steps_per_epoch
        self.real_ratio = real_ratio
        self.is_train = is_train

    def __len__(self):
        return self.steps_per_epoch if self.is_train else len(self.synth.utts)

    def _slice(self, sp: SSLPairSplit, utt: dict, is_real_flag: int):
        off, L, T = utt["offset"], utt["length"], self.seg_len
        if L >= T:
            st = np.random.randint(0, L - T + 1) if self.is_train else (L - T) // 2
            s, e = off + st, off + st + T
            pad = 0
        else:
            s, e = off, off + L
            pad = T - L
        wx = np.array(sp.w_ssl[s:e], dtype=np.float32)
        cx = np.array(sp.c_ssl[s:e], dtype=np.float32)
        mel = np.array(sp.mel[s:e], dtype=np.float32)
        f0 = np.array(sp.f0[s:e], dtype=np.float32)
        uv = np.array(sp.uv[s:e], dtype=np.float32)
        if pad > 0:
            wx = np.pad(wx, ((0, pad), (0, 0)), mode="edge")
            cx = np.pad(cx, ((0, pad), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
            f0 = np.pad(f0, (0, pad), mode="constant")
            uv = np.pad(uv, (0, pad), mode="constant")
        spk = utt["speaker_id"]
        f0_mu, f0_sd, _ = self.spk_f0.get(spk, (5.0, 0.22, 0))
        return (
            torch.from_numpy(wx),
            torch.from_numpy(cx),
            torch.from_numpy(mel),
            torch.from_numpy(f0),
            torch.from_numpy(uv),
            torch.tensor(f0_mu, dtype=torch.float32),
            torch.tensor(f0_sd, dtype=torch.float32),
            torch.tensor(is_real_flag, dtype=torch.long),
        )

    def __getitem__(self, idx):
        if self.is_train:
            if self.real is not None and len(self.real.utts) > 0 and np.random.rand() < self.real_ratio:
                return self._slice(self.real, self.real.utts[np.random.randint(0, len(self.real.utts))], 1)
            return self._slice(self.synth, self.synth.utts[np.random.randint(0, len(self.synth.utts))], 0)
        return self._slice(self.synth, self.synth.utts[idx], 0)


def augment_ssl(x: torch.Tensor) -> torch.Tensor:
    B, T, C = x.shape
    std = x.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    m_n = (torch.rand(B, 1, 1, device=x.device) < 0.75).float()
    x = x + m_n * (0.03 + 0.06 * torch.rand(B, 1, 1, device=x.device)) * std * torch.randn_like(x)
    m_a = (torch.rand(B, 1, 1, device=x.device) < 0.55).float()
    x = x * (1.0 + m_a * 0.12 * torch.randn(B, 1, C, device=x.device)) + m_a * 0.05 * std * torch.randn(B, 1, C, device=x.device)
    if T > 8:
        for b in range(B):
            if np.random.rand() < 0.30:
                ms = np.random.randint(0, T - 3)
                x[b, ms : ms + np.random.randint(1, 3), :] = 0.0
    return x


@torch.no_grad()
def eval_model(model: SuperCausalMemF0Net, loader: DataLoader, cb_aid: dict | None, device: str):
    model.eval()
    coss, uv_accs, f0_rs, knn_mels = [], [], [], []
    if cb_aid is not None:
        cf = cb_aid["feats"].float().to(device)
        cm = cb_aid["mels"].float().to(device)
        clf0 = cb_aid["lf0"].float().to(device)
        cuv = cb_aid["uv"].float().to(device)
        c_mu, c_sd = cb_aid["f0_mu"], cb_aid["f0_sd"]

    for batch in loader:
        wx, cx, mel, f0, uv, f0_mu, f0_sd, _ = [t.to(device) for t in batch]
        lf0_abs = torch.log(torch.clamp(f0, 45.0, 450.0))
        lf0_z = torch.clamp((lf0_abs - f0_mu.unsqueeze(1)) / f0_sd.unsqueeze(1), -3.5, 3.5)

        q, pf0, puv, pen = model(wx)
        qn = F.normalize(q, p=2, dim=-1)
        yn = F.normalize(cx, p=2, dim=-1)
        coss.append((qn * yn).sum(-1).mean().item())
        uv_accs.append(((torch.sigmoid(puv) > 0.5).float() == uv).float().mean().item())
        m = uv > 0.5
        if m.sum() >= 32:
            p = pf0[m] - pf0[m].mean(); t = lf0_z[m] - lf0_z[m].mean()
            f0_rs.append(((p * t).sum() / (torch.sqrt((p * p).sum() * (t * t).sum()) + 1e-6)).item())

        if cb_aid is not None:
            qf = qn.reshape(-1, 768)
            pl = (pf0.reshape(-1) * c_sd + c_mu)
            pu = torch.sigmoid(puv.reshape(-1))
            sim = torch.matmul(qf, cf.t())
            diff2 = torch.clamp((pl.unsqueeze(1) - clf0.unsqueeze(0)) ** 2, max=0.5)
            sim = sim - 2.0 * (pu.unsqueeze(1) > 0.5).float() * cuv.unsqueeze(0) * diff2
            ts, idx = torch.topk(sim, k=16, dim=-1)
            w = F.softmax(ts / 0.06, dim=-1)
            pmel = torch.sum(cm[idx] * w.unsqueeze(-1), dim=1)
            knn_mels.append(F.l1_loss(pmel, mel.reshape(-1, 100)).item())

    return {
        "cos": float(np.mean(coss)),
        "uv": float(np.mean(uv_accs)),
        "f0_r": float(np.mean(f0_rs)) if f0_rs else 0.0,
        "knn_mel": float(np.mean(knn_mels)) if knn_mels else 0.0,
    }


def save_v4_net(model: SuperCausalMemF0Net, path: Path, metrics: dict):
    torch.save(
        {
            "version": "v4_super_causal_knn",
            "encoder": "wlbp6",
            "in_dim": model.in_dim,
            "out_dim": model.out_dim,
            "hid": model.hid,
            "dilations": model.dilations,
            "state": {k: v.cpu().half() for k, v in model.state_dict().items()},
            "metrics": metrics,
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default="/content/v3_cache")
    parser.add_argument("--out_dir", type=str, default="/content/v4_ckpts")
    parser.add_argument("--epochs_s1", type=int, default=16)
    parser.add_argument("--epochs_s2", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--steps_per_epoch", type=int, default=16000)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = torch.load(cache_dir / "meta.pt", map_location="cpu", weights_only=False)

    # 1. Ensure clean_wlbp6 features exist (~90s on T4)
    ensure_clean_wlbp6(cache_dir, meta, device)

    # 2. Build clean studio target codebooks
    print("\n=== Building Clean Studio Target Codebooks ===", flush=True)
    cb_paths = build_studio_codebooks(cache_dir, meta, out_dir)
    cb_aid = torch.load(cb_paths["aidataset_male"], map_location="cpu", weights_only=False)
    cb_tw = torch.load(cb_paths["studio_male_warm"], map_location="cpu", weights_only=False)

    train_sp = SSLPairSplit(cache_dir, "train", meta)
    val_sp = SSLPairSplit(cache_dir, "val", meta)
    real_tr_sp = SSLPairSplit(cache_dir, "real_train", meta)
    real_va_sp = SSLPairSplit(cache_dir, "real_val", meta)

    model = SuperCausalMemF0Net(in_dim=768, out_dim=768, hid=256, dilations=(1, 2, 4, 8, 1, 2, 4), drop=0.12).to(device)
    print(f"\nSuperCausalMemF0Net params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    val_ds = SSLPairDataset(val_sp, None, meta["speaker_f0"], seg_len=128, is_train=False)
    real_val_ds = SSLPairDataset(real_va_sp, None, meta["speaker_f0"], seg_len=128, is_train=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)
    real_val_loader = DataLoader(real_val_ds, batch_size=8, shuffle=False, num_workers=1)

    t0 = time.time()

    # =========================================================================
    # STAGE 1: Universal 16.54h Whisper-to-Clean-WavLM + Prosody Pretraining
    # =========================================================================
    print(f"\n--- Stage 1: Universal 16.54h Pretraining ({args.epochs_s1} epochs, real_ratio=0.14) ---", flush=True)
    tr_ds = SSLPairDataset(train_sp, real_tr_sp, meta["speaker_f0"], seg_len=128, steps_per_epoch=args.steps_per_epoch, real_ratio=0.14)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_s1, eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_s1 = -1e9
    for ep in range(1, args.epochs_s1 + 1):
        model.train()
        coss = []
        for batch in tr_loader:
            wx, cx, mel, f0, uv, f0_mu, f0_sd, _ = [t.to(device) for t in batch]
            wx = augment_ssl(wx)
            lf0_abs = torch.log(torch.clamp(f0, 45.0, 450.0))
            lf0_z = torch.clamp((lf0_abs - f0_mu.unsqueeze(1)) / f0_sd.unsqueeze(1), -3.5, 3.5)
            en_gt = (mel.mean(dim=-1) + 4.0) / 3.0

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                q, pf0, puv, pen = model(wx)
                qn = F.normalize(q.float(), p=2, dim=-1)
                yn = F.normalize(cx.float(), p=2, dim=-1)
                l_cos = (1.0 - (qn * yn).sum(-1)).mean()
                l_l1 = F.l1_loss(q.float(), cx.float())

                # In-batch frame-level InfoNCE across 512 random frames (sharp phonetic discrimination!)
                qf = qn.reshape(-1, 768)
                yf = yn.reshape(-1, 768)
                sel = torch.randperm(qf.shape[0], device=device)[:512]
                l_nce = F.cross_entropy(torch.matmul(qf[sel], yf[sel].t()) / 0.06, torch.arange(len(sel), device=device))

                l_uv = F.binary_cross_entropy_with_logits(puv.float(), uv)
                l_en = F.smooth_l1_loss(pen.float(), en_gt)
                vm = uv > 0.5
                if vm.sum() > 16:
                    vm_d = (uv[:, 1:] > 0.5) & (uv[:, :-1] > 0.5)
                    l_f0_dt = F.smooth_l1_loss(
                        (pf0.float()[:, 1:] - pf0.float()[:, :-1])[vm_d], (lf0_z[:, 1:] - lf0_z[:, :-1])[vm_d]
                    ) if vm_d.sum() > 16 else pf0.float().sum() * 0.0
                    l_f0 = F.smooth_l1_loss(pf0.float()[vm], lf0_z[vm]) + 0.8 * pearson_loss(pf0.float(), lf0_z, uv) + 0.5 * l_f0_dt
                else:
                    l_f0 = pf0.float().sum() * 0.0

                loss = 1.0 * l_cos + 0.15 * l_l1 + 0.45 * l_nce + 0.35 * l_f0 + 0.25 * l_uv + 0.20 * l_en

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            coss.append(1.0 - l_cos.item())

        sched.step()
        if ep % 2 == 0 or ep == 1 or ep == args.epochs_s1:
            vm = eval_model(model, val_loader, None, device)
            rvm = eval_model(model, real_val_loader, cb_aid, device)
            sc = 0.5 * vm["cos"] + 0.5 * rvm["cos"]
            if sc > best_s1:
                best_s1 = sc
                save_v4_net(model, out_dir / "larynx_v4_univ_wlbp6.pt", {"val": vm, "real_val": rvm})
            print(
                f"[S1 ep {ep:02d}/{args.epochs_s1}] tr_cos={np.mean(coss):.4f} | "
                f"val cos={vm['cos']:.4f} f0_r={vm['f0_r']:.3f} uv={vm['uv']:.3f} | "
                f"real cos={rvm['cos']:.4f} knn_mel={rvm['knn_mel']:.3f} f0_r={rvm['f0_r']:.3f} uv={rvm['uv']:.3f} | {(time.time()-t0)/60:.1f}m",
                flush=True,
            )

    # =========================================================================
    # STAGE 2: Differentiable F0-Coherent Soft-kNN Refinement (with 70% universal replay!)
    # =========================================================================
    print(f"\n--- Stage 2: Differentiable Soft-kNN Polish ({args.epochs_s2} epochs, real_ratio=0.30) ---", flush=True)
    # Load best S1 weights
    ck = torch.load(out_dir / "larynx_v4_univ_wlbp6.pt", map_location=device, weights_only=False)
    model.load_state_dict({k: v.float() for k, v in ck["state"].items()})

    # Load aidataset codebook onto GPU for differentiable Soft-kNN on real batches (stride 2 = 23.5k frames)
    mem_cf = cb_aid["feats"][::2].float().to(device)
    mem_cm = cb_aid["mels"][::2].float().to(device)
    mem_lf0 = cb_aid["lf0"][::2].float().to(device)
    mem_uv = cb_aid["uv"][::2].float().to(device)
    aid_mu, aid_sd = cb_aid["f0_mu"], cb_aid["f0_sd"]

    tr_ds2 = SSLPairDataset(train_sp, real_tr_sp, meta["speaker_f0"], seg_len=128, steps_per_epoch=args.steps_per_epoch // 2, real_ratio=0.30)
    tr_loader2 = DataLoader(tr_ds2, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)

    opt2 = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.epochs_s2, eta_min=3e-5)

    best_s2 = 1e9
    for ep in range(1, args.epochs_s2 + 1):
        model.train()
        km_ls = []
        for batch in tr_loader2:
            wx, cx, mel, f0, uv, f0_mu, f0_sd, is_real = [t.to(device) for t in batch]
            wx = augment_ssl(wx)
            lf0_abs = torch.log(torch.clamp(f0, 45.0, 450.0))
            lf0_z = torch.clamp((lf0_abs - f0_mu.unsqueeze(1)) / f0_sd.unsqueeze(1), -3.5, 3.5)
            en_gt = (mel.mean(dim=-1) + 4.0) / 3.0

            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                q, pf0, puv, pen = model(wx)
                qn = F.normalize(q.float(), p=2, dim=-1)
                yn = F.normalize(cx.float(), p=2, dim=-1)
                l_cos = (1.0 - (qn * yn).sum(-1)).mean()
                l_l1 = F.l1_loss(q.float(), cx.float())
                qf = qn.reshape(-1, 768); yf = yn.reshape(-1, 768)
                sel = torch.randperm(qf.shape[0], device=device)[:512]
                l_nce = F.cross_entropy(torch.matmul(qf[sel], yf[sel].t()) / 0.06, torch.arange(len(sel), device=device))
                l_uv = F.binary_cross_entropy_with_logits(puv.float(), uv)
                l_en = F.smooth_l1_loss(pen.float(), en_gt)
                vm = uv > 0.5
                l_f0 = (F.smooth_l1_loss(pf0.float()[vm], lf0_z[vm]) + 0.8 * pearson_loss(pf0.float(), lf0_z, uv)) if vm.sum() > 16 else pf0.float().sum() * 0.0

                # Differentiable F0-Coherent Soft-kNN Mel/FG/DT loss on real aidataset items in batch!
                r_idx = torch.where(is_real == 1)[0]
                if len(r_idx) >= 2:
                    n_pairs = 64
                    bi = r_idx[torch.randint(0, len(r_idx), (n_pairs,), device=device)]
                    ti = torch.randint(0, wx.shape[1] - 1, (n_pairs,), device=device)
                    q_sub = torch.cat([qn[bi, ti], qn[bi, ti + 1]], dim=0)
                    tm0, tm1 = mel[bi, ti], mel[bi, ti + 1]
                    tgt_mel = torch.cat([tm0, tm1], dim=0)
                    pl = torch.cat([pf0.float()[bi, ti], pf0.float()[bi, ti + 1]], dim=0).detach() * aid_sd + aid_mu
                    pu = torch.sigmoid(torch.cat([puv.float()[bi, ti], puv.float()[bi, ti + 1]], dim=0).detach())
                    sim = torch.matmul(q_sub, mem_cf.t())
                    diff2 = torch.clamp((pl.unsqueeze(1) - mem_lf0.unsqueeze(0)) ** 2, max=0.5)
                    sim = sim - 2.0 * (pu.unsqueeze(1) > 0.5).float() * mem_uv.unsqueeze(0) * diff2
                    ts, idx_k = torch.topk(sim, k=16, dim=-1)
                    w = F.softmax(ts / 0.06, dim=-1)
                    pmel = torch.sum(mem_cm[idx_k] * w.unsqueeze(-1), dim=1)
                    l_kmel = F.l1_loss(pmel, tgt_mel)
                    l_kfg = F.l1_loss(pmel[:, 1:] - pmel[:, :-1], tgt_mel[:, 1:] - tgt_mel[:, :-1])
                    l_kdt = F.l1_loss(pmel[n_pairs:] - pmel[:n_pairs], tm1 - tm0)
                    km_ls.append(l_kmel.item())
                else:
                    l_kmel = l_kfg = l_kdt = q.float().sum() * 0.0

                loss = (
                    0.8 * l_cos + 0.12 * l_l1 + 0.35 * l_nce
                    + 0.65 * l_kmel + 0.35 * l_kfg + 0.30 * l_kdt
                    + 0.35 * l_f0 + 0.25 * l_uv + 0.20 * l_en
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt2)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt2)
            scaler.update()

        sched2.step()
        vm = eval_model(model, val_loader, None, device)
        rvm = eval_model(model, real_val_loader, cb_aid, device)
        if rvm["knn_mel"] < best_s2:
            best_s2 = rvm["knn_mel"]
            save_v4_net(model, out_dir / "larynx_v4_knn_wlbp6.pt", {"val": vm, "real_val": rvm})
        print(
            f"[S2 ep {ep:02d}/{args.epochs_s2}] tr_kmel={np.mean(km_ls) if km_ls else 0:.3f} | "
            f"val cos={vm['cos']:.4f} f0_r={vm['f0_r']:.3f} uv={vm['uv']:.3f} | "
            f"real cos={rvm['cos']:.4f} knn_mel={rvm['knn_mel']:.3f} f0_r={rvm['f0_r']:.3f} uv={rvm['uv']:.3f} | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )

    print(f"\n=== V4 TRAINING COMPLETE in {(time.time()-t0)/60:.1f} min! Saved to {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
