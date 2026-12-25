"""
Software Artificial Larynx v7 — Upstream Causal Translators with End-to-End Waveform Reconstruction Loss.

Supports two complementary training modes (sharing `/content/v7_cache` & `larynx_v7_wavlm_vocos.pt`):
  1. `--mode pure_noreal`:
       Trains `SuperCausalMemF0Net` (`wlbp6` + `dh2`) on 100% PURE `pseudo_whisper_v1`
       (0% `aidataset`!) with Stage 1 SSL+InfoNCE+F0/UV + Stage 2 End-to-End Waveform
       Reconstruction Polish (`WavLMVocosDecoder` -> MR-STFT + Waveform-Mel + Frozen-WavLM
       Round-Trip Loss). Directly tests dropping `aidataset` completely!
  2. `--mode e2e_direct`:
       Trains Zero-kNN `CausalStudioTranslator` (`[w_wlbp6, w_dh2] + studio_spk_id -> studio_wavlm + lf0 + uv`)
       end-to-end directly through `WavLMVocosDecoder` on 4 pure studio speakers
       (`tw_male`, `tw_female`, `SSB0005`, `expr_ex01` — ZERO `aidataset` timbre, ZERO kNN stitching!)
       with MR-STFT + Waveform-Mel + MPD/MRD LSGAN + Feature Matching + Frozen-WavLM Round-Trip Loss!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from vocos import Vocos

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from larynx_models import CausalStudioTranslator, SuperCausalMemF0Net, WavLMVocosDecoder
from train_larynx_v5_gan import (
    HOP,
    SR,
    MultiPeriodDiscriminator,
    MultiResSTFTDiscriminator,
    feat_match_loss,
)
from train_larynx_v7_vocos import (
    STUDIO_TARGETS,
    FrozenWavLMPerceptualLoss,
    MultiResSTFT4Loss,
    lsgan_d,
    lsgan_g,
)

STUDIO_SPK_LIST = [spk for _, spk in STUDIO_TARGETS.values()]  # ['tw_male', 'tw_female', 'SSB0005', 'expr_ex01']


def pearson_loss(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask > 0.5
    if m.sum() < 16:
        return pred.sum() * 0.0
    p = pred[m] - pred[m].mean()
    t = tgt[m] - tgt[m].mean()
    return 1.0 - (p * t).sum() / (torch.sqrt((p * p).sum() * (t * t).sum()) + 1e-6)


def augment_ssl(x: torch.Tensor) -> torch.Tensor:
    B, T, C = x.shape
    std = x.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    m_n = (torch.rand(B, 1, 1, device=x.device) < 0.75).float()
    x = x + m_n * (0.03 + 0.07 * torch.rand(B, 1, 1, device=x.device)) * std * torch.randn_like(x)
    m_a = (torch.rand(B, 1, 1, device=x.device) < 0.55).float()
    x = x * (1.0 + m_a * 0.14 * torch.randn(B, 1, C, device=x.device)) + m_a * 0.05 * std * torch.randn(B, 1, C, device=x.device)
    if T > 8:
        for b in range(B):
            if np.random.rand() < 0.30:
                ms = np.random.randint(0, T - 3)
                x[b, ms : ms + np.random.randint(1, 3), :] = 0.0
    return x


def load_v7_vocos(ckpt_path: Path, device: str):
    vocos_base = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device)
    mel_extractor = vocos_base.feature_extractor
    mel_extractor.eval()
    for p_ in mel_extractor.parameters():
        p_.requires_grad_(False)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    dec = WavLMVocosDecoder(
        vocos_base,
        wavlm_dim=cfg["wavlm_dim"],
        hid=cfg["hid"],
        mel_dim=cfg["mel_dim"],
        vocos_dim=cfg["vocos_dim"],
        dilations=tuple(cfg["dilations"]),
        drop=0.0,
    ).to(device)
    dec.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    dec.eval()
    for p_ in dec.parameters():
        p_.requires_grad_(False)
    return dec, mel_extractor


# =============================================================================
# Mode 1: Pure pseudo_whisper_v1 (0% aidataset) SuperCausalMemF0Net + E2E Wav Polish
# =============================================================================
class PureSynthDataset(Dataset):
    def __init__(self, cache_dir: Path, split: str, enc: str, meta: dict, seg_len: int = 80, steps: int = 8000, is_train: bool = True):
        sp = meta["splits"][split]
        N = sp["total_frames"]
        self.utts = [u for u in sp["utts"] if u["length"] >= 48]
        self.spk_f0 = meta["speaker_f0"]
        self.wx = np.memmap(cache_dir / f"{split}_{enc}.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.cx = np.memmap(cache_dir / f"{split}_clean_{enc}.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.mel = np.memmap(cache_dir / f"{split}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))
        self.f0 = np.memmap(cache_dir / f"{split}_f0.f16", dtype=np.float16, mode="r", shape=(N,))
        self.uv = np.memmap(cache_dir / f"{split}_uv.u8", dtype=np.uint8, mode="r", shape=(N,))
        self.wav = np.memmap(cache_dir / f"{split}_wav.i16", dtype=np.int16, mode="r", shape=(N * HOP,))
        self.seg_len = seg_len
        self.steps = steps
        self.is_train = is_train

    def __len__(self):
        return self.steps if self.is_train else min(len(self.utts), 200)

    def __getitem__(self, idx):
        u = self.utts[np.random.randint(0, len(self.utts))] if self.is_train else self.utts[idx * max(1, len(self.utts) // 200)]
        off, L, T = u["offset"], u["length"], self.seg_len
        if L >= T:
            st = np.random.randint(0, L - T + 1) if self.is_train else (L - T) // 2
            s, e, pad = off + st, off + st + T, 0
        else:
            s, e, pad = off, off + L, T - L
        wx = np.array(self.wx[s:e], dtype=np.float32)
        cx = np.array(self.cx[s:e], dtype=np.float32)
        mel = np.array(self.mel[s:e], dtype=np.float32)
        f0 = np.array(self.f0[s:e], dtype=np.float32)
        uv = np.array(self.uv[s:e], dtype=np.float32)
        wav = np.array(self.wav[s * HOP : e * HOP], dtype=np.float32) / 32767.0
        if pad > 0:
            wx = np.pad(wx, ((0, pad), (0, 0)), mode="edge")
            cx = np.pad(cx, ((0, pad), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
            f0 = np.pad(f0, (0, pad), mode="constant")
            uv = np.pad(uv, (0, pad), mode="constant")
            wav = np.pad(wav, (0, pad * HOP), mode="constant")
        f0_mu, f0_sd, _ = self.spk_f0.get(u["speaker_id"], (5.0, 0.22, 0))
        return (
            torch.from_numpy(wx), torch.from_numpy(cx), torch.from_numpy(mel),
            torch.from_numpy(f0), torch.from_numpy(uv), torch.from_numpy(wav),
            torch.tensor(f0_mu, dtype=torch.float32), torch.tensor(f0_sd, dtype=torch.float32),
        )


def train_pure_noreal(args, meta: dict, device: str):
    cache_dir, out_dir = Path(args.cache_dir), Path(args.out_dir)
    decoder, mel_extractor = load_v7_vocos(out_dir / "larynx_v7_wavlm_vocos.pt", device)
    stft_loss_fn = MultiResSTFT4Loss().to(device)
    wavlm_loss_fn = FrozenWavLMPerceptualLoss(device)

    for enc in args.encoders.split(","):
        enc = enc.strip()
        print(f"\n=== [v7 Pure No-Real (0% aidataset)] Training SuperCausalMemF0Net ({enc}) ===", flush=True)
        model = SuperCausalMemF0Net(in_dim=768, out_dim=768, hid=256, dilations=(1, 2, 4, 8, 1, 2, 4), drop=0.10).to(device)
        tr_ds = PureSynthDataset(cache_dir, "train", enc, meta, seg_len=80, steps=args.steps_per_epoch, is_train=True)
        va_ds = PureSynthDataset(cache_dir, "val", enc, meta, seg_len=80, is_train=False)
        tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)
        va_loader = DataLoader(va_ds, batch_size=24, shuffle=False, num_workers=2)

        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
        t0 = time.time()
        best_cos = -1e9

        for ep in range(1, args.epochs + 1):
            model.train()
            use_wav_loss = (enc == "wlbp6" and ep > max(4, args.epochs // 2))
            coss, stfts = [], []
            for batch in tr_loader:
                wx, cx, mel, f0, uv, wav_gt, f0_mu, f0_sd = [t.to(device) for t in batch]
                wx = augment_ssl(wx)
                lf0_abs = torch.log(torch.clamp(f0, 45.0, 450.0))
                lf0_z = torch.clamp((lf0_abs - f0_mu.unsqueeze(1)) / f0_sd.unsqueeze(1), -3.5, 3.5)
                en_gt = (mel.mean(dim=-1) + 4.0) / 3.0

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    q, pf0, puv, pen = model(wx)
                    qf = q.float()
                    qn = F.normalize(qf, p=2, dim=-1)
                    yn = F.normalize(cx.float(), p=2, dim=-1)
                    l_cos = (1.0 - (qn * yn).sum(-1)).mean()
                    l_l1 = F.l1_loss(qf, cx.float())
                    sel = torch.randperm(qn.shape[0] * qn.shape[1], device=device)[:512]
                    l_nce = F.cross_entropy(
                        torch.matmul(qn.reshape(-1, 768)[sel], yn.reshape(-1, 768)[sel].t()) / 0.06,
                        torch.arange(len(sel), device=device),
                    )
                    l_uv = F.binary_cross_entropy_with_logits(puv.float(), uv)
                    l_en = F.smooth_l1_loss(pen.float(), en_gt)
                    vm = uv > 0.5
                    if vm.sum() > 16:
                        vm_d = (uv[:, 1:] > 0.5) & (uv[:, :-1] > 0.5)
                        l_f0_dt = F.smooth_l1_loss(
                            (pf0.float()[:, 1:] - pf0.float()[:, :-1])[vm_d],
                            (lf0_z[:, 1:] - lf0_z[:, :-1])[vm_d],
                        ) if vm_d.sum() > 16 else pf0.float().sum() * 0.0
                        l_f0 = F.smooth_l1_loss(pf0.float()[vm], lf0_z[vm]) + 0.8 * pearson_loss(pf0.float(), lf0_z, uv) + 0.5 * l_f0_dt
                    else:
                        l_f0 = pf0.float().sum() * 0.0
                    loss = 1.0 * l_cos + 0.20 * l_l1 + 0.45 * l_nce + 0.35 * l_f0 + 0.25 * l_uv + 0.15 * l_en

                if use_wav_loss:
                    # End-to-end waveform reconstruction loss through frozen WavLMVocosDecoder!
                    pred_lf0 = torch.clamp(pf0.float() * f0_sd.unsqueeze(1) + f0_mu.unsqueeze(1), 3.8, 6.1)
                    pred_uv = torch.sigmoid(puv.float())
                    pwav = decoder(qf[:12], pred_lf0[:12], pred_uv[:12])
                    L = min(pwav.shape[-1], wav_gt.shape[-1])
                    pw_c = pwav.float()[..., 512 : L - 512]
                    wr_c = wav_gt[:12, 512 : L - 512]
                    l_stft = stft_loss_fn(pw_c, wr_c)
                    l_wlm = wavlm_loss_fn(pw_c, wr_c)
                    with torch.no_grad():
                        m_gt_w = mel_extractor(wr_c)
                    l_wmel = F.l1_loss(mel_extractor(pw_c), m_gt_w)
                    loss = loss + 0.35 * l_stft + 0.35 * l_wmel + 0.45 * l_wlm
                    stfts.append(l_stft.item())

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
                coss.append(1.0 - l_cos.item())

            sched.step()
            model.eval()
            vc, vf = [], []
            with torch.no_grad():
                for batch in va_loader:
                    wx, cx, _, f0, uv, _, f0_mu, f0_sd = [t.to(device) for t in batch]
                    q, pf0, _, _ = model(wx)
                    vc.append(F.cosine_similarity(q.float(), cx.float(), dim=-1).mean().item())
                    lf0_z = torch.clamp((torch.log(torch.clamp(f0, 45.0, 450.0)) - f0_mu.unsqueeze(1)) / f0_sd.unsqueeze(1), -3.5, 3.5)
                    m = uv > 0.5
                    if m.sum() >= 32:
                        p_ = pf0[m] - pf0[m].mean(); t_ = lf0_z[m] - lf0_z[m].mean()
                        vf.append(((p_ * t_).sum() / (torch.sqrt((p_ * p_).sum() * (t_ * t_).sum()) + 1e-6)).item())
            mcos = float(np.mean(vc))
            st_str = f" stft={np.mean(stfts):.3f}" if stfts else ""
            print(f"[pure_{enc} ep {ep:02d}/{args.epochs}] tr_cos={np.mean(coss):.4f}{st_str} | val_cos={mcos:.4f} f0_r={np.mean(vf):.3f} | {(time.time()-t0)/60:.1f}m", flush=True)
            if mcos > best_cos or ep == args.epochs:
                if mcos > best_cos:
                    best_cos = mcos
                torch.save(
                    {
                        "version": "v7_pure_noreal_super_causal",
                        "encoder": enc,
                        "in_dim": model.in_dim,
                        "out_dim": model.out_dim,
                        "hid": model.hid,
                        "dilations": model.dilations,
                        "state": {k: v.cpu().half() for k, v in model.state_dict().items()},
                        "val_cos": mcos,
                    },
                    out_dir / f"larynx_v7_pure_{enc}.pt",
                )


# =============================================================================
# Mode 2: Zero-kNN End-to-End CausalStudioTranslator -> WavLMVocosDecoder (GAN + Perceptual!)
# =============================================================================
class StudioE2EDataset(Dataset):
    """
    Samples 4 pristine studio speakers (`tw_male`, `tw_female`, `SSB0005`, `expr_ex01`)
    for direct end-to-end waveform reconstruction training (ZERO aidataset!).
    """

    def __init__(self, cache_dir: Path, meta: dict, seg_len: int = 80, steps: int = 4800):
        sp = meta["splits"]["train"]
        N = sp["total_frames"]
        self.spk_to_id = {spk: i for i, spk in enumerate(STUDIO_SPK_LIST)}
        self.spk_f0 = meta["speaker_f0"]
        self.by_spk = {i: [] for i in range(len(STUDIO_SPK_LIST))}
        for u in sp["utts"]:
            if u["length"] >= 48 and u["speaker_id"] in self.spk_to_id:
                self.by_spk[self.spk_to_id[u["speaker_id"]]].append(u)
        print("Studio E2E counts:", {STUDIO_SPK_LIST[i]: len(v) for i, v in self.by_spk.items()}, flush=True)

        self.w1 = np.memmap(cache_dir / "train_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.w2 = np.memmap(cache_dir / "train_dh2.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.cw = np.memmap(cache_dir / "train_clean_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.mel = np.memmap(cache_dir / "train_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))
        self.f0 = np.memmap(cache_dir / "train_f0.f16", dtype=np.float16, mode="r", shape=(N,))
        self.uv = np.memmap(cache_dir / "train_uv.u8", dtype=np.uint8, mode="r", shape=(N,))
        self.wav = np.memmap(cache_dir / "train_wav.i16", dtype=np.int16, mode="r", shape=(N * HOP,))
        self.seg_len = seg_len
        self.steps = steps

    def __len__(self):
        return self.steps

    def __getitem__(self, idx):
        sid = np.random.randint(0, len(STUDIO_SPK_LIST))
        utts = self.by_spk[sid]
        u = utts[np.random.randint(0, len(utts))]
        off, L, T = u["offset"], u["length"], self.seg_len
        if L >= T:
            st = np.random.randint(0, L - T + 1)
            s, e, pad = off + st, off + st + T, 0
        else:
            s, e, pad = off, off + L, T - L
        w1 = np.array(self.w1[s:e], dtype=np.float32)
        w2 = np.array(self.w2[s:e], dtype=np.float32)
        cw = np.array(self.cw[s:e], dtype=np.float32)
        mel = np.array(self.mel[s:e], dtype=np.float32)
        f0 = np.array(self.f0[s:e], dtype=np.float32)
        uv = np.array(self.uv[s:e], dtype=np.float32)
        wav = np.array(self.wav[s * HOP : e * HOP], dtype=np.float32) / 32767.0
        if pad > 0:
            w1 = np.pad(w1, ((0, pad), (0, 0)), mode="edge")
            w2 = np.pad(w2, ((0, pad), (0, 0)), mode="edge")
            cw = np.pad(cw, ((0, pad), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
            f0 = np.pad(f0, (0, pad), mode="constant")
            uv = np.pad(uv, (0, pad), mode="constant")
            wav = np.pad(wav, (0, pad * HOP), mode="constant")
        f0_mu, f0_sd, _ = self.spk_f0.get(u["speaker_id"], (4.9, 0.22, 0))
        return (
            torch.from_numpy(w1), torch.from_numpy(w2), torch.from_numpy(cw),
            torch.from_numpy(mel), torch.from_numpy(f0), torch.from_numpy(uv),
            torch.from_numpy(wav), torch.tensor(sid, dtype=torch.long),
            torch.tensor(f0_mu, dtype=torch.float32), torch.tensor(f0_sd, dtype=torch.float32),
        )


def train_e2e_direct(args, meta: dict, device: str):
    """
    Trains Zero-kNN `CausalStudioTranslator` directly through `WavLMVocosDecoder` with:
      - Universal multi-lingual phonetic alignment (using frozen 16.54h v4 teacher on all speakers!)
      - Direct studio WavLM + Waveform MR-STFT + Waveform-Mel + MPD/MRD LSGAN + Frozen-WavLM Round-Trip Loss!
    """
    cache_dir, out_dir = Path(args.cache_dir), Path(args.out_dir)
    decoder, mel_extractor = load_v7_vocos(out_dir / "larynx_v7_wavlm_vocos.pt", device)
    stft_loss_fn = MultiResSTFT4Loss().to(device)
    wavlm_loss_fn = FrozenWavLMPerceptualLoss(device)
    disc_mpd = MultiPeriodDiscriminator().to(device)
    disc_mrd = MultiResSTFTDiscriminator().to(device)
    disc_params = list(disc_mpd.parameters()) + list(disc_mrd.parameters())

    # Also build a universal multi-speaker dataset to distill universal phonetics into the shared encoder!
    sp_tr = meta["splits"]["train"]
    N_tr = sp_tr["total_frames"]
    univ_utts = [u for u in sp_tr["utts"] if u["length"] >= 48]
    mm_u_w1 = np.memmap(cache_dir / "train_wlbp6.f16", dtype=np.float16, mode="r", shape=(N_tr, 768))
    mm_u_w2 = np.memmap(cache_dir / "train_dh2.f16", dtype=np.float16, mode="r", shape=(N_tr, 768))
    mm_u_cw = np.memmap(cache_dir / "train_clean_wlbp6.f16", dtype=np.float16, mode="r", shape=(N_tr, 768))
    mm_u_f0 = np.memmap(cache_dir / "train_f0.f16", dtype=np.float16, mode="r", shape=(N_tr,))
    mm_u_uv = np.memmap(cache_dir / "train_uv.u8", dtype=np.uint8, mode="r", shape=(N_tr,))

    # Build studio codebooks on GPU so universal utterances can ALSO compute pseudo-target studio WavLM via k=4!
    studio_cbs = []
    for preset in STUDIO_TARGETS.keys():
        d = torch.load(out_dir / "studio_codebooks" / f"v7_cb_{preset}.pt", map_location="cpu", weights_only=False)
        studio_cbs.append({"w_raw": d["w_raw"].to(device), "w_norm": d["w_norm"].to(device), "f0_mu": d["f0_mu"], "f0_sd": d["f0_sd"]})

    model = CausalStudioTranslator(
        in_dim=1536, out_dim=768, num_speakers=len(STUDIO_SPK_LIST), spk_dim=128, hid=320,
        dilations=(1, 2, 4, 8, 1, 2, 4), drop=0.08,
    ).to(device)
    print(f"\n=== [v7-B Zero-kNN E2E Direct CausalStudioTranslator] params={sum(p.numel() for p in model.parameters())/1e6:.2f}M ===", flush=True)

    st_ds = StudioE2EDataset(cache_dir, meta, seg_len=80, steps=args.steps_per_epoch)
    st_loader = DataLoader(st_ds, batch_size=20, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)

    opt_g = torch.optim.AdamW(model.parameters(), lr=6.0e-4, weight_decay=1e-2, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc_params, lr=2.0e-4, weight_decay=1e-3, betas=(0.8, 0.99))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=3e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=2e-5)
    scaler_g = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(); disc_mpd.train(); disc_mrd.train()
        gan_w = 0.0 if ep <= 2 else min(1.0, (ep - 2) / 2.0)
        stfts, wlms, u_coss = [], [], []

        for step_i, batch in enumerate(st_loader):
            w1, w2, cw_gt, mel_gt, f0, uv, wav_gt, sid, f0_mu, f0_sd = [t.to(device) for t in batch]
            x = torch.cat([augment_ssl(w1), augment_ssl(w2)], dim=-1)
            lf0_abs = torch.log(torch.clamp(f0, 45.0, 450.0))
            lf0_z = torch.clamp((lf0_abs - f0_mu.unsqueeze(1)) / f0_sd.unsqueeze(1), -3.5, 3.5)
            en_gt = (mel_gt.mean(dim=-1) + 4.0) / 3.0

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                w_pred, pf0, puv, pen = model(x, sid)
            wf = w_pred.float()
            pred_lf0 = torch.clamp(pf0.float() * f0_sd.unsqueeze(1) + f0_mu.unsqueeze(1), 3.8, 6.1)
            pred_uv = torch.sigmoid(puv.float())
            pwav = decoder(wf, pred_lf0, pred_uv)
            L = min(pwav.shape[-1], wav_gt.shape[-1])
            pw_c = pwav.float()[..., 512 : L - 512]
            wr_c = wav_gt[..., 512 : L - 512]

            # 1) D step on studio waveforms
            if ep >= 2:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    rp_o, _ = disc_mpd(wr_c)
                    fp_o, _ = disc_mpd(pw_c.detach())
                    rs_o, _ = disc_mrd(wr_c)
                    fs_o, _ = disc_mrd(pw_c.detach())
                    loss_d = lsgan_d(rp_o, fp_o) + lsgan_d(rs_o, fs_o)
                scaler_d.scale(loss_d).backward()
                scaler_d.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(disc_params, 5.0)
                scaler_d.step(opt_d)
                scaler_d.update()

            # 2) G step: Studio E2E Waveform + Perceptual + Cross-Speaker Distillation Replay!
            opt_g.zero_grad(set_to_none=True)
            l_w_cos = (1.0 - F.cosine_similarity(wf, cw_gt, dim=-1)).mean()
            l_w_l1 = F.l1_loss(wf, cw_gt)
            l_stft = stft_loss_fn(pw_c, wr_c)
            l_wlm = wavlm_loss_fn(pw_c, wr_c)
            with torch.no_grad():
                m_gt_w = mel_extractor(wr_c)
            l_wmel = F.l1_loss(mel_extractor(pw_c), m_gt_w)

            l_uv = F.binary_cross_entropy_with_logits(puv.float(), uv)
            l_en = F.smooth_l1_loss(pen.float(), en_gt)
            vm = uv > 0.5
            l_f0 = (F.smooth_l1_loss(pf0.float()[vm], lf0_z[vm]) + 0.8 * pearson_loss(pf0.float(), lf0_z, uv)) if vm.sum() > 16 else pf0.float().sum() * 0.0

            loss_g = (
                1.2 * l_w_cos + 0.25 * l_w_l1
                + 1.6 * l_stft + 1.4 * l_wmel + 2.2 * l_wlm
                + 0.45 * l_f0 + 0.30 * l_uv + 0.15 * l_en
            )
            if gan_w > 0.0:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    with torch.no_grad():
                        _, rp_fm = disc_mpd(wr_c)
                        _, rs_fm = disc_mrd(wr_c)
                    fp_o, fp_fm = disc_mpd(pw_c)
                    fs_o, fs_fm = disc_mrd(pw_c)
                loss_g = loss_g + gan_w * (0.40 * (lsgan_g(fp_o) + lsgan_g(fs_o)) + 1.8 * (feat_match_loss(rp_fm, fp_fm) + feat_match_loss(rs_fm, fs_fm)))

            # Cross-lingual / multi-speaker generalization replay every step (distills k=4 studio targets on random non-studio speakers!)
            if step_i % 2 == 0:
                bu = 12
                uw1_l, uw2_l, ucw_l, uf0_l, uuv_l, umu_l, usd_l = [], [], [], [], [], [], []
                for _ in range(bu):
                    u = univ_utts[np.random.randint(0, len(univ_utts))]
                    st_u = np.random.randint(0, max(1, u["length"] - 80 + 1))
                    s0, e0 = u["offset"] + st_u, u["offset"] + st_u + min(80, u["length"])
                    pad_u = 80 - (e0 - s0)
                    a1 = np.array(mm_u_w1[s0:e0], dtype=np.float32)
                    a2 = np.array(mm_u_w2[s0:e0], dtype=np.float32)
                    ac = np.array(mm_u_cw[s0:e0], dtype=np.float32)
                    af = np.array(mm_u_f0[s0:e0], dtype=np.float32)
                    au = np.array(mm_u_uv[s0:e0], dtype=np.float32)
                    if pad_u > 0:
                        a1 = np.pad(a1, ((0, pad_u), (0, 0)), mode="edge")
                        a2 = np.pad(a2, ((0, pad_u), (0, 0)), mode="edge")
                        ac = np.pad(ac, ((0, pad_u), (0, 0)), mode="edge")
                        af = np.pad(af, (0, pad_u), mode="constant")
                        au = np.pad(au, (0, pad_u), mode="constant")
                    fm, fs, _ = meta["speaker_f0"].get(u["speaker_id"], (4.9, 0.22, 0))
                    uw1_l.append(a1); uw2_l.append(a2); ucw_l.append(ac); uf0_l.append(af); uuv_l.append(au)
                    umu_l.append(fm); usd_l.append(fs)
                uw1 = torch.from_numpy(np.stack(uw1_l)).to(device)
                uw2 = torch.from_numpy(np.stack(uw2_l)).to(device)
                ucw = torch.from_numpy(np.stack(ucw_l)).to(device)
                uf0 = torch.from_numpy(np.stack(uf0_l)).to(device)
                uuv = torch.from_numpy(np.stack(uuv_l)).to(device)
                umu = torch.tensor(umu_l, device=device, dtype=torch.float32).unsqueeze(1)
                usd = torch.tensor(usd_l, device=device, dtype=torch.float32).unsqueeze(1)
                u_sid = torch.randint(0, len(STUDIO_SPK_LIST), (bu,), device=device)

                # Build clean studio k=4 WavLM pseudo-targets for these unseen/cross-lingual speakers!
                with torch.no_grad():
                    ucw_n = F.normalize(ucw, p=2, dim=-1).half()
                    u_tgt = torch.empty_like(ucw)
                    for bi in range(bu):
                        cb = studio_cbs[int(u_sid[bi].item())]
                        sim_u = torch.matmul(ucw_n[bi], cb["w_norm"].t()).float()
                        ts_u, idx_u = torch.topk(sim_u, k=4, dim=-1)
                        wu = F.softmax(ts_u / 0.05, dim=-1)
                        u_tgt[bi] = torch.sum(cb["w_raw"][idx_u].float() * wu.unsqueeze(-1), dim=-2)

                ux = torch.cat([augment_ssl(uw1), augment_ssl(uw2)], dim=-1)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    uw_pr, upf0, upuv, _ = model(ux, u_sid)
                uw_f = uw_pr.float()
                lu_cos = (1.0 - F.cosine_similarity(uw_f, u_tgt, dim=-1)).mean()
                lu_l1 = F.l1_loss(uw_f, u_tgt)
                lu_uv = F.binary_cross_entropy_with_logits(upuv.float(), uuv)
                ulf0_z = torch.clamp((torch.log(torch.clamp(uf0, 45.0, 450.0)) - umu) / usd, -3.5, 3.5)
                uvm = uuv > 0.5
                lu_f0 = (F.smooth_l1_loss(upf0.float()[uvm], ulf0_z[uvm]) + 0.8 * pearson_loss(upf0.float(), ulf0_z, uuv)) if uvm.sum() > 16 else upf0.float().sum() * 0.0
                loss_g = loss_g + 0.85 * (lu_cos + 0.25 * lu_l1 + 0.35 * lu_f0 + 0.25 * lu_uv)
                u_coss.append(1.0 - lu_cos.item())

            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler_g.step(opt_g)
            scaler_g.update()
            stfts.append(l_stft.item()); wlms.append(l_wlm.item())

        sched_g.step(); sched_d.step()
        print(
            f"[v7-B E2E ep {ep:02d}/{args.epochs}] stft={np.mean(stfts):.3f} wlm={np.mean(wlms):.3f} univ_cos={np.mean(u_coss):.4f} | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )
        ck = {
            "version": "v7_e2e_direct_studio",
            "speakers": STUDIO_SPK_LIST,
            "speaker_presets": list(STUDIO_TARGETS.keys()),
            "speaker_f0": {
                preset: (studio_cbs[i]["f0_mu"], studio_cbs[i]["f0_sd"])
                for i, preset in enumerate(STUDIO_TARGETS.keys())
            },
            "cfg": {
                "in_dim": model.in_dim, "out_dim": model.out_dim,
                "num_speakers": model.num_speakers, "spk_dim": model.spk_dim,
                "hid": model.hid, "dilations": model.dilations,
            },
            "state": {k: v.cpu().half() for k, v in model.state_dict().items()},
            "epoch": ep,
        }
        torch.save(ck, out_dir / "larynx_v7_e2e_direct.pt")
        if ep in (6, args.epochs):
            torch.save(ck, out_dir / f"larynx_v7_e2e_direct_ep{ep:02d}.pt")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["pure_noreal", "e2e_direct"])
    p.add_argument("--cache_dir", default="/content/v7_cache")
    p.add_argument("--out_dir", default="/content/v7_ckpts")
    p.add_argument("--encoders", default="wlbp6,dh2")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps_per_epoch", type=int, default=4800)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = torch.load(Path(args.cache_dir) / "meta.pt", map_location="cpu", weights_only=False)
    if args.mode == "pure_noreal":
        train_pure_noreal(args, meta, device)
    else:
        train_e2e_direct(args, meta, device)


if __name__ == "__main__":
    main()
