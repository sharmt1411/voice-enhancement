"""
Software Artificial Larynx v7 — Universal 24kHz WavLM-L6 + Harmonic F0/UV Neural Vocoder (`WavLMVocosDecoder`)
& Pure-Studio WavLM Codebooks (100% aidataset-free target timbre!).

Key upgrades over v4/v6:
  1. ZERO `aidataset` in output timbre or vocoder training: trained exclusively on 15.2h clean
     multi-lingual/studio `pseudo_whisper_v1` audio (broadcast-grade studio timbre).
  2. Eliminates Soft-kNN 24-frame Mel averaging completely: decodes directly from sharp k=4
     WavLM-L6 features (or continuous end-to-end translated WavLM-L6) + continuous harmonic F0/UV
     via a zero-initialized 512-d residual bridge into pretrained `charactr/vocos-mel-24khz`.
  3. Full Waveform + Perceptual Reconstruction Losses:
       - Auxiliary Mel-L1 + FreqGrad + TimeGrad (anchors Vocos embed manifold)
       - Waveform Re-Extracted Mel-L1 (`vocos.feature_extractor(pred_wav)`)
       - 4-Scale Multi-Resolution STFT Loss (256/512/1024/2048 + >2kHz consonant clarity)
       - Frozen `WavLM-base+ L6` Perceptual/Semantic Round-Trip Loss (`WavLM(pred_wav)` vs `WavLM(gt_wav)`)
       - Bounded HiFi-GAN MPD (2,3,5,7,11) + MRD (256,512,1024) LSGAN + Feature Matching
  4. Training-time Leave-Utterance-Out k=4 WavLM-kNN + SSL/F0 jitter augmentation so the
     vocoder renders seamless, organic, zero-buzz 24kHz human speech in live streaming!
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
import torchaudio
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, WavLMModel
from vocos import Vocos

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from larynx_models import WavLMVocosDecoder
from train_larynx_v5_gan import (
    HOP,
    SR,
    MultiPeriodDiscriminator,
    MultiResSTFTDiscriminator,
    feat_match_loss,
)

SR_SSL = 16000

STUDIO_TARGETS = {
    "studio_tw_male": ("train", "tw_male"),        # 13.0 min warm broadcast Mandarin male
    "studio_tw_female": ("train", "tw_female"),    # 14.9 min clear broadcast Mandarin female
    "studio_cn_aishell": ("train", "SSB0005"),     # 14.0 min AISHELL-3 Mandarin studio
    "studio_en_expr": ("train", "expr_ex01"),      # 26.3 min Expresso Neumann studio male
}


class MultiResSTFT4Loss(nn.Module):
    """4-scale MR-STFT loss (256..2048) covering both low-frequency F0 harmonics & >2kHz consonants."""

    def __init__(
        self,
        fft_sizes=(256, 512, 1024, 2048),
        hop_sizes=(64, 128, 256, 512),
        win_lengths=(256, 512, 1024, 2048),
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, wl in enumerate(win_lengths):
            self.register_buffer(f"win_{i}", torch.hann_window(wl), persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        L = min(pred.shape[-1], target.shape[-1])
        pred = pred[..., :L].float()
        target = target[..., :L].float()
        total = 0.0
        for i, (n_fft, hop, wl) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
            if L < wl:
                continue
            win = getattr(self, f"win_{i}")
            sp = torch.stft(pred, n_fft, hop, wl, win, return_complex=True)
            st = torch.stft(target, n_fft, hop, wl, win, return_complex=True)
            mp = torch.sqrt(sp.real.pow(2) + sp.imag.pow(2) + 1e-7)
            mt = torch.sqrt(st.real.pow(2) + st.imag.pow(2) + 1e-7)
            sc = torch.norm(mt - mp, p="fro", dim=(-2, -1)) / (torch.norm(mt, p="fro", dim=(-2, -1)) + 1e-6)
            lm = F.l1_loss(torch.log(mp + 1e-5), torch.log(mt + 1e-5))
            hf_bin = int(n_fft * 2000 / SR)
            lm_hf = F.l1_loss(torch.log(mp[..., hf_bin:, :] + 1e-5), torch.log(mt[..., hf_bin:, :] + 1e-5))
            total = total + sc.mean() + lm + 0.55 * lm_hf
        return total / len(self.fft_sizes)


class FrozenWavLMPerceptualLoss(nn.Module):
    """Differentiable round-trip perceptual/semantic reconstruction loss through frozen WavLM-base+ L6."""

    def __init__(self, device: str):
        super().__init__()
        self.resampler = torchaudio.transforms.Resample(SR, SR_SSL).to(device)
        model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device)
        model.encoder.layers = model.encoder.layers[:6]
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.wavlm = model

    def _feat(self, wav_24k: torch.Tensor) -> torch.Tensor:
        w16 = self.resampler(wav_24k.float())
        # Normalize RMS mildly just like WavLM pretraining expects
        w16 = w16 / (w16.std(dim=-1, keepdim=True).clamp(min=1e-4))
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=w16.is_cuda):
            h = self.wavlm(w16, output_hidden_states=True).hidden_states[6]
        return h.float()

    def forward(self, pred_wav: torch.Tensor, gt_wav: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            h_gt = self._feat(gt_wav)
        h_pr = self._feat(pred_wav)
        T = min(h_pr.shape[1], h_gt.shape[1])
        h_pr = h_pr[:, :T, :]
        h_gt = h_gt[:, :T, :]
        cos_l = (1.0 - F.cosine_similarity(h_pr, h_gt, dim=-1)).mean()
        l1_l = F.l1_loss(h_pr, h_gt)
        return cos_l + 0.15 * l1_l


def lsgan_d(real_outs, fake_outs):
    return sum(0.5 * ((r - 1.0).pow(2).mean() + f.pow(2).mean()) for r, f in zip(real_outs, fake_outs)) / len(real_outs)


def lsgan_g(fake_outs):
    return sum(0.5 * (f - 1.0).pow(2).mean() for f in fake_outs) / len(fake_outs)


@torch.no_grad()
def ensure_clean_ssl(cache_dir: Path, meta: dict, enc: str, device: str):
    """Extract full-utterance clean SSL (`wlbp6` or `dh2`) for all splits from cached `*_wav.i16`."""
    splits = [sp for sp in ["train", "val", "real_train", "real_val"] if sp in meta["splits"]]
    needed = [sp for sp in splits if not (cache_dir / f"{sp}_clean_{enc}.f16").exists()]
    if not needed:
        print(f"All *_clean_{enc}.f16 already cached!", flush=True)
        return

    print(f"Extracting clean full-utterance {enc} for splits: {needed}...", flush=True)
    t0 = time.time()
    if enc == "wlbp6":
        model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device)
        model.encoder.layers = model.encoder.layers[:6]
        layer = 6
    elif enc == "dh2":
        model = AutoModel.from_pretrained("ntu-spml/distilhubert").to(device)
        layer = 2
    else:
        raise ValueError(enc)
    model.eval()
    resampler = torchaudio.transforms.Resample(SR, SR_SSL).to(device)

    for sp_name in needed:
        sp = meta["splits"][sp_name]
        utts = sp["utts"]
        N = sp["total_frames"]
        wav_mm = np.memmap(cache_dir / f"{sp_name}_wav.i16", dtype=np.int16, mode="r", shape=(N * HOP,))
        out_path = cache_dir / f"{sp_name}_clean_{enc}.f16"
        out_mm = np.memmap(out_path, dtype=np.float16, mode="w+", shape=(N, 768))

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
                h = model(t16, attention_mask=attn, output_hidden_states=True).hidden_states[layer]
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
                print(f"  [{sp_name}/{enc}] {b0}/{len(order)} utts ({time.time()-t0:.1f}s)", flush=True)

        out_mm.flush()
        del out_mm
        print(f"  [{sp_name}/{enc}] DONE ({N:,} frames, {time.time()-t0:.1f}s)", flush=True)

    del model, resampler
    torch.cuda.empty_cache()


def build_studio_wavlm_codebooks(cache_dir: Path, meta: dict, out_dir: Path) -> dict[str, Path]:
    """
    Build PURE STUDIO WavLM-L6 + DH2 codebooks (ZERO aidataset!) for sharp k=4 WavLM-kNN-VC.
    Stores BOTH raw unnormalized clean_wlbp6 (exact input distribution for WavLMVocosDecoder!)
    and L2-normalized clean_wlbp6 / clean_dh2 (for fast cosine cascade retrieval).
    """
    cb_dir = out_dir / "studio_codebooks"
    cb_dir.mkdir(parents=True, exist_ok=True)
    sp = meta["splits"]["train"]
    N = sp["total_frames"]
    mm_w = np.memmap(cache_dir / "train_clean_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
    mm_d = np.memmap(cache_dir / "train_clean_dh2.f16", dtype=np.float16, mode="r", shape=(N, 768))
    mm_f0 = np.memmap(cache_dir / "train_f0.f16", dtype=np.float16, mode="r", shape=(N,))
    mm_uv = np.memmap(cache_dir / "train_uv.u8", dtype=np.uint8, mode="r", shape=(N,))

    built = {}
    for preset, (_, spk_id) in STUDIO_TARGETS.items():
        utts = [u for u in sp["utts"] if u["speaker_id"] == spk_id]
        if not utts:
            print(f"  [WARN] No utts for {preset} ({spk_id})", flush=True)
            continue
        w_l, d_l, f0_l, uv_l = [], [], [], []
        utt_ranges = []
        cursor = 0
        for u in utts:
            s, e = u["offset"], u["offset"] + u["length"]
            w_l.append(np.array(mm_w[s:e], dtype=np.float32))
            d_l.append(np.array(mm_d[s:e], dtype=np.float32))
            f0_l.append(np.array(mm_f0[s:e], dtype=np.float32))
            uv_l.append(np.array(mm_uv[s:e], dtype=np.float32))
            utt_ranges.append((u["offset"], cursor, cursor + u["length"]))
            cursor += u["length"]

        w_raw_all = np.concatenate(w_l, 0)
        d_raw_all = np.concatenate(d_l, 0)
        f0_all = np.concatenate(f0_l, 0)
        uv_all = np.concatenate(uv_l, 0)

        # Target ~30k-45k compact frames (stride 2 if > 60k frames so CPU matmul stays ultra-fast!)
        stride = 2 if len(w_raw_all) > 60000 else 1
        w_raw = torch.from_numpy(w_raw_all[::stride])
        d_raw = torch.from_numpy(d_raw_all[::stride])
        w_norm = F.normalize(w_raw, p=2, dim=-1).half()
        d_norm = F.normalize(d_raw, p=2, dim=-1).half()
        f0_s = f0_all[::stride]
        uv_s = uv_all[::stride]
        lf0 = torch.log(torch.clamp(torch.from_numpy(f0_s).float(), min=45.0, max=450.0)).half()
        uv_t = torch.from_numpy(uv_s).half()

        vf0 = f0_s[uv_s > 0.5]
        lv = np.log(np.clip(vf0, 45.0, 450.0)) if len(vf0) >= 20 else np.array([4.8])
        f0_mu = float(lv.mean())
        f0_sd = float(np.clip(lv.std() if len(lv) > 1 else 0.22, 0.10, 0.45))

        cb_path = cb_dir / f"v7_cb_{preset}.pt"
        torch.save(
            {
                "version": "v7_studio_wavlm_cb",
                "preset": preset,
                "speaker_id": spk_id,
                "stride": stride,
                "w_raw": w_raw.half(),     # [N_cb, 768] raw WavLM-L6 for direct WavLMVocosDecoder
                "w_norm": w_norm,          # [N_cb, 768] unit-norm WavLM-L6 for cosine search
                "d_norm": d_norm,          # [N_cb, 768] unit-norm DistilHuBERT-L2 for cascade prefilter
                "lf0": lf0,
                "uv": uv_t,
                "f0_mu": f0_mu,
                "f0_sd": f0_sd,
                "utt_ranges": utt_ranges,
            },
            cb_path,
        )
        built[preset] = cb_path
        print(
            f"  Studio CB '{preset}' ({spk_id}): {w_raw.shape[0]:,} frames (stride={stride}), "
            f"F0_mu={np.exp(f0_mu):.1f}Hz (sd={f0_sd:.3f}) -> {cb_path.name}",
            flush=True,
        )
    return built


class CleanVocosDataset(Dataset):
    """
    100% Pure pseudo_whisper_v1 clean dataset (ZERO aidataset!) for training `WavLMVocosDecoder`.
    Upweights our 4 pristine studio speakers to 40% so studio-speaker rendering & LOO k=4 kNN
    adaptation get super-high exposure while retaining universal 1,992-speaker generalization.
    """

    def __init__(
        self,
        cache_dir: Path,
        split_name: str,
        meta: dict,
        seg_len: int = 80,
        steps_per_epoch: int = 6400,
        is_train: bool = True,
    ):
        sp = meta["splits"][split_name]
        N = sp["total_frames"]
        self.utts = [u for u in sp["utts"] if u["length"] >= 48]
        self.studio_spks = {spk for _, spk in STUDIO_TARGETS.values()}
        self.studio_utts = [u for u in self.utts if u["speaker_id"] in self.studio_spks]
        self.spk_to_idx = {spk: i for i, (_, spk) in enumerate(STUDIO_TARGETS.values())}

        # Build utterance -> codebook range map for exact Leave-Utterance-Out k=4 kNN augmentation
        self.utt_cb_range = {}
        for _, spk_id in STUDIO_TARGETS.values():
            cur = 0
            for u in sp["utts"]:
                if u["speaker_id"] == spk_id:
                    self.utt_cb_range[u["offset"]] = (cur, cur + u["length"])
                    cur += u["length"]

        self.c_wlbp6 = np.memmap(cache_dir / f"{split_name}_clean_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.mel = np.memmap(cache_dir / f"{split_name}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))
        self.f0 = np.memmap(cache_dir / f"{split_name}_f0.f16", dtype=np.float16, mode="r", shape=(N,))
        self.uv = np.memmap(cache_dir / f"{split_name}_uv.u8", dtype=np.uint8, mode="r", shape=(N,))
        self.wav = np.memmap(cache_dir / f"{split_name}_wav.i16", dtype=np.int16, mode="r", shape=(N * HOP,))
        self.seg_len = seg_len
        self.steps_per_epoch = steps_per_epoch
        self.is_train = is_train

    def __len__(self):
        return self.steps_per_epoch if self.is_train else min(len(self.utts), 160)

    def __getitem__(self, idx):
        if self.is_train:
            if self.studio_utts and np.random.rand() < 0.42:
                utt = self.studio_utts[np.random.randint(0, len(self.studio_utts))]
            else:
                utt = self.utts[np.random.randint(0, len(self.utts))]
        else:
            utt = self.utts[idx * max(1, len(self.utts) // 160)]

        off, L, T = utt["offset"], utt["length"], self.seg_len
        if L >= T:
            st = np.random.randint(0, L - T + 1) if self.is_train else (L - T) // 2
            s, e, pad = off + st, off + st + T, 0
        else:
            s, e, pad = off, off + L, T - L

        cw = np.array(self.c_wlbp6[s:e], dtype=np.float32)
        mel = np.array(self.mel[s:e], dtype=np.float32)
        f0 = np.array(self.f0[s:e], dtype=np.float32)
        uv = np.array(self.uv[s:e], dtype=np.float32)
        wav = np.array(self.wav[s * HOP : e * HOP], dtype=np.float32) / 32767.0
        if pad > 0:
            cw = np.pad(cw, ((0, pad), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
            f0 = np.pad(f0, (0, pad), mode="constant")
            uv = np.pad(uv, (0, pad), mode="constant")
            wav = np.pad(wav, (0, pad * HOP), mode="constant")

        lf0 = np.log(np.clip(f0, 45.0, 450.0)).astype(np.float32)
        spk_idx = self.spk_to_idx.get(utt["speaker_id"], -1)
        cb_s, cb_e = self.utt_cb_range.get(off, (-1, -1))
        return (
            torch.from_numpy(cw),
            torch.from_numpy(mel),
            torch.from_numpy(lf0),
            torch.from_numpy(uv),
            torch.from_numpy(wav),
            torch.tensor(spk_idx, dtype=torch.long),
            torch.tensor(cb_s, dtype=torch.long),
            torch.tensor(cb_e, dtype=torch.long),
        )


@torch.no_grad()
def apply_realism_aug(
    cw: torch.Tensor,
    lf0: torch.Tensor,
    uv: torch.Tensor,
    spk_idx: torch.Tensor,
    cb_s: torch.Tensor,
    cb_e: torch.Tensor,
    studio_cbs_gpu: list[dict],
    knn_prob: float = 0.60,
):
    """
    Simulates real streaming WavLM-kNN (k=4, leave-utterance-out) & direct-translator noise
    so `WavLMVocosDecoder` produces crisp, zero-buzz studio speech at live streaming time!
    """
    B, T, D = cw.shape
    cw_in = cw.clone()
    lf0_in = lf0.clone()
    uv_in = uv.clone()

    for b in range(B):
        si = int(spk_idx[b].item())
        if si >= 0 and np.random.rand() < knn_prob:
            cb = studio_cbs_gpu[si]
            # Mild query jitter before LOO k=4 retrieval to mimic whisper->clean query error!
            q = cw[b]
            if np.random.rand() < 0.65:
                sig = 0.04 + 0.08 * np.random.rand()
                q = q + sig * q.std() * torch.randn_like(q)
            qn = F.normalize(q, p=2, dim=-1).half()
            sim = torch.matmul(qn, cb["w_norm"].t()).float()  # [T, N_cb]
            st_c = int(cb_s[b].item()) // cb["stride"] - 80
            en_c = int(cb_e[b].item()) // cb["stride"] + 80
            ar = torch.arange(cb["w_norm"].shape[0], device=cw.device)
            sim.masked_fill_((ar >= st_c) & (ar <= en_c), -1e4)
            k = int(np.random.choice([4, 6]))
            ts, idx = torch.topk(sim, k=k, dim=-1)
            w = F.softmax(ts / 0.05, dim=-1)
            cw_in[b] = torch.sum(cb["w_raw"][idx].float() * w.unsqueeze(-1), dim=-2)
        elif np.random.rand() < 0.55:
            # Mild continuous SSL noise for direct end-to-end robustness
            sig = 0.02 + 0.06 * np.random.rand()
            cw_in[b] = cw[b] + sig * cw[b].std() * torch.randn_like(cw[b])

        # Mild natural F0/UV jitter
        if np.random.rand() < 0.50:
            lf0_in[b] = torch.clamp(lf0[b] + 0.025 * torch.randn_like(lf0[b]), 3.8, 6.1)
        if np.random.rand() < 0.35:
            uv_in[b] = torch.clamp(uv[b] * (0.90 + 0.10 * torch.rand_like(uv[b])), 0.0, 1.0)

    return cw_in, lf0_in, uv_in


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", default="/content/v7_cache")
    p.add_argument("--out_dir", default="/content/v7_ckpts")
    p.add_argument("--epochs_warm", type=int, default=3)
    p.add_argument("--epochs_gan", type=int, default=9)
    p.add_argument("--steps_per_epoch", type=int, default=5600)
    p.add_argument("--batch_size", type=int, default=20)
    p.add_argument("--seg_len", type=int, default=80)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_dir, out_dir = Path(args.cache_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = torch.load(cache_dir / "meta.pt", map_location="cpu", weights_only=False)

    # 1. Extract clean_wlbp6 + clean_dh2 (~2.5 min on T4 if not cached)
    ensure_clean_ssl(cache_dir, meta, "wlbp6", device)
    ensure_clean_ssl(cache_dir, meta, "dh2", device)

    # 2. Build 100% pure-studio WavLM-L6 + DH2 codebooks (ZERO aidataset!)
    print("\n=== Building 100% Pure-Studio WavLM Codebooks (ZERO aidataset) ===", flush=True)
    cb_paths = build_studio_wavlm_codebooks(cache_dir, meta, out_dir)

    studio_cbs_gpu = []
    for preset in STUDIO_TARGETS.keys():
        d = torch.load(cb_paths[preset], map_location="cpu", weights_only=False)
        studio_cbs_gpu.append(
            {
                "w_raw": d["w_raw"].to(device),
                "w_norm": d["w_norm"].to(device),
                "stride": int(d["stride"]),
            }
        )

    # 3. Initialize WavLMVocosDecoder from pretrained charactr/vocos-mel-24khz
    vocos_base = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device)
    mel_extractor = vocos_base.feature_extractor
    mel_extractor.eval()
    for param in mel_extractor.parameters():
        param.requires_grad_(False)

    decoder = WavLMVocosDecoder(vocos_base, wavlm_dim=768, hid=256, mel_dim=100, vocos_dim=512, dilations=(1, 2, 4), drop=0.05).to(device)
    bridge_params = [
        p_ for n, p_ in decoder.named_parameters()
        if not n.startswith("backbone.") and not n.startswith("head.")
    ]
    vocos_params = [
        p_ for n, p_ in decoder.named_parameters()
        if n.startswith("backbone.") or n.startswith("head.")
    ]
    print(
        f"WavLMVocosDecoder params: bridge={sum(p_.numel() for p_ in bridge_params)/1e6:.2f}M, "
        f"vocos={sum(p_.numel() for p_ in vocos_params)/1e6:.2f}M",
        flush=True,
    )

    stft_loss_fn = MultiResSTFT4Loss().to(device)
    wavlm_loss_fn = FrozenWavLMPerceptualLoss(device)
    disc_mpd = MultiPeriodDiscriminator().to(device)
    disc_mrd = MultiResSTFTDiscriminator().to(device)
    disc_params = list(disc_mpd.parameters()) + list(disc_mrd.parameters())

    tr_ds = CleanVocosDataset(cache_dir, "train", meta, seg_len=args.seg_len, steps_per_epoch=args.steps_per_epoch, is_train=True)
    va_ds = CleanVocosDataset(cache_dir, "val", meta, seg_len=args.seg_len, is_train=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=2)

    total_epochs = args.epochs_warm + args.epochs_gan
    t0 = time.time()

    # Phase 1: freeze Vocos backbone/head, warm up bridge cleanly
    for p_ in vocos_params:
        p_.requires_grad_(False)
    opt_g = torch.optim.AdamW(bridge_params, lr=8.0e-4, weight_decay=1e-2, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc_params, lr=2.0e-4, weight_decay=1e-3, betas=(0.8, 0.99))
    scaler_g = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    best_val = 1e9
    print(f"\n=== Training WavLMVocosDecoder ({args.epochs_warm} warm + {args.epochs_gan} joint GAN+Perceptual epochs) ===", flush=True)

    for ep in range(1, total_epochs + 1):
        # Transition to Phase 2: unfreeze Vocos backbone + head with conservative LR + cosine schedule
        if ep == args.epochs_warm + 1:
            print("\n--- Phase 2: Unfreezing Vocos Backbone+Head + MPD/MRD LSGAN + WavLM Round-Trip ---", flush=True)
            for p_ in vocos_params:
                p_.requires_grad_(True)
            opt_g = torch.optim.AdamW(
                [
                    {"params": bridge_params, "lr": 3.5e-4},
                    {"params": vocos_params, "lr": 1.0e-4},
                ],
                weight_decay=1e-2,
                betas=(0.8, 0.99),
            )
            sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs_gan, eta_min=1.5e-5)
            sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs_gan, eta_min=1.5e-5)

        decoder.train()
        if ep <= args.epochs_warm:
            decoder.backbone.eval()
            decoder.head.eval()
        disc_mpd.train()
        disc_mrd.train()

        # Ramp GAN cleanly after 1 epoch of D warmup in Phase 2
        if ep <= args.epochs_warm:
            gan_w = 0.0
            train_d = (ep == args.epochs_warm)  # Pre-warm D on last warm epoch!
        else:
            gan_w = min(1.0, (ep - args.epochs_warm) / 2.0)
            train_d = True

        d_ls, stft_ls, wlm_ls, wmel_ls = [], [], [], []
        for batch in tr_loader:
            cw, mel_gt, lf0, uv, wav_gt, spk_idx, cb_s, cb_e = [t.to(device) for t in batch]
            cw_in, lf0_in, uv_in = apply_realism_aug(
                cw, lf0, uv, spk_idx, cb_s, cb_e, studio_cbs_gpu,
                knn_prob=0.35 if ep <= args.epochs_warm else 0.65,
            )

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                pwav, mel_aux = decoder(cw_in, lf0_in, uv_in, return_mel=True)

            pwav_f = pwav.float()
            L = min(pwav_f.shape[-1], wav_gt.shape[-1])
            pwav_c = pwav_f[..., 512 : L - 512]
            wav_r = wav_gt[..., 512 : L - 512]

            # 1) Discriminator step
            if train_d:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    rp_o, _ = disc_mpd(wav_r)
                    fp_o, _ = disc_mpd(pwav_c.detach())
                    rs_o, _ = disc_mrd(wav_r)
                    fs_o, _ = disc_mrd(pwav_c.detach())
                    loss_d = lsgan_d(rp_o, fp_o) + lsgan_d(rs_o, fs_o)
                scaler_d.scale(loss_d).backward()
                scaler_d.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(disc_params, 5.0)
                scaler_d.step(opt_d)
                scaler_d.update()
                d_ls.append(loss_d.item())

            # 2) Generator step (Full Waveform + Perceptual Reconstruction Losses!)
            opt_g.zero_grad(set_to_none=True)
            mel_aux_f = mel_aux.float()
            l_mel_aux = (
                F.l1_loss(mel_aux_f, mel_gt)
                + 0.6 * F.l1_loss(mel_aux_f[:, :, 1:] - mel_aux_f[:, :, :-1], mel_gt[:, :, 1:] - mel_gt[:, :, :-1])
                + 0.4 * F.l1_loss(mel_aux_f[:, 1:, :] - mel_aux_f[:, :-1, :], mel_gt[:, 1:, :] - mel_gt[:, :-1, :])
            )
            # Re-extracted waveform Mel L1
            with torch.no_grad():
                m_gt_w = mel_extractor(wav_r)
            m_pr_w = mel_extractor(pwav_c)
            l_wav_mel = F.l1_loss(m_pr_w, m_gt_w)

            # 4-scale Multi-Res STFT with >2kHz emphasis
            l_stft = stft_loss_fn(pwav_c, wav_r)

            # Frozen WavLM-base+ L6 Perceptual Round-Trip Reconstruction Loss!
            l_wlm = wavlm_loss_fn(pwav_c, wav_r)

            loss_g = 1.0 * l_mel_aux + 2.0 * l_wav_mel + 2.2 * l_stft + 2.5 * l_wlm

            if gan_w > 0.0:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    with torch.no_grad():
                        _, rp_fm = disc_mpd(wav_r)
                        _, rs_fm = disc_mrd(wav_r)
                    fp_o, fp_fm = disc_mpd(pwav_c)
                    fs_o, fs_fm = disc_mrd(pwav_c)
                l_adv = lsgan_g(fp_o) + lsgan_g(fs_o)
                l_fm = feat_match_loss(rp_fm, fp_fm) + feat_match_loss(rs_fm, fs_fm)
                loss_g = loss_g + gan_w * (0.60 * l_adv + 2.5 * l_fm)

            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 2.5)
            scaler_g.step(opt_g)
            scaler_g.update()

            stft_ls.append(l_stft.item())
            wlm_ls.append(l_wlm.item())
            wmel_ls.append(l_wav_mel.item())

        if ep > args.epochs_warm:
            sched_g.step()
            sched_d.step()

        # Validation on unseen held-out speakers (val split)
        decoder.eval()
        v_stft, v_wlm, v_wmel = [], [], []
        with torch.no_grad():
            for batch in va_loader:
                cw, mel_gt, lf0, uv, wav_gt, _, _, _ = [t.to(device) for t in batch]
                pwav = decoder(cw, lf0, uv)
                L = min(pwav.shape[-1], wav_gt.shape[-1])
                pwav_c = pwav.float()[..., 512 : L - 512]
                wav_r = wav_gt[..., 512 : L - 512]
                v_stft.append(stft_loss_fn(pwav_c, wav_r).item())
                v_wlm.append(wavlm_loss_fn(pwav_c, wav_r).item())
                v_wmel.append(F.l1_loss(mel_extractor(pwav_c), mel_extractor(wav_r)).item())

        val_score = float(np.mean(v_stft) + np.mean(v_wlm) + np.mean(v_wmel))
        d_s = f"{np.mean(d_ls):.3f}" if d_ls else "warm"
        print(
            f"[v7 Vocos ep {ep:02d}/{total_epochs}] D={d_s} tr stft={np.mean(stft_ls):.3f} wmel={np.mean(wmel_ls):.3f} wlm={np.mean(wlm_ls):.3f} | "
            f"val stft={np.mean(v_stft):.3f} wmel={np.mean(v_wmel):.3f} wlm={np.mean(v_wlm):.3f} | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )

        ck_obj = {
            "version": "v7_wavlm_vocos",
            "cfg": {"wavlm_dim": 768, "hid": 256, "mel_dim": 100, "vocos_dim": 512, "dilations": (1, 2, 4)},
            "state": decoder.decode_bridge_state_dict(),
            "val": {"stft": float(np.mean(v_stft)), "wmel": float(np.mean(v_wmel)), "wlm": float(np.mean(v_wlm))},
            "epoch": ep,
        }
        torch.save(ck_obj, out_dir / "larynx_v7_wavlm_vocos_latest.pt")
        if ep > args.epochs_warm and val_score < best_val:
            best_val = val_score
            torch.save(ck_obj, out_dir / "larynx_v7_wavlm_vocos.pt")
        if ep in (args.epochs_warm + 4, total_epochs):
            torch.save(ck_obj, out_dir / f"larynx_v7_wavlm_vocos_ep{ep:02d}.pt")

    print(f"=== WavLMVocosDecoder DONE in {(time.time()-t0)/60:.1f}m! Best val={best_val:.4f} ===", flush=True)


if __name__ == "__main__":
    main()
