"""
Software Artificial Larynx v10 (RAG-Larynx) Colab GPU Trainer.

  Stage 1 (`--stage 1`):
    Trains `DualSSLPhoneticQueryNetV10` on ALL 16.54h `pseudo_whisper_v1` + 14x oversampled
    real `aidataset` using speaker-centered (`c - 0.85 * mu_spk`) Cosine + In-Batch InfoNCE
    + F0 (SmoothL1 + Pearson + Delta) + UV + Energy + 96-d GRL bottleneck distillation,
    with strong phone-mic & channel-dropout SSL augmentation.

  Codebooks (`--stage cb`):
    Exports compact speaker-centered (`alpha=0.85`) multi-voice pure real-human studio codebooks:
      - `zh_bright_female` (SSB0005, AISHELL-3)
      - `zh_warm_female`   (SSB0395, AISHELL-3)
      - `zh_warm_male`     (SSB0629, AISHELL-3)
      - `zh_deep_male`     (SSB0623, AISHELL-3)
      - `en_studio_male`   (expr_ex01, Expresso)
      - `en_studio_female` (expr_ex02, Expresso)

  Stage 2 (`--stage 2`):
    Trains ONE universal `UniversalRAGMelRefinerV10` across the TOP 40 pure real-human studio
    speakers (~5.5h Mandarin + English, male & female) using speaker-grouped Leave-Utterance-Out
    Soft-kNN (with random small-codebook subsampling + 55% query jitter + fresh SSL augmentation)
    PLUS real `aidataset` & dialect cross-speaker retrieval in EVERY step!
    Supervised end-to-end through 100% FROZEN `Vocos` + 4-Scale MR-STFT + Frozen `WavLM-L6`
    (same-speaker perceptual + cross-speaker utterance-centered phonetic consistency!) +
    Frozen `WavLM-SV` + HiFi-GAN MPD/MRD LSGAN + Feature Matching.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import math
import os
from pathlib import Path
import random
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

from larynx_v10_models import DualSSLPhoneticQueryNetV10, UniversalRAGMelRefinerV10
from train_larynx_v5_gan import (
    HOP,
    SR,
    MultiPeriodDiscriminator,
    MultiResSTFTDiscriminator,
    feat_match_loss,
    vocos_diff_decode,
)
from train_larynx_v7_vocos import (
    FrozenWavLMPerceptualLoss,
    MultiResSTFT4Loss,
    lsgan_d,
    lsgan_g,
)
from train_larynx_v9_cfm import (
    BlockShuffleSampler,
    FrozenSpeakerSimLoss,
    mel_grad_loss,
)
from train_larynx_v92_sf import _measure_batch_f0_hnr

CENTER_ALPHA = 0.85

FLAGSHIP_CODEBOOKS = {
    "zh_warm_female": ("SSB0395", 52000),      # 51,499f stride=1 (14.35 dB, Round 9 #1 champion 4.095!)
    "zh_clear_female": ("SSB0758", 48000),     # 46,297f stride=1 (15.19 dB #1 cleanest AISHELL-3 female!)
    "zh_bright_female": ("SSB0005", 40000),    # 39,255f stride=2 (15.00 dB)
    "zh_deep_male": ("SSB0623", 42000),        # 41,196f stride=1 (9.62 dB, Round 9 #2 champion 3.940!)
    "zh_warm_male": ("SSB0139", 36000),        # 31,839f stride=1 (12.04 dB #1 cleanest AISHELL-3 male!)
    "zh_warm_male_394": ("SSB0394", 40000),    # 37,663f stride=1 (11.43 dB #2 cleanest AISHELL-3 male!)
    "en_studio_male": ("expr_ex01", 38000),
    "en_studio_female": ("expr_ex02", 40000),
}


def augment_whisper_ssl_v10(w_ssl: torch.Tensor) -> torch.Tensor:
    """
    Strong phone-mic + channel-drift + temporal-dropout augmentation on [B, T, 1536] whisper SSL.
    Simulates quiet/muffled real phone mics (`phone_1041`) during both Stage 1 and Stage 2.
    """
    B, T, C = w_ssl.shape
    x = w_ssl
    std = x.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)

    # 1) Additive Gaussian + global gain jitter (75%)
    m_n = (torch.rand(B, 1, 1, device=x.device) < 0.75).float()
    g_sc = 1.0 + m_n * (0.24 * torch.rand(B, 1, 1, device=x.device) - 0.12)
    n_sc = 0.04 + 0.08 * torch.rand(B, 1, 1, device=x.device)
    x = x * g_sc + m_n * n_sc * std * torch.randn_like(x)

    # 2) Per-channel EQ/mic affine drift (55%)
    m_a = (torch.rand(B, 1, 1, device=x.device) < 0.55).float()
    x = x * (1.0 + m_a * 0.14 * torch.randn(B, 1, C, device=x.device)) + m_a * 0.06 * std * torch.randn(
        B, 1, C, device=x.device
    )

    # 3) Channel dropout (30%)
    m_cd = (torch.rand(B, 1, 1, device=x.device) < 0.30).float()
    keep = (torch.rand(B, 1, C, device=x.device) > 0.10).float()
    x = x * (1.0 - m_cd + m_cd * keep)

    # 4) Local temporal attenuation / burst mask (25%)
    if T > 12:
        for b in range(B):
            if random.random() < 0.25:
                s0 = random.randint(0, T - 5)
                ln = random.randint(2, 4)
                x[b, s0 : s0 + ln] = x[b, s0 : s0 + ln] * random.uniform(0.15, 0.55)
    return x


def infonce_frame_loss(q: torch.Tensor, k: torch.Tensor, valid: torch.Tensor, n_samples: int = 512, temp: float = 0.07) -> torch.Tensor:
    """Fast in-batch InfoNCE loss on valid normalized frame embeddings [B, T, D]."""
    mask = valid.reshape(-1) > 0.5
    idx_v = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    if idx_v.numel() < 32:
        return q.sum() * 0.0
    if idx_v.numel() > n_samples:
        perm = torch.randperm(idx_v.numel(), device=q.device)[:n_samples]
        idx_v = idx_v[perm]
    qf = q.reshape(-1, q.shape[-1])[idx_v]
    kf = k.reshape(-1, k.shape[-1])[idx_v]
    logits = torch.matmul(qf, kf.t()) / temp
    labels = torch.arange(qf.shape[0], device=q.device)
    return F.cross_entropy(logits, labels)


def f0_pearson_loss(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask > 0.5
    if m.sum() < 16:
        return pred.sum() * 0.0
    p = pred[m] - pred[m].mean()
    t = tgt[m] - tgt[m].mean()
    return 1.0 - (p * t).sum() / (torch.sqrt((p * p).sum() * (t * t).sum()) + 1e-6)


class Stage1V10Dataset(Dataset):
    """Fast pread memmap dataset for Stage 1 DualSSLPhoneticQueryNetV10."""

    def __init__(self, cache_dir: Path, meta: dict, split: str = "train", crop_frames: int = 128, center_alpha: float = CENTER_ALPHA):
        self.cache_dir = cache_dir
        self.split = split
        self.crop_frames = crop_frames
        self.center_alpha = float(center_alpha)

        sp = meta["splits"][split]
        self.utts = sp["utts"]
        self.spk_table = sp["spk_table"]
        self.mel_mean = meta["mel_mean"].astype(np.float32)
        self.mel_std = meta["mel_std"].astype(np.float32)

        self.indices: list[int] = []
        for idx, u in enumerate(self.utts):
            if u["length"] < 40:
                continue
            if u["source"] == "aidataset_real" and split == "train":
                self.indices.extend([idx] * 14)
            else:
                self.indices.append(idx)
        self._opened = False

    def _open(self):
        if self._opened:
            return
        s = self.split
        self._fds = {
            "ww": os.open(str(self.cache_dir / f"{s}_w_wlbp6.f16"), os.O_RDONLY),
            "wd": os.open(str(self.cache_dir / f"{s}_w_dh2.f16"), os.O_RDONLY),
            "cw": os.open(str(self.cache_dir / f"{s}_c_wlbp6.f16"), os.O_RDONLY),
            "cd": os.open(str(self.cache_dir / f"{s}_c_dh2.f16"), os.O_RDONLY),
            "m": os.open(str(self.cache_dir / f"{s}_mel.f16"), os.O_RDONLY),
            "f0": os.open(str(self.cache_dir / f"{s}_f0.f16"), os.O_RDONLY),
            "uv": os.open(str(self.cache_dir / f"{s}_uv.u8"), os.O_RDONLY),
        }
        self._opened = True

    def _pread(self, key: str, s0: int, s1: int, dim: int, dtype) -> np.ndarray:
        sz = np.dtype(dtype).itemsize
        raw = os.pread(self._fds[key], (s1 - s0) * dim * sz, s0 * dim * sz)
        arr = np.frombuffer(raw, dtype=dtype)
        return arr.reshape(s1 - s0, dim).astype(np.float32) if dim > 1 else arr.astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i: int):
        self._open()
        u = self.utts[self.indices[i]]
        off, L, T = u["offset"], u["length"], self.crop_frames
        if L >= T:
            st = random.randint(0, L - T) if self.split == "train" else (L - T) // 2
            s0, s1, pad = off + st, off + st + T, 0
        else:
            s0, s1, pad = off, off + L, T - L

        ww = self._pread("ww", s0, s1, 768, np.float16)
        wd = self._pread("wd", s0, s1, 768, np.float16)
        cw = self._pread("cw", s0, s1, 768, np.float16)
        cd = self._pread("cd", s0, s1, 768, np.float16)
        mel = self._pread("m", s0, s1, 100, np.float16)
        f0 = self._pread("f0", s0, s1, 1, np.float16)
        uv = self._pread("uv", s0, s1, 1, np.uint8)

        spk_st = self.spk_table[u["speaker_id"]]
        cw = cw - self.center_alpha * spk_st["mean_c_wlbp6"][None, :]
        cd = cd - self.center_alpha * spk_st["mean_c_dh2"][None, :]

        valid = np.ones(s1 - s0, dtype=np.float32)
        if pad > 0:
            ww = np.pad(ww, ((0, pad), (0, 0)), mode="edge")
            wd = np.pad(wd, ((0, pad), (0, 0)), mode="edge")
            cw = np.pad(cw, ((0, pad), (0, 0)), mode="edge")
            cd = np.pad(cd, ((0, pad), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
            f0 = np.pad(f0, (0, pad), mode="constant")
            uv = np.pad(uv, (0, pad), mode="constant")
            valid = np.pad(valid, (0, pad), mode="constant")

        w_ssl = np.concatenate([ww, wd], axis=-1)
        mel_norm = (mel - self.mel_mean[None, :]) / self.mel_std[None, :]
        energy = mel_norm.mean(axis=-1).astype(np.float32)
        lf0_abs = np.log(np.clip(f0, 50.0, 420.0)).astype(np.float32)
        lf0_z = np.clip((lf0_abs - float(u["f0_mu"])) / max(float(u["f0_sd"]), 0.10), -3.5, 3.5).astype(np.float32)

        return {
            "w_ssl": torch.from_numpy(w_ssl),
            "cw": torch.from_numpy(cw),
            "cd": torch.from_numpy(cd),
            "lf0_z": torch.from_numpy(lf0_z),
            "uv": torch.from_numpy(uv),
            "energy": torch.from_numpy(energy),
            "valid": torch.from_numpy(valid),
            "mean_spk": torch.from_numpy(spk_st["mean_spk_emb"].astype(np.float32)),
        }


def train_stage1_v10(args, meta, device):
    print("\n" + "=" * 78, flush=True)
    print(f" STAGE 1 (v10): DualSSLPhoneticQueryNetV10 (center_alpha={CENTER_ALPHA:.2f}, 16.54h + real)", flush=True)
    print("=" * 78, flush=True)

    ds_tr = Stage1V10Dataset(args.cache_dir, meta, "train", crop_frames=128, center_alpha=CENTER_ALPHA)
    ds_va = Stage1V10Dataset(args.cache_dir, meta, "val", crop_frames=128, center_alpha=CENTER_ALPHA)
    dl_tr = DataLoader(
        ds_tr,
        batch_size=args.bs_1,
        sampler=BlockShuffleSampler(len(ds_tr), block_size=256),
        num_workers=2,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    dl_va = DataLoader(ds_va, batch_size=args.bs_1, shuffle=False, num_workers=2, pin_memory=True)

    model = DualSSLPhoneticQueryNetV10(
        hid=288,
        bot_dim=96,
        dilations=(1, 2, 4, 8, 1, 2, 4),
        center_alpha=CENTER_ALPHA,
        bot_noise_std=0.12,
        drop=0.10,
    ).to(device)
    print(f"  DualSSLPhoneticQueryNetV10 params={sum(p.numel() for p in model.parameters())/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_1, betas=(0.8, 0.99), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_1, eta_min=3e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1e9
    out_path = args.out_dir / "v10_stage1_query.pt"

    for ep in range(1, args.epochs_1 + 1):
        t0 = time.time()
        model.train()
        grl_lam = min(1.0, 0.15 + 0.15 * (ep - 1))
        st = {"cos_w": 0.0, "cos_d": 0.0, "nce": 0.0, "f0": 0.0, "n": 0}

        for batch in dl_tr:
            w_ssl = augment_whisper_ssl_v10(batch["w_ssl"].to(device, non_blocking=True))
            cw = F.normalize(batch["cw"].to(device, non_blocking=True), p=2, dim=-1)
            cd = F.normalize(batch["cd"].to(device, non_blocking=True), p=2, dim=-1)
            lf0_z_gt = batch["lf0_z"].to(device, non_blocking=True)
            uv_gt = batch["uv"].to(device, non_blocking=True)
            en_gt = batch["energy"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            mean_spk = batch["mean_spk"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(w_ssl, add_bot_noise=True)
                v_sum = valid.sum() + 1e-6

                cos_w = (out["q_w"] * cw).sum(dim=-1)
                cos_d = (out["q_d"] * cd).sum(dim=-1)
                l_cw = ((1.0 - cos_w) * valid).sum() / v_sum
                l_cd = ((1.0 - cos_d) * valid).sum() / v_sum
                l_nce = 0.5 * (
                    infonce_frame_loss(out["q_w"].float(), cw.float(), valid)
                    + infonce_frame_loss(out["q_d"].float(), cd.float(), valid)
                )

                pw, pd, pred_spk = model.predict_aux_losses(out["c_bot"], grl_lambda=grl_lam)
                l_bot = (((1.0 - (pw * cw).sum(-1)) + (1.0 - (pd * cd).sum(-1))) * valid).sum() / (2.0 * v_sum)
                l_adv = (1.0 - F.cosine_similarity(pred_spk, mean_spk, dim=-1)).mean()

                uv_v = (uv_gt > 0.5).float() * valid
                l_f0 = (F.smooth_l1_loss(out["lf0_z"], lf0_z_gt, reduction="none") * uv_v).sum() / (uv_v.sum() + 1e-6)
                l_pr = f0_pearson_loss(out["lf0_z"].float(), lf0_z_gt.float(), uv_v)
                uv_pair = uv_v[:, 1:] * uv_v[:, :-1]
                l_df0 = (
                    F.smooth_l1_loss(
                        out["lf0_z"][:, 1:] - out["lf0_z"][:, :-1],
                        lf0_z_gt[:, 1:] - lf0_z_gt[:, :-1],
                        reduction="none",
                    )
                    * uv_pair
                ).sum() / (uv_pair.sum() + 1e-6)
                l_uv = (F.binary_cross_entropy_with_logits(out["uv_logit"], uv_gt, reduction="none") * valid).sum() / v_sum
                l_en = (F.smooth_l1_loss(out["energy"], en_gt, reduction="none") * valid).sum() / v_sum

                loss = (
                    2.2 * l_cw
                    + 1.8 * l_cd
                    + 0.22 * l_nce
                    + 1.0 * l_bot
                    + 0.35 * l_adv
                    + 0.9 * l_f0
                    + 0.45 * l_pr
                    + 0.55 * l_df0
                    + 0.45 * l_uv
                    + 0.45 * l_en
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            st["cos_w"] += float((1.0 - l_cw).item())
            st["cos_d"] += float((1.0 - l_cd).item())
            st["nce"] += float(l_nce.item())
            st["f0"] += float(l_f0.item())
            st["n"] += 1

        sched.step()

        # Validation
        model.eval()
        va = {"cos_w": 0.0, "cos_d": 0.0, "f0_r": 0.0, "uv_acc": 0.0, "n": 0}
        with torch.no_grad():
            for batch in dl_va:
                w_ssl = batch["w_ssl"].to(device)
                cw = F.normalize(batch["cw"].to(device), p=2, dim=-1)
                cd = F.normalize(batch["cd"].to(device), p=2, dim=-1)
                lf0_z_gt = batch["lf0_z"].to(device)
                uv_gt = batch["uv"].to(device)
                valid = batch["valid"].to(device)
                out = model(w_ssl, add_bot_noise=False)
                v_sum = valid.sum() + 1e-6
                va["cos_w"] += float((((out["q_w"] * cw).sum(-1) * valid).sum() / v_sum).item())
                va["cos_d"] += float((((out["q_d"] * cd).sum(-1) * valid).sum() / v_sum).item())
                uv_v = (uv_gt > 0.5).float() * valid
                va["f0_r"] += float((1.0 - f0_pearson_loss(out["lf0_z"], lf0_z_gt, uv_v)).item())
                uv_ok = ((out["uv_prob"] > 0.5).float() == (uv_gt > 0.5).float()).float()
                va["uv_acc"] += float(((uv_ok * valid).sum() / v_sum).item())
                va["n"] += 1

        n_tr, n_va = max(1, st["n"]), max(1, va["n"])
        val_cw, val_cd = va["cos_w"] / n_va, va["cos_d"] / n_va
        val_f0r, val_uv = va["f0_r"] / n_va, va["uv_acc"] / n_va
        val_sc = 0.55 * val_cw + 0.45 * val_cd + 0.15 * val_f0r
        print(
            f"[S1-v10 ep {ep:02d}/{args.epochs_1}] ({time.time()-t0:.1f}s) | "
            f"tr cosW={st['cos_w']/n_tr:.3f} cosD={st['cos_d']/n_tr:.3f} nce={st['nce']/n_tr:.3f} | "
            f"val cosW={val_cw:.3f} cosD={val_cd:.3f} F0r={val_f0r:.3f} UV={val_uv:.3f}",
            flush=True,
        )
        if val_sc > best_score:
            best_score = val_sc
            torch.save(
                {
                    "version": "v10_stage1_query",
                    "center_alpha": CENTER_ALPHA,
                    "query_cfg": model.cfg,
                    "query_state": {k: v.cpu().half() for k, v in model.state_dict().items()},
                    "val_cos_w": val_cw,
                    "val_cos_d": val_cd,
                    "val_f0_r": val_f0r,
                    "epoch": ep,
                },
                out_path,
            )
    print(f"[Stage 1-v10] Saved best query net (score={best_score:.4f}) -> {out_path}", flush=True)


def build_speaker_codebook_arrays(
    cache_dir: Path,
    meta: dict,
    split: str,
    spk_id: str,
    max_frames: int = 38000,
    center_alpha: float = CENTER_ALPHA,
) -> dict:
    """Build speaker-centered L2-normalized codebook tensors + utterance offset map for LOO masking."""
    sp = meta["splits"][split]
    N = sp["total_frames"]
    spk_st = sp["spk_table"][spk_id]
    utts = [sp["utts"][i] for i in spk_st["utt_indices"]]
    total_f = sum(u["length"] for u in utts)
    stride = max(1, int(math.ceil(total_f / max_frames)))

    mm_cw = np.memmap(cache_dir / f"{split}_c_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
    mm_cd = np.memmap(cache_dir / f"{split}_c_dh2.f16", dtype=np.float16, mode="r", shape=(N, 768))
    mm_m = np.memmap(cache_dir / f"{split}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))
    mm_f0 = np.memmap(cache_dir / f"{split}_f0.f16", dtype=np.float16, mode="r", shape=(N,))
    mm_uv = np.memmap(cache_dir / f"{split}_uv.u8", dtype=np.uint8, mode="r", shape=(N,))

    mu_w = spk_st["mean_c_wlbp6"].astype(np.float32)[None, :]
    mu_d = spk_st["mean_c_dh2"].astype(np.float32)[None, :]

    w_l, d_l, m_l, f0_l, uv_l = [], [], [], [], []
    utt_cb_ranges = {}
    cursor = 0
    for u_idx, u in zip(spk_st["utt_indices"], utts):
        s, e = u["offset"], u["offset"] + u["length"]
        cw = np.array(mm_cw[s:e], dtype=np.float32) - center_alpha * mu_w
        cd = np.array(mm_cd[s:e], dtype=np.float32) - center_alpha * mu_d
        w_l.append(cw)
        d_l.append(cd)
        m_l.append(np.array(mm_m[s:e], dtype=np.float32))
        f0_l.append(np.array(mm_f0[s:e], dtype=np.float32))
        uv_l.append(np.array(mm_uv[s:e], dtype=np.float32))
        utt_cb_ranges[u_idx] = (cursor // stride, (cursor + u["length"] + stride - 1) // stride)
        cursor += u["length"]

    w_all = np.concatenate(w_l, axis=0)[::stride]
    d_all = np.concatenate(d_l, axis=0)[::stride]
    m_all = np.concatenate(m_l, axis=0)[::stride]
    f0_all = np.concatenate(f0_l, axis=0)[::stride]
    uv_all = np.concatenate(uv_l, axis=0)[::stride]

    w_norm = F.normalize(torch.from_numpy(w_all), p=2, dim=-1).half()
    d_norm = F.normalize(torch.from_numpy(d_all), p=2, dim=-1).half()
    mels = torch.from_numpy(m_all).half()
    lf0 = torch.log(torch.clamp(torch.from_numpy(f0_all).float(), min=50.0, max=420.0)).half()
    uv_t = torch.from_numpy(uv_all).half()

    return {
        "speaker_id": spk_id,
        "stride": stride,
        "center_alpha": center_alpha,
        "w_norm": w_norm,
        "d_norm": d_norm,
        "mels": mels,
        "lf0": lf0,
        "uv": uv_t,
        "spk_emb": spk_st["mean_spk_emb"].astype(np.float32),
        "f0_mu": float(spk_st["f0_mu"]),
        "f0_sd": float(spk_st["f0_sd"]),
        "utt_cb_ranges": utt_cb_ranges,
    }


def export_flagship_codebooks(args, meta):
    print("\n" + "=" * 78, flush=True)
    print(" CODEBOOKS (v10): Exporting 6 Flagship Pure-Human Studio Speaker-Centered Codebooks", flush=True)
    print("=" * 78, flush=True)
    tr_spks = meta["splits"]["train"]["spk_table"]
    for vname, (spk_id, max_f) in FLAGSHIP_CODEBOOKS.items():
        if spk_id not in tr_spks:
            print(f"  [WARN] Speaker {spk_id} not found for {vname}, skipping.", flush=True)
            continue
        cb = build_speaker_codebook_arrays(args.cache_dir, meta, "train", spk_id, max_frames=max_f, center_alpha=CENTER_ALPHA)
        save_obj = {k: v for k, v in cb.items() if k != "utt_cb_ranges"}
        save_obj["version"] = "v10_speaker_centered_cb"
        save_obj["voice"] = vname
        out_p = args.out_dir / f"larynx_v10_cb_{vname}.pt"
        torch.save(save_obj, out_p)
        print(
            f"  [CB] {vname:18s} ({spk_id:10s}) -> {save_obj['mels'].shape[0]:6,d}f (stride={cb['stride']}) "
            f"F0={math.exp(cb['f0_mu']):5.1f}Hz -> {out_p.name} ({out_p.stat().st_size/1e6:.1f} MB)",
            flush=True,
        )


class SpeakerCenteredWavLMPhoneticLoss(nn.Module):
    """
    Cross-speaker phonetic round-trip loss using utterance-mean-centered Frozen WavLM-L6!
    Preserves 100% of real-whisper & dialect articulation on cross-speaker swaps WITHOUT
    dragging the target speaker's pitch or gender toward the source whisperer!
    """

    def __init__(self, wlm_loss_mod: FrozenWavLMPerceptualLoss):
        super().__init__()
        self.wlm_ref = wlm_loss_mod

    def forward(self, wav_sw: torch.Tensor, wav_src_clean: torch.Tensor) -> torch.Tensor:
        h1 = self.wlm_ref._feat(wav_sw)
        with torch.no_grad():
            h2 = self.wlm_ref._feat(wav_src_clean)
        L = min(h1.shape[1], h2.shape[1])
        h1 = h1[:, :L, :]
        h2 = h2[:, :L, :]
        # Subtract utterance mean to strip speaker timbre/pitch, leaving pure frame-wise phonetics!
        h1c = F.normalize(h1 - 0.85 * h1.mean(dim=1, keepdim=True), p=2, dim=-1)
        h2c = F.normalize(h2 - 0.85 * h2.mean(dim=1, keepdim=True), p=2, dim=-1)
        return (1.0 - (h1c * h2c).sum(dim=-1)).mean()


class MultiSpeakerStudioPool:
    """
    Holds speaker-centered codebooks for top pure studio speakers (CPU RAM + LRU GPU cache)
    and serves fast speaker-grouped mini-batches with exact Leave-Utterance-Out masking!
    """

    def __init__(
        self,
        cache_dir: Path,
        meta: dict,
        split: str,
        mel_mean: np.ndarray,
        mel_std: np.ndarray,
        max_speakers: int = 40,
        max_cb_frames: int = 36000,
        gpu_cache_size: int = 12,
        device: str = "cuda",
    ):
        self.cache_dir = cache_dir
        self.split = split
        self.device = device
        self.sp = meta["splits"][split]
        self.utts = self.sp["utts"]
        self.spk_table = self.sp["spk_table"]
        self.mel_mean = torch.from_numpy(mel_mean).float().view(1, 100)
        self.mel_std = torch.from_numpy(mel_std).float().view(1, 100)
        self.gpu_cache_size = gpu_cache_size
        self._gpu_cache: OrderedDict[str, dict] = OrderedDict()

        # Select top pure studio speakers with enough utterances for LOO retrieval
        min_utts = 16 if split == "train" else 6
        min_frames = 8000 if split == "train" else 3000
        cands = []
        for sid, st in self.spk_table.items():
            valid_u = [ui for ui in st["utt_indices"] if self.utts[ui]["length"] >= 48]
            if st["is_studio"] >= 1.0 and len(valid_u) >= min_utts and st["n_frames"] >= min_frames:
                cands.append((sid, st["n_frames"], valid_u))
        cands.sort(key=lambda x: x[1], reverse=True)
        # Ensure all 6 flagship speakers are always included in train pool
        flag_sids = {v[0] for v in FLAGSHIP_CODEBOOKS.values()}
        selected = []
        seen = set()
        for sid, nf, vu in cands:
            if sid in flag_sids:
                selected.append((sid, nf, vu))
                seen.add(sid)
        for sid, nf, vu in cands:
            if len(selected) >= max_speakers:
                break
            if sid not in seen:
                selected.append((sid, nf, vu))
                seen.add(sid)

        self.speakers: list[str] = []
        self.spk_utts: dict[str, list[int]] = {}
        self.spk_cbs_cpu: dict[str, dict] = {}
        self.spk_weights: list[float] = []

        tot_f = 0
        for sid, nf, vu in selected:
            cb = build_speaker_codebook_arrays(cache_dir, meta, split, sid, max_frames=max_cb_frames, center_alpha=CENTER_ALPHA)
            # Pre-standardize Mel on CPU for instant GPU retrieval
            cb["mels_norm"] = ((cb["mels"].float() - self.mel_mean) / self.mel_std).half()
            self.speakers.append(sid)
            self.spk_utts[sid] = vu
            self.spk_cbs_cpu[sid] = cb
            # Give flagship voices 2.2x sampling priority while covering all 40 speakers richly
            self.spk_weights.append(2.2 if sid in flag_sids else 1.0)
            tot_f += cb["mels"].shape[0]

        # Build diverse cross-speaker / real-whisper source pool (`aidataset_real` + dialects + cross-gender)
        self.real_utts = [i for i, u in enumerate(self.utts) if u["source"] == "aidataset_real" and u["length"] >= 48]
        self.dialect_utts = [
            i for i, u in enumerate(self.utts) if u["is_studio"] < 1.0 and u["source"] != "aidataset_real" and u["length"] >= 48
        ]
        self.all_utts_valid = [i for i, u in enumerate(self.utts) if u["length"] >= 48]

        # Open pread file descriptors
        self._fds = {
            "ww": os.open(str(cache_dir / f"{split}_w_wlbp6.f16"), os.O_RDONLY),
            "wd": os.open(str(cache_dir / f"{split}_w_dh2.f16"), os.O_RDONLY),
            "m": os.open(str(cache_dir / f"{split}_mel.f16"), os.O_RDONLY),
            "wav": os.open(str(cache_dir / f"{split}_wav.i16"), os.O_RDONLY),
        }
        print(
            f"  [Pool:{split}] {len(self.speakers)} studio speakers ({tot_f:,} cb frames) | "
            f"real_aidataset={len(self.real_utts)} utts | dialects={len(self.dialect_utts)} utts",
            flush=True,
        )

    def get_cb_gpu(self, sid: str) -> dict:
        if sid in self._gpu_cache:
            self._gpu_cache.move_to_end(sid)
            return self._gpu_cache[sid]
        cpu_cb = self.spk_cbs_cpu[sid]
        gpu_cb = {
            "w_norm": cpu_cb["w_norm"].to(self.device, non_blocking=True),
            "d_norm": cpu_cb["d_norm"].to(self.device, non_blocking=True),
            "mels_norm": cpu_cb["mels_norm"].to(self.device, non_blocking=True),
            "lf0": cpu_cb["lf0"].float().to(self.device, non_blocking=True),
            "uv": cpu_cb["uv"].float().to(self.device, non_blocking=True),
            "spk_emb": torch.from_numpy(cpu_cb["spk_emb"]).to(self.device, non_blocking=True),
            "f0_mu": cpu_cb["f0_mu"],
            "f0_sd": cpu_cb["f0_sd"],
            "utt_cb_ranges": cpu_cb["utt_cb_ranges"],
        }
        self._gpu_cache[sid] = gpu_cb
        while len(self._gpu_cache) > self.gpu_cache_size:
            self._gpu_cache.popitem(last=False)
        return gpu_cb

    def _pread(self, key: str, s0: int, s1: int, dim: int, dtype) -> np.ndarray:
        sz = np.dtype(dtype).itemsize
        raw = os.pread(self._fds[key], (s1 - s0) * dim * sz, s0 * dim * sz)
        arr = np.frombuffer(raw, dtype=dtype)
        return arr.reshape(s1 - s0, dim).astype(np.float32) if dim > 1 else arr.astype(np.float32)

    def load_utts_batch(self, utt_idxs: list[int], crop_frames: int = 96, is_train: bool = True):
        B = len(utt_idxs)
        T = crop_frames
        w_ssl_b = np.empty((B, T, 1536), dtype=np.float32)
        mel_b = np.empty((B, T, 100), dtype=np.float32)
        wav_b = np.empty((B, T * HOP), dtype=np.float32)
        valid_b = np.empty((B, T), dtype=np.float32)

        for bi, u_idx in enumerate(utt_idxs):
            u = self.utts[u_idx]
            off, L = u["offset"], u["length"]
            if L >= T:
                if is_train:
                    st = random.randint(0, min(16, L - T)) if random.random() < 0.25 else random.randint(0, L - T)
                else:
                    st = (L - T) // 2
                s0, s1, pad = off + st, off + st + T, 0
            else:
                s0, s1, pad = off, off + L, T - L
            ww = self._pread("ww", s0, s1, 768, np.float16)
            wd = self._pread("wd", s0, s1, 768, np.float16)
            mel = self._pread("m", s0, s1, 100, np.float16)
            wav = self._pread("wav", s0 * HOP, s1 * HOP, 1, np.int16) / 32767.0
            val = np.ones(s1 - s0, dtype=np.float32)
            if pad > 0:
                ww = np.pad(ww, ((0, pad), (0, 0)), mode="edge")
                wd = np.pad(wd, ((0, pad), (0, 0)), mode="edge")
                mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
                wav = np.pad(wav, (0, pad * HOP), mode="constant")
                val = np.pad(val, (0, pad), mode="constant")
            w_ssl_b[bi] = np.concatenate([ww, wd], axis=-1)
            mel_b[bi] = mel
            wav_b[bi] = wav
            valid_b[bi] = val

        mel_t = (torch.from_numpy(mel_b) - self.mel_mean.view(1, 1, 100)) / self.mel_std.view(1, 1, 100)
        return (
            torch.from_numpy(w_ssl_b).to(self.device, non_blocking=True),
            mel_t.to(self.device, non_blocking=True),
            torch.from_numpy(wav_b).to(self.device, non_blocking=True),
            torch.from_numpy(valid_b).to(self.device, non_blocking=True),
        )


@torch.no_grad()
def gpu_loo_soft_knn(
    q_w: torch.Tensor,
    q_d: torch.Tensor,
    lf0_abs: torch.Tensor,
    uv_prob: torch.Tensor,
    cb_gpu: dict,
    cb_ranges: list[tuple[int, int]] | None = None,
    k: int = 16,
    tau: float = 0.055,
    lam_f0: float = 2.0,
    w_weight: float = 0.58,
    add_jitter: bool = True,
    subsample_prob: float = 0.15,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorized GPU Leave-Utterance-Out Soft-kNN against one studio speaker's codebook.
    Returns: m_knn_mean [B, T, 100], m_knn_top1 [B, T, 100], knn_conf [B, T, 2]
    """
    B, T, _ = q_w.shape
    device = q_w.device

    if add_jitter:
        m_j = (torch.rand(B, 1, 1, device=device) < 0.55).float()
        sig = 0.06 + 0.10 * torch.rand(B, 1, 1, device=device)
        q_w = F.normalize(q_w + m_j * sig * torch.randn_like(q_w), p=2, dim=-1)
        q_d = F.normalize(q_d + m_j * sig * torch.randn_like(q_d), p=2, dim=-1)

    cb_w = cb_gpu["w_norm"]
    cb_d = cb_gpu["d_norm"]
    cb_m = cb_gpu["mels_norm"]
    cb_lf0 = cb_gpu["lf0"]
    cb_uv = cb_gpu["uv"]
    N_cb = cb_m.shape[0]

    # Optional random small-codebook subsampling (15%) for zero-shot 10-30s clip robustness!
    sub_idx = None
    if subsample_prob > 0.0 and random.random() < subsample_prob and N_cb > 2500:
        n_sub = random.randint(900, min(4000, N_cb))
        sub_idx = torch.randperm(N_cb, device=device)[:n_sub]
        cb_w = cb_w.index_select(0, sub_idx)
        cb_d = cb_d.index_select(0, sub_idx)
        cb_m = cb_m.index_select(0, sub_idx)
        cb_lf0 = cb_lf0.index_select(0, sub_idx)
        cb_uv = cb_uv.index_select(0, sub_idx)

    # Fast fp16 matmul -> fp32 score
    sim = (
        w_weight * torch.matmul(q_w.half(), cb_w.t()) + (1.0 - w_weight) * torch.matmul(q_d.half(), cb_d.t())
    ).float()

    # Exact Leave-Utterance-Out masking (+/- 90 frames margin)
    if cb_ranges is not None:
        orig_pos = sub_idx if sub_idx is not None else torch.arange(N_cb, device=device)
        pos_v = orig_pos.view(1, 1, -1)
        s_t = torch.tensor([r[0] - 90 for r in cb_ranges], device=device).view(B, 1, 1)
        e_t = torch.tensor([r[1] + 90 for r in cb_ranges], device=device).view(B, 1, 1)
        sim.masked_fill_((pos_v >= s_t) & (pos_v <= e_t), -1e4)

    diff2 = torch.clamp((lf0_abs.unsqueeze(-1) - cb_lf0.view(1, 1, -1)) ** 2, max=0.5)
    vm = (uv_prob.unsqueeze(-1) > 0.5).float() * cb_uv.view(1, 1, -1)
    sim = sim - lam_f0 * vm * diff2

    k_use = min(k, sim.shape[-1])
    ts, idx = torch.topk(sim, k=k_use, dim=-1)
    w = F.softmax(ts / tau, dim=-1)
    m_all = cb_m[idx].float()  # [B, T, k, 100]
    m_mean = torch.sum(m_all * w.unsqueeze(-1), dim=-2)
    m_top1 = m_all[:, :, 0, :]
    ent = -(w * torch.log(w.clamp(min=1e-7))).sum(dim=-1) / math.log(max(k_use, 2))
    conf = torch.stack([ts[:, :, 0], ent], dim=-1)
    return m_mean, m_top1, conf


def train_stage2_v10(args, meta, device):
    print("\n" + "=" * 78, flush=True)
    print(" STAGE 2 (v10): UniversalRAGMelRefinerV10 (Top 40 Studio Speakers + Real Whisper GAN)", flush=True)
    print("=" * 78, flush=True)

    ck1 = torch.load(args.out_dir / "v10_stage1_query.pt", map_location="cpu", weights_only=False)
    query_net = DualSSLPhoneticQueryNetV10(**ck1["query_cfg"], drop=0.0).to(device)
    query_net.load_state_dict({k: v.float() for k, v in ck1["query_state"].items()})
    query_net.eval()
    for p in query_net.parameters():
        p.requires_grad_(False)

    refiner = UniversalRAGMelRefinerV10(
        bot_dim=query_net.bot_dim,
        ssl_dim=1536,
        ssl_proj_dim=160,
        hid=288,
        cond_dim=192,
        dilations=(1, 2, 4, 8, 1, 2, 4, 8),
        max_delta=3.0,
        drop=0.06,
    ).to(device)
    refiner_ema = copy.deepcopy(refiner).eval()
    for p in refiner_ema.parameters():
        p.requires_grad_(False)
    print(f"  UniversalRAGMelRefinerV10.1 (+w_ssl bypass) params={sum(p.numel() for p in refiner.parameters())/1e6:.2f}M", flush=True)

    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device)
    vocos.eval()
    for p in vocos.parameters():
        p.requires_grad_(False)

    mr_stft = MultiResSTFT4Loss().to(device)
    wlm_loss = FrozenWavLMPerceptualLoss(device)
    wlm_phon_loss = SpeakerCenteredWavLMPhoneticLoss(wlm_loss)
    spk_loss = FrozenSpeakerSimLoss(device)

    mpd = MultiPeriodDiscriminator().to(device)
    mrd = MultiResSTFTDiscriminator().to(device)
    disc_params = list(mpd.parameters()) + list(mrd.parameters())

    opt_g = torch.optim.AdamW(refiner.parameters(), lr=args.lr_2, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc_params, lr=args.lr_2 * 0.85, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs_2, eta_min=2.5e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs_2, eta_min=2.5e-5)
    scaler_g = torch.amp.GradScaler("cuda")
    scaler_d = torch.amp.GradScaler("cuda")

    mel_mean_np = meta["mel_mean"].astype(np.float32)
    mel_std_np = meta["mel_std"].astype(np.float32)
    mel_mean = torch.from_numpy(mel_mean_np).to(device).view(1, 1, 100)
    mel_std = torch.from_numpy(mel_std_np).to(device).view(1, 1, 100)

    tr_pool = MultiSpeakerStudioPool(
        args.cache_dir, meta, "train", mel_mean_np, mel_std_np, max_speakers=40, max_cb_frames=36000, gpu_cache_size=12, device=device
    )
    va_pool = MultiSpeakerStudioPool(
        args.cache_dir, meta, "val", mel_mean_np, mel_std_np, max_speakers=12, max_cb_frames=24000, gpu_cache_size=6, device=device
    )

    s_warm = 2
    s_off = s_warm * HOP
    ema_decay = 0.990
    best_val = 1e9
    out_final = args.out_dir / "larynx_v101_rag.pt"

    for ep in range(1, args.epochs_2 + 1):
        t0 = time.time()
        refiner.train()
        mpd.train()
        mrd.train()
        st = {"stft": 0.0, "wlm": 0.0, "spk": 0.0, "sw_spk": 0.0, "sw_ph": 0.0, "d": 0.0, "n": 0}
        w_gan = 0.0 if ep == 1 else (0.50 if ep == 2 else 1.0)

        for step_i in range(args.steps_per_ep_2):
            # Pick 2 studio speakers -> 4 utts each (B_same = 8) + 4 cross-speaker/real-whisper utts (B_sw = 4)
            sids = random.choices(tr_pool.speakers, weights=tr_pool.spk_weights, k=2)
            cb1 = tr_pool.get_cb_gpu(sids[0])
            cb2 = tr_pool.get_cb_gpu(sids[1])

            u1 = random.choices(tr_pool.spk_utts[sids[0]], k=4)
            u2 = random.choices(tr_pool.spk_utts[sids[1]], k=4)
            w_ssl_s, mel_gt_s, wav_gt_s, valid_s = tr_pool.load_utts_batch(u1 + u2, crop_frames=96, is_train=True)
            w_ssl_s = augment_whisper_ssl_v10(w_ssl_s)

            # Cross-speaker / Real-whisper batch: 2 aidataset_real + 2 dialect/diverse utts
            u_sw = []
            for _ in range(2):
                if tr_pool.real_utts and random.random() < 0.70:
                    u_sw.append(random.choice(tr_pool.real_utts))
                else:
                    u_sw.append(random.choice(tr_pool.all_utts_valid))
            for _ in range(2):
                if tr_pool.dialect_utts and random.random() < 0.65:
                    u_sw.append(random.choice(tr_pool.dialect_utts))
                else:
                    u_sw.append(random.choice(tr_pool.all_utts_valid))
            w_ssl_sw, _, wav_src_sw, _ = tr_pool.load_utts_batch(u_sw, crop_frames=96, is_train=True)
            w_ssl_sw = augment_whisper_ssl_v10(w_ssl_sw)

            w_ssl_all = torch.cat([w_ssl_s, w_ssl_sw], dim=0)
            # Run frozen Stage-1 DualSSLPhoneticQueryNetV10 once for all 12 items
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                q_all = query_net(w_ssl_all, add_bot_noise=False)
            qw_all = q_all["q_w"].float()
            qd_all = q_all["q_d"].float()
            cb_all = q_all["c_bot"].float()
            lf0z_all = q_all["lf0_z"].float()
            uv_all = q_all["uv_prob"].float()
            en_all = q_all["energy"].float()

            # --- Part A: Same-Speaker Studio LOO Retrieval ---
            lf0_1 = torch.clamp(lf0z_all[:4] * cb1["f0_sd"] + cb1["f0_mu"], 4.0, 6.2)
            lf0_2 = torch.clamp(lf0z_all[4:8] * cb2["f0_sd"] + cb2["f0_mu"], 4.0, 6.2)
            r1 = [cb1["utt_cb_ranges"][ui] for ui in u1]
            r2 = [cb2["utt_cb_ranges"][ui] for ui in u2]
            mm1, mt1, cf1 = gpu_loo_soft_knn(qw_all[:4], qd_all[:4], lf0_1, uv_all[:4], cb1, cb_ranges=r1, add_jitter=True)
            mm2, mt2, cf2 = gpu_loo_soft_knn(qw_all[4:8], qd_all[4:8], lf0_2, uv_all[4:8], cb2, cb_ranges=r2, add_jitter=True)

            mm_s = torch.cat([mm1, mm2], dim=0)
            mt_s = torch.cat([mt1, mt2], dim=0)
            cf_s = torch.cat([cf1, cf2], dim=0)
            lf0_s = torch.cat([lf0_1, lf0_2], dim=0)
            spk_s = torch.cat([cb1["spk_emb"].view(1, 512).expand(4, -1), cb2["spk_emb"].view(1, 512).expand(4, -1)], dim=0)
            f0mu_s = torch.tensor([cb1["f0_mu"]] * 4 + [cb2["f0_mu"]] * 4, device=device, dtype=torch.float32)

            # --- Part B: Cross-Speaker / Real-Whisper Retrieval onto cb1 & cb2 ---
            lf0_sw1 = torch.clamp(lf0z_all[8:10] * cb1["f0_sd"] + cb1["f0_mu"], 4.0, 6.2)
            lf0_sw2 = torch.clamp(lf0z_all[10:12] * cb2["f0_sd"] + cb2["f0_mu"], 4.0, 6.2)
            mm_sw1, mt_sw1, cf_sw1 = gpu_loo_soft_knn(qw_all[8:10], qd_all[8:10], lf0_sw1, uv_all[8:10], cb1, cb_ranges=None, add_jitter=True)
            mm_sw2, mt_sw2, cf_sw2 = gpu_loo_soft_knn(qw_all[10:12], qd_all[10:12], lf0_sw2, uv_all[10:12], cb2, cb_ranges=None, add_jitter=True)

            mm_sw = torch.cat([mm_sw1, mm_sw2], dim=0)
            mt_sw = torch.cat([mt_sw1, mt_sw2], dim=0)
            cf_sw = torch.cat([cf_sw1, cf_sw2], dim=0)
            lf0_sw = torch.cat([lf0_sw1, lf0_sw2], dim=0)
            spk_sw = torch.cat([cb1["spk_emb"].view(1, 512).expand(2, -1), cb2["spk_emb"].view(1, 512).expand(2, -1)], dim=0)
            f0mu_sw = torch.tensor([cb1["f0_mu"]] * 2 + [cb2["f0_mu"]] * 2, device=device, dtype=torch.float32)

            # 25% modality dropout on w_ssl bypass so refiner stays 100% OOD-safe while sharpening consonants!
            ssl_keep = (torch.rand(12, 1, 1, device=device) > 0.25).float()
            w_ssl_ref = w_ssl_all * ssl_keep

            # Forward UniversalRAGMelRefinerV10.1 (both batches together!)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                mel_hat_all = refiner(
                    torch.cat([mm_s, mm_sw], dim=0),
                    torch.cat([mt_s, mt_sw], dim=0),
                    cb_all,
                    torch.cat([lf0_s, lf0_sw], dim=0),
                    uv_all,
                    en_all,
                    torch.cat([cf_s, cf_sw], dim=0),
                    torch.cat([spk_s, spk_sw], dim=0),
                    torch.cat([f0mu_s, f0mu_sw], dim=0),
                    w_ssl=w_ssl_ref,
                )
            mel_hat_s = mel_hat_all[:8].float()
            mel_hat_sw = mel_hat_all[8:].float()

            wav_full_s = vocos_diff_decode(vocos, mel_hat_s * mel_std + mel_mean)
            wav_full_sw = vocos_diff_decode(vocos, mel_hat_sw * mel_std + mel_mean)
            n_cmp = min(wav_full_s.shape[1] - s_off, wav_gt_s.shape[1] - s_off)
            wav_hat = wav_full_s[:, s_off : s_off + n_cmp]
            wav_real = wav_gt_s[:, s_off : s_off + n_cmp]
            wav_sw = wav_full_sw[:, s_off : s_off + n_cmp]
            wav_src = wav_src_sw[:, s_off : s_off + n_cmp]

            # 1) Discriminator step (from ep >= 2)
            loss_d_val = 0.0
            if ep >= 2:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    rp_r, _ = mpd(wav_real)
                    rp_f, _ = mpd(wav_hat.detach())
                    rs_r, _ = mrd(wav_real)
                    rs_f, _ = mrd(wav_hat.detach())
                    rp_sw, _ = mpd(wav_sw.detach())
                    rs_sw, _ = mrd(wav_sw.detach())
                    loss_d = (
                        lsgan_d(rp_r, rp_f)
                        + lsgan_d(rs_r, rs_f)
                        + 0.35 * (lsgan_d(rp_r, rp_sw) + lsgan_d(rs_r, rs_sw))
                    )
                scaler_d.scale(loss_d).backward()
                scaler_d.unscale_(opt_d)
                nn.utils.clip_grad_norm_(disc_params, 5.0)
                scaler_d.step(opt_d)
                scaler_d.update()
                loss_d_val = float(loss_d.item())

            # 2) Generator step
            opt_g.zero_grad(set_to_none=True)
            l_stft = mr_stft(wav_hat, wav_real)
            l_wlm = wlm_loss(wav_hat, wav_real)
            l_spk = spk_loss(wav_hat, spk_s)

            vm = valid_s[:, s_warm:].unsqueeze(-1)
            l_mel = ((mel_hat_s[:, s_warm:] - mel_gt_s[:, s_warm:]).abs() * vm).sum() / (vm.sum() * 100.0 + 1e-6)
            l_grad = mel_grad_loss(mel_hat_s[:, s_warm:], mel_gt_s[:, s_warm:], vm)

            l_sw_spk = spk_loss(wav_sw, spk_sw)
            l_sw_ph = wlm_phon_loss(wav_sw, wav_src)
            l_sw_anc = (mel_hat_sw[:, s_warm:] - mm_sw[:, s_warm:]).abs().mean()

            loss_g = (
                2.4 * l_stft
                + 3.2 * l_wlm
                + 1.0 * l_spk
                + 1.6 * l_mel
                + 1.1 * l_grad
                + 1.8 * l_sw_spk
                + 1.8 * l_sw_ph
                + 0.08 * l_sw_anc
            )
            if w_gan > 0.0:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    with torch.no_grad():
                        _, fp_r = mpd(wav_real)
                        _, fs_r = mrd(wav_real)
                    gp_f, fp_f = mpd(wav_hat)
                    gs_f, fs_f = mrd(wav_hat)
                    gp_sw, _ = mpd(wav_sw)
                    gs_sw, _ = mrd(wav_sw)
                    l_adv = lsgan_g(gp_f) + lsgan_g(gs_f)
                    l_adv_sw = lsgan_g(gp_sw) + lsgan_g(gs_sw)
                    l_fm = feat_match_loss(fp_r, fp_f) + feat_match_loss(fs_r, fs_f)
                loss_g = loss_g + w_gan * (0.35 * l_adv + 0.18 * l_adv_sw + 2.2 * l_fm)

            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            nn.utils.clip_grad_norm_(refiner.parameters(), 2.0)
            scaler_g.step(opt_g)
            scaler_g.update()

            with torch.no_grad():
                for pe, p in zip(refiner_ema.parameters(), refiner.parameters()):
                    pe.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)

            st["stft"] += float(l_stft.item())
            st["wlm"] += float(l_wlm.item())
            st["spk"] += float(1.0 - l_spk.item())
            st["sw_spk"] += float(1.0 - l_sw_spk.item())
            st["sw_ph"] += float(1.0 - l_sw_ph.item())
            st["d"] += loss_d_val
            st["n"] += 1

        sched_g.step()
        sched_d.step()

        # Validation on held-out val speakers (strict LOO + cross-speaker swap + F0/HNR!)
        refiner_ema.eval()
        va = {"kstft": 0.0, "rstft": 0.0, "kwlm": 0.0, "rwlm": 0.0, "spk": 0.0, "sw_spk": 0.0, "n": 0}
        f0_errs, hnr_vals = [], []
        val_pool_use = va_pool if len(va_pool.speakers) >= 2 else tr_pool
        with torch.no_grad():
            for si_v, sid in enumerate(val_pool_use.speakers[:8]):
                cb_v = val_pool_use.get_cb_gpu(sid)
                u_v = val_pool_use.spk_utts[sid][:4]
                w_ssl_v, mel_gt_v, wav_gt_v, _ = val_pool_use.load_utts_batch(u_v, crop_frames=96, is_train=False)
                qv = query_net(w_ssl_v, add_bot_noise=False)
                lf0_v = torch.clamp(qv["lf0_z"] * cb_v["f0_sd"] + cb_v["f0_mu"], 4.0, 6.2)
                rv = [cb_v["utt_cb_ranges"][ui] for ui in u_v]
                mm_v, mt_v, cf_v = gpu_loo_soft_knn(
                    qv["q_w"], qv["q_d"], lf0_v, qv["uv_prob"], cb_v, cb_ranges=rv, add_jitter=False, subsample_prob=0.0
                )
                B_v = len(u_v)
                spk_v = cb_v["spk_emb"].view(1, 512).expand(B_v, -1)
                f0mu_v = torch.full((B_v,), cb_v["f0_mu"], device=device, dtype=torch.float32)

                mel_hat_v = refiner_ema(
                    mm_v, mt_v, qv["c_bot"], lf0_v, qv["uv_prob"], qv["energy"], cf_v, spk_v, f0mu_v, w_ssl=w_ssl_v
                )
                wk = vocos_diff_decode(vocos, mm_v * mel_std + mel_mean)
                wr = vocos_diff_decode(vocos, mel_hat_v * mel_std + mel_mean)
                n_cmp = min(wr.shape[1] - s_off, wav_gt_v.shape[1] - s_off)
                wk_c, wr_c, gt_c = wk[:, s_off : s_off + n_cmp], wr[:, s_off : s_off + n_cmp], wav_gt_v[:, s_off : s_off + n_cmp]
                va["kstft"] += float(mr_stft(wk_c, gt_c).item())
                va["rstft"] += float(mr_stft(wr_c, gt_c).item())
                va["kwlm"] += float(wlm_loss(wk_c, gt_c).item())
                va["rwlm"] += float(wlm_loss(wr_c, gt_c).item())
                va["spk"] += float((1.0 - spk_loss(wr_c, spk_v)).item())

                # Cross-speaker swap check onto next speaker
                sid_next = val_pool_use.speakers[(si_v + 1) % len(val_pool_use.speakers)]
                cb_n = val_pool_use.get_cb_gpu(sid_next)
                lf0_n = torch.clamp(qv["lf0_z"] * cb_n["f0_sd"] + cb_n["f0_mu"], 4.0, 6.2)
                mm_n, mt_n, cf_n = gpu_loo_soft_knn(
                    qv["q_w"], qv["q_d"], lf0_n, qv["uv_prob"], cb_n, cb_ranges=None, add_jitter=False, subsample_prob=0.0
                )
                spk_n = cb_n["spk_emb"].view(1, 512).expand(B_v, -1)
                f0mu_n = torch.full((B_v,), cb_n["f0_mu"], device=device, dtype=torch.float32)
                mel_sw_v = refiner_ema(
                    mm_n, mt_n, qv["c_bot"], lf0_n, qv["uv_prob"], qv["energy"], cf_n, spk_n, f0mu_n, w_ssl=w_ssl_v
                )
                w_sw_v = vocos_diff_decode(vocos, mel_sw_v * mel_std + mel_mean)[:, s_off : s_off + n_cmp]
                va["sw_spk"] += float((1.0 - spk_loss(w_sw_v, spk_n)).item())
                if si_v < 4:
                    fe, hn = _measure_batch_f0_hnr(w_sw_v.cpu().numpy(), f0mu_n.cpu().numpy())
                    if hn > 0:
                        f0_errs.append(fe)
                        hnr_vals.append(hn)
                va["n"] += 1

        n_tr, n_va = max(1, st["n"]), max(1, va["n"])
        val_rstft = va["rstft"] / n_va
        val_rwlm = va["rwlm"] / n_va
        val_spk = va["spk"] / n_va
        val_sw = va["sw_spk"] / n_va
        mean_f0e = float(np.mean(f0_errs)) if f0_errs else 0.0
        mean_hnr = float(np.mean(hnr_vals)) if hnr_vals else 0.0
        val_comp = val_rstft + 1.8 * val_rwlm + 0.6 * (1.0 - val_spk) + 0.8 * (1.0 - val_sw)

        print(
            f"[S2-v10.1 ep {ep:02d}/{args.epochs_2}] ({time.time()-t0:.1f}s) D={st['d']/n_tr:.3f} | "
            f"val stft:{va['kstft']/n_va:.3f}->{val_rstft:.3f} wlm:{va['kwlm']/n_va:.3f}->{val_rwlm:.3f} "
            f"spk={val_spk:.3f} SWAP={val_sw:.3f} F0err={mean_f0e:.1f}Hz HNR={mean_hnr:.1f}dB",
            flush=True,
        )
        if ep >= 2 and val_comp < best_val:
            best_val = val_comp
            torch.save(
                {
                    "version": "v10.1_rag_universal",
                    "center_alpha": CENTER_ALPHA,
                    "query_cfg": ck1["query_cfg"],
                    "query_state": ck1["query_state"],
                    "refiner_cfg": refiner.cfg,
                    "refiner_state": {k: v.cpu().half() for k, v in refiner_ema.state_dict().items()},
                    "mel_mean": mel_mean_np,
                    "mel_std": mel_std_np,
                    "val_stft": val_rstft,
                    "val_wlm": val_rwlm,
                    "val_spk_cos": val_spk,
                    "val_swap_cos": val_sw,
                    "val_f0_err_hz": mean_f0e,
                    "val_hnr_db": mean_hnr,
                    "epoch": ep,
                },
                out_final,
            )

    print(f"[Stage 2-v10.1] DONE! Saved unified checkpoint -> {out_final} (best_comp={best_val:.4f})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--stage", default="all", choices=["1", "cb", "2", "all"])
    parser.add_argument("--epochs_1", type=int, default=8)
    parser.add_argument("--epochs_2", type=int, default=12)
    parser.add_argument("--steps_per_ep_2", type=int, default=340)
    parser.add_argument("--bs_1", type=int, default=32)
    parser.add_argument("--lr_1", type=float, default=6.5e-4)
    parser.add_argument("--lr_2", type=float, default=3.2e-4)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = torch.load(args.cache_dir / "meta.pt", map_location="cpu", weights_only=False)
    print(f"[v10-train] device={device}, train_utts={meta['splits']['train']['num_utts']}, val_utts={meta['splits']['val']['num_utts']}", flush=True)

    if args.stage in ("1", "all"):
        train_stage1_v10(args, meta, device)
    if args.stage in ("cb", "all"):
        export_flagship_codebooks(args, meta)
    if args.stage in ("2", "all"):
        train_stage2_v10(args, meta, device)


if __name__ == "__main__":
    main()
