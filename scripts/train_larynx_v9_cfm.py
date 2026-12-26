"""
2-Stage Colab GPU Trainer for Software Artificial Larynx v9 (Gen-2 Multi-Speaker Causal CFM).

  Stage 1A (`--stage 1a`):
    Trains `CausalContentProsodyV9` (speaker-invariant 64-d phonetic bottleneck via GRL speaker-confusion
    + speaker-mean-centered clean SSL distillation + expressive F0/UV/energy + speaker-conditioned
    coarse Mel prior) AND `AdaptiveTimbreNet` (causal whisper -> speaker embedding & pitch range).

  Stage 1B (`--stage 1b`):
    Trains `CausalMelCFMV9` with Prefix-Conditioned Prior-Anchored OT-CFM (logit-normal time sampling,
    cross-utterance same-speaker embeddings, studio-quality conditioning, 20% CFG dropout, EMA).

  Stage 2 (`--stage 2`):
    Differentiable 4-step unrolled ODE fine-tuning directly through 100% FROZEN `Vocos`:
      - 4-Scale High-Freq MR-STFT + Waveform Mel-L1
      - Frozen `WavLM-base+ L6` Perceptual Round-Trip Loss (clarity & naturalness)
      - Frozen `WavLM-base-plus-sv` Speaker Cosine Similarity Loss (exact studio male/female timbre!)
      - Bounded HiFi-GAN MPD + MRD LSGAN + Feature Matching (zero metallic buzz!)
      - OT-CFM Velocity Anchor Loss (prevents trajectory drift)

Exports a single compact (~30 MB fp16) universal checkpoint `larynx_v9_cfm.pt`.
"""

from __future__ import annotations

import argparse
import copy
import math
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
import torchaudio
from torch.utils.data import DataLoader, Dataset
from transformers import WavLMForXVector
from vocos import Vocos

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from larynx_v9_models import AdaptiveTimbreNet, CausalContentProsodyV9, CausalMelCFMV9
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


class FrozenSpeakerSimLoss(nn.Module):
    """Frozen `microsoft/wavlm-base-plus-sv` speaker similarity loss directly on 24kHz waveform."""

    def __init__(self, device: str):
        super().__init__()
        self.sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device)
        self.sv.eval()
        for p in self.sv.parameters():
            p.requires_grad_(False)
        self.resamp = torchaudio.transforms.Resample(SR, 16000).to(device)

    def forward(self, wav_hat_24k: torch.Tensor, target_spk_emb: torch.Tensor) -> torch.Tensor:
        w16 = self.resamp(wav_hat_24k.float())
        emb = self.sv(w16).embeddings
        emb = F.normalize(emb.float(), p=2, dim=-1)
        tgt = F.normalize(target_spk_emb.float(), p=2, dim=-1)
        return (1.0 - (emb * tgt).sum(dim=-1)).mean()


class V9MemmapDataset(Dataset):
    def __init__(
        self,
        cache_dir: Path,
        meta: dict,
        split: str = "train",
        crop_frames: int = 128,
        need_clean_ssl: bool = True,
        need_wav: bool = False,
        studio_only_focus: bool = False,
        augment: bool = True,
    ):
        self.cache_dir = cache_dir
        self.split = split
        self.crop_frames = crop_frames
        self.need_clean_ssl = need_clean_ssl
        self.need_wav = need_wav
        self.augment = augment

        sp = meta["splits"][split]
        self.N = sp["total_frames"]
        self.utts = sp["utts"]
        self.spk_table = sp["spk_table"]
        self.mel_mean = meta["mel_mean"].astype(np.float32)
        self.mel_std = meta["mel_std"].astype(np.float32)

        # Build sampling index list (oversample real aidataset ~8x for real-whisper robustness)
        self.indices: list[int] = []
        for idx, u in enumerate(self.utts):
            if u["length"] < 40:
                continue
            if studio_only_focus:
                # Stage 2 focuses heavily on studio real-human recordings + real aidataset
                if u["is_studio"] >= 1.0:
                    self.indices.append(idx)
                elif u["source"] == "aidataset_real":
                    reps = 10 if split == "train" else 2
                    self.indices.extend([idx] * reps)
                elif u["is_studio"] >= 0.5 and (idx % 3 == 0):
                    self.indices.append(idx)
            else:
                if u["source"] == "aidataset_real" and split == "train":
                    self.indices.extend([idx] * 12)
                else:
                    self.indices.append(idx)

        self._opened = False

    def _open_memmaps(self):
        if self._opened:
            return
        import os as _os

        s = self.split
        self._fds = {
            "ww": _os.open(str(self.cache_dir / f"{s}_w_wlbp6.f16"), _os.O_RDONLY),
            "wd": _os.open(str(self.cache_dir / f"{s}_w_dh2.f16"), _os.O_RDONLY),
            "wm": _os.open(str(self.cache_dir / f"{s}_w_mel.f16"), _os.O_RDONLY),
            "m": _os.open(str(self.cache_dir / f"{s}_mel.f16"), _os.O_RDONLY),
            "f0": _os.open(str(self.cache_dir / f"{s}_f0.f16"), _os.O_RDONLY),
            "uv": _os.open(str(self.cache_dir / f"{s}_uv.u8"), _os.O_RDONLY),
        }
        if self.need_clean_ssl:
            self._fds["cw"] = _os.open(str(self.cache_dir / f"{s}_c_wlbp6.f16"), _os.O_RDONLY)
            self._fds["cd"] = _os.open(str(self.cache_dir / f"{s}_c_dh2.f16"), _os.O_RDONLY)
        if self.need_wav:
            self._fds["wav"] = _os.open(str(self.cache_dir / f"{s}_wav.i16"), _os.O_RDONLY)
        self._os = _os
        self._opened = True

    def _pread_2d(self, key: str, s0: int, s1: int, dim: int, dtype) -> np.ndarray:
        item_sz = np.dtype(dtype).itemsize
        n_rows = s1 - s0
        raw = self._os.pread(self._fds[key], n_rows * dim * item_sz, s0 * dim * item_sz)
        arr = np.frombuffer(raw, dtype=dtype)
        return arr.reshape(n_rows, dim).astype(np.float32) if dim > 1 else arr.astype(np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i: int):
        self._open_memmaps()
        u_idx = self.indices[i]
        u = self.utts[u_idx]
        L = u["length"]
        off = u["offset"]
        T = self.crop_frames

        if L >= T:
            st = random.randint(0, L - T) if self.split == "train" else (L - T) // 2
            s0 = off + st
            s1 = s0 + T
            pad_r = 0
        else:
            s0 = off
            s1 = off + L
            pad_r = T - L

        ww = self._pread_2d("ww", s0, s1, 768, np.float16)
        wd = self._pread_2d("wd", s0, s1, 768, np.float16)
        wm = self._pread_2d("wm", s0, s1, 100, np.float16)
        mel = self._pread_2d("m", s0, s1, 100, np.float16)
        f0 = self._pread_2d("f0", s0, s1, 1, np.float16)
        uv = self._pread_2d("uv", s0, s1, 1, np.uint8)

        if self.need_clean_ssl:
            cw = self._pread_2d("cw", s0, s1, 768, np.float16)
            cd = self._pread_2d("cd", s0, s1, 768, np.float16)
            spk_st = self.spk_table[u["speaker_id"]]
            cw = cw - spk_st["mean_c_wlbp6"][None, :]
            cd = cd - spk_st["mean_c_dh2"][None, :]

        if self.need_wav:
            wav = self._pread_2d("wav", s0 * HOP, s1 * HOP, 1, np.int16) / 32767.0

        valid = np.ones(s1 - s0, dtype=np.float32)
        if pad_r > 0:
            ww = np.pad(ww, ((0, pad_r), (0, 0)), mode="edge")
            wd = np.pad(wd, ((0, pad_r), (0, 0)), mode="edge")
            wm = np.pad(wm, ((0, pad_r), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, pad_r), (0, 0)), mode="edge")
            f0 = np.pad(f0, (0, pad_r), mode="constant")
            uv = np.pad(uv, (0, pad_r), mode="constant")
            valid = np.pad(valid, (0, pad_r), mode="constant")
            if self.need_clean_ssl:
                cw = np.pad(cw, ((0, pad_r), (0, 0)), mode="constant")
                cd = np.pad(cd, ((0, pad_r), (0, 0)), mode="constant")
            if self.need_wav:
                wav = np.pad(wav, (0, pad_r * HOP), mode="constant")

        w_ssl = np.concatenate([ww, wd], axis=-1)  # [T, 1536]

        # Stronger OOD phone-mic whisper augmentation (eliminates real phone-mic crackle!)
        if self.augment and self.split == "train":
            if random.random() < 0.50:
                scale = random.uniform(0.88, 1.12)
                w_ssl = w_ssl * scale + np.random.randn(*w_ssl.shape).astype(np.float32) * 0.11
            if random.random() < 0.35:
                ch_mask = (np.random.rand(1, w_ssl.shape[1]) > 0.12).astype(np.float32)
                w_ssl = w_ssl * ch_mask
            if random.random() < 0.20 and w_ssl.shape[0] > 16:
                b0 = random.randint(0, w_ssl.shape[0] - 6)
                w_ssl[b0 : b0 + random.randint(2, 5)] *= random.uniform(0.2, 0.6)
            if random.random() < 0.35:
                slope = np.linspace(-1.0, 1.0, 100, dtype=np.float32) * random.uniform(-1.0, 1.0)
                wm = wm + slope[None, :] + random.uniform(-0.5, 0.5)

        # Standardize clean Mel & whisper Mel
        mel_norm = (mel - self.mel_mean[None, :]) / self.mel_std[None, :]
        wm_norm = (wm - self.mel_mean[None, :]) / self.mel_std[None, :]
        energy = mel_norm.mean(axis=-1).astype(np.float32)  # [T]

        lf0_abs = np.log(np.clip(f0, 50.0, 420.0)).astype(np.float32)
        f0_mu = float(u["f0_mu"])
        f0_sd = float(u["f0_sd"])
        lf0_z = np.clip((lf0_abs - f0_mu) / max(f0_sd, 0.10), -3.5, 3.5).astype(np.float32)

        # Cross-utterance same-speaker embedding sampling (80% different utt of same speaker!)
        spk_st = self.spk_table[u["speaker_id"]]
        peer_idxs = spk_st["utt_indices"]
        if self.split == "train" and len(peer_idxs) > 1 and random.random() < 0.80:
            p_idx = random.choice(peer_idxs)
            if p_idx == u_idx and len(peer_idxs) > 1:
                p_idx = peer_idxs[(peer_idxs.index(u_idx) + 1) % len(peer_idxs)]
            spk_emb = self.utts[p_idx]["spk_emb"].copy()
        else:
            spk_emb = spk_st["mean_spk_emb"].copy()
        if self.augment and self.split == "train" and random.random() < 0.50:
            spk_emb = spk_emb + np.random.randn(512).astype(np.float32) * 0.02
            spk_emb = spk_emb / (np.linalg.norm(spk_emb) + 1e-8)

        item = {
            "w_ssl": torch.from_numpy(w_ssl),
            "w_mel": torch.from_numpy(wm_norm),
            "mel_norm": torch.from_numpy(mel_norm),
            "mel_raw": torch.from_numpy(mel),
            "lf0_abs": torch.from_numpy(lf0_abs),
            "lf0_z": torch.from_numpy(lf0_z),
            "uv": torch.from_numpy(uv),
            "energy": torch.from_numpy(energy),
            "valid": torch.from_numpy(valid),
            "spk_emb": torch.from_numpy(spk_emb.astype(np.float32)),
            "mean_spk_emb": torch.from_numpy(spk_st["mean_spk_emb"].astype(np.float32)),
            "f0_mu": torch.tensor(f0_mu, dtype=torch.float32),
            "f0_sd": torch.tensor(f0_sd, dtype=torch.float32),
            "is_studio": torch.tensor([float(u["is_studio"])], dtype=torch.float32),
        }
        if self.need_clean_ssl:
            item["c_wlbp6"] = torch.from_numpy(cw)
            item["c_dh2"] = torch.from_numpy(cd)
        if self.need_wav:
            item["wav"] = torch.from_numpy(wav.astype(np.float32))
        return item


class BlockShuffleSampler(torch.utils.data.Sampler):
    """
    Shuffles dataset in contiguous blocks of `block_size` utterances (and shuffles within a small
    rolling buffer of 4 blocks) so OS SSD read-ahead hits 1+ GB/s instead of random 36GB page faults.
    """

    def __init__(self, indices_len: int, block_size: int = 128):
        self.n = indices_len
        self.block_size = block_size

    def __iter__(self):
        blocks = [list(range(i, min(self.n, i + self.block_size))) for i in range(0, self.n, self.block_size)]
        random.shuffle(blocks)
        out = []
        # Shuffle within each group of 2 adjacent blocks for strong batch speaker diversity + fast sequential I/O
        for i in range(0, len(blocks), 2):
            grp = blocks[i] + (blocks[i + 1] if i + 1 < len(blocks) else [])
            random.shuffle(grp)
            out.extend(grp)
        return iter(out)

    def __len__(self):
        return self.n


def mel_grad_loss(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # pred, tgt: [B, T, 100], mask: [B, T, 1]
    fg = ((pred[:, :, 1:] - pred[:, :, :-1]) - (tgt[:, :, 1:] - tgt[:, :, :-1])).abs()
    tg = ((pred[:, 1:, :] - pred[:, :-1, :]) - (tgt[:, 1:, :] - tgt[:, :-1, :])).abs()
    m_t = mask[:, 1:, :] * mask[:, :-1, :]
    l_fg = (fg * mask).sum() / (mask.sum() * 99.0 + 1e-6)
    l_tg = (tg * m_t).sum() / (m_t.sum() * 100.0 + 1e-6)
    return l_fg + 0.5 * l_tg


def train_stage1a(args, meta, device):
    print("\n" + "=" * 72, flush=True)
    print(" STAGE 1A: CausalContentProsodyV9 + AdaptiveTimbreNet (Multi-Speaker)", flush=True)
    print("=" * 72, flush=True)

    ds_tr = V9MemmapDataset(args.cache_dir, meta, "train", crop_frames=128, need_clean_ssl=True, need_wav=False, augment=True)
    ds_va = V9MemmapDataset(args.cache_dir, meta, "val", crop_frames=128, need_clean_ssl=True, need_wav=False, augment=False)
    dl_tr = DataLoader(
        ds_tr,
        batch_size=args.bs_1a,
        sampler=BlockShuffleSampler(len(ds_tr), block_size=128),
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        drop_last=True,
    )
    dl_va = DataLoader(ds_va, batch_size=args.bs_1a, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    front = CausalContentProsodyV9().to(device)
    timbre = AdaptiveTimbreNet().to(device)
    out_path = args.out_dir / "v9_stage1a.pt"
    if args.resume_1a and out_path.exists():
        ck_r = torch.load(out_path, map_location="cpu", weights_only=False)
        front.load_state_dict({k: v.float() for k, v in ck_r["front_state"].items()})
        timbre.load_state_dict({k: v.float() for k, v in ck_r["timbre_state"].items()})
        print(f"  [1A] Warm-resumed from {out_path} (prev val_mel={ck_r.get('val_mel', 9.9):.4f})", flush=True)

    opt = torch.optim.AdamW(
        list(front.parameters()) + list(timbre.parameters()),
        lr=args.lr_1a,
        betas=(0.8, 0.99),
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_1a, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda")

    # High-frequency consonant weighting across 100 Mel bins (bins >= 45 ~ >2kHz)
    bin_w = torch.ones((1, 1, 100), device=device)
    bin_w[:, :, 45:] = 1.35

    best_val = 1e9
    out_path = args.out_dir / "v9_stage1a.pt"

    for ep in range(1, args.epochs_1a + 1):
        t0 = time.time()
        front.train()
        timbre.train()
        grl_lam = min(1.50, 0.15 + (ep - 1) / 5.0 * 1.35)
        tr_stats = {"mel": 0.0, "dist": 0.0, "f0": 0.0, "tmb": 0.0, "n": 0}

        for batch in dl_tr:
            w_ssl = batch["w_ssl"].to(device, non_blocking=True)
            w_mel = batch["w_mel"].to(device, non_blocking=True)
            mel_norm = batch["mel_norm"].to(device, non_blocking=True)
            lf0_abs = batch["lf0_abs"].to(device, non_blocking=True)
            lf0_z = batch["lf0_z"].to(device, non_blocking=True)
            uv = batch["uv"].to(device, non_blocking=True)
            energy = batch["energy"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            spk_emb = batch["spk_emb"].to(device, non_blocking=True)
            mean_spk = batch["mean_spk_emb"].to(device, non_blocking=True)
            f0_mu = batch["f0_mu"].to(device, non_blocking=True)
            f0_sd = batch["f0_sd"].to(device, non_blocking=True)
            is_stu = batch["is_studio"].to(device, non_blocking=True)
            cw = batch["c_wlbp6"].to(device, non_blocking=True)
            cd = batch["c_dh2"].to(device, non_blocking=True)

            # Scheduled teacher-forcing on prosody into prior_net (anneal 0.5 -> 0.0)
            use_gt_pros = random.random() < max(0.0, 0.5 - 0.5 * (ep / max(1, args.epochs_1a)))

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = front.forward_step(
                    w_ssl,
                    spk_emb,
                    f0_mu,
                    f0_sd,
                    is_stu,
                    add_noise=True,
                    gt_lf0_abs=lf0_abs if use_gt_pros else None,
                    gt_uv=uv if use_gt_pros else None,
                    gt_energy=energy if use_gt_pros else None,
                )
                vm = valid.unsqueeze(-1)
                # 1. Speaker-centered clean SSL phonetic distillation
                pw, pd, p_adv = front.predict_aux_losses(out["content"], grl_lambda=grl_lam)
                cos_w = (1.0 - F.cosine_similarity(pw, cw, dim=-1)) * valid
                cos_d = (1.0 - F.cosine_similarity(pd, cd, dim=-1)) * valid
                l_dist = (cos_w.sum() + cos_d.sum()) / (valid.sum() + 1e-6)

                # 2. GRL speaker confusion loss (minimized wrt spk_adv_head, maximized wrt content via GRL!)
                l_adv_spk = (1.0 - (p_adv * mean_spk).sum(dim=-1)).mean()

                # 3. Expressive prosody losses
                v_mask = uv * valid
                l_f0 = (F.smooth_l1_loss(out["lf0_z"], lf0_z, reduction="none") * v_mask).sum() / (v_mask.sum() + 1e-6)
                v_diff = v_mask[:, 1:] * v_mask[:, :-1]
                l_df0 = (
                    F.smooth_l1_loss(
                        out["lf0_z"][:, 1:] - out["lf0_z"][:, :-1],
                        lf0_z[:, 1:] - lf0_z[:, :-1],
                        reduction="none",
                    )
                    * v_diff
                ).sum() / (v_diff.sum() + 1e-6)
                l_uv = (F.binary_cross_entropy_with_logits(out["uv_logit"], uv, reduction="none") * valid).sum() / (valid.sum() + 1e-6)
                l_en = (F.smooth_l1_loss(out["energy"], energy, reduction="none") * valid).sum() / (valid.sum() + 1e-6)

                # 4. Speaker-conditioned coarse Mel prior loss
                l_mel = ((out["y_prior"] - mel_norm).abs() * bin_w * vm).sum() / (vm.sum() * bin_w.sum() + 1e-6)
                l_grad = mel_grad_loss(out["y_prior"], mel_norm, vm)

                # 5. AdaptiveTimbreNet loss (Cosine + InfoNCE across batch + F0 stats)
                speech_m = ((energy > -0.8) & (valid > 0.5)).float()
                p_spk, p_f0mu, p_f0sd = timbre(w_ssl, w_mel, speech_mask=speech_m)
                l_tmb_cos = (1.0 - (p_spk * mean_spk).sum(dim=-1)).mean()
                logits_nce = torch.matmul(p_spk, mean_spk.t()) / 0.08
                labels_nce = torch.arange(p_spk.shape[0], device=device)
                l_tmb_nce = F.cross_entropy(logits_nce, labels_nce)
                l_tmb_f0 = F.smooth_l1_loss(p_f0mu, f0_mu) + 2.0 * F.smooth_l1_loss(p_f0sd, f0_sd)

                loss = (
                    2.5 * l_mel
                    + 1.0 * l_grad
                    + 1.5 * l_dist
                    + 0.75 * l_adv_spk
                    + 0.8 * (l_f0 + 0.5 * l_df0)
                    + 0.6 * l_uv
                    + 0.5 * l_en
                    + 1.0 * l_tmb_cos
                    + 0.25 * l_tmb_nce
                    + 1.2 * l_tmb_f0
                )

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(list(front.parameters()) + list(timbre.parameters()), 2.0)
            scaler.step(opt)
            scaler.update()

            tr_stats["mel"] += float(l_mel.item())
            tr_stats["dist"] += float(l_dist.item())
            tr_stats["f0"] += float(l_f0.item())
            tr_stats["tmb"] += float(l_tmb_cos.item())
            tr_stats["n"] += 1

        sched.step()

        # Validation
        front.eval()
        timbre.eval()
        va_mel, va_tmb, va_f0mu, va_n = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for batch in dl_va:
                w_ssl = batch["w_ssl"].to(device)
                w_mel = batch["w_mel"].to(device)
                mel_norm = batch["mel_norm"].to(device)
                valid = batch["valid"].to(device)
                spk_emb = batch["spk_emb"].to(device)
                mean_spk = batch["mean_spk_emb"].to(device)
                f0_mu = batch["f0_mu"].to(device)
                f0_sd = batch["f0_sd"].to(device)
                is_stu = batch["is_studio"].to(device)
                energy = batch["energy"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = front.forward_step(w_ssl, spk_emb, f0_mu, f0_sd, is_stu, add_noise=False)
                    vm = valid.unsqueeze(-1)
                    l_m = ((out["y_prior"] - mel_norm).abs() * vm).sum() / (vm.sum() * 100.0 + 1e-6)
                    speech_m = ((energy > -0.8) & (valid > 0.5)).float()
                    p_spk, p_f0mu, _ = timbre(w_ssl, w_mel, speech_mask=speech_m)
                    cos_t = (p_spk * mean_spk).sum(dim=-1).mean()
                    err_hz = (torch.exp(p_f0mu) - torch.exp(f0_mu)).abs().mean()
                va_mel += float(l_m.item())
                va_tmb += float(cos_t.item())
                va_f0mu += float(err_hz.item())
                va_n += 1

        va_mel /= max(1, va_n)
        va_tmb /= max(1, va_n)
        va_f0mu /= max(1, va_n)
        n = max(1, tr_stats["n"])
        print(
            f"[1A ep {ep:02d}/{args.epochs_1a}] ({time.time()-t0:.1f}s) grl={grl_lam:.2f} | "
            f"tr_mel={tr_stats['mel']/n:.3f} dist={tr_stats['dist']/n:.3f} f0={tr_stats['f0']/n:.3f} | "
            f"val_mel={va_mel:.3f} timbre_cos={va_tmb:.3f} f0mu_err={va_f0mu:.1f}Hz",
            flush=True,
        )
        if va_mel < best_val:
            best_val = va_mel
            torch.save(
                {
                    "front_cfg": front.cfg,
                    "front_state": {k: v.cpu().half() for k, v in front.state_dict().items()},
                    "timbre_state": {k: v.cpu().half() for k, v in timbre.state_dict().items()},
                    "mel_mean": meta["mel_mean"],
                    "mel_std": meta["mel_std"],
                    "val_mel": va_mel,
                    "epoch": ep,
                },
                out_path,
            )
    print(f"[Stage 1A] Saved best checkpoint (val_mel={best_val:.4f}) -> {out_path}", flush=True)


@torch.no_grad()
def build_ram_front_cache(front: CausalContentProsodyV9, cache_dir: Path, meta: dict, split: str, device: str) -> dict:
    """
    Single sequential pass over SSD cache -> computes frozen `front` outputs (content, y_prior, src_raw)
    + standardized mel_norm in ~45s and holds all 16.54h in ~2.85 GB RAM for 20x faster Stage 1B & 2!
    """
    t0 = time.time()
    sp = meta["splits"][split]
    N = sp["total_frames"]
    utts = sp["utts"]
    spk_table = sp["spk_table"]
    mel_mean = meta["mel_mean"].astype(np.float32)
    mel_std = meta["mel_std"].astype(np.float32)

    mm_ww = np.memmap(cache_dir / f"{split}_w_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
    mm_wd = np.memmap(cache_dir / f"{split}_w_dh2.f16", dtype=np.float16, mode="r", shape=(N, 768))
    mm_m = np.memmap(cache_dir / f"{split}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))

    out_content = np.empty((N, front.content_dim), dtype=np.float16)
    out_yprior = np.empty((N, 100), dtype=np.float16)
    out_src = np.empty((N, 12), dtype=np.float16)
    out_mel = np.empty((N, 100), dtype=np.float16)
    out_pros = np.empty((N, 3), dtype=np.float16)  # [lf0_z, uv_prob, energy]

    front.eval()
    bs = 32
    for i in range(0, len(utts), bs):
        sub = utts[i : i + bs]
        max_l = max(u["length"] for u in sub)
        w_buf = np.zeros((len(sub), max_l, 1536), dtype=np.float32)
        spks = np.zeros((len(sub), 512), dtype=np.float32)
        f0_mus = np.zeros((len(sub),), dtype=np.float32)
        f0_sds = np.zeros((len(sub),), dtype=np.float32)
        stus = np.zeros((len(sub), 1), dtype=np.float32)

        for bi, u in enumerate(sub):
            s0, s1 = u["offset"], u["offset"] + u["length"]
            L = u["length"]
            w_buf[bi, :L, :768] = mm_ww[s0:s1]
            w_buf[bi, :L, 768:] = mm_wd[s0:s1]
            m_raw = np.array(mm_m[s0:s1], dtype=np.float32)
            out_mel[s0:s1] = ((m_raw - mel_mean[None, :]) / mel_std[None, :]).astype(np.float16)
            spks[bi] = spk_table[u["speaker_id"]]["mean_spk_emb"]
            f0_mus[bi] = u["f0_mu"]
            f0_sds[bi] = u["f0_sd"]
            stus[bi, 0] = float(u["is_studio"])

        with torch.amp.autocast("cuda", dtype=torch.float16):
            fout = front.forward_step(
                torch.from_numpy(w_buf).to(device),
                torch.from_numpy(spks).to(device),
                torch.from_numpy(f0_mus).to(device),
                torch.from_numpy(f0_sds).to(device),
                torch.from_numpy(stus).to(device),
                add_noise=False,
            )
        ct_np = fout["content"].half().cpu().numpy()
        yp_np = fout["y_prior"].half().cpu().numpy()
        sr_np = fout["src_raw"].half().cpu().numpy()
        pr_np = torch.stack([fout["lf0_z"], fout["uv_prob"], fout["energy"]], dim=-1).half().cpu().numpy()
        for bi, u in enumerate(sub):
            s0, s1 = u["offset"], u["offset"] + u["length"]
            L = u["length"]
            out_content[s0:s1] = ct_np[bi, :L]
            out_yprior[s0:s1] = yp_np[bi, :L]
            out_src[s0:s1] = sr_np[bi, :L]
            out_pros[s0:s1] = pr_np[bi, :L]

    gb = (out_content.nbytes + out_yprior.nbytes + out_src.nbytes + out_mel.nbytes + out_pros.nbytes) / 1e9
    print(f"  [RAM-Cache] '{split}' {len(utts)} utts ({N:,}f) cached in {gb:.2f} GB RAM ({time.time()-t0:.1f}s)", flush=True)
    return {"content": out_content, "y_prior": out_yprior, "src_raw": out_src, "mel_norm": out_mel, "pros": out_pros}


class V9RAMFrontDataset(Dataset):
    """Zero-disk-I/O RAM-resident dataset for ultra-fast Stage 1B and Stage 2 training."""

    def __init__(
        self,
        ram_cache: dict,
        cache_dir: Path,
        meta: dict,
        split: str = "train",
        crop_frames: int = 128,
        need_wav: bool = False,
        studio_only_focus: bool = False,
        augment: bool = True,
    ):
        self.ram = ram_cache
        self.cache_dir = cache_dir
        self.split = split
        self.crop_frames = crop_frames
        self.need_wav = need_wav
        self.augment = augment

        sp = meta["splits"][split]
        self.utts = sp["utts"]
        self.spk_table = sp["spk_table"]
        self.indices: list[int] = []
        for idx, u in enumerate(self.utts):
            if u["length"] < 40:
                continue
            if studio_only_focus:
                if u["is_studio"] >= 1.0:
                    self.indices.append(idx)
                elif u["source"] == "aidataset_real":
                    reps = 12 if split == "train" else 2
                    self.indices.extend([idx] * reps)
                elif u["is_studio"] >= 0.5 and (idx % 3 == 0):
                    self.indices.append(idx)
            else:
                if u["source"] == "aidataset_real" and split == "train":
                    self.indices.extend([idx] * 12)
                else:
                    self.indices.append(idx)
        self._wav_fd = None

    def _open_wav(self):
        if self.need_wav and self._wav_fd is None:
            import os as _os
            self._os = _os
            self._wav_fd = _os.open(str(self.cache_dir / f"{self.split}_wav.i16"), _os.O_RDONLY)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i: int):
        u_idx = self.indices[i]
        u = self.utts[u_idx]
        L = u["length"]
        off = u["offset"]
        T = self.crop_frames

        if L >= T:
            st = random.randint(0, L - T) if self.split == "train" else (L - T) // 2
            s0 = off + st
            s1 = s0 + T
            pad_r = 0
        else:
            s0 = off
            s1 = off + L
            pad_r = T - L

        ct = self.ram["content"][s0:s1].astype(np.float32)
        yp = self.ram["y_prior"][s0:s1].astype(np.float32)
        sr = self.ram["src_raw"][s0:s1].astype(np.float32)
        mel_norm = self.ram["mel_norm"][s0:s1].astype(np.float32)
        pros = self.ram["pros"][s0:s1].astype(np.float32)
        valid = np.ones(s1 - s0, dtype=np.float32)

        if self.need_wav:
            self._open_wav()
            raw = self._os.pread(self._wav_fd, (s1 - s0) * HOP * 2, s0 * HOP * 2)
            wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32767.0

        if pad_r > 0:
            ct = np.pad(ct, ((0, pad_r), (0, 0)), mode="edge")
            yp = np.pad(yp, ((0, pad_r), (0, 0)), mode="edge")
            sr = np.pad(sr, ((0, pad_r), (0, 0)), mode="edge")
            mel_norm = np.pad(mel_norm, ((0, pad_r), (0, 0)), mode="edge")
            pros = np.pad(pros, ((0, pad_r), (0, 0)), mode="edge")
            valid = np.pad(valid, (0, pad_r), mode="constant")
            if self.need_wav:
                wav = np.pad(wav, (0, pad_r * HOP), mode="constant")

        spk_st = self.spk_table[u["speaker_id"]]
        peer_idxs = spk_st["utt_indices"]
        if self.split == "train" and len(peer_idxs) > 1 and random.random() < 0.80:
            p_idx = random.choice(peer_idxs)
            if p_idx == u_idx and len(peer_idxs) > 1:
                p_idx = peer_idxs[(peer_idxs.index(u_idx) + 1) % len(peer_idxs)]
            spk_emb = self.utts[p_idx]["spk_emb"].copy()
        else:
            spk_emb = spk_st["mean_spk_emb"].copy()
        if self.augment and self.split == "train" and random.random() < 0.50:
            spk_emb = spk_emb + np.random.randn(512).astype(np.float32) * 0.02
            spk_emb = spk_emb / (np.linalg.norm(spk_emb) + 1e-8)

        item = {
            "content": torch.from_numpy(ct),
            "y_prior": torch.from_numpy(yp),
            "src_raw": torch.from_numpy(sr),
            "mel_norm": torch.from_numpy(mel_norm),
            "lf0_z": torch.from_numpy(pros[:, 0]),
            "uv_prob": torch.from_numpy(pros[:, 1]),
            "energy": torch.from_numpy(pros[:, 2]),
            "valid": torch.from_numpy(valid),
            "spk_emb": torch.from_numpy(spk_emb.astype(np.float32)),
            "mean_spk_emb": torch.from_numpy(spk_st["mean_spk_emb"].astype(np.float32)),
            "f0_mu": torch.tensor(float(u["f0_mu"]), dtype=torch.float32),
            "f0_sd": torch.tensor(float(u["f0_sd"]), dtype=torch.float32),
            "is_studio": torch.tensor([float(u["is_studio"])], dtype=torch.float32),
        }
        if self.need_wav:
            item["wav"] = torch.from_numpy(wav)
        return item


def train_stage1b(args, meta, device, ram_tr=None, ram_va=None):
    print("\n" + "=" * 72, flush=True)
    print(" STAGE 1B: CausalMelCFMV9 OT-CFM Velocity Pretraining (100% RAM-Cached)", flush=True)
    print("=" * 72, flush=True)

    ck1a = torch.load(args.out_dir / "v9_stage1a.pt", map_location="cpu", weights_only=False)
    front = CausalContentProsodyV9(**ck1a["front_cfg"]).to(device)
    front.load_state_dict({k: v.float() for k, v in ck1a["front_state"].items()})
    front.eval()
    for p in front.parameters():
        p.requires_grad_(False)

    if ram_tr is None:
        ram_tr = build_ram_front_cache(front, args.cache_dir, meta, "train", device)
    if ram_va is None:
        ram_va = build_ram_front_cache(front, args.cache_dir, meta, "val", device)

    ds_tr = V9RAMFrontDataset(ram_tr, args.cache_dir, meta, "train", crop_frames=128, need_wav=False, augment=True)
    ds_va = V9RAMFrontDataset(ram_va, args.cache_dir, meta, "val", crop_frames=128, need_wav=False, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=args.bs_1b, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.bs_1b, shuffle=False, num_workers=0, pin_memory=True)

    cfm = CausalMelCFMV9(content_dim=front.content_dim, dilations=(1, 2, 4, 8, 1, 2, 4)).to(device)
    cfm_ema = copy.deepcopy(cfm).eval()
    for p in cfm_ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(cfm.parameters(), lr=args.lr_1b, betas=(0.8, 0.99), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_1b, eta_min=2e-5)
    scaler = torch.amp.GradScaler("cuda")

    bin_w = torch.ones((1, 1, 100), device=device)
    bin_w[:, :, 45:] = 1.35
    sigma_0 = args.sigma_0
    ema_decay = 0.995
    best_val = 1e9
    out_path = args.out_dir / "v9_stage1b.pt"

    for ep in range(1, args.epochs_1b + 1):
        t0 = time.time()
        cfm.train()
        tr_loss, tr_n = 0.0, 0

        for batch in dl_tr:
            y_prior = batch["y_prior"].to(device, non_blocking=True)
            content = batch["content"].to(device, non_blocking=True)
            src_raw = batch["src_raw"].to(device, non_blocking=True)
            mel_norm = batch["mel_norm"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            spk_emb = batch["spk_emb"].to(device, non_blocking=True)
            is_stu = batch["is_studio"].to(device, non_blocking=True)
            B, T, M = mel_norm.shape

            # Prefix-inpainting mask (75% clean prefix 8..32f, 25% zero prefix for chunk-0 start)
            is_ctx = torch.zeros((B, T, 1), device=device)
            for bi in range(B):
                if random.random() < 0.75:
                    l_ctx = random.randint(8, 32)
                    is_ctx[bi, :l_ctx, 0] = 1.0

            t_flow = torch.sigmoid(torch.randn((B,), device=device) * 1.0 + 0.2).clamp(1e-3, 1.0 - 1e-3)
            eps = torch.randn_like(mel_norm)
            x_0 = y_prior + sigma_0 * eps
            tv = t_flow.view(B, 1, 1)
            x_t = torch.where(is_ctx > 0.5, mel_norm, (1.0 - tv) * x_0 + tv * mel_norm)
            v_tgt = mel_norm - x_0

            # CFG dropout: 10% full condition drop, 10% speaker-only drop
            r_cfg = torch.rand((B,), device=device)
            drop_all = (r_cfg < 0.10).view(B, 1, 1)
            drop_spk = (r_cfg < 0.20).view(B, 1)
            yp_in = torch.where(drop_all, torch.zeros_like(y_prior), y_prior)
            ct_in = torch.where(drop_all, torch.zeros_like(content), content)
            sr_in = torch.where(drop_all, torch.zeros_like(src_raw), src_raw)
            sp_in = torch.where(drop_spk, torch.zeros_like(spk_emb), spk_emb)
            st_in = torch.where(drop_all.squeeze(-1), torch.zeros_like(is_stu), is_stu)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                v_pred = cfm(x_t, t_flow, is_ctx, yp_in, ct_in, sr_in, sp_in, st_in)
                tgt_mask = (1.0 - is_ctx) * valid.unsqueeze(-1)
                diff = v_pred - v_tgt
                l_mse = ((diff * diff) * bin_w * tgt_mask).sum() / (tgt_mask.sum() * bin_w.sum() + 1e-6)
                l_l1 = (diff.abs() * bin_w * tgt_mask).sum() / (tgt_mask.sum() * bin_w.sum() + 1e-6)
                loss = 0.80 * l_mse + 0.20 * l_l1

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(cfm.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                for pe, p in zip(cfm_ema.parameters(), cfm.parameters()):
                    pe.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)

            tr_loss += float(loss.item())
            tr_n += 1

        sched.step()

        cfm_ema.eval()
        va_mel, va_prior, va_n = 0.0, 0.0, 0
        with torch.no_grad():
            for bi, batch in enumerate(dl_va):
                if bi >= 16:
                    break
                y_prior = batch["y_prior"].to(device)
                content = batch["content"].to(device)
                src_raw = batch["src_raw"].to(device)
                mel_norm = batch["mel_norm"].to(device)
                valid = batch["valid"].to(device)
                spk_emb = batch["spk_emb"].to(device)
                is_stu = batch["is_studio"].to(device)
                ctx_m = mel_norm[:, :16, :]
                gen = cfm_ema.sample_chunk(
                    ctx_m, y_prior, content, src_raw, spk_emb,
                    n_steps=4, sigma_0=sigma_0, cfg_scale=1.35, is_studio=is_stu, seed=42,
                )
                vm = valid[:, 16:].unsqueeze(-1)
                lm = ((gen - mel_norm[:, 16:, :]).abs() * vm).sum() / (vm.sum() * 100.0 + 1e-6)
                lp = ((y_prior[:, 16:, :] - mel_norm[:, 16:, :]).abs() * vm).sum() / (vm.sum() * 100.0 + 1e-6)
                va_mel += float(lm.item())
                va_prior += float(lp.item())
                va_n += 1

        va_mel /= max(1, va_n)
        va_prior /= max(1, va_n)
        print(
            f"[1B ep {ep:02d}/{args.epochs_1b}] ({time.time()-t0:.1f}s) | "
            f"tr_vel={tr_loss/max(1,tr_n):.4f} | val_4step_mel={va_mel:.4f} (prior={va_prior:.4f})",
            flush=True,
        )
        if va_mel < best_val:
            best_val = va_mel
            torch.save(
                {
                    "cfm_cfg": cfm.cfg,
                    "cfm_state": {k: v.cpu().half() for k, v in cfm.state_dict().items()},
                    "cfm_ema_state": {k: v.cpu().half() for k, v in cfm_ema.state_dict().items()},
                    "sigma_0": sigma_0,
                    "val_4step_mel": va_mel,
                    "epoch": ep,
                },
                out_path,
            )
    print(f"[Stage 1B] Saved best checkpoint (val_4step_mel={best_val:.4f}) -> {out_path}", flush=True)
    return ram_tr, ram_va


def train_stage2(args, meta, device, ram_tr=None, ram_va=None):
    print("\n" + "=" * 72, flush=True)
    print(" STAGE 2 (v9.1): Cross-Speaker Swap + 4-Step Unrolled ODE + Frozen Vocos + WavLM-L6/SV + GAN", flush=True)
    print("=" * 72, flush=True)

    ck1a = torch.load(args.out_dir / "v9_stage1a.pt", map_location="cpu", weights_only=False)
    ck1b = torch.load(args.out_dir / "v9_stage1b.pt", map_location="cpu", weights_only=False)

    front = CausalContentProsodyV9(**ck1a["front_cfg"], drop=0.05).to(device)
    front.load_state_dict({k: v.float() for k, v in ck1a["front_state"].items()})
    front.eval()
    if ram_tr is None:
        ram_tr = build_ram_front_cache(front, args.cache_dir, meta, "train", device)
    if ram_va is None:
        ram_va = build_ram_front_cache(front, args.cache_dir, meta, "val", device)

    # Freeze content/prosody front blocks, keep prior decoder trainable for crisp cross-gender priors!
    for p in front.parameters():
        p.requires_grad_(False)
    prior_modules = [front.spk_proj, front.src_proj, front.prior_in, front.prior_blocks, front.prior_norm, front.prior_head]
    prior_params = []
    for m in prior_modules:
        for p in m.parameters():
            p.requires_grad_(True)
            prior_params.append(p)
    front_ema = copy.deepcopy(front).eval()
    for p in front_ema.parameters():
        p.requires_grad_(False)

    cfm = CausalMelCFMV9(**ck1b["cfm_cfg"]).to(device)
    cfm.load_state_dict({k: v.float() for k, v in ck1b["cfm_ema_state"].items()})
    cfm_ema = copy.deepcopy(cfm).eval()
    for p in cfm_ema.parameters():
        p.requires_grad_(False)

    # 100% Frozen Vocos + Perceptual Losses + Bounded MPD/MRD Discriminators
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device)
    vocos.eval()
    for p in vocos.parameters():
        p.requires_grad_(False)

    mr_stft = MultiResSTFT4Loss().to(device)
    wlm_loss = FrozenWavLMPerceptualLoss(device)
    spk_loss = FrozenSpeakerSimLoss(device)

    mpd = MultiPeriodDiscriminator().to(device)
    mrd = MultiResSTFTDiscriminator().to(device)

    opt_g = torch.optim.AdamW(
        [
            {"params": cfm.parameters(), "lr": args.lr_2},
            {"params": prior_params, "lr": args.lr_2 * 0.35},
        ],
        betas=(0.8, 0.99),
        weight_decay=1e-4,
    )
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=args.lr_2 * 1.2, betas=(0.8, 0.99))

    ds_tr = V9RAMFrontDataset(
        ram_tr, args.cache_dir, meta, "train", crop_frames=96, need_wav=True, studio_only_focus=True, augment=True
    )
    ds_va = V9RAMFrontDataset(
        ram_va, args.cache_dir, meta, "val", crop_frames=96, need_wav=True, studio_only_focus=True, augment=False
    )
    dl_tr = DataLoader(ds_tr, batch_size=args.bs_2, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=args.bs_2, shuffle=False, num_workers=0, pin_memory=True)

    mel_mean = torch.from_numpy(meta["mel_mean"]).float().to(device).view(1, 1, 100)
    mel_std = torch.from_numpy(meta["mel_std"]).float().to(device).view(1, 1, 100)
    sigma_0 = float(ck1b["sigma_0"])
    L_ctx = 16
    ema_decay = 0.992

    best_score = 1e9
    out_final = args.out_dir / "larynx_v9_cfm.pt"

    for ep in range(1, args.epochs_2 + 1):
        t0 = time.time()
        cfm.train()
        front.eval()
        for m in prior_modules:
            m.train()
        mpd.train()
        mrd.train()
        st = {"stft": 0.0, "wlm": 0.0, "spk": 0.0, "sw_spk": 0.0, "d": 0.0, "n": 0}

        for step_i, batch in enumerate(dl_tr):
            content = batch["content"].to(device, non_blocking=True)
            lf0_z = batch["lf0_z"].to(device, non_blocking=True)
            uv_prob = batch["uv_prob"].to(device, non_blocking=True)
            energy = batch["energy"].to(device, non_blocking=True)
            mel_norm = batch["mel_norm"].to(device, non_blocking=True)
            wav_gt = batch["wav"].to(device, non_blocking=True)
            valid = batch["valid"].to(device, non_blocking=True)
            spk_emb = batch["spk_emb"].to(device, non_blocking=True)
            mean_spk = batch["mean_spk_emb"].to(device, non_blocking=True)
            f0_mu = batch["f0_mu"].to(device, non_blocking=True)
            f0_sd = batch["f0_sd"].to(device, non_blocking=True)
            is_stu = batch["is_studio"].to(device, non_blocking=True)
            B, T, _ = mel_norm.shape

            # --- A. Recompute same-speaker y_prior differentiably through trainable prior_net ---
            lf0_same = torch.clamp(lf0_z * f0_sd.unsqueeze(1) + f0_mu.unsqueeze(1), 4.0, 6.2)
            src_raw = front.encode_source(lf0_same, uv_prob, energy)
            y_prior, _ = front.decode_prior_step(content, src_raw, spk_emb, is_stu)

            ctx_m = mel_norm[:, :L_ctx, :]
            gen_norm = cfm.sample_chunk(
                ctx_m,
                y_prior,
                content,
                src_raw,
                spk_emb,
                n_steps=4,
                sigma_0=sigma_0,
                cfg_scale=1.0,
                is_studio=is_stu,
                differentiable=True,
                grad_last_steps=2,
            )
            full_norm = torch.cat([ctx_m, gen_norm], dim=1)
            full_mel = full_norm * mel_std + mel_mean

            wav_full_hat = vocos_diff_decode(vocos, full_mel)
            s_off = L_ctx * HOP
            n_cmp = min(wav_full_hat.shape[1] - s_off, wav_gt.shape[1] - s_off)
            wav_hat = wav_full_hat[:, s_off : s_off + n_cmp]
            wav_real = wav_gt[:, s_off : s_off + n_cmp]

            # --- B. Cross-Speaker Timbre Swap (first B_sw items swapped to different/opposite-gender target!) ---
            B_sw = min(4, B)
            perm = (torch.arange(B_sw, device=device) + random.randint(1, max(1, B - 1))) % B
            spk_sw = mean_spk[perm]
            f0mu_sw = f0_mu[perm]
            f0sd_sw = f0_sd[perm]
            stu_sw = is_stu[perm]
            lf0_sw = torch.clamp(lf0_z[:B_sw] * f0sd_sw.unsqueeze(1) + f0mu_sw.unsqueeze(1), 4.0, 6.2)
            src_sw = front.encode_source(lf0_sw, uv_prob[:B_sw], energy[:B_sw])
            yp_sw, _ = front.decode_prior_step(content[:B_sw], src_sw, spk_sw, stu_sw)
            ctx_zero = torch.zeros((B_sw, 0, 100), device=device)
            gen_sw = cfm.sample_chunk(
                ctx_zero,
                yp_sw,
                content[:B_sw],
                src_sw,
                spk_sw,
                n_steps=4,
                sigma_0=sigma_0,
                cfg_scale=1.0,
                is_studio=stu_sw,
                differentiable=True,
                grad_last_steps=2,
            )
            mel_sw = gen_sw * mel_std + mel_mean
            wav_sw_full = vocos_diff_decode(vocos, mel_sw)
            wav_sw = wav_sw_full[:, s_off : s_off + n_cmp]

            # --- 1. Update Discriminators (real vs same-speaker fake & cross-speaker swap fake!) ---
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
                    + 0.35 * (lsgan_d(rp_r[:], rp_sw) + lsgan_d(rs_r[:], rs_sw))
                )
            loss_d.backward()
            nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 5.0)
            opt_d.step()

            # --- 2. Update Generator (CFM + prior_net) ---
            opt_g.zero_grad(set_to_none=True)
            l_stft = mr_stft(wav_hat, wav_real)
            l_wlm = wlm_loss(wav_hat, wav_real)
            l_spk = spk_loss(wav_hat, mean_spk)
            l_mel = (gen_norm - mel_norm[:, L_ctx:, :]).abs().mean()
            l_prior = (y_prior - mel_norm).abs().mean()
            l_grad = mel_grad_loss(gen_norm, mel_norm[:, L_ctx:, :], valid[:, L_ctx:].unsqueeze(-1))

            # Cross-speaker swap losses: nail target speaker B timbre + keep speaker A phonemes + clean GAN!
            l_sw_spk = spk_loss(wav_sw, spk_sw)
            l_sw_wlm = wlm_loss(wav_sw, wav_real[:B_sw])

            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, fp_r = mpd(wav_real)
                gp_f, fp_f = mpd(wav_hat)
                _, fs_r = mrd(wav_real)
                gs_f, fs_f = mrd(wav_hat)
                gp_sw, _ = mpd(wav_sw)
                gs_sw, _ = mrd(wav_sw)
                l_adv = lsgan_g(gp_f) + lsgan_g(gs_f)
                l_adv_sw = lsgan_g(gp_sw) + lsgan_g(gs_sw)
                l_fm = feat_match_loss(fp_r, fp_f) + feat_match_loss(fs_r, fs_f)

            # Anchor OT-CFM velocity loss
            is_ctx = torch.zeros((B, T, 1), device=device)
            is_ctx[:, :L_ctx, 0] = 1.0
            t_f = torch.sigmoid(torch.randn((B,), device=device) + 0.2).clamp(1e-3, 1.0 - 1e-3)
            yp_det = y_prior.detach()
            x_0 = yp_det + sigma_0 * torch.randn_like(mel_norm)
            x_t = torch.where(is_ctx > 0.5, mel_norm, (1.0 - t_f.view(B, 1, 1)) * x_0 + t_f.view(B, 1, 1) * mel_norm)
            r_cfg = torch.rand((B,), device=device)
            drop_all = (r_cfg < 0.15).view(B, 1, 1)
            v_pred = cfm(
                x_t,
                t_f,
                is_ctx,
                torch.where(drop_all, torch.zeros_like(yp_det), yp_det),
                torch.where(drop_all, torch.zeros_like(content), content),
                torch.where(drop_all, torch.zeros_like(src_raw), src_raw),
                torch.where(drop_all.squeeze(-1), torch.zeros_like(spk_emb), spk_emb),
                torch.where(drop_all.squeeze(-1), torch.zeros_like(is_stu), is_stu),
            )
            l_cfm_anchor = ((v_pred[:, L_ctx:, :] - (mel_norm[:, L_ctx:, :] - x_0[:, L_ctx:, :])) ** 2).mean()

            w_gan = 1.0 if ep >= 2 else 0.35
            loss_g = (
                2.4 * l_stft
                + 2.8 * l_wlm
                + 1.5 * l_spk
                + 1.6 * l_mel
                + 0.8 * l_prior
                + 0.6 * l_grad
                + 0.6 * l_cfm_anchor
                + 2.4 * l_sw_spk
                + 1.6 * l_sw_wlm
                + w_gan * (0.12 * l_adv + 0.14 * l_adv_sw + 1.4 * l_fm)
            )
            loss_g.backward()
            nn.utils.clip_grad_norm_(list(cfm.parameters()) + prior_params, 2.0)
            opt_g.step()

            with torch.no_grad():
                for pe, p in zip(cfm_ema.parameters(), cfm.parameters()):
                    pe.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)
                for pe, p in zip(front_ema.parameters(), front.parameters()):
                    pe.data.mul_(ema_decay).add_(p.data, alpha=1.0 - ema_decay)

            st["stft"] += float(l_stft.item())
            st["wlm"] += float(l_wlm.item())
            st["spk"] += float(l_spk.item())
            st["sw_spk"] += float(l_sw_spk.item())
            st["d"] += float(loss_d.item())
            st["n"] += 1

            if (step_i + 1) >= args.steps_per_ep_2:
                break

        # Validation: measure BOTH same-speaker AND cross-speaker swap target cosine similarity!
        cfm_ema.eval()
        front_ema.eval()
        va_stft, va_wlm, va_spk, va_sw_spk, va_n = 0.0, 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for bi, batch in enumerate(dl_va):
                if bi >= 20:
                    break
                content = batch["content"].to(device)
                lf0_z = batch["lf0_z"].to(device)
                uv_prob = batch["uv_prob"].to(device)
                energy = batch["energy"].to(device)
                mel_norm = batch["mel_norm"].to(device)
                wav_gt = batch["wav"].to(device)
                spk_emb = batch["spk_emb"].to(device)
                mean_spk = batch["mean_spk_emb"].to(device)
                f0_mu = batch["f0_mu"].to(device)
                f0_sd = batch["f0_sd"].to(device)
                is_stu = batch["is_studio"].to(device)
                B_v = mel_norm.shape[0]

                lf0_same = torch.clamp(lf0_z * f0_sd.unsqueeze(1) + f0_mu.unsqueeze(1), 4.0, 6.2)
                src_raw = front_ema.encode_source(lf0_same, uv_prob, energy)
                y_prior, _ = front_ema.decode_prior_step(content, src_raw, spk_emb, is_stu)
                ctx_m = mel_norm[:, :L_ctx, :]
                gen_norm = cfm_ema.sample_chunk(
                    ctx_m, y_prior, content, src_raw, spk_emb,
                    n_steps=4, sigma_0=0.15, cfg_scale=1.0, is_studio=is_stu, seed=42,
                )
                full_mel = torch.cat([ctx_m, gen_norm], dim=1) * mel_std + mel_mean
                wav_full = vocos_diff_decode(vocos, full_mel)
                s_off = L_ctx * HOP
                n_cmp = min(wav_full.shape[1] - s_off, wav_gt.shape[1] - s_off)
                wh = wav_full[:, s_off : s_off + n_cmp]
                wr = wav_gt[:, s_off : s_off + n_cmp]
                va_stft += float(mr_stft(wh, wr).item())
                va_wlm += float(wlm_loss(wh, wr).item())
                va_spk += float(spk_loss(wh, mean_spk).item())

                # Cross-speaker swap validation (roll by 1!)
                perm = torch.roll(torch.arange(B_v, device=device), 1)
                lf0_sw = torch.clamp(lf0_z * f0_sd[perm].unsqueeze(1) + f0_mu[perm].unsqueeze(1), 4.0, 6.2)
                src_sw = front_ema.encode_source(lf0_sw, uv_prob, energy)
                stu1 = torch.ones((B_v, 1), device=device)
                yp_sw, _ = front_ema.decode_prior_step(content, src_sw, mean_spk[perm], stu1)
                gen_sw = cfm_ema.sample_chunk(
                    torch.zeros((B_v, 0, 100), device=device), yp_sw, content, src_sw, mean_spk[perm],
                    n_steps=4, sigma_0=0.15, cfg_scale=1.0, is_studio=stu1, seed=42,
                )
                w_sw = vocos_diff_decode(vocos, gen_sw * mel_std + mel_mean)[:, s_off : s_off + n_cmp]
                va_sw_spk += float(spk_loss(w_sw, mean_spk[perm]).item())
                va_n += 1

        va_stft /= max(1, va_n)
        va_wlm /= max(1, va_n)
        va_spk /= max(1, va_n)
        va_sw_spk /= max(1, va_n)
        val_comp = va_stft + 1.5 * va_wlm + 0.8 * va_spk + 1.4 * va_sw_spk
        n = max(1, st["n"])
        print(
            f"[S2 ep {ep:02d}/{args.epochs_2}] ({time.time()-t0:.1f}s) | "
            f"tr stft={st['stft']/n:.3f} wlm={st['wlm']/n:.3f} sw_spk={st['sw_spk']/n:.3f} D={st['d']/n:.3f} | "
            f"val stft={va_stft:.3f} wlm={va_wlm:.3f} spk_cos={1.0-va_spk:.3f} SWAP_cos={1.0-va_sw_spk:.3f}",
            flush=True,
        )

        if val_comp < best_score:
            best_score = val_comp
            torch.save(
                {
                    "version": "v9.1_causal_cfm_cross_speaker",
                    "front_cfg": ck1a["front_cfg"],
                    "front_state": {k: v.cpu().half() for k, v in front_ema.state_dict().items()},
                    "timbre_state": ck1a["timbre_state"],
                    "cfm_cfg": cfm.cfg,
                    "cfm_state": {k: v.cpu().half() for k, v in cfm_ema.state_dict().items()},
                    "mel_mean": meta["mel_mean"],
                    "mel_std": meta["mel_std"],
                    "sigma_0": sigma_0,
                    "val_stft": va_stft,
                    "val_wlm": va_wlm,
                    "val_spk_cos": 1.0 - va_spk,
                    "val_swap_cos": 1.0 - va_sw_spk,
                    "epoch": ep,
                },
                out_final,
            )

    torch.save(
        {
            "version": "v9.1_causal_cfm_stage1b",
            "front_cfg": ck1a["front_cfg"],
            "front_state": ck1a["front_state"],
            "timbre_state": ck1a["timbre_state"],
            "cfm_cfg": ck1b["cfm_cfg"],
            "cfm_state": ck1b["cfm_ema_state"],
            "mel_mean": meta["mel_mean"],
            "mel_std": meta["mel_std"],
            "sigma_0": sigma_0,
        },
        args.out_dir / "larynx_v9_cfm_stage1b.pt",
    )
    print(f"[Stage 2] DONE! Unified v9.1 checkpoint -> {out_final} (best_comp={best_score:.4f})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--stage", default="all", choices=["1a", "1b", "2", "all"])
    parser.add_argument("--epochs_1a", type=int, default=8)
    parser.add_argument("--epochs_1b", type=int, default=22)
    parser.add_argument("--epochs_2", type=int, default=8)
    parser.add_argument("--steps_per_ep_2", type=int, default=220)
    parser.add_argument("--bs_1a", type=int, default=32)
    parser.add_argument("--bs_1b", type=int, default=32)
    parser.add_argument("--bs_2", type=int, default=8)
    parser.add_argument("--lr_1a", type=float, default=6e-4)
    parser.add_argument("--lr_1b", type=float, default=5e-4)
    parser.add_argument("--lr_2", type=float, default=1.2e-4)
    parser.add_argument("--sigma_0", type=float, default=0.30)
    parser.add_argument("--resume_1a", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = torch.load(args.cache_dir / "meta.pt", map_location="cpu", weights_only=False)
    print(f"[v9.1-train] device={device}, train_utts={meta['splits']['train']['num_utts']}, val_utts={meta['splits']['val']['num_utts']}", flush=True)

    ram_tr, ram_va = None, None
    if args.stage in ("1a", "all"):
        train_stage1a(args, meta, device)
    if args.stage in ("1b", "all"):
        ram_tr, ram_va = train_stage1b(args, meta, device, ram_tr=ram_tr, ram_va=ram_va)
    if args.stage in ("2", "all"):
        train_stage2(args, meta, device, ram_tr=ram_tr, ram_va=ram_va)


if __name__ == "__main__":
    main()
