"""
Multi-Phase GPU Trainer for Software Artificial Larynx v3 (CausalSFMelNet).

Phase 1: Reconstruction + Source-Filter + Clean-SSL Distillation + GRL Speaker Disentanglement
         on 16.54h pseudo_whisper_v1 (+ 8% real aidataset pairs).
Phase 2: Adversarial Sharpness (2D Mel PatchGAN + Multi-Resolution Waveform STFT Discriminator
         through frozen Vocos + Feature Matching + Multi-Res STFT Loss) with 18% real aidataset mix.
Phase 3: Sim-to-Real Frontend Adaptation (freeze sharp studio SourceFilterMelDecoder, adapt
         ContentEncoder + ProsodyEncoder with 35% real aidataset + 65% pseudo_whisper_v1 replay).

Usage (on Colab GPU):
    python scripts/train_larynx_v3.py --cache_dir /content/v3_cache --encoder wlbp6 --out_dir /content/v3_ckpts
"""

from __future__ import annotations

import argparse
import math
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
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader, Dataset
from vocos import Vocos

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from larynx_models import CausalSFMelNet

SR = 24000
HOP = 256

CURATED_SPEAKERS = {
    "studio_male_cn": "SSB0394",
    "studio_male_young": "SSB0623",
    "studio_male_warm": "tw_male",
    "studio_female_warm": "tw_female",
    "studio_female_cn": "SSB0751",
    "studio_male_en": "expr_ex01",
    "aidataset_male": "aidataset_male",
}


# ---------------------------------------------------------------------------
# Gradient Reversal Layer (for Speaker Disentanglement)
# ---------------------------------------------------------------------------
class _GRLFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 0.08) -> torch.Tensor:
    return _GRLFn.apply(x, lambd)


# ---------------------------------------------------------------------------
# Multi-Resolution STFT Loss (differentiable through frozen Vocos)
# ---------------------------------------------------------------------------
class MultiResSTFTLoss(nn.Module):
    def __init__(self, fft_sizes=(512, 1024, 2048), hop_sizes=(128, 256, 512), win_lengths=(512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths
        for i, wl in enumerate(win_lengths):
            self.register_buffer(f"win_{i}", torch.hann_window(wl), persistent=False)

    def forward(self, pred_wav: torch.Tensor, gt_wav: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for i, (n_fft, hop, wl) in enumerate(zip(self.fft_sizes, self.hop_sizes, self.win_lengths)):
            win = getattr(self, f"win_{i}")
            sp = torch.stft(pred_wav, n_fft, hop_length=hop, win_length=wl, window=win, return_complex=True)
            sg = torch.stft(gt_wav, n_fft, hop_length=hop, win_length=wl, window=win, return_complex=True)
            mp = torch.sqrt(sp.real.pow(2) + sp.imag.pow(2) + 1e-7)
            mg = torch.sqrt(sg.real.pow(2) + sg.imag.pow(2) + 1e-7)
            sc = torch.norm(mg - mp, p="fro", dim=(-2, -1)) / (torch.norm(mg, p="fro", dim=(-2, -1)) + 1e-6)
            lm = F.l1_loss(torch.log(mp + 1e-5), torch.log(mg + 1e-5))
            loss = loss + sc.mean() + lm
        return loss / len(self.fft_sizes)


# ---------------------------------------------------------------------------
# Adversarial Discriminators (2D Mel PatchGAN + Multi-Res STFT Discriminator)
# ---------------------------------------------------------------------------
class _Conv2dPatchD(nn.Module):
    def __init__(self, chs=(32, 64, 128, 256)):
        super().__init__()
        layers = []
        in_c = 1
        strides = [(2, 2), (2, 2), (2, 2), (1, 1)]
        for c, st in zip(chs, strides):
            layers.append(
                nn.Sequential(
                    spectral_norm(nn.Conv2d(in_c, c, kernel_size=(5, 5), stride=st, padding=(2, 2))),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )
            in_c = c
        self.layers = nn.ModuleList(layers)
        self.out = spectral_norm(nn.Conv2d(in_c, 1, kernel_size=(3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor):
        fmaps = []
        h = x
        for layer in self.layers:
            h = layer(h)
            fmaps.append(h)
        logits = self.out(h)
        return logits, fmaps


class MultiScaleMelDiscriminator(nn.Module):
    """3-scale 2D Mel PatchGAN discriminator to eliminate harmonic blur & buzz."""

    def __init__(self):
        super().__init__()
        self.ds = nn.ModuleList([_Conv2dPatchD() for _ in range(3)])
        self.pool = nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2))

    def forward(self, mel: torch.Tensor):
        # mel: [B, T, 100] -> [B, 1, 100, T]
        x = mel.transpose(1, 2).unsqueeze(1)
        outs, fmaps = [], []
        for i, d in enumerate(self.ds):
            if i > 0:
                x = self.pool(x)
            o, fm = d(x)
            outs.append(o)
            fmaps.append(fm)
        return outs, fmaps


class MultiResSTFTDiscriminator(nn.Module):
    """Multi-resolution log-STFT spectrogram discriminator (Vocos/EnCodec recipe)."""

    def __init__(self, fft_sizes=(512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.ds = nn.ModuleList([_Conv2dPatchD(chs=(32, 64, 128, 128)) for _ in fft_sizes])
        for i, n_fft in enumerate(fft_sizes):
            self.register_buffer(f"win_{i}", torch.hann_window(n_fft), persistent=False)

    def forward(self, wav: torch.Tensor):
        outs, fmaps = [], []
        for i, (n_fft, d) in enumerate(zip(self.fft_sizes, self.ds)):
            win = getattr(self, f"win_{i}")
            stft = torch.stft(
                wav, n_fft, hop_length=n_fft // 4, win_length=n_fft, window=win, return_complex=True
            )
            mag = torch.log(torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-7) + 1e-5)
            # [B, 1, F, T]
            o, fm = d(mag.unsqueeze(1))
            outs.append(o)
            fmaps.append(fm)
        return outs, fmaps


def hinge_d_loss(real_outs, fake_outs):
    loss = 0.0
    for r, f in zip(real_outs, fake_outs):
        loss = loss + torch.mean(F.relu(1.0 - r)) + torch.mean(F.relu(1.0 + f))
    return loss / len(real_outs)


def hinge_g_loss(fake_outs):
    loss = 0.0
    for f in fake_outs:
        loss = loss + torch.mean(F.relu(1.0 - f))
    return loss / len(fake_outs)


def feature_matching_loss(real_fmaps, fake_fmaps):
    loss = 0.0
    cnt = 0
    for rf_list, ff_list in zip(real_fmaps, fake_fmaps):
        for rf, ff in zip(rf_list, ff_list):
            loss = loss + F.l1_loss(ff, rf.detach())
            cnt += 1
    return loss / max(cnt, 1)


def pearson_loss(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    m = mask > 0.5
    if m.sum() < 16:
        return pred.sum() * 0.0
    p = pred[m] - pred[m].mean()
    t = tgt[m] - tgt[m].mean()
    return 1.0 - (p * t).sum() / (torch.sqrt((p * p).sum() * (t * t).sum()) + 1e-6)


# ---------------------------------------------------------------------------
# SSD-Memmap Dataset (zero CPU RAM OOM on Colab)
# ---------------------------------------------------------------------------
class MemmapSplit:
    def __init__(self, cache_dir: Path, split_name: str, encoders: list[str], clean_ssl_enc: str | None, meta: dict):
        sp = meta["splits"][split_name]
        self.utts = [u for u in sp["utts"] if u["length"] >= 48]
        N = sp["total_frames"]
        self.N = N
        self.mel = np.memmap(cache_dir / f"{split_name}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))
        self.f0 = np.memmap(cache_dir / f"{split_name}_f0.f16", dtype=np.float16, mode="r", shape=(N,))
        self.uv = np.memmap(cache_dir / f"{split_name}_uv.u8", dtype=np.uint8, mode="r", shape=(N,))
        self.encs = {
            e: np.memmap(cache_dir / f"{split_name}_{e}.f16", dtype=np.float16, mode="r", shape=(N, 768))
            for e in encoders
        }
        self.clean_ssl = (
            np.memmap(cache_dir / f"{split_name}_clean_{clean_ssl_enc}.f16", dtype=np.float16, mode="r", shape=(N, 768))
            if clean_ssl_enc and (cache_dir / f"{split_name}_clean_{clean_ssl_enc}.f16").exists()
            else None
        )


class MixedWhisperDataset(Dataset):
    def __init__(
        self,
        synth_split: MemmapSplit,
        real_split: MemmapSplit | None,
        encoders: list[str],
        spk_embs: dict[str, torch.Tensor],
        spk_f0: dict[str, tuple[float, float, int]],
        spk_to_idx: dict[str, int],
        seg_len: int = 144,
        steps_per_epoch: int = 2000,
        real_ratio: float = 0.10,
        is_train: bool = True,
    ):
        self.synth = synth_split
        self.real = real_split
        self.encoders = encoders
        self.spk_embs = spk_embs
        self.spk_f0 = spk_f0
        self.spk_to_idx = spk_to_idx
        self.seg_len = seg_len
        self.steps_per_epoch = steps_per_epoch
        self.real_ratio = real_ratio
        self.is_train = is_train

    def __len__(self):
        return self.steps_per_epoch if self.is_train else len(self.synth.utts)

    def _slice_item(self, sp: MemmapSplit, utt: dict):
        off = utt["offset"]
        L = utt["length"]
        T = self.seg_len
        if L >= T:
            st = np.random.randint(0, L - T + 1) if self.is_train else (L - T) // 2
            s, e = off + st, off + st + T
            pad = 0
        else:
            s, e = off, off + L
            pad = T - L

        xs = [np.array(sp.encs[enc][s:e], dtype=np.float32) for enc in self.encoders]
        x = np.concatenate(xs, axis=-1) if len(xs) > 1 else xs[0]
        mel = np.array(sp.mel[s:e], dtype=np.float32)
        f0 = np.array(sp.f0[s:e], dtype=np.float32)
        uv = np.array(sp.uv[s:e], dtype=np.float32)
        cssl = (
            np.array(sp.clean_ssl[s:e], dtype=np.float32)
            if sp.clean_ssl is not None
            else np.zeros((e - s, 768), dtype=np.float32)
        )

        if pad > 0:
            x = np.pad(x, ((0, pad), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
            f0 = np.pad(f0, (0, pad), mode="constant", constant_values=0.0)
            uv = np.pad(uv, (0, pad), mode="constant", constant_values=0.0)
            cssl = np.pad(cssl, ((0, pad), (0, 0)), mode="edge")

        spk = utt["speaker_id"]
        emb = self.spk_embs[spk].numpy().astype(np.float32)
        f0_mu, f0_sd, _ = self.spk_f0.get(spk, (5.0, 0.22, 0))
        spk_idx = self.spk_to_idx.get(spk, 0)

        return (
            torch.from_numpy(x),
            torch.from_numpy(mel),
            torch.from_numpy(f0),
            torch.from_numpy(uv),
            torch.from_numpy(cssl),
            torch.from_numpy(emb),
            torch.tensor(f0_mu, dtype=torch.float32),
            torch.tensor(f0_sd, dtype=torch.float32),
            torch.tensor(spk_idx, dtype=torch.long),
        )

    def __getitem__(self, idx):
        if self.is_train:
            use_real = (self.real is not None) and (len(self.real.utts) > 0) and (np.random.rand() < self.real_ratio)
            sp = self.real if use_real else self.synth
            utt = sp.utts[np.random.randint(0, len(sp.utts))]
            return self._slice_item(sp, utt)
        else:
            return self._slice_item(self.synth, self.synth.utts[idx])


def augment_whisper_ssl(x: torch.Tensor) -> torch.Tensor:
    """Online microphone/speaker/channel domain augmentation on whisper SSL features."""
    B, T, C = x.shape
    std = x.std(dim=(1, 2), keepdim=True).clamp(min=1e-4)
    # 1. Additive Gaussian noise (p=0.75)
    m_noise = (torch.rand(B, 1, 1, device=x.device) < 0.75).float()
    sigma = (0.03 + 0.06 * torch.rand(B, 1, 1, device=x.device)) * std
    x = x + m_noise * sigma * torch.randn_like(x)
    # 2. Random per-utterance channel affine scale & shift (p=0.60, simulates mic/vocal-tract shift)
    m_aff = (torch.rand(B, 1, 1, device=x.device) < 0.60).float()
    scale = 1.0 + m_aff * 0.12 * torch.randn(B, 1, C, device=x.device)
    shift = m_aff * 0.06 * std * torch.randn(B, 1, C, device=x.device)
    x = x * scale + shift
    # 3. Short temporal masking (p=0.30, 1-2 frames)
    if T > 8:
        for b in range(B):
            if np.random.rand() < 0.30:
                ms = np.random.randint(0, T - 3)
                ml = np.random.randint(1, 3)
                x[b, ms : ms + ml, :] = 0.0
    return x


@torch.no_grad()
def evaluate_split(model: CausalSFMelNet, loader: DataLoader, device: str):
    model.eval()
    mel_l1s, uv_accs, f0_rs, en_l1s = [], [], [], []
    for batch in loader:
        x, mel, f0, uv, _, emb, f0_mu, f0_sd, _ = [t.to(device) for t in batch]
        lf0_abs = torch.log(torch.clamp(f0, min=45.0, max=450.0))
        lf0_z = torch.clamp((lf0_abs - f0_mu.unsqueeze(1)) / f0_sd.unsqueeze(1), -3.5, 3.5)
        en_gt = (mel.mean(dim=-1) + 4.0) / 3.0

        mel_p, f0_p, uv_l, en_p, _ = model(x, emb, f0_mu.unsqueeze(1), f0_sd.unsqueeze(1))
        mel_l1s.append(F.l1_loss(mel_p, mel).item())
        en_l1s.append(F.l1_loss(en_p, en_gt).item())
        uv_pred = (torch.sigmoid(uv_l) > 0.5).float()
        uv_accs.append((uv_pred == uv).float().mean().item())
        m = uv > 0.5
        if m.sum() >= 32:
            p = f0_p[m] - f0_p[m].mean()
            t = lf0_z[m] - lf0_z[m].mean()
            r = ((p * t).sum() / (torch.sqrt((p * p).sum() * (t * t).sum()) + 1e-6)).item()
            f0_rs.append(r)

    return {
        "mel_l1": float(np.mean(mel_l1s)),
        "uv_acc": float(np.mean(uv_accs)),
        "f0_r": float(np.mean(f0_rs)) if f0_rs else 0.0,
        "en_l1": float(np.mean(en_l1s)),
    }


def save_checkpoint(model: CausalSFMelNet, encoders: list[str], meta: dict, path: Path, metrics: dict):
    spk_bank = {}
    for preset, spk_id in CURATED_SPEAKERS.items():
        if spk_id in meta["speaker_embs"]:
            mu, sd, cnt = meta["speaker_f0"][spk_id]
            spk_bank[preset] = {
                "speaker_id": spk_id,
                "emb": meta["speaker_embs"][spk_id].cpu().float(),
                "f0_mu": float(mu),
                "f0_sd": float(sd),
                "n_voiced": int(cnt),
            }
    ckpt = {
        "version": "v3_causal_sf_mel",
        "encoders": encoders,
        "config": {
            "in_dim": model.in_dim,
            "content_dim": model.content_dim,
            "spk_dim": model.spk_dim,
            "spk_hid": model.spk_hid,
            "mel_dim": model.mel_dim,
            "content_hid": model.content_hid,
            "prosody_hid": model.prosody_hid,
            "dec_hid": model.dec_hid,
            "content_dilations": model.content_dilations,
            "prosody_dilations": model.prosody_dilations,
            "dec_dilations": model.dec_dilations,
        },
        "state": {k: v.cpu().half() for k, v in model.state_dict().items()},
        "speaker_bank": spk_bank,
        "metrics": metrics,
        "left_ctx_ms": meta["left_ctx_ms"],
        "right_ctx_ms": meta["right_ctx_ms"],
    }
    torch.save(ckpt, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default="/content/v3_cache")
    parser.add_argument("--out_dir", type=str, default="/content/v3_ckpts")
    parser.add_argument("--encoders", nargs="+", default=["wlbp6"], help="One or more encoders, e.g. wlbp6 or mh6 or dh2")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--seg_len", type=int, default=144)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--steps_per_epoch", type=int, default=9600, help="Samples per epoch (div by batch_size = iters)")
    parser.add_argument("--epochs_p1", type=int, default=14, help="Phase 1 warmup epochs (no GAN)")
    parser.add_argument("--epochs_p2", type=int, default=16, help="Phase 2 GAN + MR-STFT + Real mix epochs")
    parser.add_argument("--epochs_p3", type=int, default=6, help="Phase 3 Sim-to-Real frontend polish epochs")
    parser.add_argument("--lr_p1", type=float, default=1.2e-3)
    parser.add_argument("--lr_p2", type=float, default=2.5e-4)
    parser.add_argument("--lr_p3", type=float, default=1.0e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or "+".join(args.encoders)

    print(f"=== Training CausalSFMelNet v3 [{tag}] on {device} ===")
    meta = torch.load(cache_dir / "meta.pt", map_location="cpu", weights_only=False)
    clean_ssl_enc = meta.get("clean_ssl_encoder", None)

    train_sp = MemmapSplit(cache_dir, "train", args.encoders, clean_ssl_enc, meta)
    val_sp = MemmapSplit(cache_dir, "val", args.encoders, clean_ssl_enc, meta)
    real_tr_sp = MemmapSplit(cache_dir, "real_train", args.encoders, clean_ssl_enc, meta)
    real_va_sp = MemmapSplit(cache_dir, "real_val", args.encoders, clean_ssl_enc, meta)

    # Speaker index table for GRL adversarial speaker classifier
    all_train_spks = sorted(set(u["speaker_id"] for u in train_sp.utts + real_tr_sp.utts))
    spk_to_idx = {s: i for i, s in enumerate(all_train_spks)}
    n_spks = len(all_train_spks)
    print(f"Train utts={len(train_sp.utts)}, RealTrain={len(real_tr_sp.utts)}, Val={len(val_sp.utts)}, RealVal={len(real_va_sp.utts)}, Spks={n_spks}")

    in_dim = 768 * len(args.encoders)
    model = CausalSFMelNet(in_dim=in_dim, drop=0.1).to(device)
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # Training-only auxiliary heads
    ssl_head = nn.Sequential(
        nn.Linear(model.content_dim, 512),
        nn.GELU(),
        nn.Linear(512, 768),
    ).to(device)
    spk_cls = nn.Sequential(
        nn.Linear(model.content_dim, 256),
        nn.SiLU(),
        nn.Dropout(0.1),
        nn.Linear(256, n_spks),
    ).to(device)

    # Frozen Vocos for differentiable waveform MR-STFT & MRD
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()
    for p in vocos.parameters():
        p.requires_grad_(False)
    mrstft_loss = MultiResSTFTLoss().to(device)

    # Discriminators for Phase 2
    mel_d = MultiScaleMelDiscriminator().to(device)
    stft_d = MultiResSTFTDiscriminator().to(device)

    val_ds = MixedWhisperDataset(val_sp, None, args.encoders, meta["speaker_embs"], meta["speaker_f0"], spk_to_idx, seg_len=args.seg_len, is_train=False)
    real_val_ds = MixedWhisperDataset(real_va_sp, None, args.encoders, meta["speaker_embs"], meta["speaker_f0"], spk_to_idx, seg_len=args.seg_len, is_train=False)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=args.num_workers)
    real_val_loader = DataLoader(real_val_ds, batch_size=16, shuffle=False, num_workers=1)

    t0 = time.time()

    def compute_recon_losses(batch, use_mrstft: bool = True, tf_prob: float = 0.5, grl_lam: float = 0.08):
        x, mel, f0, uv, cssl, emb, f0_mu, f0_sd, spk_idx = [t.to(device) for t in batch]
        x_aug = augment_whisper_ssl(x)

        lf0_abs = torch.log(torch.clamp(f0, min=45.0, max=450.0))
        lf0_z_gt = torch.clamp((lf0_abs - f0_mu.unsqueeze(1)) / f0_sd.unsqueeze(1), -3.5, 3.5)
        en_gt = (mel.mean(dim=-1) + 4.0) / 3.0

        # 50/50 scheduled sampling: jittered ground-truth source vs predicted prosody
        if np.random.rand() < tf_prob:
            lf0_jit = torch.clamp(lf0_abs + 0.03 * torch.randn_like(lf0_abs), 3.9, 6.1)
            en_jit = en_gt + 0.03 * torch.randn_like(en_gt)
            override = (lf0_jit, uv, en_jit)
        else:
            override = None

        mel_p, f0_p, uv_l, en_p, c = model(
            x_aug,
            emb,
            f0_mu.unsqueeze(1),
            f0_sd.unsqueeze(1),
            override_source=override,
            content_noise_std=0.04,
        )

        # Mel + Frequency-Gradient + Time-Delta losses
        l_mel = F.l1_loss(mel_p, mel)
        l_fg = F.l1_loss(mel_p[:, :, 1:] - mel_p[:, :, :-1], mel[:, :, 1:] - mel[:, :, :-1])
        l_dt = F.l1_loss(mel_p[:, 1:, :] - mel_p[:, :-1, :], mel[:, 1:, :] - mel[:, :-1, :])

        # Prosody losses
        l_uv = F.binary_cross_entropy_with_logits(uv_l, uv)
        l_en = F.smooth_l1_loss(en_p, en_gt)
        vm = uv > 0.5
        if vm.sum() > 16:
            l_f0_l1 = F.smooth_l1_loss(f0_p[vm], lf0_z_gt[vm])
            l_f0_pr = pearson_loss(f0_p, lf0_z_gt, uv)
            vm_d = (uv[:, 1:] > 0.5) & (uv[:, :-1] > 0.5)
            l_f0_dt = F.smooth_l1_loss(
                (f0_p[:, 1:] - f0_p[:, :-1])[vm_d], (lf0_z_gt[:, 1:] - lf0_z_gt[:, :-1])[vm_d]
            ) if vm_d.sum() > 16 else f0_p.sum() * 0.0
            l_f0 = l_f0_l1 + 0.8 * l_f0_pr + 0.5 * l_f0_dt
        else:
            l_f0 = f0_p.sum() * 0.0

        # Clean SSL phonetic distillation (when clean_ssl cached)
        if train_sp.clean_ssl is not None:
            c_ssl = F.normalize(ssl_head(c), p=2, dim=-1)
            gt_ssl = F.normalize(cssl, p=2, dim=-1)
            l_ssl = (1.0 - (c_ssl * gt_ssl).sum(dim=-1)).mean()
        else:
            l_ssl = mel_p.sum() * 0.0

        # GRL Speaker adversarial disentanglement on pooled content
        c_pool = grad_reverse(c.mean(dim=1), grl_lam)
        l_grl = F.cross_entropy(spk_cls(c_pool), spk_idx)

        # Frozen-Vocos Multi-Res STFT loss (compute on half batch for speed if B > 16)
        wav_p = wav_g = None
        if use_mrstft:
            sub = min(mel_p.shape[0], 16)
            wav_p = vocos.decode(mel_p[:sub].transpose(1, 2).float())
            with torch.no_grad():
                wav_g = vocos.decode(mel[:sub].transpose(1, 2).float())
            l_stft = mrstft_loss(wav_p, wav_g)
        else:
            l_stft = mel_p.sum() * 0.0

        total = (
            45.0 * l_mel
            + 15.0 * l_fg
            + 15.0 * l_dt
            + 8.0 * l_stft
            + 2.5 * l_f0
            + 1.5 * l_uv
            + 2.5 * l_en
            + 2.0 * l_ssl
            + 0.12 * l_grl
        )
        return total, mel_p, mel, wav_p, wav_g, {
            "mel": l_mel.item(),
            "stft": l_stft.item(),
            "f0": l_f0.item(),
            "uv": l_uv.item(),
            "ssl": l_ssl.item(),
        }

    # =========================================================================
    # PHASE 1: Reconstruction + Disentanglement + Frozen-Vocos MR-STFT Warmup
    # =========================================================================
    print(f"\n--- Phase 1: Warmup ({args.epochs_p1} epochs, real_ratio=0.08) ---", flush=True)
    tr_ds_p1 = MixedWhisperDataset(
        train_sp, real_tr_sp, args.encoders, meta["speaker_embs"], meta["speaker_f0"], spk_to_idx,
        seg_len=args.seg_len, steps_per_epoch=args.steps_per_epoch, real_ratio=0.08, is_train=True,
    )
    tr_loader_p1 = DataLoader(tr_ds_p1, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True, pin_memory=True)

    g_params = list(model.parameters()) + list(ssl_head.parameters()) + list(spk_cls.parameters())
    opt_g = torch.optim.AdamW(g_params, lr=args.lr_p1, betas=(0.8, 0.99), weight_decay=1e-2)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs_p1, eta_min=2e-4)

    best_p1 = 1e9
    for ep in range(1, args.epochs_p1 + 1):
        model.train(); ssl_head.train(); spk_cls.train()
        logs = []
        for batch in tr_loader_p1:
            opt_g.zero_grad(set_to_none=True)
            loss, _, _, _, _, info = compute_recon_losses(batch, use_mrstft=(ep >= 3), tf_prob=0.5, grl_lam=0.08)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(g_params, 2.0)
            opt_g.step()
            logs.append(info["mel"])
        sched_g.step()

        vm = evaluate_split(model, val_loader, device)
        rvm = evaluate_split(model, real_val_loader, device)
        score = 0.5 * vm["mel_l1"] + 0.5 * rvm["mel_l1"]
        if score < best_p1:
            best_p1 = score
            save_checkpoint(model, args.encoders, meta, out_dir / f"larynx_v3_{tag}_p1.pt", {"val": vm, "real_val": rvm})
        print(
            f"[P1 ep {ep:02d}/{args.epochs_p1}] tr_mel={np.mean(logs):.3f} | "
            f"val_mel={vm['mel_l1']:.3f} f0_r={vm['f0_r']:.3f} uv={vm['uv_acc']:.3f} | "
            f"real_mel={rvm['mel_l1']:.3f} f0_r={rvm['f0_r']:.3f} uv={rvm['uv_acc']:.3f} | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )

    # =========================================================================
    # PHASE 2: Adversarial Sharpness (MelPatchD + MRD on Frozen Vocos) + 18% Real Mix
    # =========================================================================
    print(f"\n--- Phase 2: Adversarial Sharpness ({args.epochs_p2} epochs, real_ratio=0.18) ---", flush=True)
    tr_ds_p2 = MixedWhisperDataset(
        train_sp, real_tr_sp, args.encoders, meta["speaker_embs"], meta["speaker_f0"], spk_to_idx,
        seg_len=args.seg_len, steps_per_epoch=args.steps_per_epoch, real_ratio=0.18, is_train=True,
    )
    tr_loader_p2 = DataLoader(tr_ds_p2, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True, pin_memory=True)

    opt_g = torch.optim.AdamW(g_params, lr=args.lr_p2, betas=(0.8, 0.99), weight_decay=1e-2)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs_p2, eta_min=5e-5)
    d_params = list(mel_d.parameters()) + list(stft_d.parameters())
    opt_d = torch.optim.AdamW(d_params, lr=args.lr_p2 * 0.8, betas=(0.8, 0.99), weight_decay=1e-3)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs_p2, eta_min=5e-5)

    best_p2 = 1e9
    for ep in range(1, args.epochs_p2 + 1):
        model.train(); ssl_head.train(); spk_cls.train(); mel_d.train(); stft_d.train()
        adv_w = min(1.0, ep / 3.0)  # gentle 3-epoch ramp for rock-solid GAN stability
        d_losses, g_advs, tr_mels = [], [], []

        for batch in tr_loader_p2:
            # 1. Forward G
            loss_rec, mel_p, mel_gt, wav_p, wav_g, info = compute_recon_losses(
                batch, use_mrstft=True, tf_prob=0.45, grl_lam=0.10
            )

            # 2. Update Discriminators
            for p in d_params:
                p.requires_grad_(True)
            opt_d.zero_grad(set_to_none=True)
            rm_o, _ = mel_d(mel_gt)
            fm_o, _ = mel_d(mel_p.detach())
            rs_o, _ = stft_d(wav_g)
            fs_o, _ = stft_d(wav_p.detach())
            loss_d = hinge_d_loss(rm_o, fm_o) + hinge_d_loss(rs_o, fs_o)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(d_params, 5.0)
            opt_d.step()

            # 3. Update Generator (recon + adv + feature matching)
            for p in d_params:
                p.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            with torch.no_grad():
                _, rm_f = mel_d(mel_gt)
                _, rs_f = stft_d(wav_g)
            fm_o, fm_f = mel_d(mel_p)
            fs_o, fs_f = stft_d(wav_p)
            l_adv = hinge_g_loss(fm_o) + hinge_g_loss(fs_o)
            l_fm = feature_matching_loss(rm_f, fm_f) + feature_matching_loss(rs_f, fs_f)
            loss_g = loss_rec + adv_w * (1.2 * l_adv + 2.5 * l_fm)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(g_params, 2.0)
            opt_g.step()

            d_losses.append(loss_d.item())
            g_advs.append(l_adv.item())
            tr_mels.append(info["mel"])

        sched_g.step()
        sched_d.step()

        vm = evaluate_split(model, val_loader, device)
        rvm = evaluate_split(model, real_val_loader, device)
        score = 0.5 * vm["mel_l1"] + 0.5 * rvm["mel_l1"]
        # Save after GAN ramp has matured (ep >= 4)
        if ep >= 4 and score < best_p2:
            best_p2 = score
            save_checkpoint(model, args.encoders, meta, out_dir / f"larynx_v3_{tag}_p2.pt", {"val": vm, "real_val": rvm})
        if ep == args.epochs_p2:
            save_checkpoint(model, args.encoders, meta, out_dir / f"larynx_v3_{tag}_p2_last.pt", {"val": vm, "real_val": rvm})
        print(
            f"[P2 ep {ep:02d}/{args.epochs_p2}] tr_mel={np.mean(tr_mels):.3f} d={np.mean(d_losses):.3f} g_adv={np.mean(g_advs):.3f} | "
            f"val_mel={vm['mel_l1']:.3f} f0_r={vm['f0_r']:.3f} uv={vm['uv_acc']:.3f} | "
            f"real_mel={rvm['mel_l1']:.3f} f0_r={rvm['f0_r']:.3f} uv={rvm['uv_acc']:.3f} | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )

    # =========================================================================
    # PHASE 3: Sim-to-Real Frontend Polish (freeze crisp studio Mel Decoder!)
    # =========================================================================
    if args.epochs_p3 > 0:
        print(f"\n--- Phase 3: Sim-to-Real Frontend Polish ({args.epochs_p3} epochs, real_ratio=0.35, decoder frozen) ---", flush=True)
        # Load best P2 weights before polishing frontend
        best_p2_path = out_dir / f"larynx_v3_{tag}_p2.pt"
        if best_p2_path.exists():
            ck = torch.load(best_p2_path, map_location=device, weights_only=False)
            model.load_state_dict({k: v.float() for k, v in ck["state"].items()})

        # Freeze studio Mel Decoder + Speaker Projection + Discriminators so timbre quality cannot degrade!
        for mod in [model.spk_proj, model.src_proj, model.d_in, model.d_blocks, model.d_norm, model.mel_head, mel_d, stft_d]:
            for p in mod.parameters():
                p.requires_grad_(False)
        mel_d.eval(); stft_d.eval()

        fe_params = [p for p in model.parameters() if p.requires_grad] + list(ssl_head.parameters()) + list(spk_cls.parameters())
        opt_fe = torch.optim.AdamW(fe_params, lr=args.lr_p3, betas=(0.8, 0.99), weight_decay=1e-2)
        sched_fe = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fe, T_max=args.epochs_p3, eta_min=1e-5)

        tr_ds_p3 = MixedWhisperDataset(
            train_sp, real_tr_sp, args.encoders, meta["speaker_embs"], meta["speaker_f0"], spk_to_idx,
            seg_len=args.seg_len, steps_per_epoch=args.steps_per_epoch // 2, real_ratio=0.35, is_train=True,
        )
        tr_loader_p3 = DataLoader(tr_ds_p3, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, drop_last=True, pin_memory=True)

        best_p3 = 1e9
        for ep in range(1, args.epochs_p3 + 1):
            model.train(); ssl_head.train(); spk_cls.train()
            tr_mels = []
            for batch in tr_loader_p3:
                opt_fe.zero_grad(set_to_none=True)
                # Use predicted prosody 80% of the time in Phase 3 to maximize live inference alignment!
                loss_rec, mel_p, mel_gt, wav_p, wav_g, info = compute_recon_losses(
                    batch, use_mrstft=True, tf_prob=0.20, grl_lam=0.06
                )
                with torch.no_grad():
                    _, rm_f = mel_d(mel_gt)
                    _, rs_f = stft_d(wav_g)
                fm_o, fm_f = mel_d(mel_p)
                fs_o, fs_f = stft_d(wav_p)
                l_adv = hinge_g_loss(fm_o) + hinge_g_loss(fs_o)
                l_fm = feature_matching_loss(rm_f, fm_f) + feature_matching_loss(rs_f, fs_f)
                loss = loss_rec + 0.6 * l_adv + 1.5 * l_fm
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fe_params, 1.5)
                opt_fe.step()
                tr_mels.append(info["mel"])
            sched_fe.step()

            vm = evaluate_split(model, val_loader, device)
            rvm = evaluate_split(model, real_val_loader, device)
            score = 0.4 * vm["mel_l1"] + 0.6 * rvm["mel_l1"]
            if score < best_p3:
                best_p3 = score
                save_checkpoint(model, args.encoders, meta, out_dir / f"larynx_v3_{tag}.pt", {"val": vm, "real_val": rvm})
            print(
                f"[P3 ep {ep:02d}/{args.epochs_p3}] tr_mel={np.mean(tr_mels):.3f} | "
                f"val_mel={vm['mel_l1']:.3f} f0_r={vm['f0_r']:.3f} uv={vm['uv_acc']:.3f} | "
                f"real_mel={rvm['mel_l1']:.3f} f0_r={rvm['f0_r']:.3f} uv={rvm['uv_acc']:.3f} | {(time.time()-t0)/60:.1f}m",
                flush=True,
            )

    print(f"\n=== Training Complete for [{tag}] in {(time.time()-t0)/60:.1f} min! Saved to {out_dir} ===")


if __name__ == "__main__":
    main()
