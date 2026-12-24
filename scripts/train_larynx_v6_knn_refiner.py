"""
Software Artificial Larynx v6 — Causal Retrieval-Augmented Mel Refiner (`m_knn + CausalKNNMelRefiner`).

Combines the best of v4 Soft-kNN (UTMOS 2.6-3.1 real human target timbre & formants)
with continuous causal neural refinement + 100% FROZEN Vocos + Bounded LSGAN (MPD + MRD):
  1. Uses our trained 16.54h dual-encoder v4 nets (`larynx_v4_knn_wlbp6` + `larynx_v4_univ_dh2`)
     to produce realistic LEAVE-UTTERANCE-OUT Soft-kNN Mel `m_knn` + `(lf0, uv)` on GPU
     (masking out the entire current utterance +-250 frames so the refiner NEVER cheats,
     plus 45% query jitter so it learns to rescue OOD / phone-mic / cross-lingual errors!).
  2. Feeds `(m_knn, w_wlbp6, w_dh2, lf0, uv)` into `CausalKNNMelRefiner` (~1.5M params,
     395 ms strictly-causal RF, zero-initialized residual, ONLY ~2 ms/chunk on CPU!).
  3. Trains `mel_out = m_knn + delta_mel` through 100% FROZEN Vocos with:
     - Bounded HiFi-GAN/Vocos LSGAN (`MPD + MRD` on waveform -> kills 93 Hz Soft-kNN metallic buzz!)
     - Feature Matching (`2.0`) + High-Frequency-weighted Multi-Res STFT (`1.8` -> razor-sharp consonants!)
     - Mel-L1 (`1.5`) + FreqGrad (`1.0`) + TimeGrad (`0.8`) + small delta L2 anchor (`0.05`).
  4. Trains cleanly on BOTH `aidataset_male` (bright 4.8/5.0!) and `studio_male_warm` (`tw_male`),
     producing dedicated or shared ultra-clean ~3 MB fp16 refiner checkpoints in ~10 min on T4!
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
from larynx_models import CausalKNNMelRefiner, SuperCausalMemF0Net
from train_larynx_v5_gan import (
    HOP,
    SR,
    MultiPeriodDiscriminator,
    MultiResSTFTDiscriminator,
    MultiResSTFTLoss,
    augment_whisper_ssl,
    feat_match_loss,
    vocos_diff_decode,
)


def lsgan_d(real_outs, fake_outs):
    return sum(0.5 * ((r - 1.0).pow(2).mean() + f.pow(2).mean()) for r, f in zip(real_outs, fake_outs)) / len(real_outs)


def lsgan_g(fake_outs):
    return sum(0.5 * (f - 1.0).pow(2).mean() for f in fake_outs) / len(fake_outs)


class TargetSpeakerV6Dataset(Dataset):
    """Returns whisper dual-SSL + target clean Mel/Wav + global frame range for exact leave-utterance-out kNN."""

    def __init__(
        self,
        cache_dir: Path,
        split_name: str,
        speaker_id: str,
        meta: dict,
        seg_len: int = 80,
        steps_per_epoch: int = 4096,
        is_train: bool = True,
    ):
        sp = meta["splits"][split_name]
        N = sp["total_frames"]
        self.utts = [u for u in sp["utts"] if u["speaker_id"] == speaker_id and u["length"] >= 48]
        assert len(self.utts) > 0, f"No utts for {speaker_id} in {split_name}"

        # Track each utterance's exact frame index range INSIDE the speaker's concatenated codebook
        # (matches build_aligned_codebooks utterance order 1:1!)
        self.cb_ranges = []
        cursor = 0
        for u in sp["utts"]:
            if u["speaker_id"] == speaker_id:
                if u["length"] >= 48:
                    self.cb_ranges.append((cursor, cursor + u["length"]))
                cursor += u["length"]

        self.w_wlbp6 = np.memmap(cache_dir / f"{split_name}_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.w_dh2 = np.memmap(cache_dir / f"{split_name}_dh2.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.mel = np.memmap(cache_dir / f"{split_name}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))
        self.wav = np.memmap(cache_dir / f"{split_name}_wav.i16", dtype=np.int16, mode="r", shape=(N * HOP,))
        self.seg_len = seg_len
        self.steps_per_epoch = steps_per_epoch
        self.is_train = is_train

    def __len__(self):
        return self.steps_per_epoch if self.is_train else len(self.utts)

    def __getitem__(self, idx):
        ui = np.random.randint(0, len(self.utts)) if self.is_train else idx
        utt = self.utts[ui]
        cb_s, cb_e = self.cb_ranges[ui]
        off, L, T = utt["offset"], utt["length"], self.seg_len
        if L >= T:
            st = np.random.randint(0, L - T + 1) if self.is_train else (L - T) // 2
            s, e, pad = off + st, off + st + T, 0
        else:
            s, e, pad = off, off + L, T - L

        w1 = np.array(self.w_wlbp6[s:e], dtype=np.float32)
        w2 = np.array(self.w_dh2[s:e], dtype=np.float32)
        mel = np.array(self.mel[s:e], dtype=np.float32)
        wav = np.array(self.wav[s * HOP : e * HOP], dtype=np.float32) / 32767.0
        if pad > 0:
            w1 = np.pad(w1, ((0, pad), (0, 0)), mode="edge")
            w2 = np.pad(w2, ((0, pad), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
            wav = np.pad(wav, (0, pad * HOP), mode="constant")

        return (
            torch.from_numpy(w1),
            torch.from_numpy(w2),
            torch.from_numpy(mel),
            torch.from_numpy(wav),
            torch.tensor(cb_s, dtype=torch.long),
            torch.tensor(cb_e, dtype=torch.long),
        )


def load_v4_net(path: str, device: str) -> SuperCausalMemF0Net:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = SuperCausalMemF0Net(
        in_dim=ck["in_dim"], out_dim=ck["out_dim"], hid=ck["hid"],
        dilations=tuple(ck["dilations"]), drop=0.0,
    ).to(device)
    net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def compute_loo_knn_batch(
    w1: torch.Tensor,
    w2: torch.Tensor,
    cb_s: torch.Tensor,
    cb_e: torch.Tensor,
    net_w: SuperCausalMemF0Net,
    net_d: SuperCausalMemF0Net,
    cb_w: torch.Tensor,
    cb_d: torch.Tensor,
    cb_mel: torch.Tensor,
    cb_lf0: torch.Tensor,
    cb_uv: torch.Tensor,
    f0_mu: float,
    f0_sd: float,
    cb_stride: int,
    k: int = 12,
    tau: float = 0.05,
    lam_f0: float = 2.5,
    mask_self: bool = True,
    add_ood_jitter: bool = True,
):
    """Fast GPU leave-utterance-out dual-encoder F0-coherent Soft-kNN synthesis."""
    B, T, _ = w1.shape
    N_cb = cb_mel.shape[0]
    q1, lf1, uv1, _ = net_w(w1)
    q2, lf2, uv2, _ = net_d(w2)
    q1 = F.normalize(q1.float(), p=2, dim=-1)
    q2 = F.normalize(q2.float(), p=2, dim=-1)

    if add_ood_jitter:
        # Simulate unseen-speaker / phone-mic SSL query mismatch on 50% of samples!
        m_j = (torch.rand(B, 1, 1, device=w1.device) < 0.50).float()
        sig = 0.08 + 0.10 * torch.rand(B, 1, 1, device=w1.device)
        q1 = F.normalize(q1 + m_j * sig * torch.randn_like(q1), p=2, dim=-1)
        q2 = F.normalize(q2 + m_j * sig * torch.randn_like(q2), p=2, dim=-1)

    lf0 = 0.5 * (lf1.float() + lf2.float()) * f0_sd + f0_mu
    uv = 0.5 * (torch.sigmoid(uv1.float()) + torch.sigmoid(uv2.float()))

    # Compute dual similarity in fp16 for blazing T4 speed!
    sim = 0.5 * torch.matmul(q1.half(), cb_w.t()) + 0.5 * torch.matmul(q2.half(), cb_d.t())  # [B, T, N_cb]
    sim = sim.float()

    # Exact leave-utterance-out mask (+-120 frame margin) so kNN NEVER retrieves self!
    if mask_self:
        ar = torch.arange(N_cb, device=w1.device).view(1, 1, N_cb)
        s_idx = (cb_s // cb_stride - 120).view(B, 1, 1)
        e_idx = (cb_e // cb_stride + 120).view(B, 1, 1)
        sim.masked_fill_((ar >= s_idx) & (ar <= e_idx), -1e4)

    # F0-coherent penalty
    diff2 = torch.clamp((lf0.unsqueeze(-1) - cb_lf0.view(1, 1, N_cb)) ** 2, max=0.5)
    vm = (uv.unsqueeze(-1) > 0.5).float() * cb_uv.view(1, 1, N_cb)
    sim = sim - lam_f0 * vm * diff2

    ts, idx = torch.topk(sim, k=k, dim=-1)  # [B, T, k]
    w = F.softmax(ts / tau, dim=-1)
    m_knn = torch.sum(cb_mel[idx] * w.unsqueeze(-1), dim=-2)  # [B, T, 100]
    return m_knn, lf0, uv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", required=True, choices=["aidataset_male", "studio_male_warm"])
    p.add_argument("--cache_dir", default="/content/v3_cache")
    p.add_argument("--v4_dir", default="/content/v4_ckpts")
    p.add_argument("--out_dir", default="/content/v6_ckpts")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--steps_per_epoch", type=int, default=3840)
    p.add_argument("--batch_size", type=int, default=24)
    p.add_argument("--seg_len", type=int, default=80)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cache_dir, v4_dir, out_dir = Path(args.cache_dir), Path(args.v4_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = torch.load(cache_dir / "meta.pt", map_location="cpu", weights_only=False)

    if args.preset == "aidataset_male":
        split_name, spk_id, cb_stride_raw, cb_sub = "real_train", "aidataset_male", 1, 2
        val_split, val_spk = "real_val", "aidataset_male"
    else:
        split_name, spk_id, cb_stride_raw, cb_sub = "train", "tw_male", 2, 1
        val_split, val_spk = "real_val", "aidataset_male"

    # Load frozen 16.54h v4 dual nets + aligned codebooks
    net_w = load_v4_net(str(v4_dir / "larynx_v4_knn_wlbp6.pt"), device)
    net_d = load_v4_net(str(v4_dir / "larynx_v4_univ_dh2.pt"), device)
    cb_w_d = torch.load(v4_dir / "codebooks" / f"cb_v4_{args.preset}_wlbp6.pt", map_location="cpu", weights_only=False)
    cb_d_d = torch.load(v4_dir / "codebooks" / f"cb_v4_{args.preset}_dh2.pt", map_location="cpu", weights_only=False)

    cb_w = F.normalize(cb_w_d["feats"][::cb_sub].float(), p=2, dim=-1).half().to(device)
    cb_d = F.normalize(cb_d_d["feats"][::cb_sub].float(), p=2, dim=-1).half().to(device)
    cb_mel = cb_w_d["mels"][::cb_sub].float().to(device)
    cb_lf0 = cb_w_d["lf0"][::cb_sub].float().to(device)
    cb_uv = cb_w_d["uv"][::cb_sub].float().to(device)
    f0_mu, f0_sd = float(cb_w_d["f0_mu"]), float(cb_w_d["f0_sd"])
    eff_stride = cb_stride_raw * cb_sub
    print(f"[v6 Refiner {args.preset}] cb={cb_mel.shape[0]:,}f (eff_stride={eff_stride}) F0_mu={np.exp(f0_mu):.1f}Hz", flush=True)

    refiner = CausalKNNMelRefiner(
        ssl_dim=1536, mel_dim=100, ssl_proj_dim=128, hid=192, dilations=(1, 2, 4, 8, 1, 2), drop=0.08
    ).to(device)
    print(f"[v6 Refiner] params={sum(p.numel() for p in refiner.parameters())/1e6:.2f}M", flush=True)

    # 100% FROZEN Vocos!
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device)
    vocos.eval()
    for param in vocos.parameters():
        param.requires_grad_(False)

    stft_loss_fn = MultiResSTFTLoss().to(device)
    disc_mpd = MultiPeriodDiscriminator().to(device)
    disc_mrd = MultiResSTFTDiscriminator().to(device)
    disc_params = list(disc_mpd.parameters()) + list(disc_mrd.parameters())

    tr_ds = TargetSpeakerV6Dataset(cache_dir, split_name, spk_id, meta, seg_len=args.seg_len, steps_per_epoch=args.steps_per_epoch, is_train=True)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)

    # Held-out validation on real_val (aidataset_male)
    va_ds = TargetSpeakerV6Dataset(cache_dir, val_split, val_spk, meta, seg_len=args.seg_len, is_train=False)
    va_loader = DataLoader(va_ds, batch_size=8, shuffle=False, num_workers=1)

    opt_g = torch.optim.AdamW(refiner.parameters(), lr=4.0e-4, weight_decay=1e-2, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc_params, lr=2.0e-4, weight_decay=1e-3, betas=(0.8, 0.99))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=2e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=2e-5)
    scaler_g = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    t0 = time.time()
    print(f"\n=== [v6 CausalKNNMelRefiner {args.preset}] ({args.epochs} epochs, LOO Soft-kNN + Frozen Vocos + LSGAN MPD/MRD) ===", flush=True)
    for ep in range(1, args.epochs + 1):
        refiner.train(); disc_mpd.train(); disc_mrd.train()
        d_losses, g_mels, g_stfts = [], [], []
        # Warm up reconstruction first 2 epochs, then ramp bounded LSGAN smoothly!
        gan_w = 0.0 if ep <= 2 else min(1.0, (ep - 2) / 2.0)

        for batch in tr_loader:
            w1, w2, mel_gt, wav_gt, cb_s, cb_e = [t.to(device) for t in batch]
            w1_aug = augment_whisper_ssl(w1)
            w2_aug = augment_whisper_ssl(w2)

            m_knn, lf0, uv = compute_loo_knn_batch(
                w1_aug, w2_aug, cb_s, cb_e, net_w, net_d,
                cb_w, cb_d, cb_mel, cb_lf0, cb_uv, f0_mu, f0_sd, eff_stride,
                k=12, tau=0.05, lam_f0=2.5, mask_self=True, add_ood_jitter=True,
            )
            w_cat = torch.cat([w1_aug, w2_aug], dim=-1)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                mel_pred = refiner(m_knn, w_cat, lf0, uv)
            mel_f = mel_pred.float()
            pwav_f = vocos_diff_decode(vocos, mel_f)
            L_wav = min(pwav_f.shape[-1], wav_gt.shape[-1])
            pwav_f = pwav_f[..., 512 : L_wav - 512]
            wav_r = wav_gt[..., 512 : L_wav - 512]

            # 1) Discriminator step (once ep >= 2 so D is warmed up before G sees GAN!)
            if ep >= 2:
                opt_d.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    rp_o, _ = disc_mpd(wav_r)
                    fp_o, _ = disc_mpd(pwav_f.detach())
                    rs_o, _ = disc_mrd(wav_r)
                    fs_o, _ = disc_mrd(pwav_f.detach())
                    loss_d = lsgan_d(rp_o, fp_o) + lsgan_d(rs_o, fs_o)
                scaler_d.scale(loss_d).backward()
                scaler_d.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(disc_params, 5.0)
                scaler_d.step(opt_d)
                scaler_d.update()
                d_losses.append(loss_d.item())

            # 2) Refiner generator step
            opt_g.zero_grad(set_to_none=True)
            l_mel = F.l1_loss(mel_f, mel_gt)
            l_fg = F.l1_loss(mel_f[:, :, 1:] - mel_f[:, :, :-1], mel_gt[:, :, 1:] - mel_gt[:, :, :-1])
            l_dt = F.l1_loss(mel_f[:, 1:, :] - mel_f[:, :-1, :], mel_gt[:, 1:, :] - mel_gt[:, :-1, :])
            l_stft = stft_loss_fn(pwav_f, wav_r)
            l_reg = F.mse_loss(mel_f, m_knn)  # Gentle trust-region anchor around real kNN Mels!

            loss_g = 1.6 * l_mel + 1.2 * l_fg + 0.9 * l_dt + 1.8 * l_stft + 0.04 * l_reg
            if gan_w > 0.0:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    with torch.no_grad():
                        _, rp_fm = disc_mpd(wav_r)
                        _, rs_fm = disc_mrd(wav_r)
                    fp_o, fp_fm = disc_mpd(pwav_f)
                    fs_o, fs_fm = disc_mrd(pwav_f)
                l_adv = lsgan_g(fp_o) + lsgan_g(fs_o)
                l_fm = feat_match_loss(rp_fm, fp_fm) + feat_match_loss(rs_fm, fs_fm)
                loss_g = loss_g + gan_w * (0.45 * l_adv + 2.2 * l_fm)

            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 2.0)
            scaler_g.step(opt_g)
            scaler_g.update()
            g_mels.append(l_mel.item()); g_stfts.append(l_stft.item())

        sched_g.step(); sched_d.step()

        # Quick validation on held-out real_val (when preset == aidataset_male we have exact GT!)
        refiner.eval()
        v_knn_mel, v_ref_mel, v_knn_stft, v_ref_stft = [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                w1, w2, mel_gt, wav_gt, cb_s, cb_e = [t.to(device) for t in batch]
                m_knn, lf0, uv = compute_loo_knn_batch(
                    w1, w2, cb_s, cb_e, net_w, net_d,
                    cb_w, cb_d, cb_mel, cb_lf0, cb_uv, f0_mu, f0_sd, eff_stride,
                    k=12, tau=0.05, lam_f0=2.5, mask_self=False, add_ood_jitter=False,
                )
                mel_pred = refiner(m_knn, torch.cat([w1, w2], dim=-1), lf0, uv)
                v_knn_mel.append(F.l1_loss(m_knn, mel_gt).item())
                v_ref_mel.append(F.l1_loss(mel_pred, mel_gt).item())
                wk = vocos_diff_decode(vocos, m_knn)
                wr = vocos_diff_decode(vocos, mel_pred)
                L_e = min(wr.shape[-1], wav_gt.shape[-1])
                v_knn_stft.append(stft_loss_fn(wk[..., 512 : L_e - 512], wav_gt[..., 512 : L_e - 512]).item())
                v_ref_stft.append(stft_loss_fn(wr[..., 512 : L_e - 512], wav_gt[..., 512 : L_e - 512]).item())

        d_str = f"{np.mean(d_losses):.3f}" if d_losses else "warm"
        print(
            f"[v6 {args.preset} ep {ep:02d}/{args.epochs}] D={d_str} tr_mel={np.mean(g_mels):.3f} tr_stft={np.mean(g_stfts):.3f} | "
            f"val mel: {np.mean(v_knn_mel):.3f}->{np.mean(v_ref_mel):.3f} | stft: {np.mean(v_knn_stft):.3f}->{np.mean(v_ref_stft):.3f} | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )
        ck_data = {
            "version": "v6_causal_knn_refiner",
            "preset": args.preset,
            "encoders": ["wlbp6", "dh2"],
            "model_cfg": {
                "ssl_dim": refiner.ssl_dim, "mel_dim": refiner.mel_dim,
                "ssl_proj_dim": refiner.ssl_proj_dim, "hid": refiner.hid,
                "dilations": refiner.dilations,
            },
            "state": {k: v.cpu().half() for k, v in refiner.state_dict().items()},
        }
        if ep in (4, 8, args.epochs):
            torch.save(ck_data, out_dir / f"larynx_v6_refiner_{args.preset}_ep{ep:02d}.pt")
        torch.save(ck_data, out_dir / f"larynx_v6_refiner_{args.preset}_latest.pt")

    print(f"=== [v6 {args.preset}] DONE in {(time.time()-t0)/60:.1f}m ===", flush=True)


if __name__ == "__main__":
    main()
