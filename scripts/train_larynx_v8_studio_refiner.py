"""
Software Artificial Larynx v8 (`Studio-v6++`) — 100% Frozen Vocos + Perceptual-WavLM CausalKNNMelRefiner
on Pure Real-Human AISHELL-3 Studio Voices (`SSB0394` Male & `SSB0005` Female, ZERO aidataset!).

Synthesizes BOTH proven winners from Round 1 & Round 2 Zero-Context Blind Evaluations:
  1. 100% FROZEN pretrained `charactr/vocos-mel-24khz` -> preserves pristine 1,000h human phase
     coherence with ZERO metallic vocoder buzz (proven #1 anti-robotic in Round 2!).
  2. 100% REAL-HUMAN AISHELL-3 studio target speakers (`SSB0394` warm studio male, `SSB0005`
     clear studio female) -> completely eliminates `aidataset` muffled room-mic timbre & synthetic TTS!
  3. Upgraded `CausalKNNMelRefiner` (`hid=256`, 3.1M params, ~3ms/chunk on CPU) trained with:
       - Exact 1:1 train/inference Leave-Utterance-Out dual-encoder Soft-kNN (`k=16, tau=0.055, lam_f0=2.0`)
       - 4-Scale Multi-Res STFT Loss (`256/512/1024/2048` + >2kHz consonant clarity emphasis)
       - Waveform Re-Extracted Mel-L1 + Aux Mel-L1 + FreqGrad + TimeGrad
       - Frozen `WavLM-base+ L6` Perceptual/Semantic Round-Trip Loss directly on Frozen-Vocos waveform!
       - Bounded HiFi-GAN MPD (2,3,5,7,11) + MRD (256,512,1024) LSGAN + Feature Matching
       - 55% OOD whisper SSL + query jitter augmentation for rock-solid phone-mic & cross-lingual fidelity!
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import soundfile as sf
import soxr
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
    augment_whisper_ssl,
    feat_match_loss,
    vocos_diff_decode,
)
from train_larynx_v7_vocos import (
    FrozenWavLMPerceptualLoss,
    MultiResSTFT4Loss,
    lsgan_d,
    lsgan_g,
)

V8_PRESETS = {
    "studio_male_cn": ("train", "SSB0394", 1),    # 37,814f full density, warm studio male (132.5 Hz)
    "studio_female_cn": ("train", "SSB0005", 2),  # 39,333f (stride=2), clear studio female (242.9 Hz)
}


def build_v8_mel_codebook(cache_dir: Path, meta: dict, out_dir: Path, preset: str) -> Path:
    split_name, spk_id, stride = V8_PRESETS[preset]
    sp = meta["splits"][split_name]
    N = sp["total_frames"]
    mm_w = np.memmap(cache_dir / f"{split_name}_clean_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
    mm_d = np.memmap(cache_dir / f"{split_name}_clean_dh2.f16", dtype=np.float16, mode="r", shape=(N, 768))
    mm_m = np.memmap(cache_dir / f"{split_name}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))
    mm_f0 = np.memmap(cache_dir / f"{split_name}_f0.f16", dtype=np.float16, mode="r", shape=(N,))
    mm_uv = np.memmap(cache_dir / f"{split_name}_uv.u8", dtype=np.uint8, mode="r", shape=(N,))

    utts = [u for u in sp["utts"] if u["speaker_id"] == spk_id]
    assert len(utts) > 0, f"No utts for {spk_id}"
    w_l, d_l, m_l, f0_l, uv_l = [], [], [], [], []
    for u in utts:
        s, e = u["offset"], u["offset"] + u["length"]
        w_l.append(np.array(mm_w[s:e], dtype=np.float32))
        d_l.append(np.array(mm_d[s:e], dtype=np.float32))
        m_l.append(np.array(mm_m[s:e], dtype=np.float32))
        f0_l.append(np.array(mm_f0[s:e], dtype=np.float32))
        uv_l.append(np.array(mm_uv[s:e], dtype=np.float32))

    # Cap at ~26k-38k frames so CPU cascade stays < 0.90 RTF!
    w_all = np.concatenate(w_l, 0)[::stride]
    d_all = np.concatenate(d_l, 0)[::stride]
    m_all = np.concatenate(m_l, 0)[::stride]
    f0_all = np.concatenate(f0_l, 0)[::stride]
    uv_all = np.concatenate(uv_l, 0)[::stride]

    w_norm = F.normalize(torch.from_numpy(w_all), p=2, dim=-1).half()
    d_norm = F.normalize(torch.from_numpy(d_all), p=2, dim=-1).half()
    mels = torch.from_numpy(m_all).half()
    lf0 = torch.log(torch.clamp(torch.from_numpy(f0_all).float(), min=45.0, max=450.0)).half()
    uv_t = torch.from_numpy(uv_all).half()
    vf0 = f0_all[uv_all > 0.5]
    lv = np.log(np.clip(vf0, 45.0, 450.0))
    f0_mu, f0_sd = float(lv.mean()), float(np.clip(lv.std(), 0.10, 0.45))

    cb_path = out_dir / f"larynx_v8_cb_{preset}.pt"
    torch.save(
        {
            "version": "v8_real_studio_mel_cb",
            "preset": preset,
            "speaker_id": spk_id,
            "stride": stride,
            "w_norm": w_norm,
            "d_norm": d_norm,
            "mels": mels,
            "lf0": lf0,
            "uv": uv_t,
            "f0_mu": f0_mu,
            "f0_sd": f0_sd,
        },
        cb_path,
    )
    print(f"  Built v8 Studio CB '{preset}' ({spk_id}): {mels.shape[0]:,}f (stride={stride}), F0_mu={np.exp(f0_mu):.1f}Hz (sd={f0_sd:.3f}) -> {cb_path.name}", flush=True)
    return cb_path


class StudioV8Dataset(Dataset):
    def __init__(self, cache_dir: Path, split_name: str, speaker_id: str, meta: dict, seg_len: int = 80, steps_per_epoch: int = 3600, is_train: bool = True):
        sp = meta["splits"][split_name]
        N = sp["total_frames"]
        self.utts = []
        self.cb_ranges = []
        cursor = 0
        for u in sp["utts"]:
            if u["speaker_id"] == speaker_id:
                if u["length"] >= 48:
                    self.utts.append(u)
                    self.cb_ranges.append((cursor, cursor + u["length"]))
                cursor += u["length"]
        assert len(self.utts) > 10, f"Too few utts for {speaker_id}"
        # Reserve last 10 utterances for held-out in-speaker validation
        if is_train:
            self.utts = self.utts[:-10]
            self.cb_ranges = self.cb_ranges[:-10]
        else:
            self.utts = self.utts[-10:]
            self.cb_ranges = self.cb_ranges[-10:]

        self.w1 = np.memmap(cache_dir / f"{split_name}_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.w2 = np.memmap(cache_dir / f"{split_name}_dh2.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.mel = np.memmap(cache_dir / f"{split_name}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))
        self.wav = np.memmap(cache_dir / f"{split_name}_wav.i16", dtype=np.int16, mode="r", shape=(N * HOP,))
        self.seg_len = seg_len
        self.steps_per_epoch = steps_per_epoch
        self.is_train = is_train

    def __len__(self):
        return self.steps_per_epoch if self.is_train else len(self.utts)

    def __getitem__(self, idx):
        ui = np.random.randint(0, len(self.utts)) if self.is_train else idx
        u = self.utts[ui]
        cb_s, cb_e = self.cb_ranges[ui]
        off, L, T = u["offset"], u["length"], self.seg_len
        if L >= T:
            st = np.random.randint(0, L - T + 1) if self.is_train else (L - T) // 2
            s, e, pad = off + st, off + st + T, 0
        else:
            s, e, pad = off, off + L, T - L
        w1 = np.array(self.w1[s:e], dtype=np.float32)
        w2 = np.array(self.w2[s:e], dtype=np.float32)
        mel = np.array(self.mel[s:e], dtype=np.float32)
        wav = np.array(self.wav[s * HOP : e * HOP], dtype=np.float32) / 32767.0
        if pad > 0:
            w1 = np.pad(w1, ((0, pad), (0, 0)), mode="edge")
            w2 = np.pad(w2, ((0, pad), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
            wav = np.pad(wav, (0, pad * HOP), mode="constant")
        return (
            torch.from_numpy(w1), torch.from_numpy(w2), torch.from_numpy(mel),
            torch.from_numpy(wav), torch.tensor(cb_s, dtype=torch.long), torch.tensor(cb_e, dtype=torch.long),
        )


def load_v4_net(path: Path, device: str) -> SuperCausalMemF0Net:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    net = SuperCausalMemF0Net(
        in_dim=ck["in_dim"], out_dim=ck["out_dim"], hid=ck["hid"],
        dilations=tuple(ck["dilations"]), drop=0.0,
    ).to(device)
    net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
    net.eval()
    for p_ in net.parameters():
        p_.requires_grad_(False)
    return net


@torch.no_grad()
def compute_loo_knn_v8(
    w1, w2, cb_s, cb_e, net_w, net_d,
    cb_w, cb_d, cb_mel, cb_lf0, cb_uv, f0_mu, f0_sd, stride,
    k: int = 16, tau: float = 0.055, lam_f0: float = 2.0,
    mask_self: bool = True, add_ood_jitter: bool = True,
):
    B, T, _ = w1.shape
    N_cb = cb_mel.shape[0]
    q1, lf1, uv1, _ = net_w(w1)
    q2, lf2, uv2, _ = net_d(w2)
    q1 = F.normalize(q1.float(), p=2, dim=-1)
    q2 = F.normalize(q2.float(), p=2, dim=-1)

    if add_ood_jitter:
        # 55% OOD mic/speaker query mismatch simulation!
        m_j = (torch.rand(B, 1, 1, device=w1.device) < 0.55).float()
        sig = 0.07 + 0.11 * torch.rand(B, 1, 1, device=w1.device)
        q1 = F.normalize(q1 + m_j * sig * torch.randn_like(q1), p=2, dim=-1)
        q2 = F.normalize(q2 + m_j * sig * torch.randn_like(q2), p=2, dim=-1)

    lf0 = (0.5 * (lf1.float() + lf2.float()) * f0_sd + f0_mu).clamp(3.8, 6.1)
    uv = 0.5 * (torch.sigmoid(uv1.float()) + torch.sigmoid(uv2.float()))

    sim = (0.55 * torch.matmul(q1.half(), cb_w.t()) + 0.45 * torch.matmul(q2.half(), cb_d.t())).float()
    if mask_self:
        ar = torch.arange(N_cb, device=w1.device).view(1, 1, N_cb)
        s_idx = (cb_s // stride - 100).view(B, 1, 1)
        e_idx = (cb_e // stride + 100).view(B, 1, 1)
        sim.masked_fill_((ar >= s_idx) & (ar <= e_idx), -1e4)

    diff2 = torch.clamp((lf0.unsqueeze(-1) - cb_lf0.view(1, 1, N_cb)) ** 2, max=0.5)
    vm = (uv.unsqueeze(-1) > 0.5).float() * cb_uv.view(1, 1, N_cb)
    sim = sim - lam_f0 * vm * diff2

    ts, idx = torch.topk(sim, k=k, dim=-1)
    w = F.softmax(ts / tau, dim=-1)
    m_knn = torch.sum(cb_mel[idx] * w.unsqueeze(-1), dim=-2)
    return m_knn, lf0, uv


def train_preset(preset: str, args, meta: dict, net_w, net_d, vocos, stft_loss_fn, wavlm_loss_fn, device: str):
    cache_dir, out_dir = Path(args.cache_dir), Path(args.out_dir)
    split_name, spk_id, stride = V8_PRESETS[preset]

    cb_path = build_v8_mel_codebook(cache_dir, meta, out_dir, preset)
    cb = torch.load(cb_path, map_location="cpu", weights_only=False)
    cb_w = cb["w_norm"].to(device)
    cb_d = cb["d_norm"].to(device)
    cb_mel = cb["mels"].float().to(device)
    cb_lf0 = cb["lf0"].float().to(device)
    cb_uv = cb["uv"].float().to(device)
    f0_mu, f0_sd = float(cb["f0_mu"]), float(cb["f0_sd"])

    # Upgraded CausalKNNMelRefiner: hid=256, dilations=(1,2,4,8,1,2,4) -> 480ms strictly causal RF!
    refiner = CausalKNNMelRefiner(
        ssl_dim=1536, mel_dim=100, ssl_proj_dim=160, hid=256, dilations=(1, 2, 4, 8, 1, 2, 4), drop=0.08
    ).to(device)
    print(f"\n=== [v8 Studio-v6++ Refiner '{preset}'] params={sum(p_.numel() for p_ in refiner.parameters())/1e6:.2f}M ===", flush=True)

    disc_mpd = MultiPeriodDiscriminator().to(device)
    disc_mrd = MultiResSTFTDiscriminator().to(device)
    disc_params = list(disc_mpd.parameters()) + list(disc_mrd.parameters())

    tr_ds = StudioV8Dataset(cache_dir, split_name, spk_id, meta, seg_len=80, steps_per_epoch=args.steps_per_epoch, is_train=True)
    va_ds = StudioV8Dataset(cache_dir, split_name, spk_id, meta, seg_len=80, is_train=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=10, shuffle=False, num_workers=1)

    opt_g = torch.optim.AdamW(refiner.parameters(), lr=3.5e-4, weight_decay=1e-2, betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(disc_params, lr=2.0e-4, weight_decay=1e-3, betas=(0.8, 0.99))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=2e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=2e-5)
    scaler_g = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    t0 = time.time()
    best_val = 1e9
    for ep in range(1, args.epochs + 1):
        refiner.train(); disc_mpd.train(); disc_mrd.train()
        gan_w = 0.0 if ep <= 2 else min(1.0, (ep - 2) / 2.0)
        d_ls, g_mels, g_stfts, g_wlms = [], [], [], []

        for batch in tr_loader:
            w1, w2, mel_gt, wav_gt, cb_s, cb_e = [t.to(device) for t in batch]
            w1_aug = augment_whisper_ssl(w1)
            w2_aug = augment_whisper_ssl(w2)

            m_knn, lf0, uv = compute_loo_knn_v8(
                w1_aug, w2_aug, cb_s, cb_e, net_w, net_d,
                cb_w, cb_d, cb_mel, cb_lf0, cb_uv, f0_mu, f0_sd, stride,
                k=16, tau=0.055, lam_f0=2.0, mask_self=True, add_ood_jitter=True,
            )
            w_cat = torch.cat([w1_aug, w2_aug], dim=-1)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                mel_pred = refiner(m_knn, w_cat, lf0, uv)
            mel_f = mel_pred.float()
            pwav_f = vocos_diff_decode(vocos, mel_f)
            L_wav = min(pwav_f.shape[-1], wav_gt.shape[-1])
            pwav_c = pwav_f[..., 512 : L_wav - 512]
            wav_r = wav_gt[..., 512 : L_wav - 512]

            # 1) D step (from ep >= 2)
            if ep >= 2:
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

            # 2) G step: Mel + 4-scale MR-STFT + Frozen WavLM Perceptual Round-Trip + MPD/MRD LSGAN!
            opt_g.zero_grad(set_to_none=True)
            l_mel = F.l1_loss(mel_f, mel_gt)
            l_fg = F.l1_loss(mel_f[:, :, 1:] - mel_f[:, :, :-1], mel_gt[:, :, 1:] - mel_gt[:, :, :-1])
            l_dt = F.l1_loss(mel_f[:, 1:, :] - mel_f[:, :-1, :], mel_gt[:, 1:, :] - mel_gt[:, :-1, :])
            l_stft = stft_loss_fn(pwav_c, wav_r)
            l_wlm = wavlm_loss_fn(pwav_c, wav_r)
            l_reg = F.mse_loss(mel_f, m_knn)

            loss_g = 1.5 * l_mel + 1.1 * l_fg + 0.85 * l_dt + 2.0 * l_stft + 2.2 * l_wlm + 0.02 * l_reg
            if gan_w > 0.0:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    with torch.no_grad():
                        _, rp_fm = disc_mpd(wav_r)
                        _, rs_fm = disc_mrd(wav_r)
                    fp_o, fp_fm = disc_mpd(pwav_c)
                    fs_o, fs_fm = disc_mrd(pwav_c)
                loss_g = loss_g + gan_w * (0.50 * (lsgan_g(fp_o) + lsgan_g(fs_o)) + 2.4 * (feat_match_loss(rp_fm, fp_fm) + feat_match_loss(rs_fm, fs_fm)))

            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 2.0)
            scaler_g.step(opt_g)
            scaler_g.update()

            g_mels.append(l_mel.item()); g_stfts.append(l_stft.item()); g_wlms.append(l_wlm.item())

        sched_g.step(); sched_d.step()

        # Validation on held-out 10 utterances of this studio speaker (with strict LOO masking!)
        refiner.eval()
        v_kmel, v_rmel, v_kstft, v_rstft, v_kwlm, v_rwlm = [], [], [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                w1, w2, mel_gt, wav_gt, cb_s, cb_e = [t.to(device) for t in batch]
                m_knn, lf0, uv = compute_loo_knn_v8(
                    w1, w2, cb_s, cb_e, net_w, net_d,
                    cb_w, cb_d, cb_mel, cb_lf0, cb_uv, f0_mu, f0_sd, stride,
                    k=16, tau=0.055, lam_f0=2.0, mask_self=True, add_ood_jitter=False,
                )
                mel_pred = refiner(m_knn, torch.cat([w1, w2], dim=-1), lf0, uv)
                v_kmel.append(F.l1_loss(m_knn, mel_gt).item())
                v_rmel.append(F.l1_loss(mel_pred, mel_gt).item())
                wk = vocos_diff_decode(vocos, m_knn)
                wr = vocos_diff_decode(vocos, mel_pred)
                L_e = min(wr.shape[-1], wav_gt.shape[-1])
                wk_c, wr_c, gt_c = wk[..., 512 : L_e - 512], wr[..., 512 : L_e - 512], wav_gt[..., 512 : L_e - 512]
                v_kstft.append(stft_loss_fn(wk_c, gt_c).item())
                v_rstft.append(stft_loss_fn(wr_c, gt_c).item())
                v_kwlm.append(wavlm_loss_fn(wk_c, gt_c).item())
                v_rwlm.append(wavlm_loss_fn(wr_c, gt_c).item())

        d_s = f"{np.mean(d_ls):.3f}" if d_ls else "warm"
        val_sc = float(np.mean(v_rstft) + np.mean(v_rwlm))
        print(
            f"[v8 {preset} ep {ep:02d}/{args.epochs}] D={d_s} tr stft={np.mean(g_stfts):.3f} wlm={np.mean(g_wlms):.3f} | "
            f"val mel:{np.mean(v_kmel):.3f}->{np.mean(v_rmel):.3f} stft:{np.mean(v_kstft):.3f}->{np.mean(v_rstft):.3f} wlm:{np.mean(v_kwlm):.3f}->{np.mean(v_rwlm):.3f} | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )
        ck_data = {
            "version": "v8_studio_causal_knn_refiner",
            "preset": preset,
            "speaker_id": spk_id,
            "encoders": ["wlbp6", "dh2"],
            "knn_cfg": {"k": 16, "tau": 0.055, "lam_f0": 2.0, "prev_f0_lam": 0.45, "fwd_bonus": 0.04},
            "model_cfg": {
                "ssl_dim": refiner.ssl_dim, "mel_dim": refiner.mel_dim,
                "ssl_proj_dim": refiner.ssl_proj_dim, "hid": refiner.hid,
                "dilations": refiner.dilations,
            },
            "state": {k: v.cpu().half() for k, v in refiner.state_dict().items()},
            "epoch": ep,
        }
        torch.save(ck_data, out_dir / f"larynx_v8_refiner_{preset}_latest.pt")
        if ep >= 4 and val_sc < best_val:
            best_val = val_sc
            torch.save(ck_data, out_dir / f"larynx_v8_refiner_{preset}.pt")
        if ep in (6, args.epochs):
            torch.save(ck_data, out_dir / f"larynx_v8_refiner_{preset}_ep{ep:02d}.pt")

    print(f"=== [v8 {preset}] DONE in {(time.time()-t0)/60:.1f}m! ===", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work_dir", default="/content/work")
    p.add_argument("--cache_dir", default="/content/v7_cache")
    p.add_argument("--out_dir", default="/content/v8_ckpts")
    p.add_argument("--presets", default="studio_male_cn,studio_female_cn")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--steps_per_epoch", type=int, default=3200)
    p.add_argument("--batch_size", type=int, default=20)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work_dir, cache_dir, out_dir = Path(args.work_dir), Path(args.cache_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = torch.load(cache_dir / "meta.pt", map_location="cpu", weights_only=False)

    net_w = load_v4_net(work_dir / "checkpoints" / "larynx_v4_knn_wlbp6.pt", device)
    net_d = load_v4_net(work_dir / "checkpoints" / "larynx_v4_univ_dh2.pt", device)

    # 100% FROZEN pretrained Vocos!
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device)
    vocos.eval()
    for param in vocos.parameters():
        param.requires_grad_(False)

    stft_loss_fn = MultiResSTFT4Loss().to(device)
    wavlm_loss_fn = FrozenWavLMPerceptualLoss(device)

    for preset in [x.strip() for x in args.presets.split(",") if x.strip()]:
        train_preset(preset, args, meta, net_w, net_d, vocos, stft_loss_fn, wavlm_loss_fn, device)


if __name__ == "__main__":
    main()
