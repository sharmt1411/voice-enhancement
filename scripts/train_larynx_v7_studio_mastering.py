"""
Software Artificial Larynx v7.2 — Real-Human Studio Mastering for `WavLMVocosDecoder`
& Full-Density Real-Human Studio Codebooks (`SSB0394`, `SSB0139`, `SSB0005`, `expr_ex01`).

Driven directly by Round 1 Zero-Context Blind Evaluation findings:
  1. Drops synthetic TTS voices (`tw_male`, `tw_female`) AND `aidataset` completely from target
     timbre and vocoder mastering; trains 100% exclusively on REAL-HUMAN studio recordings
     (`mandarin_studio` AISHELL-3 + `english_studio` LibriTTS-R + `expressive_emotional` Expresso).
  2. Real-Query LOO k=4 Adaptation: on 65% of target studio utterances, runs the ACTUAL frozen
     dual-encoder streaming upstream (`larynx_v4_knn_wlbp6` + `larynx_v4_univ_dh2`) on sliding-window
     whisper SSL to perform exact Leave-Utterance-Out k=4 WavLM retrieval, training `WavLMVocosDecoder`
     to turn real streaming k=4 outputs into crisp, zero-buzz studio-grade 24kHz audio!
  3. Boosted Frozen-WavLM Perceptual Round-Trip Loss (3.2) + >2kHz consonant clarity + MPD/MRD LSGAN
     to maximize clarity on phone-mic whisper & fast Cantonese while eliminating robotic buzz.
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

from larynx_models import SuperCausalMemF0Net, WavLMVocosDecoder
from train_larynx_v5_gan import (
    HOP,
    SR,
    MultiPeriodDiscriminator,
    MultiResSTFTDiscriminator,
    feat_match_loss,
)
from train_larynx_v7_vocos import (
    FrozenWavLMPerceptualLoss,
    MultiResSTFT4Loss,
    lsgan_d,
    lsgan_g,
)

# 100% REAL-HUMAN STUDIO SPEAKERS (auditioned & verified by ear; ZERO TTS, ZERO aidataset!)
REAL_STUDIO_TARGETS = {
    "studio_male_cn": ("SSB0394", 1),      # 6.72m, 37,814f full density, warm natural Chinese studio male (132.5 Hz)
    "studio_male_bright": ("SSB0139", 1),  # 5.68m, 31,972f full density, bright clean Chinese studio male (136.4 Hz)
    "studio_female_cn": ("SSB0005", 2),    # 13.97m, 39,333f, Round 1 blind-eval champion 4.04-4.23! (242.9 Hz)
    "studio_male_en": ("expr_ex01", 3),    # 26.38m, 49,469f, Expresso Neumann studio male (165.6 Hz)
}

REAL_STUDIO_DOMAINS = {"mandarin_studio", "english_studio", "expressive_emotional"}


def build_real_studio_codebooks(cache_dir: Path, meta: dict, out_dir: Path) -> dict[str, Path]:
    cb_dir = out_dir / "real_studio_codebooks"
    cb_dir.mkdir(parents=True, exist_ok=True)
    sp = meta["splits"]["train"]
    N = sp["total_frames"]
    mm_w = np.memmap(cache_dir / "train_clean_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
    mm_d = np.memmap(cache_dir / "train_clean_dh2.f16", dtype=np.float16, mode="r", shape=(N, 768))
    mm_f0 = np.memmap(cache_dir / "train_f0.f16", dtype=np.float16, mode="r", shape=(N,))
    mm_uv = np.memmap(cache_dir / "train_uv.u8", dtype=np.uint8, mode="r", shape=(N,))

    built = {}
    for preset, (spk_id, stride) in REAL_STUDIO_TARGETS.items():
        utts = [u for u in sp["utts"] if u["speaker_id"] == spk_id]
        assert len(utts) > 0, f"Missing {spk_id}"
        w_l, d_l, f0_l, uv_l = [], [], [], []
        for u in utts:
            s, e = u["offset"], u["offset"] + u["length"]
            w_l.append(np.array(mm_w[s:e], dtype=np.float32))
            d_l.append(np.array(mm_d[s:e], dtype=np.float32))
            f0_l.append(np.array(mm_f0[s:e], dtype=np.float32))
            uv_l.append(np.array(mm_uv[s:e], dtype=np.float32))
        w_raw = torch.from_numpy(np.concatenate(w_l, 0)[::stride])
        d_raw = torch.from_numpy(np.concatenate(d_l, 0)[::stride])
        w_norm = F.normalize(w_raw, p=2, dim=-1).half()
        d_norm = F.normalize(d_raw, p=2, dim=-1).half()
        f0_s = np.concatenate(f0_l, 0)[::stride]
        uv_s = np.concatenate(uv_l, 0)[::stride]
        lf0 = torch.log(torch.clamp(torch.from_numpy(f0_s).float(), min=45.0, max=450.0)).half()
        uv_t = torch.from_numpy(uv_s).half()
        vf0 = f0_s[uv_s > 0.5]
        lv = np.log(np.clip(vf0, 45.0, 450.0))
        f0_mu, f0_sd = float(lv.mean()), float(np.clip(lv.std(), 0.10, 0.45))

        cb_path = cb_dir / f"v7_cb_{preset}.pt"
        torch.save(
            {
                "version": "v72_real_studio_wavlm_cb",
                "preset": preset,
                "speaker_id": spk_id,
                "stride": stride,
                "w_raw": w_raw.half(),
                "w_norm": w_norm,
                "d_norm": d_norm,
                "lf0": lf0,
                "uv": uv_t,
                "f0_mu": f0_mu,
                "f0_sd": f0_sd,
            },
            cb_path,
        )
        built[preset] = cb_path
        print(
            f"  Real Studio CB '{preset}' ({spk_id}): {w_raw.shape[0]:,} frames (stride={stride}), "
            f"F0_mu={np.exp(f0_mu):.1f}Hz (sd={f0_sd:.3f}) -> {cb_path.name}",
            flush=True,
        )
    return built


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


class RealStudioMasteringDataset(Dataset):
    """Samples 100% REAL-HUMAN studio recordings (AISHELL-3 + LibriTTS-R + Expresso; ZERO TTS, ZERO aidataset!)."""

    def __init__(self, cache_dir: Path, split_name: str, meta: dict, seg_len: int = 80, steps_per_epoch: int = 4400, is_train: bool = True):
        sp = meta["splits"][split_name]
        N = sp["total_frames"]
        self.utts = [u for u in sp["utts"] if u["length"] >= 48 and u.get("domain", "") in REAL_STUDIO_DOMAINS]
        self.target_spks = [spk for spk, _ in REAL_STUDIO_TARGETS.values()]
        self.spk_to_idx = {spk: i for i, spk in enumerate(self.target_spks)}
        self.target_utts = [u for u in self.utts if u["speaker_id"] in self.spk_to_idx]
        self.utt_cb_range = {}
        for spk_id in self.target_spks:
            cur = 0
            for u in sp["utts"]:
                if u["speaker_id"] == spk_id:
                    self.utt_cb_range[u["offset"]] = (cur, cur + u["length"])
                    cur += u["length"]

        self.w_wlbp6 = np.memmap(cache_dir / f"{split_name}_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.w_dh2 = np.memmap(cache_dir / f"{split_name}_dh2.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.c_wlbp6 = np.memmap(cache_dir / f"{split_name}_clean_wlbp6.f16", dtype=np.float16, mode="r", shape=(N, 768))
        self.mel = np.memmap(cache_dir / f"{split_name}_mel.f16", dtype=np.float16, mode="r", shape=(N, 100))
        self.f0 = np.memmap(cache_dir / f"{split_name}_f0.f16", dtype=np.float16, mode="r", shape=(N,))
        self.uv = np.memmap(cache_dir / f"{split_name}_uv.u8", dtype=np.uint8, mode="r", shape=(N,))
        self.wav = np.memmap(cache_dir / f"{split_name}_wav.i16", dtype=np.int16, mode="r", shape=(N * HOP,))
        self.seg_len = seg_len
        self.steps_per_epoch = steps_per_epoch
        self.is_train = is_train

    def __len__(self):
        return self.steps_per_epoch if self.is_train else min(len(self.utts), 120)

    def __getitem__(self, idx):
        if self.is_train:
            if self.target_utts and np.random.rand() < 0.55:
                u = self.target_utts[np.random.randint(0, len(self.target_utts))]
            else:
                u = self.utts[np.random.randint(0, len(self.utts))]
        else:
            u = self.utts[idx * max(1, len(self.utts) // 120)]

        off, L, T = u["offset"], u["length"], self.seg_len
        if L >= T:
            st = np.random.randint(0, L - T + 1) if self.is_train else (L - T) // 2
            s, e, pad = off + st, off + st + T, 0
        else:
            s, e, pad = off, off + L, T - L

        ww = np.array(self.w_wlbp6[s:e], dtype=np.float32)
        wd = np.array(self.w_dh2[s:e], dtype=np.float32)
        cw = np.array(self.c_wlbp6[s:e], dtype=np.float32)
        mel = np.array(self.mel[s:e], dtype=np.float32)
        f0 = np.array(self.f0[s:e], dtype=np.float32)
        uv = np.array(self.uv[s:e], dtype=np.float32)
        wav = np.array(self.wav[s * HOP : e * HOP], dtype=np.float32) / 32767.0
        if pad > 0:
            ww = np.pad(ww, ((0, pad), (0, 0)), mode="edge")
            wd = np.pad(wd, ((0, pad), (0, 0)), mode="edge")
            cw = np.pad(cw, ((0, pad), (0, 0)), mode="edge")
            mel = np.pad(mel, ((0, pad), (0, 0)), mode="edge")
            f0 = np.pad(f0, (0, pad), mode="constant")
            uv = np.pad(uv, (0, pad), mode="constant")
            wav = np.pad(wav, (0, pad * HOP), mode="constant")

        lf0 = np.log(np.clip(f0, 45.0, 450.0)).astype(np.float32)
        spk_idx = self.spk_to_idx.get(u["speaker_id"], -1)
        cb_s, cb_e = self.utt_cb_range.get(off, (-1, -1))
        return (
            torch.from_numpy(ww), torch.from_numpy(wd), torch.from_numpy(cw),
            torch.from_numpy(mel), torch.from_numpy(lf0), torch.from_numpy(uv),
            torch.from_numpy(wav), torch.tensor(spk_idx, dtype=torch.long),
            torch.tensor(cb_s, dtype=torch.long), torch.tensor(cb_e, dtype=torch.long),
        )


@torch.no_grad()
def build_real_streaming_inputs(
    ww, wd, cw, lf0, uv, spk_idx, cb_s, cb_e,
    net_w, net_d, studio_cbs_gpu,
):
    """
    On 70% of target studio items, runs the ACTUAL upstream v4 dual-encoder on sliding-window
    whisper SSL to produce exact Leave-Utterance-Out k=4 retrieved WavLM + blended F0/UV!
    """
    B, T, _ = cw.shape
    cw_in = cw.clone()
    lf0_in = lf0.clone()
    uv_in = uv.clone()

    # Batch run frozen v4 upstream nets on whisper SSL
    qw_all, lw_all, uw_all, _ = net_w(ww)
    qd_all, ld_all, ud_all, _ = net_d(wd)
    qw_all = F.normalize(qw_all.float(), p=2, dim=-1)
    qd_all = F.normalize(qd_all.float(), p=2, dim=-1)

    for b in range(B):
        si = int(spk_idx[b].item())
        if si >= 0 and np.random.rand() < 0.72:
            cb = studio_cbs_gpu[si]
            # 60% real streaming upstream whisper query, 40% clean-jittered query
            if np.random.rand() < 0.65:
                qw = qw_all[b]
                qd = qd_all[b]
                # Optional OOD mic jitter
                if np.random.rand() < 0.40:
                    qw = F.normalize(qw + 0.06 * torch.randn_like(qw), p=2, dim=-1)
                    qd = F.normalize(qd + 0.06 * torch.randn_like(qd), p=2, dim=-1)
                sim = 0.55 * torch.matmul(qw.half(), cb["w_norm"].t()).float() + 0.45 * torch.matmul(qd.half(), cb["d_norm"].t()).float()
                p_lf0 = (0.5 * (lw_all[b] + ld_all[b]).float() * cb["f0_sd"] + cb["f0_mu"]).clamp(3.8, 6.1)
                p_uv = 0.5 * (torch.sigmoid(uw_all[b].float()) + torch.sigmoid(ud_all[b].float()))
            else:
                q = F.normalize(cw[b] + 0.05 * cw[b].std() * torch.randn_like(cw[b]), p=2, dim=-1).half()
                sim = torch.matmul(q, cb["w_norm"].t()).float()
                p_lf0 = torch.clamp(lf0[b] + 0.025 * torch.randn_like(lf0[b]), 3.8, 6.1)
                p_uv = uv[b]

            # Exact leave-utterance-out mask (+-80 frame margin)
            st_c = int(cb_s[b].item()) // cb["stride"] - 80
            en_c = int(cb_e[b].item()) // cb["stride"] + 80
            ar = torch.arange(cb["w_norm"].shape[0], device=cw.device)
            sim.masked_fill_((ar >= st_c) & (ar <= en_c), -1e4)

            # Mild F0-coherent penalty matching inference
            diff2 = torch.clamp((p_lf0.unsqueeze(-1) - cb["lf0"].unsqueeze(0)) ** 2, max=0.5)
            sim = sim - 1.2 * (p_uv.unsqueeze(-1) > 0.5).float() * cb["uv"].unsqueeze(0) * diff2

            k = int(np.random.choice([4, 6]))
            ts, idx = torch.topk(sim, k=k, dim=-1)
            w = F.softmax(ts / 0.045, dim=-1)
            cw_in[b] = torch.sum(cb["w_raw"][idx].float() * w.unsqueeze(-1), dim=-2)
            ret_lf0 = (cb["lf0"][idx] * w).sum(dim=-1)
            lf0_in[b] = 0.65 * p_lf0 + 0.35 * ret_lf0
            uv_in[b] = p_uv
        elif np.random.rand() < 0.50:
            cw_in[b] = cw[b] + (0.02 + 0.04 * np.random.rand()) * cw[b].std() * torch.randn_like(cw[b])
            lf0_in[b] = torch.clamp(lf0[b] + 0.02 * torch.randn_like(lf0[b]), 3.8, 6.1)

    return cw_in, lf0_in, uv_in


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work_dir", default="/content/work")
    p.add_argument("--cache_dir", default="/content/v7_cache")
    p.add_argument("--v7_dir", default="/content/v7_ckpts")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--steps_per_epoch", type=int, default=4000)
    p.add_argument("--batch_size", type=int, default=20)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    work_dir, cache_dir, v7_dir = Path(args.work_dir), Path(args.cache_dir), Path(args.v7_dir)
    meta = torch.load(cache_dir / "meta.pt", map_location="cpu", weights_only=False)

    print("=== Building 100% Real-Human Studio Codebooks (ZERO TTS, ZERO aidataset) ===", flush=True)
    cb_paths = build_real_studio_codebooks(cache_dir, meta, v7_dir)
    studio_cbs_gpu = []
    for preset in REAL_STUDIO_TARGETS.keys():
        d = torch.load(cb_paths[preset], map_location="cpu", weights_only=False)
        studio_cbs_gpu.append({
            "w_raw": d["w_raw"].to(device),
            "w_norm": d["w_norm"].to(device),
            "d_norm": d["d_norm"].to(device),
            "lf0": d["lf0"].float().to(device),
            "uv": d["uv"].float().to(device),
            "f0_mu": float(d["f0_mu"]),
            "f0_sd": float(d["f0_sd"]),
            "stride": int(d["stride"]),
        })

    # Load frozen v4 dual upstream nets for exact real-streaming LOO k=4 training!
    net_w = load_v4_net(work_dir / "checkpoints" / "larynx_v4_knn_wlbp6.pt", device)
    net_d = load_v4_net(work_dir / "checkpoints" / "larynx_v4_univ_dh2.pt", device)

    # Load our already-trained v7.1 WavLMVocosDecoder as initialization!
    vocos_base = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device)
    mel_extractor = vocos_base.feature_extractor
    mel_extractor.eval()
    for param in mel_extractor.parameters():
        param.requires_grad_(False)

    ck = torch.load(v7_dir / "larynx_v7_wavlm_vocos.pt", map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    decoder = WavLMVocosDecoder(
        vocos_base, wavlm_dim=cfg["wavlm_dim"], hid=cfg["hid"],
        mel_dim=cfg["mel_dim"], vocos_dim=cfg["vocos_dim"], dilations=tuple(cfg["dilations"]), drop=0.03,
    ).to(device)
    decoder.load_state_dict({k: v.float() for k, v in ck["state"].items()})

    bridge_params = [p_ for n, p_ in decoder.named_parameters() if not n.startswith("backbone.") and not n.startswith("head.")]
    vocos_params = [p_ for n, p_ in decoder.named_parameters() if n.startswith("backbone.") or n.startswith("head.")]

    stft_loss_fn = MultiResSTFT4Loss().to(device)
    wavlm_loss_fn = FrozenWavLMPerceptualLoss(device)
    disc_mpd = MultiPeriodDiscriminator().to(device)
    disc_mrd = MultiResSTFTDiscriminator().to(device)
    disc_params = list(disc_mpd.parameters()) + list(disc_mrd.parameters())

    tr_ds = RealStudioMasteringDataset(cache_dir, "train", meta, seg_len=80, steps_per_epoch=args.steps_per_epoch, is_train=True)
    va_ds = RealStudioMasteringDataset(cache_dir, "val", meta, seg_len=80, is_train=False)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True, pin_memory=True)
    va_loader = DataLoader(va_ds, batch_size=16, shuffle=False, num_workers=2)

    opt_g = torch.optim.AdamW(
        [{"params": bridge_params, "lr": 1.8e-4}, {"params": vocos_params, "lr": 6.0e-5}],
        weight_decay=1e-2, betas=(0.8, 0.99),
    )
    opt_d = torch.optim.AdamW(disc_params, lr=1.8e-4, weight_decay=1e-3, betas=(0.8, 0.99))
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=1.0e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=1.0e-5)
    scaler_g = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    t0 = time.time()
    print(f"\n=== [v7.2 Real-Human Studio Mastering] ({args.epochs} epochs, 100% Real Studio + Live v4 LOO k=4) ===", flush=True)
    for ep in range(1, args.epochs + 1):
        decoder.train(); disc_mpd.train(); disc_mrd.train()
        gan_w = 0.0 if ep == 1 else min(1.0, (ep - 1) / 1.5)  # Warm D on ep 1, full LSGAN from ep 2!
        d_ls, stft_ls, wlm_ls, wmel_ls = [], [], [], []

        for batch in tr_loader:
            ww, wd, cw, mel_gt, lf0, uv, wav_gt, spk_idx, cb_s, cb_e = [t.to(device) for t in batch]
            cw_in, lf0_in, uv_in = build_real_streaming_inputs(
                ww, wd, cw, lf0, uv, spk_idx, cb_s, cb_e, net_w, net_d, studio_cbs_gpu
            )
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                pwav, mel_aux = decoder(cw_in, lf0_in, uv_in, return_mel=True)

            pwav_f = pwav.float()
            L = min(pwav_f.shape[-1], wav_gt.shape[-1])
            pwav_c = pwav_f[..., 512 : L - 512]
            wav_r = wav_gt[..., 512 : L - 512]

            # 1) D step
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

            # 2) G step (strong WavLM perceptual round-trip + MR-STFT + Waveform-Mel + LSGAN!)
            opt_g.zero_grad(set_to_none=True)
            mel_aux_f = mel_aux.float()
            l_mel_aux = F.l1_loss(mel_aux_f, mel_gt) + 0.5 * F.l1_loss(mel_aux_f[:, :, 1:] - mel_aux_f[:, :, :-1], mel_gt[:, :, 1:] - mel_gt[:, :, :-1])
            with torch.no_grad():
                m_gt_w = mel_extractor(wav_r)
            l_wav_mel = F.l1_loss(mel_extractor(pwav_c), m_gt_w)
            l_stft = stft_loss_fn(pwav_c, wav_r)
            l_wlm = wavlm_loss_fn(pwav_c, wav_r)

            loss_g = 0.8 * l_mel_aux + 2.2 * l_wav_mel + 2.4 * l_stft + 3.2 * l_wlm
            if gan_w > 0.0:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    with torch.no_grad():
                        _, rp_fm = disc_mpd(wav_r)
                        _, rs_fm = disc_mrd(wav_r)
                    fp_o, fp_fm = disc_mpd(pwav_c)
                    fs_o, fs_fm = disc_mrd(pwav_c)
                loss_g = loss_g + gan_w * (0.65 * (lsgan_g(fp_o) + lsgan_g(fs_o)) + 2.8 * (feat_match_loss(rp_fm, fp_fm) + feat_match_loss(rs_fm, fs_fm)))

            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 2.5)
            scaler_g.step(opt_g)
            scaler_g.update()

            stft_ls.append(l_stft.item()); wlm_ls.append(l_wlm.item()); wmel_ls.append(l_wav_mel.item())

        sched_g.step(); sched_d.step()

        decoder.eval()
        v_stft, v_wlm, v_wmel = [], [], []
        with torch.no_grad():
            for batch in va_loader:
                _, _, cw, _, lf0, uv, wav_gt, _, _, _ = [t.to(device) for t in batch]
                pwav = decoder(cw, lf0, uv)
                L = min(pwav.shape[-1], wav_gt.shape[-1])
                pwav_c = pwav.float()[..., 512 : L - 512]
                wav_r = wav_gt[..., 512 : L - 512]
                v_stft.append(stft_loss_fn(pwav_c, wav_r).item())
                v_wlm.append(wavlm_loss_fn(pwav_c, wav_r).item())
                v_wmel.append(F.l1_loss(mel_extractor(pwav_c), mel_extractor(wav_r)).item())

        print(
            f"[v7.2 Studio ep {ep:02d}/{args.epochs}] D={np.mean(d_ls):.3f} tr stft={np.mean(stft_ls):.3f} wmel={np.mean(wmel_ls):.3f} wlm={np.mean(wlm_ls):.3f} | "
            f"val stft={np.mean(v_stft):.3f} wmel={np.mean(v_wmel):.3f} wlm={np.mean(v_wlm):.3f} | {(time.time()-t0)/60:.1f}m",
            flush=True,
        )
        ck_obj = {
            "version": "v72_real_studio_wavlm_vocos",
            "cfg": cfg,
            "state": decoder.decode_bridge_state_dict(),
            "val": {"stft": float(np.mean(v_stft)), "wmel": float(np.mean(v_wmel)), "wlm": float(np.mean(v_wlm))},
            "epoch": ep,
        }
        torch.save(ck_obj, v7_dir / "larynx_v72_wavlm_vocos.pt")

    print(f"=== v7.2 Real-Human Studio Mastering DONE in {(time.time()-t0)/60:.1f}m! ===", flush=True)


if __name__ == "__main__":
    main()
