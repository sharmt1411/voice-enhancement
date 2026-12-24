"""
Reproducible builder for the Software Artificial Larynx (F0-Coherent Soft-kNN Memory Network).

Steps (leak-free, language-agnostic Audio -> Audio — NO ASR, NO TTS, NO sentence memorization):
  1. Aligns paired whisper/normal recordings from dataset/aidataset/audio_{breath,normal}_{1,2,3}.wav
     using cross-correlation envelope lag correction (excluding Pair 1 [16s..28s] which overlaps
     held-out audio_breath_9.wav, and reserving Pair 1 [170s..end] + Pair 3 [T-30s..T] as val/test).
  2. Extracts Vocos 24kHz Mel targets, Praat AC pitch/UV targets, and truncated SSL features:
       - mh6   : utter-project/mHuBERT-147 layer 6 (147 languages)
       - wlbp6 : microsoft/wavlm-base-plus layer 6 (noise-robust masked speech)
       - dh2   : ntu-spml/distilhubert layer 2 (ultra-fast 2-layer CPU mode)
  3. Trains FastCausalMemF0Net in two stages (InfoNCE contrastive warm-up -> differentiable
     F0-coherent Soft-kNN retrieval with contiguous temporal-delta onset loss & channel aug).
  4. Exports compact fp16 codebooks & network weights into checkpoints/.

Usage:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/build_larynx.py --encoders mh6 wlbp6 dh2
"""

import argparse
import os
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import parselmouth
from scipy.signal import correlate
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
from transformers import AutoModel, WavLMModel
from vocos import Vocos

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
from larynx_models import FastCausalMemF0Net

SR = 24000
HOP = 256


def load_24k(path: str) -> np.ndarray:
    y, sr = sf.read(path)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = soxr.resample(y.astype(np.float32), sr, SR)
    return y.astype(np.float32)


def align_pair(yb: np.ndarray, yn: np.ndarray, max_lag_frames: int = 40):
    nb = len(yb) // HOP
    nn_ = len(yn) // HOP
    eb = np.array([np.sqrt(np.mean(yb[i * HOP : (i + 1) * HOP] ** 2)) for i in range(nb)])
    en = np.array([np.sqrt(np.mean(yn[i * HOP : (i + 1) * HOP] ** 2)) for i in range(nn_)])
    eb = (eb - eb.mean()) / (eb.std() + 1e-6)
    en = (en - en.mean()) / (en.std() + 1e-6)
    corr = correlate(en, eb, mode="full")
    center = len(eb) - 1
    window = corr[center - max_lag_frames : center + max_lag_frames + 1]
    lag = int(np.argmax(window) - max_lag_frames)
    if lag > 0:
        yn = yn[lag * HOP :]
    elif lag < 0:
        yb = yb[(-lag) * HOP :]
    n = min(len(yb), len(yn)) // HOP * HOP
    return yb[:n], yn[:n], lag


def extract_f0_uv(y: np.ndarray, n_frames: int):
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    dt = HOP / SR
    pitch = snd.to_pitch_ac(time_step=dt, pitch_floor=55, pitch_ceiling=300, silence_threshold=0.03, voicing_threshold=0.35)
    t_grid = np.arange(n_frames) * dt + dt * 0.5
    f0 = np.nan_to_num([pitch.get_value_at_time(float(t)) for t in t_grid], nan=0.0).astype(np.float32)
    return f0, (f0 > 0).astype(np.float32)


def extract_ssl_sliding(m, layer: int, y: np.ndarray, T: int, ch_f: int = 19, l_ms: int = 300, r_ms: int = 60):
    y16 = soxr.resample(y, SR, 16000).astype(np.float32)
    hs = []
    with torch.no_grad():
        for sf_i in range(0, T, ch_f):
            ef_i = min(T, sf_i + ch_f)
            s0 = max(0, int((sf_i * HOP / SR - l_ms / 1000.0) * 16000))
            e0 = min(len(y16), int((ef_i * HOP / SR + r_ms / 1000.0) * 16000))
            h = m(torch.from_numpy(y16[s0:e0]).unsqueeze(0), output_hidden_states=True).hidden_states[layer]
            n_w = h.shape[1]
            t_out = (torch.arange(sf_i, ef_i).float() + 0.5) * HOP / SR * 16000.0 - s0
            pos = ((t_out - 200.0) / 320.0).clamp(0.0, max(0.0, float(n_w) - 1.0001))
            pl = pos.long()
            pw = (pos - pl.float()).unsqueeze(-1)
            hs.append(h[0, pl] * (1.0 - pw) + h[0, (pl + 1).clamp(max=n_w - 1)] * pw)
    return torch.cat(hs, dim=0)[:T].numpy().astype(np.float32)


def extract_ssl(kind: str, wavs_24k, n_frames_list, sliding: bool = False):
    if kind == "mh6":
        m = AutoModel.from_pretrained("utter-project/mHuBERT-147").eval()
        m.encoder.layers = m.encoder.layers[:6]
        layer = 6
    elif kind == "wlbp6":
        m = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").eval()
        m.encoder.layers = m.encoder.layers[:6]
        layer = 6
    elif kind == "dh2":
        m = AutoModel.from_pretrained("ntu-spml/distilhubert").eval()
        layer = 2
    else:
        raise ValueError(kind)

    feats = []
    for y, T in zip(wavs_24k, n_frames_list):
        if sliding:
            feats.append(extract_ssl_sliding(m, layer, y, T))
        else:
            y16 = soxr.resample(y, SR, 16000).astype(np.float32)
            with torch.no_grad():
                h = m(torch.from_numpy(y16).unsqueeze(0), output_hidden_states=True).hidden_states[layer]
                h = F.interpolate(h.transpose(1, 2), size=T, mode="linear", align_corners=False).squeeze(0).transpose(0, 1)
            feats.append(h.numpy().astype(np.float32))
    return feats


def make_chunks(xs, ys, f0s, uvs, ynfs, seq_len=128, hop=64):
    items = []
    for x, y, f0, uv, ynf in zip(xs, ys, f0s, uvs, ynfs):
        for s in range(0, len(x) - seq_len + 1, hop):
            e = s + seq_len
            items.append((x[s:e], y[s:e], f0[s:e], uv[s:e], ynf[s:e]))
    return items


def pearson_loss(pred, tgt, mask):
    m = mask > 0.5
    if m.sum() < 16:
        return pred.sum() * 0.0
    p = pred[m] - pred[m].mean()
    t = tgt[m] - tgt[m].mean()
    return 1.0 - (p * t).sum() / (torch.sqrt((p * p).sum() * (t * t).sum()) + 1e-6)


def train_encoder(kind, tr_x, tr_y, tr_f0, tr_uv, tr_ynf, val_x, val_y, val_f0, val_uv, val_ynf, ckpt_dir,
                  epochs_nce=12, epochs_mem=10, bs=16, k_train=24, tau=0.08, lam_f0=1.2, stride=2):
    all_f0 = np.concatenate(tr_f0, 0)
    all_uv = np.concatenate(tr_uv, 0)
    vf0 = np.log(all_f0[all_uv > 0.5])
    f0_mu, f0_sd = float(vf0.mean()), float(vf0.std() + 1e-5)

    full_cf = F.normalize(torch.from_numpy(np.concatenate(tr_ynf, 0)).float(), p=2, dim=-1)
    full_cm = torch.from_numpy(np.concatenate(tr_y, 0)).float()
    full_lf0 = torch.log(torch.clamp(torch.from_numpy(all_f0).float(), min=40.0, max=350.0))
    full_uv = torch.from_numpy(all_uv).float()

    mem_cf = full_cf[::stride].contiguous()
    mem_cm = full_cm[::stride].contiguous()
    mem_lf0 = full_lf0[::stride].contiguous()
    mem_uv = full_uv[::stride].contiguous()

    dim = tr_x[0].shape[-1]
    model = FastCausalMemF0Net(dim, dim, hid=160, dilations=(1, 2, 4, 8, 1, 2), drop=0.15)
    tr_c = make_chunks(tr_x, tr_y, tr_f0, tr_uv, tr_ynf, seq_len=128, hop=64)
    val_c = make_chunks(val_x, val_y, val_f0, val_uv, val_ynf, seq_len=128, hop=64)

    # Stage 1: Fast contrastive + F0/UV alignment warm-up
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_nce)
    t0 = time.time()
    for ep in range(1, epochs_nce + 1):
        model.train()
        perm = np.random.permutation(len(tr_c))
        for b0 in range(0, len(perm), bs):
            idxs = perm[b0 : b0 + bs]
            xb = torch.from_numpy(np.stack([tr_c[j][0] for j in idxs])).float()
            yf = torch.from_numpy(np.stack([tr_c[j][4] for j in idxs])).float()
            f0t = torch.from_numpy(np.stack([tr_c[j][2] for j in idxs])).float()
            uvt = torch.from_numpy(np.stack([tr_c[j][3] for j in idxs])).float()
            lf0z = (torch.log(torch.clamp(f0t, min=40.0, max=350.0)) - f0_mu) / f0_sd
            if np.random.rand() < 0.7:
                xb = xb + 0.08 * torch.randn_like(xb) * xb.std()
            q, pf0, puv = model(xb)
            qn = F.normalize(q, p=2, dim=-1)
            yn = F.normalize(yf, p=2, dim=-1)
            l_cos = (1.0 - (qn * yn).sum(-1)).mean()
            pf, yf_f = qn.reshape(-1, dim), yn.reshape(-1, dim)
            sel = torch.randperm(pf.shape[0])[:256]
            l_nce = F.cross_entropy(torch.matmul(pf[sel], yf_f[sel].t()) / 0.06, torch.arange(len(sel)))
            l_uv = F.binary_cross_entropy_with_logits(puv, uvt)
            vm = uvt > 0.5
            l_f0 = (F.smooth_l1_loss(pf0[vm], lf0z[vm]) + 0.8 * pearson_loss(pf0, lf0z, uvt)) if vm.sum() > 16 else pf0.sum() * 0.0
            loss = 0.5 * l_cos + 0.4 * l_nce + 0.35 * l_f0 + 0.25 * l_uv
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep % 4 == 0 or ep == epochs_nce:
            print(f"  [{kind}] Stage1 ep {ep}/{epochs_nce} ({time.time()-t0:.1f}s)", flush=True)

    # Stage 2: End-to-end differentiable F0-coherent Soft-kNN Mel retrieval + contiguous delta loss
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_mem)
    best_val = 1e9
    net_path = os.path.join(ckpt_dir, f"larynx_net_{kind}.pt")
    for ep in range(1, epochs_mem + 1):
        model.train()
        perm = np.random.permutation(len(tr_c))
        for b0 in range(0, len(perm), bs):
            idxs = perm[b0 : b0 + bs]
            xb = torch.from_numpy(np.stack([tr_c[j][0] for j in idxs])).float()
            yb_mel = torch.from_numpy(np.stack([tr_c[j][1] for j in idxs])).float()
            yb_f0 = torch.from_numpy(np.stack([tr_c[j][2] for j in idxs])).float()
            yb_uv = torch.from_numpy(np.stack([tr_c[j][3] for j in idxs])).float()
            yb_f = torch.from_numpy(np.stack([tr_c[j][4] for j in idxs])).float()
            lf0z = (torch.log(torch.clamp(yb_f0, min=40.0, max=350.0)) - f0_mu) / f0_sd

            if np.random.rand() < 0.75:
                xb = xb + (0.04 + 0.08 * np.random.rand()) * torch.randn_like(xb) * xb.std()
            if np.random.rand() < 0.5:
                xb = xb * (1.0 + 0.12 * torch.randn(1, 1, xb.shape[-1]))
            if np.random.rand() < 0.35:
                ms = np.random.randint(0, xb.shape[1] - 3)
                xb[:, ms : ms + 2, :] = 0.0

            q, pf0, puv = model(xb)
            qn = F.normalize(q, p=2, dim=-1)
            yn = F.normalize(yb_f, p=2, dim=-1)
            l_cos = (1.0 - (qn * yn).sum(-1)).mean()
            l_l1f = F.l1_loss(q, yb_f)
            l_uv = F.binary_cross_entropy_with_logits(puv, yb_uv)
            vm = yb_uv > 0.5
            l_f0 = (F.smooth_l1_loss(pf0[vm], lf0z[vm]) + 0.8 * pearson_loss(pf0, lf0z, yb_uv)) if vm.sum() > 16 else pf0.sum() * 0.0

            B_, T_, _ = qn.shape
            n_pairs = 64
            bi = torch.randint(0, B_, (n_pairs,))
            ti = torch.randint(0, T_ - 1, (n_pairs,))
            q_sub = torch.cat([qn[bi, ti], qn[bi, ti + 1]], dim=0)
            y_sub = torch.cat([yn[bi, ti], yn[bi, ti + 1]], dim=0)
            l_nce = F.cross_entropy(torch.matmul(q_sub, y_sub.t()) / 0.06, torch.arange(q_sub.shape[0]))
            tm0, tm1 = yb_mel[bi, ti], yb_mel[bi, ti + 1]
            tgt_mel = torch.cat([tm0, tm1], dim=0)
            pl = torch.cat([pf0[bi, ti], pf0[bi, ti + 1]], dim=0).detach() * f0_sd + f0_mu
            pu = torch.sigmoid(torch.cat([puv[bi, ti], puv[bi, ti + 1]], dim=0).detach())
            sim = torch.matmul(q_sub, mem_cf.t())
            diff2 = torch.clamp((pl.unsqueeze(1) - mem_lf0.unsqueeze(0)) ** 2, max=0.5)
            sim = sim - lam_f0 * (pu.unsqueeze(1) > 0.5).float() * mem_uv.unsqueeze(0) * diff2
            ts, idx_k = torch.topk(sim, k=k_train, dim=-1)
            w = F.softmax(ts / tau, dim=-1)
            pmel = torch.sum(mem_cm[idx_k] * w.unsqueeze(-1), dim=1)
            l_mel = F.l1_loss(pmel, tgt_mel)
            l_fg = F.l1_loss(pmel[:, 1:] - pmel[:, :-1], tgt_mel[:, 1:] - tgt_mel[:, :-1])
            l_dt = F.l1_loss(pmel[n_pairs:] - pmel[:n_pairs], tm1 - tm0)
            loss = 0.45 * l_cos + 0.08 * l_l1f + 0.35 * l_nce + 0.65 * l_mel + 0.35 * l_fg + 0.30 * l_dt + 0.35 * l_f0 + 0.25 * l_uv
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vx = torch.from_numpy(np.stack([c[0] for c in val_c])).float()
            vy = torch.from_numpy(np.stack([c[1] for c in val_c])).float().reshape(-1, 100)
            vq, vl, vu = model(vx)
            vq = F.normalize(vq, p=2, dim=-1).reshape(-1, dim)
            vl = vl.reshape(-1) * f0_sd + f0_mu
            vu = torch.sigmoid(vu.reshape(-1))
            sim = torch.matmul(vq, mem_cf.t())
            diff2 = torch.clamp((vl.unsqueeze(1) - mem_lf0.unsqueeze(0)) ** 2, max=0.5)
            sim = sim - lam_f0 * (vu.unsqueeze(1) > 0.5).float() * mem_uv.unsqueeze(0) * diff2
            ts, idx_k = torch.topk(sim, k=k_train, dim=-1)
            w = F.softmax(ts / tau, dim=-1)
            vl1 = F.l1_loss(torch.sum(mem_cm[idx_k] * w.unsqueeze(-1), dim=1), vy).item()
        if vl1 < best_val:
            best_val = vl1
            torch.save({
                "state": model.state_dict(), "in_dim": dim, "out_dim": dim,
                "hid": 160, "dilations": (1, 2, 4, 8, 1, 2), "feat": kind,
                "f0_mu": f0_mu, "f0_sd": f0_sd, "val_mel": vl1,
            }, net_path)
        print(f"  [{kind}] Stage2 ep {ep}/{epochs_mem}: val_mel={vl1:.3f} ({time.time()-t0:.1f}s)", flush=True)

    torch.save(full_cf.half(), os.path.join(ckpt_dir, f"larynx_cb_{kind}.pt"))
    print(f"[{kind}] Saved {net_path} + larynx_cb_{kind}.pt", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default=os.path.join(REPO_ROOT, "dataset", "aidataset"))
    p.add_argument("--ckpt_dir", default=os.path.join(REPO_ROOT, "checkpoints"))
    p.add_argument("--encoders", nargs="+", default=["mh6", "wlbp6", "dh2"])
    p.add_argument("--threads", type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").eval()
    pairs_b, pairs_n, mels_n, f0s_n, uvs_n, n_frames = [], [], [], [], [], []
    for i in [1, 2, 3]:
        yb = load_24k(os.path.join(args.data_dir, f"audio_breath_{i}.wav"))
        yn = load_24k(os.path.join(args.data_dir, f"audio_normal_{i}.wav"))
        yb, yn, lag = align_pair(yb, yn)
        with torch.no_grad():
            mn = vocos.feature_extractor(torch.from_numpy(yn).unsqueeze(0)).squeeze(0).transpose(0, 1).numpy().astype(np.float32)
        T = mn.shape[0]
        f0, uv = extract_f0_uv(yn, T)
        print(f"[Pair {i}] aligned lag={lag} frames, dur={len(yn)/SR:.2f}s, frames={T}")
        pairs_b.append(yb); pairs_n.append(yn); mels_n.append(mn); f0s_n.append(f0); uvs_n.append(uv); n_frames.append(T)

    def f_idx(sec): return int(round(sec * SR / HOP))
    tr_y, tr_f0, tr_uv, val_y, val_f0, val_uv = [], [], [], [], [], []
    slices = []
    for i, T in enumerate(n_frames, start=1):
        if i == 1:
            st, sv = [(0, f_idx(16)), (f_idx(28), f_idx(170))], [(f_idx(170), T)]
        elif i == 2:
            st, sv = [(0, T)], []
        else:
            st, sv = [(0, max(0, T - f_idx(30)))], [(max(0, T - f_idx(30)), max(0, T - f_idx(15)))]
        slices.append((st, sv))
        for s, e in st:
            tr_y.append(mels_n[i - 1][s:e]); tr_f0.append(f0s_n[i - 1][s:e]); tr_uv.append(uvs_n[i - 1][s:e])
        for s, e in sv:
            val_y.append(mels_n[i - 1][s:e]); val_f0.append(f0s_n[i - 1][s:e]); val_uv.append(uvs_n[i - 1][s:e])

    all_f0 = np.concatenate(tr_f0, 0)
    torch.save({
        "mels": torch.from_numpy(np.concatenate(tr_y, 0)).half(),
        "lf0": torch.log(torch.clamp(torch.from_numpy(all_f0).float(), min=40.0, max=350.0)).half(),
        "uv": torch.from_numpy(np.concatenate(tr_uv, 0)).half(),
    }, os.path.join(args.ckpt_dir, "larynx_codebook_meta.pt"))

    for kind in args.encoders:
        print(f"\n=== Extracting & Training '{kind}' ===")
        fb = extract_ssl(kind, pairs_b, n_frames, sliding=True)
        fn = extract_ssl(kind, pairs_n, n_frames, sliding=False)
        tr_x, tr_ynf, val_x, val_ynf = [], [], [], []
        for i, (st, sv) in enumerate(slices):
            for s, e in st:
                tr_x.append(fb[i][s:e]); tr_ynf.append(fn[i][s:e])
            for s, e in sv:
                val_x.append(fb[i][s:e]); val_ynf.append(fn[i][s:e])
        train_encoder(kind, tr_x, tr_y, tr_f0, tr_uv, tr_ynf, val_x, val_y, val_f0, val_uv, val_ynf, args.ckpt_dir)

    print("\nAll checkpoints built in", args.ckpt_dir)


if __name__ == "__main__":
    main()
