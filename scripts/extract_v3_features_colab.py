"""
GPU-Batched Feature Extractor for Software Artificial Larynx v3 (CausalSFMelNet).

Extracts exact streaming-matched (L=300ms, R=60ms, ch_f=19) sliding-window whisper SSL features,
clean full-utterance SSL targets, Vocos 24kHz Mel targets, Praat AC F0/UV targets, and
WavLM-SV 512-d per-speaker embeddings from:
  1. pseudo_whisper_v1 (11 train tar shards + 1 val tar shard, 12,000 pairs / 16.54h)
  2. Real paired aidataset (audio_{breath,normal}_{1,2,3}.wav, strictly leak-free splits)

Writes flat SSD-backed float16 memmaps so training runs cleanly inside Colab's 12.7 GB CPU RAM.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import parselmouth
from scipy.signal import correlate
import soundfile as sf
import soxr
import torch
import torch.nn.functional as F
import torchaudio
from transformers import AutoModel, WavLMForXVector, WavLMModel
from vocos import Vocos

SR = 24000
HOP = 256
SR_SSL = 16000
LEFT_CTX_MS = 300
RIGHT_CTX_MS = 60
CH_F = 19  # ~202.7 ms chunk, matches streaming 200ms chunk geometry


def load_24k(path: str) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = soxr.resample(y, sr, SR).astype(np.float32)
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


def _extract_f0_worker(args):
    y_bytes, n_frames = args
    y = np.frombuffer(y_bytes, dtype=np.float32)
    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    dt = HOP / SR
    pitch = snd.to_pitch_ac(
        time_step=dt,
        pitch_floor=55,
        pitch_ceiling=420,
        silence_threshold=0.03,
        voicing_threshold=0.35,
    )
    t_grid = np.arange(n_frames) * dt + dt * 0.5
    f0 = np.nan_to_num([pitch.get_value_at_time(float(t)) for t in t_grid], nan=0.0).astype(np.float32)
    uv = (f0 > 0).astype(np.uint8)
    return f0, uv


def load_truncated_ssl(kind: str, device: str):
    if kind == "wlbp6":
        m = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device)
        m.encoder.layers = m.encoder.layers[:6]
        layer = 6
    elif kind == "mh6":
        m = AutoModel.from_pretrained("utter-project/mHuBERT-147").to(device)
        m.encoder.layers = m.encoder.layers[:6]
        layer = 6
    elif kind == "dh2":
        m = AutoModel.from_pretrained("ntu-spml/distilhubert").to(device)
        layer = 2
    else:
        raise ValueError(f"Unsupported encoder: {kind}")
    m.eval()
    return m, layer


@torch.no_grad()
def extract_ssl_sliding_batched(
    model,
    layer: int,
    wavs_24k: list[np.ndarray],
    n_frames_list: list[int],
    resampler_gpu,
    device: str,
    batch_size: int = 128,
) -> list[np.ndarray]:
    """
    GPU-batched sliding-window SSL extractor matching stream_larynx.py bit-for-bit.
    Groups windows by exact length so interior windows run with zero padding,
    and shorter boundary windows use exact attention_mask.
    """
    left_ctx_24k = int(round(LEFT_CTX_MS * SR / 1000.0)) // HOP * HOP
    right_ctx_frames = int(np.ceil(RIGHT_CTX_MS * SR / 1000.0 / HOP))
    right_ctx_24k = right_ctx_frames * HOP

    # Build all chunk window descriptors across this batch of utterances
    out_arrays = [np.empty((T, 768), dtype=np.float16) for T in n_frames_list]
    windows = []  # (utt_idx, sf_i, n_new, left_off_16k, wav_16k_np)

    for u_idx, (y, T) in enumerate(zip(wavs_24k, n_frames_list)):
        n_total_24k = len(y)
        for sf_i in range(0, T, CH_F):
            ef_i = min(T, sf_i + CH_F)
            n_new = ef_i - sf_i
            cur = sf_i * HOP
            left_start = max(0, cur - left_ctx_24k)
            right_end = min(n_total_24k, ef_i * HOP + right_ctx_24k)
            win_24k = y[left_start:right_end]
            left_off_24k = cur - left_start
            left_off_16k = int(round(left_off_24k * SR_SSL / SR))
            windows.append((u_idx, sf_i, n_new, left_off_16k, win_24k))

    # Sort by window length so each GPU batch has nearly identical lengths (minimal padding)
    windows.sort(key=lambda w: len(w[4]))

    for b0 in range(0, len(windows), batch_size):
        grp = windows[b0 : b0 + batch_size]
        lens_24k = [len(w[4]) for w in grp]
        max_len_24k = max(lens_24k)
        # Ensure minimum length for Wav2Vec2/HuBERT conv frontend (>= 400 samples @ 16k -> 600 @ 24k)
        max_len_24k = max(max_len_24k, 640)

        buf_24k = np.zeros((len(grp), max_len_24k), dtype=np.float32)
        for i, w in enumerate(grp):
            buf_24k[i, : len(w[4])] = w[4]

        t24 = torch.from_numpy(buf_24k).to(device)
        t16 = resampler_gpu(t24)  # [B, L16]
        L16 = t16.shape[1]

        same_len = (min(lens_24k) == max(lens_24k)) and (min(lens_24k) >= 640)
        if same_len:
            attn_mask = None
            lens_16k = [L16] * len(grp)
        else:
            lens_16k = [max(400, min(L16, int(round(l24 * SR_SSL / SR)))) for l24 in lens_24k]
            attn_mask = torch.zeros((len(grp), L16), dtype=torch.long, device=device)
            for i, l16 in enumerate(lens_16k):
                attn_mask[i, :l16] = 1

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            if attn_mask is not None:
                h = model(t16, attention_mask=attn_mask, output_hidden_states=True).hidden_states[layer]
            else:
                h = model(t16, output_hidden_states=True).hidden_states[layer]

        h_f = h.float()  # [B, Tw, 768]
        max_nw = h_f.shape[1]

        for i, (u_idx, sf_i, n_new, left_off_16k, _) in enumerate(grp):
            # True valid SSL frame count for this item
            l16 = lens_16k[i]
            n_w = min(max_nw, max(1, (l16 - 80) // 320))
            t_out = (torch.arange(n_new, device=device).float() + 0.5) * HOP / SR * SR_SSL + left_off_16k
            pos = ((t_out - 200.0) / 320.0).clamp(0.0, max(0.0, float(n_w) - 1.0001))
            pl = pos.long()
            pw = (pos - pl.float()).unsqueeze(-1)
            pr = (pl + 1).clamp(max=n_w - 1)
            feat = h_f[i, pl, :] * (1.0 - pw) + h_f[i, pr, :] * pw  # [n_new, 768]
            out_arrays[u_idx][sf_i : sf_i + n_new] = feat.half().cpu().numpy()

    return out_arrays


@torch.no_grad()
def extract_ssl_full_batched(
    model,
    layer: int,
    wavs_24k: list[np.ndarray],
    n_frames_list: list[int],
    resampler_gpu,
    device: str,
    batch_size: int = 16,
) -> list[np.ndarray]:
    """Full-utterance clean SSL extractor (for phonetic clean-SSL distillation)."""
    order = sorted(range(len(wavs_24k)), key=lambda i: len(wavs_24k[i]))
    out_arrays = [None] * len(wavs_24k)

    for b0 in range(0, len(order), batch_size):
        idxs = order[b0 : b0 + batch_size]
        lens_24k = [len(wavs_24k[i]) for i in idxs]
        max_len = max(max(lens_24k), 640)
        buf = np.zeros((len(idxs), max_len), dtype=np.float32)
        for j, idx in enumerate(idxs):
            buf[j, : len(wavs_24k[idx])] = wavs_24k[idx]
        t16 = resampler_gpu(torch.from_numpy(buf).to(device))
        L16 = t16.shape[1]
        lens_16k = [max(400, min(L16, int(round(l24 * SR_SSL / SR)))) for l24 in lens_24k]
        attn_mask = torch.zeros((len(idxs), L16), dtype=torch.long, device=device)
        for j, l16 in enumerate(lens_16k):
            attn_mask[j, :l16] = 1

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            h = model(t16, attention_mask=attn_mask, output_hidden_states=True).hidden_states[layer]
        h_f = h.float()
        max_nw = h_f.shape[1]

        for j, idx in enumerate(idxs):
            T = n_frames_list[idx]
            n_w = min(max_nw, max(1, (lens_16k[j] - 80) // 320))
            t_out = (torch.arange(T, device=device).float() + 0.5) * HOP / SR * SR_SSL
            pos = ((t_out - 200.0) / 320.0).clamp(0.0, max(0.0, float(n_w) - 1.0001))
            pl = pos.long()
            pw = (pos - pl.float()).unsqueeze(-1)
            pr = (pl + 1).clamp(max=n_w - 1)
            feat = h_f[j, pl, :] * (1.0 - pw) + h_f[j, pr, :] * pw
            out_arrays[idx] = feat.half().cpu().numpy()

    return out_arrays


def iter_tar_pairs(tar_path: Path):
    """Yield (uid, meta_dict, clean_24k, whisper_24k) from one WebDataset tar shard."""
    with tarfile.open(tar_path, "r") as tf:
        by_uid = {}
        for m in tf.getmembers():
            uid, ext = m.name.split(".", 1)
            by_uid.setdefault(uid, {})[ext] = m
        for uid in sorted(by_uid.keys()):
            files = by_uid[uid]
            if "json" not in files or "clean.flac" not in files or "whisper.flac" not in files:
                continue
            meta = json.loads(tf.extractfile(files["json"]).read().decode("utf-8"))
            yc, src = sf.read(io.BytesIO(tf.extractfile(files["clean.flac"]).read()), dtype="float32")
            yw, srw = sf.read(io.BytesIO(tf.extractfile(files["whisper.flac"]).read()), dtype="float32")
            if yc.ndim > 1:
                yc = yc.mean(axis=1)
            if yw.ndim > 1:
                yw = yw.mean(axis=1)
            if src != SR:
                yc = soxr.resample(yc, src, SR).astype(np.float32)
            if srw != SR:
                yw = soxr.resample(yw, srw, SR).astype(np.float32)
            n = min(len(yc), len(yw))
            if n < HOP * 16:
                continue
            yield uid, meta, yc[:n].astype(np.float32), yw[:n].astype(np.float32)


def load_real_aidataset_splits(aidataset_dir: Path):
    """Load strictly leak-free train and val segments from dataset/aidataset/audio_{breath,normal}_{1,2,3}.wav."""
    train_items = []
    val_items = []
    seg_len_s = 6.0  # slice long recordings into ~6s utterances for clean batching
    seg_samps = int(seg_len_s * SR) // HOP * HOP

    for i in [1, 2, 3]:
        yb = load_24k(str(aidataset_dir / f"audio_breath_{i}.wav"))
        yn = load_24k(str(aidataset_dir / f"audio_normal_{i}.wav"))
        yb, yn, lag = align_pair(yb, yn)
        T_s = len(yn) / SR
        print(f"[Real Pair {i}] aligned lag={lag} frames, dur={T_s:.2f}s")

        # Exact leak-free split matching scripts/build_larynx.py:
        # Pair 1: [16s..28s] overlaps held-out audio_breath_9.wav -> EXCLUDED; [170s..end] -> val
        # Pair 2: [0..end] -> train
        # Pair 3: [0..T-30s] -> train; [T-30s..T-15s] -> val; [T-15s..T] -> strictly held-out test
        if i == 1:
            st = [(0, int(16 * SR)), (int(28 * SR), int(170 * SR))]
            sv = [(int(170 * SR), len(yn))]
        elif i == 2:
            st = [(0, len(yn))]
            sv = []
        else:
            st = [(0, max(0, len(yn) - int(30 * SR)))]
            sv = [(max(0, len(yn) - int(30 * SR)), max(0, len(yn) - int(15 * SR)))]

        for split_name, ranges, dest in [("real_train", st, train_items), ("real_val", sv, val_items)]:
            seg_idx = 0
            for s, e in ranges:
                s = (s // HOP) * HOP
                e = (e // HOP) * HOP
                for pos in range(s, e - HOP * 32, seg_samps):
                    end = min(e, pos + seg_samps)
                    if end - pos < HOP * 32:
                        continue
                    uid = f"{split_name}_p{i}_{seg_idx:03d}"
                    meta = {
                        "uid": uid,
                        "split": split_name,
                        "source": "aidataset_real",
                        "domain": "real_whisper",
                        "language": "zh-CN",
                        "speaker_id": "aidataset_male",
                        "synth_mode": "real_whisper",
                    }
                    dest.append((uid, meta, yn[pos:end].copy(), yb[pos:end].copy()))
                    seg_idx += 1

    print(f"[Real aidataset] train_segs={len(train_items)}, val_segs={len(val_items)}")
    return train_items, val_items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/content/pseudo_whisper_v1")
    parser.add_argument("--aidataset_dir", type=str, default="/content/work/dataset/aidataset")
    parser.add_argument("--out_dir", type=str, default="/content/v3_cache")
    parser.add_argument("--encoders", nargs="+", default=["wlbp6", "mh6", "dh2"])
    parser.add_argument("--clean_ssl_encoder", type=str, default="wlbp6")
    parser.add_argument("--ssl_batch", type=int, default=128)
    parser.add_argument("--f0_workers", type=int, default=4)
    parser.add_argument("--save_wav", action="store_true", help="Save aligned 24kHz clean audio as int16 memmap")
    parser.add_argument("--max_shards", type=int, default=0, help="0 = all shards (debug override)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    aidataset_dir = Path(args.aidataset_dir)

    print(f"=== V3 Feature Extraction on {device} ===")
    print(f"Encoders: {args.encoders} | Clean SSL: {args.clean_ssl_encoder} | Out: {out_dir}")

    t_global = time.time()
    resampler_gpu = torchaudio.transforms.Resample(SR, SR_SSL).to(device)

    # 1. Discover tar shards
    train_tars = sorted(data_dir.glob("train_*.tar"))
    val_tars = sorted(data_dir.glob("val_*.tar"))
    if args.max_shards > 0:
        train_tars = train_tars[: args.max_shards]
    print(f"Found {len(train_tars)} train shards, {len(val_tars)} val shards.")

    # Load Vocos + Speaker Embedding extractor
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()
    sv_model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(device).eval()

    # Load SSL encoders
    ssl_models = {}
    for enc in args.encoders:
        ssl_models[enc] = load_truncated_ssl(enc, device)
    if args.clean_ssl_encoder and args.clean_ssl_encoder not in ssl_models:
        ssl_models[args.clean_ssl_encoder] = load_truncated_ssl(args.clean_ssl_encoder, device)

    # Load real aidataset splits
    real_train_items, real_val_items = load_real_aidataset_splits(aidataset_dir)

    # Accumulators for per-speaker embeddings & per-speaker F0 stats (computed across train + real_train + val)
    spk_emb_sum: dict[str, np.ndarray] = {}
    spk_emb_cnt: dict[str, int] = {}
    spk_lf0_sum: dict[str, float] = {}
    spk_lf0_sq: dict[str, float] = {}
    spk_lf0_cnt: dict[str, int] = {}

    f0_pool = ProcessPoolExecutor(max_workers=args.f0_workers)

    def process_split(split_name: str, sources_iter):
        """
        Stream utterances in batches of ~128, extract Mel + F0/UV + SV + Sliding SSL,
        and append directly to flat binary files (zero RAM bloat!).
        """
        t0 = time.time()
        f_mel = open(out_dir / f"{split_name}_mel.f16", "wb")
        f_f0 = open(out_dir / f"{split_name}_f0.f16", "wb")
        f_uv = open(out_dir / f"{split_name}_uv.u8", "wb")
        f_wav = open(out_dir / f"{split_name}_wav.i16", "wb") if args.save_wav else None
        f_enc = {enc: open(out_dir / f"{split_name}_{enc}.f16", "wb") for enc in args.encoders}
        f_clean_ssl = (
            open(out_dir / f"{split_name}_clean_{args.clean_ssl_encoder}.f16", "wb")
            if args.clean_ssl_encoder
            else None
        )

        utts_meta = []
        total_frames = 0
        batch_items = []
        BATCH_UTTS = 64

        def flush_batch(items):
            nonlocal total_frames
            if not items:
                return
            cleans = [it[2] for it in items]
            whispers = [it[3] for it in items]

            # 1. Vocos Mel on GPU
            mels = []
            n_frames_list = []
            with torch.no_grad():
                for yc in cleans:
                    yt = torch.from_numpy(yc).unsqueeze(0).to(device)
                    m = vocos.feature_extractor(yt).squeeze(0).transpose(0, 1)  # [T, 100]
                    mels.append(m.half().cpu().numpy())
                    n_frames_list.append(int(m.shape[0]))

            # 2. Parallel Parselmouth F0/UV on CPU while GPU runs SV + SSL!
            f0_fut = list(
                f0_pool.map(
                    _extract_f0_worker,
                    [(yc.tobytes(), T) for yc, T in zip(cleans, n_frames_list)],
                )
            )

            # 3. Speaker embeddings via WavLM-SV on GPU (cap to 8s clean audio per utterance)
            with torch.no_grad():
                sv_lens = [min(len(yc), 8 * SR) for yc in cleans]
                max_sv = max(max(sv_lens), 4000)
                buf = np.zeros((len(cleans), max_sv), dtype=np.float32)
                for j, (yc, sl) in enumerate(zip(cleans, sv_lens)):
                    buf[j, :sl] = yc[:sl]
                t16 = resampler_gpu(torch.from_numpy(buf).to(device))
                L16 = t16.shape[1]
                attn = torch.zeros((len(cleans), L16), dtype=torch.long, device=device)
                for j, sl in enumerate(sv_lens):
                    attn[j, : min(L16, max(400, int(round(sl * SR_SSL / SR))))] = 1
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                    embs = sv_model(t16, attention_mask=attn).embeddings
                embs = F.normalize(embs.float(), p=2, dim=-1).cpu().numpy()  # [B, 512]

            # 4. Sliding-window whisper SSL for each encoder
            ssl_outs = {}
            for enc in args.encoders:
                m_ssl, lyr = ssl_models[enc]
                ssl_outs[enc] = extract_ssl_sliding_batched(
                    m_ssl, lyr, whispers, n_frames_list, resampler_gpu, device, batch_size=args.ssl_batch
                )

            # 5. Clean full-utterance SSL (optional distillation target)
            clean_ssl_out = None
            if args.clean_ssl_encoder:
                m_c, lyr_c = ssl_models[args.clean_ssl_encoder]
                clean_ssl_out = extract_ssl_full_batched(
                    m_c, lyr_c, cleans, n_frames_list, resampler_gpu, device, batch_size=16
                )

            # 6. Write to disk memmaps & accumulate speaker stats
            for j, (uid, meta, yc, _) in enumerate(items):
                T = n_frames_list[j]
                mel_j = mels[j]
                f0_j, uv_j = f0_fut[j]
                spk = str(meta.get("speaker_id", "unknown"))

                # Update speaker stats
                emb_j = embs[j].astype(np.float64)
                if spk not in spk_emb_sum:
                    spk_emb_sum[spk] = emb_j.copy()
                    spk_emb_cnt[spk] = 1
                else:
                    spk_emb_sum[spk] += emb_j
                    spk_emb_cnt[spk] += 1

                vf0 = f0_j[uv_j > 0]
                if len(vf0) > 0:
                    lv = np.log(np.clip(vf0, 45.0, 450.0)).astype(np.float64)
                    spk_lf0_sum[spk] = spk_lf0_sum.get(spk, 0.0) + float(lv.sum())
                    spk_lf0_sq[spk] = spk_lf0_sq.get(spk, 0.0) + float((lv * lv).sum())
                    spk_lf0_cnt[spk] = spk_lf0_cnt.get(spk, 0) + int(len(lv))

                f_mel.write(mel_j.astype(np.float16, copy=False).tobytes())
                f_f0.write(f0_j.astype(np.float16, copy=False).tobytes())
                f_uv.write(uv_j.astype(np.uint8, copy=False).tobytes())
                if f_wav is not None:
                    need_s = T * HOP
                    w_j = yc[:need_s]
                    if len(w_j) < need_s:
                        w_j = np.pad(w_j, (0, need_s - len(w_j)))
                    w_i16 = np.clip(np.round(w_j * 32767.0), -32768, 32767).astype(np.int16)
                    f_wav.write(w_i16.tobytes())
                for enc in args.encoders:
                    f_enc[enc].write(ssl_outs[enc][j].astype(np.float16, copy=False).tobytes())
                if f_clean_ssl is not None:
                    f_clean_ssl.write(clean_ssl_out[j].astype(np.float16, copy=False).tobytes())

                utts_meta.append(
                    {
                        "uid": uid,
                        "offset": total_frames,
                        "length": T,
                        "speaker_id": spk,
                        "domain": meta.get("domain", ""),
                        "language": meta.get("language", ""),
                        "synth_mode": meta.get("synth_mode", ""),
                    }
                )
                total_frames += T

        n_utts = 0
        for item in sources_iter:
            batch_items.append(item)
            if len(batch_items) >= BATCH_UTTS:
                flush_batch(batch_items)
                n_utts += len(batch_items)
                batch_items = []
                if n_utts % 512 == 0:
                    print(
                        f"  [{split_name}] {n_utts} utts | {total_frames:,} frames | {time.time()-t0:.1f}s",
                        flush=True,
                    )
        if batch_items:
            flush_batch(batch_items)
            n_utts += len(batch_items)

        f_mel.close()
        f_f0.close()
        f_uv.close()
        if f_wav is not None:
            f_wav.close()
        for fh in f_enc.values():
            fh.close()
        if f_clean_ssl is not None:
            f_clean_ssl.close()

        print(
            f"[{split_name}] DONE: {n_utts} utts, {total_frames:,} frames ({total_frames*HOP/SR/3600:.2f}h) in {time.time()-t0:.1f}s",
            flush=True,
        )
        return utts_meta, total_frames

    def tar_gen(tars):
        for tp in tars:
            print(f"  Reading shard {tp.name}...", flush=True)
            yield from iter_tar_pairs(tp)

    train_utts, train_frames = process_split("train", tar_gen(train_tars))
    val_utts, val_frames = process_split("val", tar_gen(val_tars))
    real_tr_utts, real_tr_frames = process_split("real_train", iter(real_train_items))
    real_va_utts, real_va_frames = process_split("real_val", iter(real_val_items))

    f0_pool.shutdown(wait=True)

    # Finalize normalized per-speaker embeddings and F0 stats
    speaker_embs = {}
    speaker_f0 = {}
    for spk, s_emb in spk_emb_sum.items():
        v = (s_emb / max(spk_emb_cnt[spk], 1)).astype(np.float32)
        v = v / (np.linalg.norm(v) + 1e-8)
        speaker_embs[spk] = torch.from_numpy(v)
        cnt = spk_lf0_cnt.get(spk, 0)
        if cnt >= 20:
            mu = spk_lf0_sum[spk] / cnt
            var = max(spk_lf0_sq[spk] / cnt - mu * mu, 0.015)
            sd = float(np.sqrt(var))
        else:
            mu, sd = 5.0, 0.22
        speaker_f0[spk] = (float(mu), float(np.clip(sd, 0.10, 0.45)), int(cnt))

    meta_out = {
        "encoders": args.encoders,
        "clean_ssl_encoder": args.clean_ssl_encoder,
        "sr": SR,
        "hop": HOP,
        "left_ctx_ms": LEFT_CTX_MS,
        "right_ctx_ms": RIGHT_CTX_MS,
        "splits": {
            "train": {"utts": train_utts, "total_frames": train_frames},
            "val": {"utts": val_utts, "total_frames": val_frames},
            "real_train": {"utts": real_tr_utts, "total_frames": real_tr_frames},
            "real_val": {"utts": real_va_utts, "total_frames": real_va_frames},
        },
        "speaker_embs": speaker_embs,
        "speaker_f0": speaker_f0,
    }
    torch.save(meta_out, out_dir / "meta.pt")
    print(
        f"\n=== ALL EXTRACTION DONE in {(time.time()-t_global)/60:.1f} min | "
        f"speakers={len(speaker_embs)} | saved {out_dir / 'meta.pt'} ==="
    )


if __name__ == "__main__":
    main()
