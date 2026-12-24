"""
Comprehensive Objective & Streaming Benchmark for Software Artificial Larynx (v2 vs v3).

Evaluates:
  - True chunk-by-chunk CPU streaming RTF, avg chunk latency, exact sample diff, seam 2nd-deriv ratio
  - Acoustic quality: Praat HNR, silence RMS, voiced ratio, HF spectral tilt
  - Paired accuracy (when reference normal audio exists): Vocos Mel-L1, F0 Pearson r, UV acc, MCD
  - Optional UTMOS (if torch.hub tarepan/SpeechMOS is available)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import librosa
import numpy as np
import parselmouth
import soundfile as sf
import soxr
import torch
from vocos import Vocos

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
from stream_larynx import HOP, SR, StreamingArtificialLarynx
from stream_larynx_v3 import StreamingArtificialLarynxV3


def seam_jump_ratio(wav: np.ndarray, chunk_ms: int) -> tuple[float, float]:
    hop_s = max(HOP, int(round(chunk_ms * SR / 1000.0)) // HOP * HOP)
    d2 = np.abs(wav[2:] - 2.0 * wav[1:-1] + wav[:-2])
    seams = np.arange(hop_s, len(wav) - 2, hop_s) - 1
    if len(seams) == 0:
        return 0.0, 0.0
    mask = np.ones(len(d2), dtype=bool)
    mask[seams] = False
    p95_r = float(np.percentile(d2[seams], 95)) / (float(np.percentile(d2[mask], 95)) + 1e-6)
    max_r = float(np.max(d2[seams])) / (float(np.max(d2[mask])) + 1e-6)
    return p95_r, max_r


def acoustic_metrics(wav_path: str, ref_path: str | None = None, vocos=None, utmos=None) -> dict:
    y, sr = sf.read(wav_path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = soxr.resample(y, sr, SR).astype(np.float32)

    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=SR)
    harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=60.0)
    hvals = harm.values[0]
    hvals = hvals[hvals > -100]
    hnr = float(np.mean(hvals)) if len(hvals) > 0 else 0.0

    dt = HOP / SR
    n_f = len(y) // HOP
    pitch = snd.to_pitch_ac(time_step=dt, pitch_floor=55, pitch_ceiling=420, silence_threshold=0.03, voicing_threshold=0.35)
    t_grid = np.arange(n_f) * dt + dt * 0.5
    f0 = np.nan_to_num([pitch.get_value_at_time(float(t)) for t in t_grid], nan=0.0).astype(np.float32)
    uv = (f0 > 0).astype(np.float32)

    # Frame RMS & silence RMS (bottom 15% frames)
    rms = np.array([np.sqrt(np.mean(y[i * HOP : (i + 1) * HOP] ** 2) + 1e-12) for i in range(n_f)])
    sil_rms = float(np.percentile(rms, 10)) if len(rms) > 0 else 0.0

    res = {
        "hnr_db": round(hnr, 2),
        "voiced_pct": round(float(uv.mean() * 100), 1),
        "f0_med_hz": round(float(np.median(f0[f0 > 0])), 1) if np.any(f0 > 0) else 0.0,
        "sil_rms": round(sil_rms, 5),
    }

    if utmos is not None:
        y16 = soxr.resample(y, SR, 16000).astype(np.float32)
        with torch.no_grad():
            res["utmos"] = round(float(utmos(torch.from_numpy(y16).unsqueeze(0), 16000).item()), 3)

    if ref_path and os.path.exists(ref_path) and vocos is not None:
        yr, srr = sf.read(ref_path, dtype="float32")
        if yr.ndim > 1:
            yr = yr.mean(axis=1)
        if srr != SR:
            yr = soxr.resample(yr, srr, SR).astype(np.float32)
        n = min(len(y), len(yr))
        y_a, yr_a = y[:n], yr[:n]
        with torch.no_grad():
            my = vocos.feature_extractor(torch.from_numpy(y_a).unsqueeze(0))[0].numpy()
            mr = vocos.feature_extractor(torch.from_numpy(yr_a).unsqueeze(0))[0].numpy()
        T_m = min(my.shape[1], mr.shape[1])
        res["mel_l1"] = round(float(np.mean(np.abs(my[:, :T_m] - mr[:, :T_m]))), 3)

        # MFCC MCD (1..13)
        mfcc_y = librosa.feature.mfcc(y=y_a, sr=SR, n_mfcc=14, hop_length=HOP)[1:]
        mfcc_r = librosa.feature.mfcc(y=yr_a, sr=SR, n_mfcc=14, hop_length=HOP)[1:]
        T_c = min(mfcc_y.shape[1], mfcc_r.shape[1])
        diff = mfcc_y[:, :T_c] - mfcc_r[:, :T_c]
        mcd = float(np.mean(np.sqrt(2.0 * np.sum(diff * diff, axis=0))) * (10.0 / np.log(10.0)) / 10.0)
        res["mcd"] = round(mcd, 2)

        # F0 Pearson r & UV agreement
        snd_r = parselmouth.Sound(yr_a.astype(np.float64), sampling_frequency=SR)
        pr = snd_r.to_pitch_ac(time_step=dt, pitch_floor=55, pitch_ceiling=420, silence_threshold=0.03, voicing_threshold=0.35)
        n_fr = n // HOP
        tg = np.arange(n_fr) * dt + dt * 0.5
        f0_r = np.nan_to_num([pr.get_value_at_time(float(t)) for t in tg], nan=0.0).astype(np.float32)
        f0_y = f0[:n_fr]
        uv_y, uv_r = (f0_y > 0), (f0_r > 0)
        res["uv_acc"] = round(float(np.mean(uv_y == uv_r) * 100), 1)
        both = uv_y & uv_r
        if both.sum() >= 10:
            ly = np.log(f0_y[both])
            lr = np.log(f0_r[both])
            ly -= ly.mean(); lr -= lr.mean()
            r = float(np.sum(ly * lr) / (np.sqrt(np.sum(ly * ly) * np.sum(lr * lr)) + 1e-6))
            res["f0_r"] = round(r, 3)

    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", choices=["v2", "v3"], default="v3")
    parser.add_argument("--mode", default="quality")
    parser.add_argument("--ckpt_path", default=None)
    parser.add_argument("--speaker", default="studio_male_warm")
    parser.add_argument("--pitch_scale", type=float, default=1.0)
    parser.add_argument("--pitch_shift", type=float, default=0.0)
    parser.add_argument("--flow_steps", type=int, default=6)
    parser.add_argument("--flow_cfg", type=float, default=1.35)
    parser.add_argument("--flow_sigma", type=float, default=None)
    parser.add_argument("--chunk_ms", type=int, default=200)
    parser.add_argument("--input_dir", default="/tmp/eval_suite/inputs")
    parser.add_argument("--out_dir", default="/tmp/eval_suite/v3_out")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").eval()
    try:
        utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
    except Exception:
        utmos = None

    if args.engine == "v3":
        larynx = StreamingArtificialLarynxV3(
            mode=args.mode,
            ckpt_path=args.ckpt_path,
            speaker=args.speaker,
            pitch_scale=args.pitch_scale,
            pitch_shift_semitones=args.pitch_shift,
            flow_steps=args.flow_steps,
            flow_cfg=args.flow_cfg,
            flow_sigma=args.flow_sigma,
        )
    else:
        larynx = StreamingArtificialLarynx(mode=args.mode)

    cases = [
        ("real_breath9", "ref_normal9"),
        ("real_ood_1041", None),
        ("real_pair3_test", "ref_pair3_test"),
        ("val_zh_whisper", "val_zh_clean"),
        ("val_dialect_whisper", "val_dialect_clean"),
        ("val_en_whisper", "val_en_clean"),
    ]

    # Warm-up run
    w_in = os.path.join(args.input_dir, "real_breath9.wav")
    larynx.process_file_streaming(w_in, os.path.join(args.out_dir, "_warmup.wav"), chunk_len_ms=args.chunk_ms)

    summary = {}
    for name, ref_name in cases:
        inp = os.path.join(args.input_dir, f"{name}.wav")
        out = os.path.join(args.out_dir, f"{name}.wav")
        ref = os.path.join(args.input_dir, f"{ref_name}.wav") if ref_name else None
        _, rtf, avg_lat = larynx.process_file_streaming(inp, out, chunk_len_ms=args.chunk_ms)
        yi, sri = sf.read(inp)
        if yi.ndim > 1:
            yi = yi.mean(axis=1)
        yo, sro = sf.read(out)
        exp_len = int(round(len(yi) * SR / sri))
        p95, mx = seam_jump_ratio(yo, args.chunk_ms)
        m = acoustic_metrics(out, ref, vocos=vocos, utmos=utmos)
        m.update({
            "rtf": round(rtf, 3),
            "avg_lat_ms": round(avg_lat, 1),
            "sample_diff": int(len(yo) - exp_len),
            "seam_p95": round(p95, 2),
            "seam_max": round(mx, 2),
        })
        summary[name] = m
        print(f"  [{name:20s}] {json.dumps(m)}", flush=True)

    larynx.close()
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved metrics to {os.path.join(args.out_dir, 'metrics.json')}")


if __name__ == "__main__":
    main()
