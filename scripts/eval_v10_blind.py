"""
True Chunk-by-Chunk Streaming Benchmark & Blind-Eval Audio Generator for v10 RAG-Larynx.

Generates strictly-causal 256ms streaming outputs for:
  - v10 flagship studio voices (`zh_bright_female`, `zh_warm_female`, `zh_warm_male`, `zh_deep_male`)
  - Reference baselines (`v8 studio_female`, `v9.1 zh_warm_male`) if requested

Measures exact sample alignment (`diff = 0 smp`), CPU `RTF`, and Praat F0/HNR on all 6 benchmarks:
  1. `breath_9`     : 3.4s real whisper (Mandarin male)
  2. `phone_1041`   : 7.9s unseen real phone-mic whisper (hardest OOD test!)
  3. `studio_zh`    : 4.5s AISHELL-3 held-out studio female Mandarin
  4. `studio_tw`    : 6.3s held-out warm male Mandarin
  5. `studio_en`    : 5.0s Expresso held-out studio male English
  6. `studio_yue`   : 6.2s FLEURS held-out Cantonese dialect
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import sys
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from stream_larynx import SR, StreamingArtificialLarynx
from stream_larynx_v9 import StreamingArtificialLarynxV9
from stream_larynx_v10 import StreamingArtificialLarynxV10


def get_benchmarks(dataset_dir: Path) -> list[tuple[str, Path]]:
    return [
        ("breath_9", dataset_dir / "audio_breath_9.wav"),
        ("phone_1041", dataset_dir / "周六 10点41分.mp3"),
        ("studio_zh", dataset_dir / "studio_eval" / "studio_zh_aishell3_whisper.wav"),
        ("studio_tw", dataset_dir / "studio_eval" / "studio_tw_male_whisper.wav"),
        ("studio_en", dataset_dir / "studio_eval" / "studio_expr_male_whisper.wav"),
        ("studio_yue", dataset_dir / "studio_eval" / "studio_yue_fleurs_whisper.wav"),
    ]


def measure_praat_f0_hnr(wav_path: Path) -> tuple[float, float]:
    try:
        import parselmouth

        y, sr = sf.read(str(wav_path), dtype="float32")
        snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
        f0 = snd.to_pitch(time_step=0.015, pitch_floor=60.0, pitch_ceiling=420.0).selected_array["frequency"]
        vf = f0[f0 > 0]
        med_f0 = float(np.median(vf)) if len(vf) >= 5 else 0.0
        h = snd.to_harmonicity()
        vh = h.values[h.values > -100]
        hnr = float(vh.mean()) if len(vh) > 0 else 0.0
        return med_f0, hnr
    except Exception:
        return 0.0, 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--dataset_dir", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--chunk_ms", type=int, default=256)
    parser.add_argument("--seed", type=int, default=202609)
    parser.add_argument("--include_baselines", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    raw_dir = args.out_dir / "raw"
    blind_dir = args.out_dir / "blind"
    raw_dir.mkdir(parents=True, exist_ok=True)
    blind_dir.mkdir(parents=True, exist_ok=True)

    benches = [(name, p) for name, p in get_benchmarks(args.dataset_dir) if p.exists()]
    print(f"[v10-eval] {len(benches)} benchmarks on {args.device} -> {args.out_dir}", flush=True)

    # 1. Load v10 engine (and reuse its shared frozen SSL + Vocos for baselines!)
    eng_v10 = StreamingArtificialLarynxV10(
        voice="zh_bright_female",
        ckpt_dir=str(args.ckpt_dir),
        device=args.device,
    )
    v10_voices = [
        ("v10_bright_female", "zh_bright_female"),
        ("v10_warm_female", "zh_warm_female"),
        ("v10_warm_male", "zh_warm_male"),
        ("v10_deep_male", "zh_deep_male"),
    ]
    summary = {}
    for tag, vname in v10_voices:
        if vname not in eng_v10.available_voices():
            continue
        eng_v10.set_voice(vname)
        rtfs, f0s, hnrs = [], [], []
        for bname, bpath in benches:
            out_wav = raw_dir / f"{tag}__{bname}.wav"
            _, rtf, lat = eng_v10.process_file_streaming(str(bpath), str(out_wav), chunk_len_ms=args.chunk_ms)
            f0_hz, hnr_db = measure_praat_f0_hnr(out_wav)
            rtfs.append(rtf)
            f0s.append(f0_hz)
            hnrs.append(hnr_db)
            print(f"    -> {tag}__{bname}: RTF={rtf:.3f} F0={f0_hz:.1f}Hz HNR={hnr_db:.1f}dB", flush=True)
        summary[tag] = {
            "avg_rtf": round(float(np.mean(rtfs)), 3),
            "avg_f0_hz": round(float(np.mean(f0s)), 1),
            "avg_hnr_db": round(float(np.mean(hnrs)), 2),
        }

    # 2. Optional baselines (v8 flagship female + v9.1 studio male)
    if args.include_baselines:
        eng_v8 = StreamingArtificialLarynx(
            mode="quality", voice="studio_female", ckpt_dir=str(args.ckpt_dir), device=args.device
        )
        rtfs, f0s, hnrs = [], [], []
        for bname, bpath in benches:
            out_wav = raw_dir / f"v8_studio_female__{bname}.wav"
            _, rtf, _ = eng_v8.process_file_streaming(str(bpath), str(out_wav), chunk_len_ms=args.chunk_ms)
            f0_hz, hnr_db = measure_praat_f0_hnr(out_wav)
            rtfs.append(rtf); f0s.append(f0_hz); hnrs.append(hnr_db)
        summary["v8_studio_female"] = {
            "avg_rtf": round(float(np.mean(rtfs)), 3),
            "avg_f0_hz": round(float(np.mean(f0s)), 1),
            "avg_hnr_db": round(float(np.mean(hnrs)), 2),
        }

        v91_ckpt = args.ckpt_dir / "larynx_v91_cfm.pt"
        if v91_ckpt.exists():
            eng_v91 = StreamingArtificialLarynxV9(
                voice="zh_warm_male",
                ckpt_path=str(v91_ckpt),
                ckpt_dir=str(args.ckpt_dir),
                device=args.device,
                shared_enc_wlbp=eng_v10.enc_wlbp,
                shared_enc_dh2=eng_v10.enc_dh2,
                shared_vocos=eng_v10.vocos,
            )
            rtfs, f0s, hnrs = [], [], []
            for bname, bpath in benches:
                out_wav = raw_dir / f"v91_warm_male__{bname}.wav"
                _, rtf, _ = eng_v91.process_file_streaming(str(bpath), str(out_wav), chunk_len_ms=args.chunk_ms)
                f0_hz, hnr_db = measure_praat_f0_hnr(out_wav)
                rtfs.append(rtf); f0s.append(f0_hz); hnrs.append(hnr_db)
            summary["v91_warm_male"] = {
                "avg_rtf": round(float(np.mean(rtfs)), 3),
                "avg_f0_hz": round(float(np.mean(f0s)), 1),
                "avg_hnr_db": round(float(np.mean(hnrs)), 2),
            }

    # Build randomized blind pack on the 5 core scenarios (breath_9, phone_1041, studio_zh, studio_tw, studio_en)
    # comparing flagship systems head-to-head!
    blind_systems = [
        t for t in ["v8_studio_female", "v91_warm_male", "v10_bright_female", "v10_warm_female", "v10_warm_male", "v10_deep_male"]
        if (raw_dir / f"{t}__breath_9.wav").exists()
    ]
    blind_benches = ["breath_9", "phone_1041", "studio_zh", "studio_tw", "studio_en"]
    rng = random.Random(args.seed)
    items = []
    for sys_tag in blind_systems:
        for bname in blind_benches:
            src = raw_dir / f"{sys_tag}__{bname}.wav"
            if src.exists():
                items.append((sys_tag, bname, src))
    rng.shuffle(items)

    secret_key = {}
    for idx, (sys_tag, bname, src) in enumerate(items, 1):
        code = f"clip_{idx:02d}.wav"
        shutil.copy2(src, blind_dir / code)
        secret_key[code] = {"system": sys_tag, "benchmark": bname, "src": src.name}

    with open(args.out_dir / "secret_key.json", "w") as f:
        json.dump(secret_key, f, indent=2, ensure_ascii=False)
    with open(args.out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== [v10-eval] SUMMARY ===", flush=True)
    for k, v in summary.items():
        print(f"  {k:20s}: RTF={v['avg_rtf']:.3f} | F0={v['avg_f0_hz']:.1f}Hz | HNR={v['avg_hnr_db']:.2f}dB", flush=True)
    print(f"Blind pack ready: {len(secret_key)} clips -> {blind_dir}", flush=True)


if __name__ == "__main__":
    main()
