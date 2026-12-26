"""
True Chunk-by-Chunk Streaming Benchmark & Blind-Eval Audio Generator for v9 Multi-Speaker Causal CFM.

Runs `StreamingArtificialLarynxV9` (`256ms` true streaming chunks) across:
  - Curated dataset studio male (`zh_warm_male` / `zh_deep_male`)
  - Curated dataset studio female (`zh_bright_female` / `zh_warm_female`)
  - Scheme-C adaptive input-voice matching (`auto_match`)
  - Stage-1B pure OT-CFM vs Stage-2 Frozen-Vocos Perceptual+Speaker+GAN CFM ablation

On 6 held-out cross-speaker / cross-lingual / real-whisper benchmarks:
  1. `breath_9`     : 3.4s real whisper (Mandarin male)
  2. `phone_1041`   : 7.9s unseen real phone-mic whisper
  3. `studio_zh`    : 4.5s AISHELL-3 held-out studio female Mandarin
  4. `studio_tw`    : 6.3s held-out warm male Mandarin
  5. `studio_en`    : 5.0s Expresso held-out studio male English
  6. `studio_yue`   : 6.2s FLEURS held-out Cantonese dialect
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore")

import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from stream_larynx_v9 import StreamingArtificialLarynxV9


def get_benchmarks(dataset_dir: Path) -> list[tuple[str, Path]]:
    return [
        ("breath_9", dataset_dir / "audio_breath_9.wav"),
        ("phone_1041", dataset_dir / "周六 10点41分.mp3"),
        ("studio_zh", dataset_dir / "studio_eval" / "studio_zh_aishell3_whisper.wav"),
        ("studio_tw", dataset_dir / "studio_eval" / "studio_tw_male_whisper.wav"),
        ("studio_en", dataset_dir / "studio_eval" / "studio_expr_male_whisper.wav"),
        ("studio_yue", dataset_dir / "studio_eval" / "studio_yue_fleurs_whisper.wav"),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_s2", type=Path, required=True)
    parser.add_argument("--ckpt_s1b", type=Path, default=None)
    parser.add_argument("--voice_bank", type=Path, required=True)
    parser.add_argument("--dataset_dir", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--chunk_ms", type=int, default=256)
    parser.add_argument("--n_steps", type=int, default=4)
    parser.add_argument("--cfg_scale", type=float, default=1.35)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    benches = [(name, p) for name, p in get_benchmarks(args.dataset_dir) if p.exists()]
    print(f"[v9-eval] {len(benches)} benchmarks on {args.device} -> {args.out_dir}", flush=True)

    # 1. Stage-2 unified v9 checkpoint across curated studio male, studio female, and auto_match
    eng_s2 = StreamingArtificialLarynxV9(
        voice="zh_warm_male",
        ckpt_path=str(args.ckpt_s2),
        voice_bank_path=str(args.voice_bank),
        n_steps=args.n_steps,
        cfg_scale=args.cfg_scale,
        device=args.device,
    )
    voices_to_test = [
        ("v9s2_male", "zh_warm_male" if "zh_warm_male" in eng_s2.voice_bank else "zh_deep_male"),
        ("v9s2_deepmale", "zh_deep_male" if "zh_deep_male" in eng_s2.voice_bank else "zh_warm_male"),
        ("v9s2_female", "zh_bright_female" if "zh_bright_female" in eng_s2.voice_bank else "zh_warm_female"),
        ("v9s2_auto", "auto_match"),
    ]
    seen = set()
    for tag, vname in voices_to_test:
        if (tag != "v9s2_auto") and vname in seen:
            continue
        seen.add(vname)
        eng_s2.set_voice(vname)
        for bname, bpath in benches:
            out_wav = args.out_dir / f"{tag}__{bname}.wav"
            eng_s2.process_file_streaming(str(bpath), str(out_wav), chunk_len_ms=args.chunk_ms)

    # 2. Optional Stage-1B pure OT-CFM ablation (male & female)
    if args.ckpt_s1b and args.ckpt_s1b.exists():
        eng_s1 = StreamingArtificialLarynxV9(
            voice="zh_warm_male",
            ckpt_path=str(args.ckpt_s1b),
            voice_bank_path=str(args.voice_bank),
            n_steps=args.n_steps,
            cfg_scale=args.cfg_scale,
            device=args.device,
        )
        for tag, vname in [("v9s1b_male", "zh_warm_male"), ("v9s1b_female", "zh_bright_female")]:
            eng_s1.set_voice(vname)
            for bname, bpath in benches:
                out_wav = args.out_dir / f"{tag}__{bname}.wav"
                eng_s1.process_file_streaming(str(bpath), str(out_wav), chunk_len_ms=args.chunk_ms)

    print("[v9-eval] ALL BENCHMARK WAVS GENERATED!", flush=True)


if __name__ == "__main__":
    main()
