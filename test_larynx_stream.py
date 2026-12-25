import argparse
import os
import sys

import numpy as np
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
from stream_larynx import HOP, SR, StreamingArtificialLarynx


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


def main():
    parser = argparse.ArgumentParser(description="Benchmark true causal streaming Software Artificial Larynx")
    parser.add_argument("--input", default=os.path.join(REPO_ROOT, "dataset", "audio_breath_9.wav"))
    parser.add_argument("--output", default=os.path.join(REPO_ROOT, "larynx_stream_output9.wav"))
    parser.add_argument("--mode", default="quality", choices=["quality", "balanced", "fast", "multilingual"])
    parser.add_argument("--voice", default="studio_female", choices=["studio_female", "warm_male"])
    parser.add_argument("--chunk_ms", type=int, default=256)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    print("=" * 64)
    print(" Software Artificial Larynx (软件版人工喉) True Stream Benchmark")
    print("=" * 64)
    print(f"Input  : {args.input}")
    print(f"Output : {args.output}")
    print(f"Config : mode={args.mode}, voice={args.voice}, chunk={args.chunk_ms}ms, codebook_stride={args.stride}")

    larynx = StreamingArtificialLarynx(
        mode=args.mode,
        voice=args.voice,
        codebook_stride=args.stride,
        num_threads=args.threads,
    )
    # Warm-up call to avoid one-time kernel/cache compilation overhead in RTF measurement
    larynx.process_file_streaming(args.input, args.output, chunk_len_ms=args.chunk_ms)
    out_path, rtf, avg_latency = larynx.process_file_streaming(
        args.input, args.output, chunk_len_ms=args.chunk_ms
    )

    y_in, sr_in = sf.read(args.input)
    if y_in.ndim > 1:
        y_in = y_in.mean(axis=1)
    y_out, sr_out = sf.read(out_path)
    expected_len = int(round(len(y_in) * SR / sr_in))
    p95_r, max_r = seam_jump_ratio(y_out, args.chunk_ms)

    print("\n--- Benchmark Results ---")
    print(f"Duration Alignment : in={expected_len/SR:.3f}s, out={len(y_out)/sr_out:.3f}s (diff={len(y_out)-expected_len} smp)")
    print(f"End-to-End RTF     : {rtf:.3f} (Requirement: RTF < 1.0)")
    print(f"Avg Chunk Latency  : {avg_latency:.1f}ms (Chunk Size: {args.chunk_ms}ms)")
    print(f"Seam 2nd-Deriv     : p95={p95_r:.2f}x interior, max={max_r:.2f}x interior")
    print(f"Saved to           : {out_path}")

    assert abs(len(y_out) - expected_len) <= 2, f"Duration mismatch: {len(y_out)} vs {expected_len}"
    assert rtf < 1.0, f"RTF {rtf:.3f} exceeds real-time threshold 1.0!"
    larynx.close()
    print("All real-time causal streaming constraints PASSED!")


if __name__ == "__main__":
    main()
