"""
Integrity & Acoustic Quality Auditor for the Pseudo-Whisper WebDataset Shards.

Checks:
  1. SHA-256 verification of every `.tar` shard against `dataset_summary.json`.
  2. Structural completeness: every pair has `.clean.flac`, `.whisper.flac`, `.json`.
  3. Zero speaker leakage between train/val for speaker-disjoint corpora (AISHELL-3, KeSpeech, LibriTTS-R, VCTK).
  4. Zero `whisper` style leakage in Expresso clean targets.
  5. Stratified acoustic verification on decoded FLAC pairs:
       - Exact 24 kHz sample rate and 0-sample alignment (`len(clean) == len(whisper)`).
       - Finite non-silent waveforms with no clipping.
       - Whisper spectral tilt shift (higher high-freq ratio > 1 kHz vs clean) & F0 suppression.
  6. Exports a few representative `.wav` comparison clips for manual listening (`view_file`).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import tarfile

import numpy as np
import pyworld as pw
import soundfile as sf


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def high_freq_ratio(y: np.ndarray, sr: int = 24000, cutoff_hz: float = 1000.0) -> float:
    spec = np.abs(np.fft.rfft(y)) ** 2
    freqs = np.fft.rfftfreq(len(y), 1.0 / sr)
    tot = float(np.sum(spec)) + 1e-12
    return float(np.sum(spec[freqs >= cutoff_hz]) / tot)


def main():
    parser = argparse.ArgumentParser(description="Verify pseudo-whisper dataset shards and acoustic quality.")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--audit_samples", type=int, default=60)
    parser.add_argument("--export_listen_dir", type=str, default="")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    summary = json.loads((data_dir / "dataset_summary.json").read_text())
    manifest = [json.loads(line) for line in (data_dir / "manifest.jsonl").read_text().splitlines() if line.strip()]

    print(f"Checking dataset: {summary['dataset_name']} ({summary['total_pairs']} pairs, {summary['total_duration_hours']}h)")
    assert len(manifest) == summary["total_pairs"], f"Manifest mismatch: {len(manifest)} vs {summary['total_pairs']}"

    # 1. Verify SHA-256 and structural completeness of every shard
    total_tar_pairs = 0
    for sh in summary["shards"]:
        p = data_dir / sh["filename"]
        assert p.exists(), f"Missing shard: {p}"
        actual_sha = sha256_file(p)
        assert actual_sha == sh["sha256"], f"SHA mismatch for {sh['filename']}"
        seen = defaultdict(set)
        with tarfile.open(p, "r") as tf:
            for m in tf.getmembers():
                if m.name.endswith(".clean.flac"):
                    seen[m.name[:-11]].add("clean")
                elif m.name.endswith(".whisper.flac"):
                    seen[m.name[:-13]].add("whisper")
                elif m.name.endswith(".json"):
                    seen[m.name[:-5]].add("json")
        bad = [u for u, parts in seen.items() if parts != {"clean", "whisper", "json"}]
        assert not bad, f"Incomplete pairs in {sh['filename']}: {bad[:5]}"
        assert len(seen) == sh["num_pairs"], f"Pair count mismatch in {sh['filename']}"
        total_tar_pairs += len(seen)
    assert total_tar_pairs == len(manifest), f"Total tar pairs {total_tar_pairs} != manifest {len(manifest)}"
    print(f"  [OK] All {len(summary['shards'])} shards passed SHA-256 & 3-file completeness ({total_tar_pairs} pairs)")

    # 2. Check speaker-disjointness for speaker-disjoint sources
    disjoint_sources = {
        "MatrixStudio/AISHELL-3",
        "TwinkStart/KeSpeech",
        "parler-tts/libritts_r_filtered",
        "sanchit-gandhi/vctk",
    }
    spk_splits = defaultdict(set)
    for r in manifest:
        if r["source"] in disjoint_sources:
            spk_splits[(r["source"], r["speaker_id"])].add(r["split"])
        if r["source"] == "ylacombe/expresso":
            assert "whisper" not in r["dialect_or_style"].lower(), f"Whisper leaked into Expresso clean: {r}"
    leaks = [k for k, v in spk_splits.items() if len(v) > 1]
    assert not leaks, f"Speaker leakage detected across train/val: {leaks[:10]}"
    print(f"  [OK] Zero train/val speaker leakage across {len(spk_splits)} speakers in disjoint corpora; zero Expresso whisper leaks")

    # 3. Stratified acoustic decode audit
    rng = random.Random(42)
    by_shard = defaultdict(list)
    for r in manifest:
        by_shard[r["shard"]].append(r)

    per_shard_pick = max(1, args.audit_samples // max(1, len(by_shard)))
    audit_uids = defaultdict(set)
    for sname, recs in by_shard.items():
        picks = rng.sample(recs, min(per_shard_pick, len(recs)))
        for r in picks:
            audit_uids[sname].add(r["uid"])

    clean_hf_ratios, whisp_hf_ratios = [], []
    clean_v_ratios, whisp_v_ratios = [], []
    mode_counts = Counter()
    listen_dir = Path(args.export_listen_dir) if args.export_listen_dir else None
    if listen_dir:
        listen_dir.mkdir(parents=True, exist_ok=True)
    exported_modes = set()

    for sname, target_uids in audit_uids.items():
        buf = defaultdict(dict)
        with tarfile.open(data_dir / sname, "r") as tf:
            for m in tf.getmembers():
                uid = None
                if m.name.endswith(".clean.flac"):
                    uid = m.name[:-11]
                    if uid in target_uids:
                        buf[uid]["clean"] = tf.extractfile(m).read()
                elif m.name.endswith(".whisper.flac"):
                    uid = m.name[:-13]
                    if uid in target_uids:
                        buf[uid]["whisper"] = tf.extractfile(m).read()
                elif m.name.endswith(".json"):
                    uid = m.name[:-5]
                    if uid in target_uids:
                        buf[uid]["meta"] = json.loads(tf.extractfile(m).read().decode("utf-8"))

        for uid, entry in buf.items():
            yc, src = sf.read(io.BytesIO(entry["clean"]), dtype="float32")
            yw, srw = sf.read(io.BytesIO(entry["whisper"]), dtype="float32")
            meta = entry["meta"]
            assert src == 24000 and srw == 24000, f"Bad SR for {uid}: {src}, {srw}"
            assert len(yc) == len(yw) == meta["n_samples"], f"Length mismatch for {uid}"
            assert np.all(np.isfinite(yc)) and np.all(np.isfinite(yw)), f"Non-finite audio for {uid}"
            assert np.max(np.abs(yc)) <= 0.999 and np.max(np.abs(yw)) <= 0.999, f"Clipped audio for {uid}"

            clean_hf_ratios.append(high_freq_ratio(yc))
            whisp_hf_ratios.append(high_freq_ratio(yw))
            f0c, _ = pw.dio(yc.astype(np.float64), 24000, frame_period=10.0)
            f0w, _ = pw.dio(yw.astype(np.float64), 24000, frame_period=10.0)
            clean_v_ratios.append(float(np.mean(f0c > 1.0)))
            whisp_v_ratios.append(float(np.mean(f0w > 1.0)))
            mode_counts[meta["synth_mode"]] += 1

            key = (meta["domain"], meta["synth_mode"])
            if listen_dir and len(exported_modes) < 6 and key not in exported_modes:
                exported_modes.add(key)
                tag = f"{len(exported_modes):02d}_{meta['domain']}_{meta['language']}_{meta['synth_mode']}"
                sf.write(listen_dir / f"{tag}_clean.wav", yc, 24000)
                sf.write(listen_dir / f"{tag}_whisper.wav", yw, 24000)

    print(f"  [OK] Decoded & audited {len(clean_hf_ratios)} FLAC pairs (0-sample exact alignment, 24 kHz, finite, unclipped)")
    print(f"       Clean   mean HF(>1kHz)={np.mean(clean_hf_ratios):.3f}, mean voiced_ratio={np.mean(clean_v_ratios):.3f}")
    print(f"       Whisper mean HF(>1kHz)={np.mean(whisp_hf_ratios):.3f}, mean voiced_ratio={np.mean(whisp_v_ratios):.3f}")
    print(f"       Audited modes: {dict(mode_counts)}")
    assert np.mean(whisp_hf_ratios) > np.mean(clean_hf_ratios), "Expected whisper to have stronger high-freq tilt!"
    assert np.mean(whisp_v_ratios) < np.mean(clean_v_ratios) * 0.5, "Expected whisper to suppress periodic voicing!"
    if listen_dir:
        print(f"  [OK] Exported {len(exported_modes)} listening pairs to {listen_dir}")


if __name__ == "__main__":
    main()
