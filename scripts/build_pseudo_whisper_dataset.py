"""
Large-Scale Multilingual & Multi-Dialect Pseudo-Whisper Dataset Builder (v1).

Builds a physically-calibrated, 0ms-aligned (pseudo-whisper, real-normal) paired
audio dataset in WebDataset-style lossless FLAC `.tar` shards (1,000 pairs/shard)
for Stage-1 pre-training of the Software Artificial Larynx (Audio -> Audio).

Design:
  - Target scale : 12,000 pairs (~15 hours, ~5.0M Vocos 24kHz frames, ~100x real set)
  - Split        : 11,000 train (train_0000..train_0010.tar) + 1,000 val (val_0000.tar)
  - Synthesis mix: 40% world_whisper + 40% lpc_whisper + 20% phone_whisper
                   with physically bounded per-utterance domain randomization.
  - Coverage     : Mandarin studio (AISHELL-3), 8 Chinese dialects (KeSpeech),
                   Shanghainese (Wu), Hong Kong Cantonese, Taiwan Mandarin,
                   English studio (LibriTTS-R), Multi-Accent English (VCTK),
                   Expressive/Emotional speech (Expresso, excl. whisper),
                   and Cross-Lingual (Japanese, Korean, French, Spanish, German).

Usage:
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
        python scripts/build_pseudo_whisper_dataset.py --out_dir /home/antigravity/pseudo_whisper_v1
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import sys
import tarfile
import time
import urllib.request
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
warnings.filterwarnings("ignore")

import librosa
import numpy as np
import pyarrow.parquet as pq
import pyworld as pw
import soundfile as sf
import soxr

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from pseudo_whisper import SR, synth_random_whisper

MIN_DUR_S = 1.5
MAX_DUR_S = 16.0
PAD_SILENCE_S = 0.15
MIN_RMS = 0.008
MIN_VOICED_RATIO = 0.20
TARGET_CLEAN_RMS = 0.10  # -20 dBFS studio clean level
MAX_CLEAN_PEAK = 0.89

MODE_CYCLE = [
    "world_whisper",
    "world_whisper",
    "lpc_whisper",
    "lpc_whisper",
    "phone_whisper",
]


def choose_mode(idx: int, rng: random.Random) -> str:
    """Exact 40/40/20 stratified mode assignment (deterministically permuted per 5-item block)."""
    block_idx = idx // 5
    pos = idx % 5
    perm = list(MODE_CYCLE)
    random.Random(block_idx * 9973 + 17).shuffle(perm)
    return perm[pos]


def get_hf_parquet_files(dataset: str, config: str | None = None, split: str | None = None) -> list[dict]:
    url = f"https://datasets-server.huggingface.co/parquet?dataset={dataset}"
    req = urllib.request.Request(url, headers={"User-Agent": "larynx-dataset-builder/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode())
            pfs = data.get("parquet_files", [])
            if config is not None:
                pfs = [p for p in pfs if p.get("config") == config]
            if split is not None:
                pfs = [p for p in pfs if p.get("split") == split]
            return pfs
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    return []


def download_file(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "larynx-dataset-builder/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f, length=1024 * 1024)
            tmp.replace(dst)
            return dst
        except Exception as e:
            if tmp.exists():
                tmp.unlink()
            if attempt == 3:
                raise RuntimeError(f"Failed downloading {url}: {e}") from e
            time.sleep(3.0 * (attempt + 1))
    return dst


def pick_even_indices(n_total: int, n_pick: int) -> list[int]:
    if n_pick >= n_total:
        return list(range(n_total))
    if n_pick <= 1:
        return [0]
    return sorted({int(round(i * (n_total - 1) / (n_pick - 1))) for i in range(n_pick)})


def _worker_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMBA_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")
    # Warm up librosa.lpc numba JIT once per worker process
    dummy = np.random.default_rng(0).standard_normal(600).astype(np.float64)
    try:
        librosa.lpc(dummy, order=24)
    except Exception:
        pass


def process_one_sample(job: dict) -> tuple[bool, dict | str]:
    """
    Worker function: decodes raw audio bytes, cleans & validates voiced speech,
    synthesizes 0ms-aligned domain-randomized pseudo-whisper, and returns lossless FLAC bytes + metadata.
    """
    try:
        raw_bytes = job["audio_bytes"]
        if not raw_bytes:
            return False, "empty_bytes"

        y, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if len(y) == 0 or not np.all(np.isfinite(y)):
            return False, "non_finite_or_empty"

        # Fast pre-trim duration sanity check (avoid wasting resample time on 0.3s clicks)
        raw_dur = len(y) / float(orig_sr)
        if raw_dur < MIN_DUR_S * 0.85:
            return False, "too_short_raw"

        if orig_sr != SR:
            y = soxr.resample(y, int(orig_sr), SR, quality="HQ").astype(np.float32)

        # Trim excessive silence while preserving natural 150ms onset/offset margins
        _, (i0, i1) = librosa.effects.trim(y, top_db=35, frame_length=1024, hop_length=256)
        pad = int(PAD_SILENCE_S * SR)
        i0 = max(0, int(i0) - pad)
        i1 = min(len(y), int(i1) + pad)
        y = y[i0:i1]

        # Cap extreme length gracefully at MAX_DUR_S on a zero-crossing / natural end
        max_len = int(MAX_DUR_S * SR)
        if len(y) > max_len:
            return False, "too_long"

        dur_s = len(y) / float(SR)
        if dur_s < MIN_DUR_S:
            return False, "too_short_trimmed"

        rms = float(np.sqrt(np.mean(y ** 2)))
        peak = float(np.max(np.abs(y)))
        if rms < MIN_RMS or peak < 0.03:
            return False, "too_quiet"

        # Normalize clean target to consistent -20 dBFS studio level (no clipping)
        scale = min(TARGET_CLEAN_RMS / (rms + 1e-8), MAX_CLEAN_PEAK / (peak + 1e-8))
        y_clean = (y * scale).astype(np.float32)

        # Verify target is genuinely voiced normal speech (reject noise/accidental whisper)
        f0_chk, _ = pw.dio(y_clean.astype(np.float64), SR, frame_period=10.0)
        voiced_ratio = float(np.mean(f0_chk > 1.0)) if len(f0_chk) > 0 else 0.0
        if voiced_ratio < MIN_VOICED_RATIO:
            return False, f"low_voicing({voiced_ratio:.2f})"

        # Synthesize 0ms-aligned physically calibrated pseudo-whisper
        mode = job["synth_mode"]
        seed = job["seed"]
        y_whisper, synth_params = synth_random_whisper(y_clean, mode=mode, seed=seed, sr=SR)

        if len(y_whisper) != len(y_clean) or not np.all(np.isfinite(y_whisper)):
            return False, "synth_invalid"
        w_rms = float(np.sqrt(np.mean(y_whisper ** 2)))
        if w_rms < 0.003:
            return False, "synth_silent"

        # Encode both to lossless 24kHz mono 16-bit FLAC
        buf_c = io.BytesIO()
        sf.write(buf_c, y_clean, SR, format="FLAC", subtype="PCM_16")
        clean_flac = buf_c.getvalue()

        buf_w = io.BytesIO()
        sf.write(buf_w, y_whisper, SR, format="FLAC", subtype="PCM_16")
        whisper_flac = buf_w.getvalue()

        meta = {
            "uid": job["uid"],
            "split": job["split"],
            "source": job["source"],
            "domain": job["domain"],
            "language": job["language"],
            "dialect_or_style": job["dialect_or_style"],
            "speaker_id": job["speaker_id"],
            "orig_sr": int(orig_sr),
            "sr": SR,
            "n_samples": int(len(y_clean)),
            "duration_s": round(dur_s, 4),
            "voiced_ratio": round(voiced_ratio, 4),
            "clean_rms": round(float(np.sqrt(np.mean(y_clean ** 2))), 5),
            "whisper_rms": round(w_rms, 5),
            "synth_mode": mode,
            "synth_params": synth_params,
        }
        return True, {
            "meta": meta,
            "clean_flac": clean_flac,
            "whisper_flac": whisper_flac,
        }
    except Exception as e:
        return False, f"exc:{type(e).__name__}:{e}"


def write_sample_to_tar(tf: tarfile.TarFile, uid: str, clean_flac: bytes, whisper_flac: bytes, meta: dict):
    meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    for suffix, data in [
        (".clean.flac", clean_flac),
        (".whisper.flac", whisper_flac),
        (".json", meta_bytes),
    ]:
        ti = tarfile.TarInfo(name=f"{uid}{suffix}")
        ti.size = len(data)
        ti.mtime = 1766534400  # deterministic mtime
        tf.addfile(ti, io.BytesIO(data))


def extract_rows_from_parquet(pq_path: Path, columns: list[str] | None = None):
    pf = pq.ParquetFile(pq_path)
    avail = set(pf.schema_arrow.names)
    use_cols = [c for c in columns if c in avail] if columns else None
    for batch in pf.iter_batches(batch_size=256, columns=use_cols):
        d = batch.to_pydict()
        n = len(next(iter(d.values())))
        for i in range(n):
            yield {k: d[k][i] for k in d}


def run_source_stage(
    stage_name: str,
    candidate_iter_fn,
    target_train: int,
    target_val: int,
    staging_dir: Path,
    executor: ProcessPoolExecutor,
    base_seed: int,
) -> Path:
    """
    Collects candidate jobs from a source corpus, synthesizes in parallel until exact
    (target_train, target_val) quotas are filled, and writes a resumable staging tar.
    """
    stage_tar = staging_dir / f"stage_{stage_name}.tar"
    stage_done = staging_dir / f"stage_{stage_name}.done.json"
    if stage_done.exists() and stage_tar.exists():
        info = json.loads(stage_done.read_text())
        print(
            f"[RESUME] {stage_name}: already done ({info['train']} train, {info['val']} val, {info['hours']:.2f}h)",
            flush=True,
        )
        return stage_tar

    t0 = time.time()
    rng = random.Random(base_seed)
    got = {"train": 0, "val": 0}
    targets = {"train": target_train, "val": target_val}
    reject_counts = Counter()
    total_dur = 0.0
    seq_idx = 0

    tmp_tar = staging_dir / f"stage_{stage_name}.tar.part"
    with tarfile.open(tmp_tar, "w") as tf:
        batch_jobs = []
        BATCH_SIZE = 32

        def flush_batch(jobs):
            nonlocal total_dur
            if not jobs:
                return
            for ok, res in executor.map(process_one_sample, jobs):
                if not ok:
                    reject_counts[str(res).split(":")[0]] += 1
                    continue
                sp = res["meta"]["split"]
                if got[sp] >= targets[sp]:
                    continue
                write_sample_to_tar(
                    tf,
                    res["meta"]["uid"],
                    res["clean_flac"],
                    res["whisper_flac"],
                    res["meta"],
                )
                got[sp] += 1
                total_dur += res["meta"]["duration_s"]

        for cand in candidate_iter_fn():
            sp = cand["split"]
            if got["train"] >= targets["train"] and got["val"] >= targets["val"]:
                break
            if got[sp] >= targets[sp]:
                continue

            seq_idx += 1
            mode = choose_mode(seq_idx, rng)
            cand["synth_mode"] = mode
            cand["seed"] = base_seed * 100000 + seq_idx
            cand["uid"] = f"{stage_name}_{sp[0]}{seq_idx:06d}"
            batch_jobs.append(cand)

            remaining = (targets["train"] - got["train"]) + (targets["val"] - got["val"])
            eff_batch = min(BATCH_SIZE, max(4, remaining))
            if len(batch_jobs) >= eff_batch:
                flush_batch(batch_jobs)
                batch_jobs = []
                if (got["train"] + got["val"]) % 200 < eff_batch:
                    elapsed = time.time() - t0
                    print(
                        f"  [{stage_name}] train={got['train']}/{target_train} val={got['val']}/{target_val} "
                        f"dur={total_dur/3600:.2f}h elapsed={elapsed:.0f}s",
                        flush=True,
                    )

        flush_batch(batch_jobs)

    tmp_tar.replace(stage_tar)
    elapsed = time.time() - t0
    done_info = {
        "stage": stage_name,
        "train": got["train"],
        "val": got["val"],
        "hours": round(total_dur / 3600.0, 4),
        "elapsed_s": round(elapsed, 1),
        "rejects": dict(reject_counts.most_common(8)),
    }
    stage_done.write_text(json.dumps(done_info, indent=2))
    print(
        f"[DONE] {stage_name}: train={got['train']}/{target_train}, val={got['val']}/{target_val}, "
        f"{total_dur/3600:.2f}h in {elapsed:.1f}s (rejects={dict(reject_counts.most_common(5))})",
        flush=True,
    )
    return stage_tar


# ==============================================================================
# Per-Corpus Streaming Candidate Generators
# ==============================================================================


def iter_aishell3(pq_cache: Path, n_train: int, n_val: int, seed: int, shard_half: str = "all"):
    """Mandarin Chinese 44.1kHz multi-speaker studio (train/test speaker-disjoint)."""
    rng = random.Random(seed)
    tr_pfs = get_hf_parquet_files("MatrixStudio/AISHELL-3", "default", "train")
    te_pfs = get_hf_parquet_files("MatrixStudio/AISHELL-3", "default", "test")

    # Spread across 10 evenly spaced train shards (~40-60 M/F speakers) + 2 test shards for val
    tr_all = [tr_pfs[i] for i in pick_even_indices(len(tr_pfs), 10)]
    te_all = [te_pfs[i] for i in pick_even_indices(len(te_pfs), 2)]
    if shard_half == "a":
        tr_sel, te_sel = tr_all[:5], te_all[:1]
    elif shard_half == "b":
        tr_sel, te_sel = tr_all[5:], te_all[1:]
    else:
        tr_sel, te_sel = tr_all, te_all

    # Cap per shard close to quota/n_shards so ALL shards contribute evenly
    per_shard_train = int(n_train / len(tr_sel) * 1.15) + 35
    per_shard_val = int(n_val / len(te_sel) * 1.25) + 35

    for split_name, sel_list, per_shard in [("val", te_sel, per_shard_val), ("train", tr_sel, per_shard_train)]:
        for s_idx, pf in enumerate(sel_list):
            local_pq = download_file(pf["url"], pq_cache / "aishell3" / f"{split_name}_{pf['filename']}")
            rows = list(extract_rows_from_parquet(local_pq, ["audio"]))
            rng.shuffle(rows)
            yielded = 0
            for r in rows:
                a = r.get("audio") or {}
                b = a.get("bytes")
                p = str(a.get("path") or "")
                spk = Path(p).stem[:7] if Path(p).stem.startswith("SSB") else f"aishell3_{split_name}_s{s_idx}"
                yield {
                    "audio_bytes": b,
                    "split": split_name,
                    "source": "MatrixStudio/AISHELL-3",
                    "domain": "mandarin_studio",
                    "language": "zh-CN",
                    "dialect_or_style": "mandarin_studio",
                    "speaker_id": spk,
                }
                yielded += 1
                if yielded >= per_shard:
                    break
            local_pq.unlink(missing_ok=True)


def iter_kespeech(pq_cache: Path, n_train: int, n_val: int, seed: int):
    """Chinese 8 major dialects + Mandarin (KeSpeech, balanced per dialect & speaker-disjoint val)."""
    rng = random.Random(seed)
    pfs = get_hf_parquet_files("TwinkStart/KeSpeech", "default", "test")
    sel = [pfs[i] for i in pick_even_indices(len(pfs), min(6, len(pfs)))]

    spk_to_split = {}
    dialect_counts = Counter()
    spk_counts = Counter()
    max_per_dialect = max(340, int((n_train + n_val) / 5.5))
    max_per_spk = 45

    for s_idx, pf in enumerate(sel):
        local_pq = download_file(pf["url"], pq_cache / "kespeech" / pf["filename"])
        rows = list(extract_rows_from_parquet(local_pq, ["audio", "ID", "Dialect"]))
        rng.shuffle(rows)
        for r in rows:
            a = r.get("audio") or {}
            raw_id = str(r.get("ID") or f"ks_{s_idx}")
            spk = raw_id.split("_")[0]
            dialect = str(r.get("Dialect") or "Mandarin").strip()
            if dialect_counts[dialect] >= max_per_dialect or spk_counts[spk] >= max_per_spk:
                continue
            if spk not in spk_to_split:
                # Deterministic ~11% speaker-disjoint holdout for val
                h = int(hashlib.md5(spk.encode()).hexdigest()[:8], 16) % 100
                spk_to_split[spk] = "val" if h < 11 else "train"
            dialect_counts[dialect] += 1
            spk_counts[spk] += 1
            yield {
                "audio_bytes": a.get("bytes"),
                "split": spk_to_split[spk],
                "source": "TwinkStart/KeSpeech",
                "domain": "chinese_dialect",
                "language": "zh-dialect",
                "dialect_or_style": f"kespeech_{dialect.lower()}",
                "speaker_id": f"ks_{spk}",
            }
        local_pq.unlink(missing_ok=True)


def iter_shanghainese(pq_cache: Path, n_train: int, n_val: int, seed: int):
    """Wu / Shanghainese studio speech (44.1kHz)."""
    rng = random.Random(seed)
    pfs = get_hf_parquet_files("CjangCjengh/shanghainese_tts", "default", "train")
    local_pq = download_file(pfs[0]["url"], pq_cache / "shanghainese" / pfs[0]["filename"])
    rows = list(extract_rows_from_parquet(local_pq, ["audio"]))
    rng.shuffle(rows)
    val_cut = max(int(n_val * 2.0), 80)
    for idx, r in enumerate(rows):
        a = r.get("audio") or {}
        yield {
            "audio_bytes": a.get("bytes"),
            "split": "val" if idx < val_cut else "train",
            "source": "CjangCjengh/shanghainese_tts",
            "domain": "chinese_dialect",
            "language": "wuu",
            "dialect_or_style": "shanghainese_wu",
            "speaker_id": "sh_tts",
        }
    local_pq.unlink(missing_ok=True)


def iter_taiwan_mandarin(pq_cache: Path, n_train: int, n_val: int, seed: int):
    """Taiwan Mandarin 24kHz (interleaved 50/50 male & female across train and val)."""
    rng = random.Random(seed)
    gender_rows = {}
    local_pqs = []
    for gender in ("male", "female"):
        pfs = get_hf_parquet_files("justin0711/taiwan-mandarin-tts-24k", "default", gender)
        local_pq = download_file(pfs[0]["url"], pq_cache / "tw_mandarin" / f"{gender}_{pfs[0]['filename']}")
        local_pqs.append(local_pq)
        rows = list(extract_rows_from_parquet(local_pq, ["audio"]))
        rng.shuffle(rows)
        gender_rows[gender] = rows

    n_max = min(len(gender_rows["male"]), len(gender_rows["female"]))
    val_cut = max(int((n_val / 2) * 1.8), 35)
    for idx in range(n_max):
        sp = "val" if idx < val_cut else "train"
        for gender in ("male", "female"):
            a = gender_rows[gender][idx].get("audio") or {}
            yield {
                "audio_bytes": a.get("bytes"),
                "split": sp,
                "source": "justin0711/taiwan-mandarin-tts-24k",
                "domain": "chinese_dialect",
                "language": "zh-TW",
                "dialect_or_style": f"taiwan_mandarin_{gender}",
                "speaker_id": f"tw_{gender}",
            }
    for p in local_pqs:
        p.unlink(missing_ok=True)


def iter_fleurs_lang(pq_cache: Path, lang_cfg: str, lang_tag: str, domain: str, n_train: int, n_val: int, seed: int):
    """FLEURS multilingual clean speech (train + validation speaker-disjoint splits)."""
    rng = random.Random(seed)
    tr_pfs = get_hf_parquet_files("google/fleurs", lang_cfg, "train")
    va_pfs = get_hf_parquet_files("google/fleurs", lang_cfg, "validation")

    for split_name, pfs in [("val", va_pfs[:1]), ("train", tr_pfs[:1])]:
        if not pfs:
            continue
        local_pq = download_file(pfs[0]["url"], pq_cache / f"fleurs_{lang_cfg}" / f"{split_name}_{pfs[0]['filename']}")
        rows = list(extract_rows_from_parquet(local_pq, ["audio", "id", "gender"]))
        rng.shuffle(rows)
        for r in rows:
            a = r.get("audio") or {}
            g = r.get("gender", "")
            yield {
                "audio_bytes": a.get("bytes"),
                "split": split_name,
                "source": f"google/fleurs:{lang_cfg}",
                "domain": domain,
                "language": lang_tag,
                "dialect_or_style": f"fleurs_{lang_cfg}",
                "speaker_id": f"fleurs_{lang_cfg}_{r.get('id', 'u')}_g{g}",
            }
        local_pq.unlink(missing_ok=True)


def iter_libritts_r(pq_cache: Path, n_train: int, n_val: int, seed: int, shard_half: str = "all"):
    """LibriTTS-R 24kHz restored clean English (train.clean.100 vs dev.clean speaker-disjoint)."""
    rng = random.Random(seed)
    tr_pfs = get_hf_parquet_files("parler-tts/libritts_r_filtered", "clean", "train.clean.100")
    va_pfs = get_hf_parquet_files("parler-tts/libritts_r_filtered", "clean", "dev.clean")

    tr_all = [tr_pfs[i] for i in pick_even_indices(len(tr_pfs), 6)]
    va_all = [va_pfs[i] for i in pick_even_indices(len(va_pfs), 2)]
    if shard_half == "a":
        tr_sel, va_sel = tr_all[:3], va_all[:1]
    elif shard_half == "b":
        tr_sel, va_sel = tr_all[3:], va_all[1:]
    else:
        tr_sel, va_sel = tr_all, va_all

    per_tr = int(n_train / len(tr_sel) * 1.20) + 40
    per_va = int(n_val / len(va_sel) * 1.30) + 30

    for split_name, sel_list, per_shard in [("val", va_sel, per_va), ("train", tr_sel, per_tr)]:
        for pf in sel_list:
            local_pq = download_file(pf["url"], pq_cache / "libritts_r" / f"{split_name}_{pf['filename']}")
            rows = list(extract_rows_from_parquet(local_pq, ["audio", "speaker_id"]))
            rng.shuffle(rows)
            spk_cnt = Counter()
            yielded = 0
            for r in rows:
                a = r.get("audio") or {}
                spk = str(r.get("speaker_id") or "unk")
                if spk_cnt[spk] >= 40:
                    continue
                spk_cnt[spk] += 1
                yield {
                    "audio_bytes": a.get("bytes"),
                    "split": split_name,
                    "source": "parler-tts/libritts_r_filtered",
                    "domain": "english_studio",
                    "language": "en",
                    "dialect_or_style": "libritts_r_clean",
                    "speaker_id": f"lt_{spk}",
                }
                yielded += 1
                if yielded >= per_shard:
                    break
            local_pq.unlink(missing_ok=True)


def iter_vctk(pq_cache: Path, n_train: int, n_val: int, seed: int):
    """VCTK 48kHz multi-accent English (mic1 only, speaker-disjoint val)."""
    rng = random.Random(seed)
    pfs = get_hf_parquet_files("sanchit-gandhi/vctk", "default", "train")
    sel = [pfs[i] for i in pick_even_indices(len(pfs), 7)]
    per_shard = int((n_train + n_val) / len(sel) * 1.35) + 40

    spk_to_split = {}
    spk_cnt = Counter()
    for pf in sel:
        local_pq = download_file(pf["url"], pq_cache / "vctk" / pf["filename"])
        rows = list(extract_rows_from_parquet(local_pq, ["audio", "speaker_id", "accent", "file"]))
        rng.shuffle(rows)
        yielded = 0
        for r in rows:
            fpath = str(r.get("file") or "")
            if "_mic2" in fpath:
                continue  # avoid mic1/mic2 duplicate sentences
            spk = str(r.get("speaker_id") or "unk")
            if spk_cnt[spk] >= 35:
                continue
            if spk not in spk_to_split:
                h = int(hashlib.md5(spk.encode()).hexdigest()[:8], 16) % 100
                spk_to_split[spk] = "val" if h < 12 else "train"
            spk_cnt[spk] += 1
            accent = str(r.get("accent") or "english").strip().lower()
            a = r.get("audio") or {}
            yield {
                "audio_bytes": a.get("bytes"),
                "split": spk_to_split[spk],
                "source": "sanchit-gandhi/vctk",
                "domain": "english_multi_accent",
                "language": "en-accent",
                "dialect_or_style": f"vctk_{accent}",
                "speaker_id": f"vctk_{spk}",
            }
            yielded += 1
            if yielded >= per_shard:
                break
        local_pq.unlink(missing_ok=True)


def iter_expresso(pq_cache: Path, n_train: int, n_val: int, seed: int):
    """Expresso 48kHz expressive/emotional speech (STRICTLY excluding whisper style!)."""
    rng = random.Random(seed)
    pfs = get_hf_parquet_files("ylacombe/expresso", "read", "train")
    sel = [pfs[i] for i in pick_even_indices(len(pfs), 6)]
    per_shard_val = max(2, int(n_val / len(sel) * 1.45) + 4)
    per_shard_train = max(10, int(n_train / len(sel) * 1.35) + 30)

    for pf in sel:
        local_pq = download_file(pf["url"], pq_cache / "expresso" / pf["filename"])
        rows = list(extract_rows_from_parquet(local_pq, ["audio", "speaker_id", "style"]))
        rng.shuffle(rows)
        val_y, tr_y = 0, 0
        for r in rows:
            style = str(r.get("style") or "default").strip().lower()
            if "whisper" in style:
                continue  # CRITICAL: clean target must be voiced speech, never real whisper!
            spk = str(r.get("speaker_id") or "ex")
            a = r.get("audio") or {}
            if val_y < per_shard_val:
                split_name = "val"
                val_y += 1
            elif tr_y < per_shard_train:
                split_name = "train"
                tr_y += 1
            else:
                break
            yield {
                "audio_bytes": a.get("bytes"),
                "split": split_name,
                "source": "ylacombe/expresso",
                "domain": "expressive_emotional",
                "language": "en-expr",
                "dialect_or_style": f"expresso_{style}",
                "speaker_id": f"expr_{spk}",
            }
        local_pq.unlink(missing_ok=True)


# ==============================================================================
# Shuffled WebDataset Shard Repacker + Manifest & Checksum Builder
# ==============================================================================


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def repack_shuffled_shards(stage_tars: list[Path], out_dir: Path, shard_size: int = 1000, seed: int = 2026):
    """
    Reads all staging tars, deterministically shuffles train and val items across all
    domains/languages, packs into WebDataset `.tar` shards (1,000 pairs/shard), and writes
    `manifest.jsonl` + `dataset_summary.json`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    # Pass 1: build lightweight index [(stage_tar_path, uid, split, meta)]
    items_by_split = {"train": [], "val": []}
    print("\n[REPACK] Indexing staged samples...", flush=True)
    for st in stage_tars:
        with tarfile.open(st, "r") as tf:
            for m in tf.getmembers():
                if m.name.endswith(".json"):
                    meta = json.loads(tf.extractfile(m).read().decode("utf-8"))
                    items_by_split[meta["split"]].append((st, meta["uid"], meta))

    rng = random.Random(seed)
    # Enforce strict train/val speaker-disjointness for speaker-disjoint corpora
    disjoint_sources = {
        "MatrixStudio/AISHELL-3",
        "TwinkStart/KeSpeech",
        "parler-tts/libritts_r_filtered",
        "sanchit-gandhi/vctk",
    }
    tr_spks = {(m["source"], m["speaker_id"]) for _, _, m in items_by_split["train"] if m["source"] in disjoint_sources}
    va_spks = {(m["source"], m["speaker_id"]) for _, _, m in items_by_split["val"] if m["source"] in disjoint_sources}
    overlap = tr_spks & va_spks
    if overlap:
        print(f"  [FIX] Resolving {len(overlap)} overlapping speaker(s) between train/val: {sorted(overlap)}", flush=True)
        moved_to_train = []
        keep_val = []
        for item in items_by_split["val"]:
            key = (item[2]["source"], item[2]["speaker_id"])
            if key in overlap:
                item[2]["split"] = "train"
                moved_to_train.append(item)
            else:
                keep_val.append(item)
        items_by_split["val"] = keep_val
        items_by_split["train"].extend(moved_to_train)

        # Re-balance exact val count using smallest strictly train-only speaker(s) of the same source
        for src in sorted({k[0] for k in overlap}):
            need = sum(1 for item in moved_to_train if item[2]["source"] == src)
            tr_counts = Counter(item[2]["speaker_id"] for item in items_by_split["train"] if item[2]["source"] == src)
            cand_spks = [s for s, _ in sorted(tr_counts.items(), key=lambda kv: kv[1]) if (src, s) not in overlap]
            moved_n = 0
            picked_spks = set()
            for s in cand_spks:
                if moved_n + tr_counts[s] <= need:
                    picked_spks.add(s)
                    moved_n += tr_counts[s]
                if moved_n == need:
                    break
            if picked_spks:
                new_train = []
                for item in items_by_split["train"]:
                    if item[2]["source"] == src and item[2]["speaker_id"] in picked_spks:
                        item[2]["split"] = "val"
                        items_by_split["val"].append(item)
                    else:
                        new_train.append(item)
                items_by_split["train"] = new_train

    for sp in ("train", "val"):
        rng.shuffle(items_by_split[sp])
        print(f"  {sp}: {len(items_by_split[sp])} samples indexed", flush=True)

    # Pre-assign final shard names so we can stream directly from each staging tar once!
    shard_assignment = {}  # (st_path, uid) -> (shard_name, final_uid, order_in_shard)
    shard_plan = defaultdict(list)  # shard_name -> list of (st_path, old_uid, final_uid)

    for sp in ("train", "val"):
        arr = items_by_split[sp]
        n_shards = max(1, (len(arr) + shard_size - 1) // shard_size)
        for i, (st, old_uid, meta) in enumerate(arr):
            sh_idx = i // shard_size
            shard_name = f"{sp}_{sh_idx:04d}.tar"
            final_uid = f"{sp[0]}{sh_idx:04d}_{i % shard_size:04d}_{meta['language'].replace('-', '_')}"
            shard_assignment[(str(st), old_uid)] = (shard_name, final_uid)
            shard_plan[shard_name].append((str(st), old_uid, final_uid))

    # Open all output shard tar writers (only ~12 files, super fast!)
    open_tars = {sname: tarfile.open(out_dir / sname, "w") for sname in sorted(shard_plan)}
    manifest_records = []

    try:
        for st in stage_tars:
            st_key = str(st)
            with tarfile.open(st, "r") as tf:
                buf = defaultdict(dict)
                for m in tf.getmembers():
                    if m.name.endswith(".clean.flac"):
                        uid = m.name[:-11]
                        buf[uid]["clean"] = tf.extractfile(m).read()
                    elif m.name.endswith(".whisper.flac"):
                        uid = m.name[:-13]
                        buf[uid]["whisper"] = tf.extractfile(m).read()
                    elif m.name.endswith(".json"):
                        uid = m.name[:-5]
                        buf[uid]["meta"] = json.loads(tf.extractfile(m).read().decode("utf-8"))

                    if len(buf[uid]) == 3:
                        entry = buf.pop(uid)
                        shard_name, final_uid = shard_assignment[(st_key, uid)]
                        meta = entry["meta"]
                        meta["uid"] = final_uid
                        meta["shard"] = shard_name
                        meta["split"] = "val" if shard_name.startswith("val_") else "train"
                        write_sample_to_tar(
                            open_tars[shard_name],
                            final_uid,
                            entry["clean"],
                            entry["whisper"],
                            meta,
                        )
                        manifest_records.append(meta)
    finally:
        for tf in open_tars.values():
            tf.close()

    # Sort manifest cleanly by (shard, uid)
    manifest_records.sort(key=lambda r: (r["shard"], r["uid"]))
    manifest_path = out_dir / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for rec in manifest_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Compute rich summary stats + SHA-256 checksums
    by_split = Counter()
    by_source = Counter()
    by_domain = Counter()
    by_lang = Counter()
    by_mode = Counter()
    dur_by_split = defaultdict(float)
    dur_by_domain = defaultdict(float)
    dur_by_lang = defaultdict(float)
    speakers = set()

    for r in manifest_records:
        sp = r["split"]
        by_split[sp] += 1
        by_source[r["source"]] += 1
        by_domain[r["domain"]] += 1
        by_lang[r["language"]] += 1
        by_mode[r["synth_mode"]] += 1
        dur_by_split[sp] += r["duration_s"]
        dur_by_domain[r["domain"]] += r["duration_s"]
        dur_by_lang[r["language"]] += r["duration_s"]
        speakers.add(r["speaker_id"])

    shards_info = []
    total_bytes = 0
    for sname in sorted(shard_plan):
        p = out_dir / sname
        sz = p.stat().st_size
        total_bytes += sz
        shards_info.append(
            {
                "filename": sname,
                "split": "val" if sname.startswith("val_") else "train",
                "num_pairs": len(shard_plan[sname]),
                "size_bytes": sz,
                "size_mb": round(sz / (1024 * 1024), 2),
                "sha256": sha256_file(p),
            }
        )

    total_sec = sum(dur_by_split.values())
    summary = {
        "dataset_name": "pseudo_whisper_v1",
        "version": "1.0",
        "sample_rate": SR,
        "audio_format": "FLAC_PCM_16_MONO",
        "alignment": "0ms_exact_sample_aligned",
        "total_pairs": len(manifest_records),
        "total_duration_hours": round(total_sec / 3600.0, 3),
        "total_frames_vocos_93_75hz": int(round(total_sec * SR / 256.0)),
        "unique_speaker_ids": len(speakers),
        "total_size_gb": round(total_bytes / (1024 ** 3), 3),
        "splits": {
            sp: {"pairs": by_split[sp], "hours": round(dur_by_split[sp] / 3600.0, 3)}
            for sp in ("train", "val")
        },
        "synthesis_modes": {
            m: {"pairs": c, "pct": round(100.0 * c / max(1, len(manifest_records)), 2)}
            for m, c in by_mode.most_common()
        },
        "domains": {
            d: {"pairs": c, "hours": round(dur_by_domain[d] / 3600.0, 3)}
            for d, c in by_domain.most_common()
        },
        "languages": {
            l: {"pairs": c, "hours": round(dur_by_lang[l] / 3600.0, 3)}
            for l, c in by_lang.most_common()
        },
        "sources": dict(by_source.most_common()),
        "shards": shards_info,
    }
    summary_path = out_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n=== DATASET BUILD SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "shards"}, indent=2, ensure_ascii=False))
    print(f"Written {len(shards_info)} shards ({summary['total_size_gb']} GB) + manifest.jsonl to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Build large-scale pseudo-whisper v1 dataset.")
    parser.add_argument("--out_dir", type=str, default="/home/antigravity/pseudo_whisper_v1")
    parser.add_argument("--cache_dir", type=str, default="/home/antigravity/.cache/larynx_ds_build")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard_size", type=int, default=1000)
    parser.add_argument("--only", nargs="*", default=None, help="Run only these stage names (skips repack)")
    parser.add_argument("--repack_only", action="store_true", help="Only repack completed staging tars")
    parser.add_argument("--smoke", action="store_true", help="Run tiny 24-sample smoke test")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    pq_cache = cache_dir / "parquet"
    staging_dir = cache_dir / "staging"
    pq_cache.mkdir(parents=True, exist_ok=True)
    staging_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        # 28-sample smoke test (2 sources, 20 train + 8 val)
        stages = [
            ("shanghainese", lambda: iter_shanghainese(pq_cache, 10, 4, 101), 10, 4, 101),
            ("expresso", lambda: iter_expresso(pq_cache, 10, 4, 102), 10, 4, 102),
        ]
        shard_size = 10
    else:
        # Full 12,000-pair (~15.0h) balanced multilingual & multi-dialect dataset:
        # 11,000 train + 1,000 val = 12 WebDataset shards (1,000 pairs/shard)
        stages = [
            # 1. Mandarin Studio (4,000 = 3,680 train + 320 val, speaker-disjoint, split into 2 fast halves)
            ("aishell3_a", lambda: iter_aishell3(pq_cache, 1840, 160, 1001, shard_half="a"), 1840, 160, 1001),
            ("aishell3_b", lambda: iter_aishell3(pq_cache, 1840, 160, 1014, shard_half="b"), 1840, 160, 1014),
            # 2. Chinese Dialects & Regional Accents (2,800 = 2,555 train + 245 val)
            ("kespeech", lambda: iter_kespeech(pq_cache, 1460, 140, 1002), 1460, 140, 1002),
            ("shanghainese", lambda: iter_shanghainese(pq_cache, 365, 35, 1003), 365, 35, 1003),
            ("tw_mandarin", lambda: iter_taiwan_mandarin(pq_cache, 365, 35, 1004), 365, 35, 1004),
            ("fleurs_yue", lambda: iter_fleurs_lang(pq_cache, "yue_hant_hk", "yue", "chinese_dialect", 365, 35, 1005), 365, 35, 1005),
            # 3. English Studio Clean (2,000 = 1,840 train + 160 val, speaker-disjoint, 2 fast halves)
            ("libritts_r_a", lambda: iter_libritts_r(pq_cache, 920, 80, 1006, shard_half="a"), 920, 80, 1006),
            ("libritts_r_b", lambda: iter_libritts_r(pq_cache, 920, 80, 1015, shard_half="b"), 920, 80, 1015),
            # 4. English Multi-Accent (1,000 = 910 train + 90 val, speaker-disjoint)
            ("vctk", lambda: iter_vctk(pq_cache, 910, 90, 1007), 910, 90, 1007),
            # 5. Expressive & Emotional Vocalizations (1,000 = 915 train + 85 val, excl. whisper)
            ("expresso", lambda: iter_expresso(pq_cache, 915, 85, 1008), 915, 85, 1008),
            # 6. Cross-Lingual Typological Diversity (1,200 = 1,100 train + 100 val, 5 langs x 240)
            ("fleurs_ja", lambda: iter_fleurs_lang(pq_cache, "ja_jp", "ja", "cross_lingual", 220, 20, 1009), 220, 20, 1009),
            ("fleurs_ko", lambda: iter_fleurs_lang(pq_cache, "ko_kr", "ko", "cross_lingual", 220, 20, 1010), 220, 20, 1010),
            ("fleurs_fr", lambda: iter_fleurs_lang(pq_cache, "fr_fr", "fr", "cross_lingual", 220, 20, 1011), 220, 20, 1011),
            ("fleurs_es", lambda: iter_fleurs_lang(pq_cache, "es_419", "es", "cross_lingual", 220, 20, 1012), 220, 20, 1012),
            ("fleurs_de", lambda: iter_fleurs_lang(pq_cache, "de_de", "de", "cross_lingual", 220, 20, 1013), 220, 20, 1013),
        ]
        shard_size = args.shard_size

    t_all = time.time()
    if not args.repack_only:
        sel_stages = stages if not args.only else [s for s in stages if s[0] in set(args.only)]
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as executor:
            for name, fn, n_tr, n_va, seed in sel_stages:
                run_source_stage(name, fn, n_tr, n_va, staging_dir, executor, seed)
        if args.only:
            print(f"\nCompleted selected stages {args.only} in {(time.time() - t_all)/60.0:.1f} min.", flush=True)
            return

    stage_tars = [staging_dir / f"stage_{s[0]}.tar" for s in stages]
    missing = [str(p) for p in stage_tars if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing staging tars before repack: {missing}")
    repack_shuffled_shards(stage_tars, out_dir, shard_size=shard_size)
    print(f"\nAll done in {(time.time() - t_all)/60.0:.1f} minutes!", flush=True)


if __name__ == "__main__":
    main()
