"""
FastAPI Web Test Workbench for Software Artificial Larynx (软件版人工喉).

Provides:
  - Built-in real whisper presets (with optional ground-truth normal references)
  - Arbitrary audio file upload & browser microphone recording conversion
  - True chunk-by-chunk streaming inference via StreamingArtificialLarynx
  - Real-time RTF, chunk latency, and waveform/spectrogram A/B inspection
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from stream_larynx import SR, StreamingArtificialLarynx  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
OUTPUT_DIR = Path(tempfile.gettempdir()) / "larynx_web_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PRESET_CACHE_DIR = OUTPUT_DIR / "presets"
PRESET_CACHE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="软件版人工喉 · 实时流式测试台", version="4.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_ENGINE_CACHE: Dict[str, StreamingArtificialLarynx] = {}
_ENGINE_LOCK = threading.Lock()

VOICE_META: Dict[str, Dict[str, Any]] = {
    "studio_female": {
        "label": "纯录音棚清亮女声 · SSB0005（v8 感知精修 · 推荐）",
        "desc": "100% 真人录音棚女声码本（零 aidataset 音色污染）+ 冻结 Vocos + WavLM 感知回环精修（5 场景独立盲听全胜 3.60–4.08，均分 3.82）",
    },
    "warm_male": {
        "label": "温润自然男声（v8 感知精修）",
        "desc": "升级版 v8 WavLM 感知回环 + 4 尺度高频 MR-STFT 因果精修，相比 v6 全面降低机械感与电音毛刺（盲听 5/5 全胜 v6）",
    },
}

MODE_META: Dict[str, Dict[str, Any]] = {
    "quality": {
        "label": "Quality（v8 双路级联 + WavLM 感知精修最佳音质）",
        "encoders": "WavLM-base+ L6 + DistilHuBERT L2 + v8 CausalKNNMelRefiner",
        "default_chunk_ms": 256,
        "desc": "16.54h 多语种/方言预训练 + 不对称并行级联检索 + 冻结 Vocos 感知回环精修（去机械感与音色质感最佳，CPU RTF < 1.0）",
    },
    "balanced": {
        "label": "Balanced（低延迟均衡）",
        "encoders": "DistilHuBERT L2 (16.54h v4/v8)",
        "default_chunk_ms": 200,
        "desc": "单路轻量因果模型，跨语种自然流畅、速度极快（CPU RTF ≈ 0.56）",
    },
    "fast": {
        "label": "Fast（100ms 极速流式）",
        "encoders": "DistilHuBERT L2 (stride=2)",
        "default_chunk_ms": 100,
        "desc": "100ms 超小分块步长 + 半密度码本，适合低延迟交互（CPU RTF ≈ 0.85）",
    },
    "multilingual": {
        "label": "Multilingual（147 语种底座 · 男声）",
        "encoders": "mHuBERT-147 L6 (16.54h v4)",
        "default_chunk_ms": 200,
        "desc": "147 语种无监督语音底座，天然语言/方言无关（自动使用男声多语种码本，CPU RTF ≈ 0.74）",
    },
}


def _ensure_pair3_clip() -> tuple[Optional[Path], Optional[Path]]:
    """Create a 10s held-out clip from pair 3 on demand for fast web testing."""
    out_b = PRESET_CACHE_DIR / "pair3_breath_10s.wav"
    out_n = PRESET_CACHE_DIR / "pair3_normal_10s.wav"
    if out_b.exists():
        return out_b, (out_n if out_n.exists() else None)
    src_b = REPO_ROOT / "dataset" / "aidataset" / "audio_breath_3.wav"
    src_n = REPO_ROOT / "dataset" / "aidataset" / "audio_normal_3.wav"
    if not src_b.exists():
        return None, None
    if not out_b.exists():
        info = sf.info(str(src_b))
        start = int(info.samplerate * 2.0)
        frames = int(info.samplerate * 10.0)
        y, sr = sf.read(str(src_b), start=start, frames=frames, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        sf.write(str(out_b), y, sr, subtype="PCM_16")
    if src_n.exists() and not out_n.exists():
        info = sf.info(str(src_n))
        start = int(info.samplerate * 2.0)
        frames = int(info.samplerate * 10.0)
        y, sr = sf.read(str(src_n), start=start, frames=frames, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        sf.write(str(out_n), y, sr, subtype="PCM_16")
    return out_b, (out_n if out_n.exists() else None)


def _get_presets() -> Dict[str, Dict[str, Any]]:
    presets: Dict[str, Dict[str, Any]] = {}
    b9 = REPO_ROOT / "dataset" / "audio_breath_9.wav"
    n9 = REPO_ROOT / "dataset" / "audio_normal_9.wav"
    if b9.exists():
        presets["breath_9"] = {
            "id": "breath_9",
            "title": "留出测试句 · 乌鸦喝水",
            "subtitle": "3.4s 真实气声（含真实正常声对照）",
            "tag": "有参考原声",
            "input_path": b9,
            "ref_path": n9 if n9.exists() else None,
        }

    p1041 = REPO_ROOT / "dataset" / "周六 10点41分.mp3"
    if p1041.exists():
        presets["phone_1041"] = {
            "id": "phone_1041",
            "title": "手机实录 · 未见场景气声",
            "subtitle": "7.9s 真实手机麦克风气声（域外泛化测试）",
            "tag": "域外实录",
            "input_path": p1041,
            "ref_path": None,
        }

    p3_b, p3_n = _ensure_pair3_clip()
    if p3_b is not None:
        presets["pair3_10s"] = {
            "id": "pair3_10s",
            "title": "连续朗读 · 10 秒长句片段",
            "subtitle": "10.0s 连续气声片段（含正常声对照）",
            "tag": "长句流式",
            "input_path": p3_b,
            "ref_path": p3_n,
        }

    studio_dir = REPO_ROOT / "dataset" / "studio_eval"
    studio_specs = [
        (
            "studio_zh_aishell3",
            "优质数据集 · 录音棚普通话 (AISHELL-3)",
            "4.5s 留出测试女声（含录音棚原声对照）",
            "优质中文",
        ),
        (
            "studio_tw_male",
            "优质数据集 · 录音棚温润男声 (台湾国语)",
            "6.3s 留出测试男声（含录音棚原声对照）",
            "优质男声",
        ),
        (
            "studio_expr_male",
            "优质数据集 · 录音棚英文表现力 (Expresso)",
            "5.0s 留出测试英文（含录音棚原声对照）",
            "优质英文",
        ),
        (
            "studio_yue_fleurs",
            "优质数据集 · 粤语方言 (FLEURS)",
            "6.2s 留出测试粤语（含正常声对照）",
            "方言泛化",
        ),
    ]
    for pid, title, subtitle, tag in studio_specs:
        w_path = studio_dir / f"{pid}_whisper.wav"
        c_path = studio_dir / f"{pid}_clean.wav"
        if w_path.exists():
            presets[pid] = {
                "id": pid,
                "title": title,
                "subtitle": subtitle,
                "tag": tag,
                "input_path": w_path,
                "ref_path": c_path if c_path.exists() else None,
            }
    return presets


def _get_engine(mode: str, voice: str = "studio_female") -> StreamingArtificialLarynx:
    if mode not in MODE_META:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")
    if voice not in VOICE_META:
        raise HTTPException(status_code=400, detail=f"Unsupported voice: {voice}")
    if mode not in _ENGINE_CACHE:
        _ENGINE_CACHE[mode] = StreamingArtificialLarynx(mode=mode, voice=voice, device="cpu")
    else:
        _ENGINE_CACHE[mode].set_voice(voice)
    return _ENGINE_CACHE[mode]


def _decode_to_wav_24k(src_path: Path, dst_path: Path) -> float:
    """Decode any audio file to 24kHz mono 16-bit PCM WAV and return duration in seconds."""
    try:
        y, sr = sf.read(str(src_path), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != SR:
            import soxr
            y = soxr.resample(y, sr, SR).astype(np.float32)
        sf.write(str(dst_path), y, SR, subtype="PCM_16")
        return len(y) / float(SR)
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise HTTPException(
                status_code=400,
                detail="无法解码该音频格式（需要 WAV/FLAC 或系统 ffmpeg 支持）。",
            )
        cmd = [
            ffmpeg,
            "-y",
            "-i",
            str(src_path),
            "-ac",
            "1",
            "-ar",
            str(SR),
            "-acodec",
            "pcm_s16le",
            "-f",
            "wav",
            str(dst_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not dst_path.exists():
            raise HTTPException(
                status_code=400,
                detail=f"音频解码失败: {res.stderr[-200:]}",
            )
        info = sf.info(str(dst_path))
        return info.frames / float(info.samplerate)


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(
        html_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "loaded_modes": list(_ENGINE_CACHE.keys()),
        "modes": MODE_META,
        "voices": VOICE_META,
        "sample_rate": SR,
    }


@app.get("/api/presets")
def list_presets():
    presets = _get_presets()
    items = []
    for pid, meta in presets.items():
        items.append(
            {
                "id": pid,
                "title": meta["title"],
                "subtitle": meta["subtitle"],
                "tag": meta["tag"],
                "audio_url": f"/api/presets/{pid}/audio",
                "reference_url": f"/api/presets/{pid}/reference" if meta["ref_path"] else None,
            }
        )
    return {"presets": items, "modes": MODE_META, "voices": VOICE_META}


@app.get("/api/presets/{preset_id}/audio")
def get_preset_audio(preset_id: str):
    presets = _get_presets()
    if preset_id not in presets:
        raise HTTPException(status_code=404, detail="Preset not found")
    path: Path = presets[preset_id]["input_path"]
    return FileResponse(
        str(path),
        headers={"Cache-Control": "no-transform, public, max-age=3600"},
    )


@app.get("/api/presets/{preset_id}/reference")
def get_preset_reference(preset_id: str):
    presets = _get_presets()
    if preset_id not in presets or presets[preset_id]["ref_path"] is None:
        raise HTTPException(status_code=404, detail="Reference audio not found")
    path: Path = presets[preset_id]["ref_path"]
    return FileResponse(
        str(path),
        media_type="audio/wav",
        headers={"Cache-Control": "no-transform, public, max-age=3600"},
    )


def _run_streaming_job(
    run_id: str,
    in_wav: Path,
    out_wav: Path,
    dur_s: float,
    mode: str,
    voice: str,
    chunk_ms: int,
    source_name: str,
    ref_url: Optional[str],
) -> Dict[str, Any]:
    if dur_s < 0.08:
        raise HTTPException(status_code=400, detail="音频时长过短（至少需要 0.1 秒）")
    if dur_s > 60.0:
        raise HTTPException(status_code=400, detail="单次测试音频请控制在 60 秒以内")

    t0 = time.perf_counter()
    with _ENGINE_LOCK:
        engine = _get_engine(mode, voice)
        eff_voice = engine.voice
        eng_ver = engine.engine_version
        _, rtf, avg_chunk_ms = engine.process_file_streaming(
            str(in_wav),
            str(out_wav),
            chunk_len_ms=chunk_ms,
            normalize_peak=True,
        )
    total_wall_ms = (time.perf_counter() - t0) * 1000.0

    in_info = sf.info(str(in_wav))
    out_info = sf.info(str(out_wav))
    sample_diff = abs(in_info.frames - out_info.frames)

    v_label = VOICE_META.get(eff_voice, {}).get("label", eff_voice)
    return {
        "run_id": run_id,
        "source_name": source_name,
        "input_url": f"/api/outputs/{in_wav.name}",
        "output_url": f"/api/outputs/{out_wav.name}",
        "reference_url": ref_url,
        "metrics": {
            "mode": mode,
            "mode_label": MODE_META[mode]["label"],
            "voice": eff_voice,
            "voice_label": v_label,
            "engine_version": eng_ver,
            "encoders": MODE_META[mode]["encoders"],
            "chunk_ms": chunk_ms,
            "algo_lookahead_ms": 64.0,
            "audio_s": round(dur_s, 3),
            "rtf": round(float(rtf), 3),
            "avg_chunk_ms": round(float(avg_chunk_ms), 1),
            "wall_ms": round(float(total_wall_ms), 1),
            "sample_diff": int(sample_diff),
            "realtime_ok": bool(rtf < 1.0),
        },
    }


@app.get("/api/convert_preset")
def convert_preset(
    preset_id: str,
    mode: str = "quality",
    voice: str = "studio_female",
    chunk_ms: int = 256,
):
    if mode not in MODE_META:
        raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")
    if voice not in VOICE_META:
        raise HTTPException(status_code=400, detail=f"Invalid voice: {voice}")
    chunk_ms = max(64, min(512, int(chunk_ms)))
    presets = _get_presets()
    if preset_id not in presets:
        raise HTTPException(status_code=404, detail="未找到指定的测试样例")
    meta = presets[preset_id]
    run_id = uuid.uuid4().hex[:10]
    in_wav = OUTPUT_DIR / f"{run_id}_in.wav"
    out_wav = OUTPUT_DIR / f"{run_id}_out.wav"
    dur_s = _decode_to_wav_24k(meta["input_path"], in_wav)
    ref_url = f"/api/presets/{preset_id}/reference" if meta["ref_path"] is not None else None
    return _run_streaming_job(run_id, in_wav, out_wav, dur_s, mode, voice, chunk_ms, meta["title"], ref_url)


@app.post("/api/convert")
async def convert_audio(
    mode: str = Form("quality"),
    voice: str = Form("studio_female"),
    chunk_ms: int = Form(256),
    preset_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    if mode not in MODE_META:
        raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")
    if voice not in VOICE_META:
        raise HTTPException(status_code=400, detail=f"Invalid voice: {voice}")
    chunk_ms = max(64, min(512, int(chunk_ms)))

    run_id = uuid.uuid4().hex[:10]
    in_wav = OUTPUT_DIR / f"{run_id}_in.wav"
    out_wav = OUTPUT_DIR / f"{run_id}_out.wav"
    ref_url: Optional[str] = None
    source_name = ""

    if file is not None and file.filename:
        suffix = Path(file.filename).suffix or ".bin"
        raw_tmp = OUTPUT_DIR / f"{run_id}_raw{suffix}"
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="上传文件为空")
        raw_tmp.write_bytes(data)
        try:
            dur_s = _decode_to_wav_24k(raw_tmp, in_wav)
        finally:
            raw_tmp.unlink(missing_ok=True)
        source_name = file.filename
    elif preset_id:
        presets = _get_presets()
        if preset_id not in presets:
            raise HTTPException(status_code=404, detail="未找到指定的测试样例")
        meta = presets[preset_id]
        dur_s = _decode_to_wav_24k(meta["input_path"], in_wav)
        source_name = meta["title"]
        if meta["ref_path"] is not None:
            ref_url = f"/api/presets/{preset_id}/reference"
    else:
        raise HTTPException(status_code=400, detail="请先选择一个样例、上传音频或录制麦克风声音")

    return _run_streaming_job(run_id, in_wav, out_wav, dur_s, mode, voice, chunk_ms, source_name, ref_url)


@app.get("/api/outputs/{filename}")
def get_output_file(filename: str, download: int = 0):
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Output not found")
    headers = {
        "Cache-Control": "no-transform, public, max-age=3600",
        "Accept-Ranges": "bytes",
    }
    if download:
        return FileResponse(str(path), media_type="audio/wav", filename=filename, headers=headers)
    return FileResponse(str(path), media_type="audio/wav", headers=headers)
