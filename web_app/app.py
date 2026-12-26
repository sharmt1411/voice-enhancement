"""
FastAPI Web Test Workbench for Software Artificial Larynx (软件版人工喉 · v6.0 旗舰多音色实时测试台).

Unified Real-Time Streaming Backend sharing ONE frozen SSL + Vocos backbone in RAM:
  - RAG-Larynx v10.1 Universal Multi-Speaker Retrieval-Augmented Refiner:
      * `zh_warm_female`  : 温婉播音女声 (SSB0395, Round 9 #1 4.095 / Round 10 4.165, phone/EN/TW #1)
      * `zh_clear_female` : 清澈播音女声 (SSB0758, Round 10 3.970, studio_zh 4.40 #1)
      * `zh_warm_male`    : 醇厚播音男声 (SSB0394, Round 10 3.865, +0.78 over old v9.1 male)
      * `zh_deep_male`    : 磁性低沉男声 (SSB0623, Round 9 3.940 / Round 10 3.855, +0.85 over old male)
      * `custom_ref`      : 自定义参考音频零样本实时克隆 (上传 5–30s 清晰原声，现场构建微型声库)
  - Flagship v8 Pure-Studio Female:
      * `studio_female`   : 清亮录音棚女声 (SSB0005, Round 10 4.180, classic crisp studio timbre)
"""

from __future__ import annotations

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

from stream_larynx import DEFAULT_CKPT_DIR, SR, StreamingArtificialLarynx  # noqa: E402
from stream_larynx_v10 import StreamingArtificialLarynxV10  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
OUTPUT_DIR = Path(tempfile.gettempdir()) / "larynx_web_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PRESET_CACHE_DIR = OUTPUT_DIR / "presets"
PRESET_CACHE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="软件版人工喉 · 实时流式测试台", version="6.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_ENGINE_CACHE: Dict[str, Any] = {}
_ENGINE_LOCK = threading.Lock()

VOICE_META: Dict[str, Dict[str, Any]] = {
    "zh_warm_female": {
        "label": "温婉播音女声（综合推荐 · 手机/中英/方言最佳）",
        "short": "温婉播音女声",
        "engine": "v101",
        "v10_voice": "zh_warm_female",
        "desc": "真人录音棚女声检索增强 + 实时声源谐波精修，手机实录气声、普通话、港台腔与英语综合表现自然无机械感",
    },
    "studio_female": {
        "label": "清亮录音棚女声（推荐 · 经典清脆女声）",
        "short": "清亮录音棚女声",
        "engine": "v8",
        "v10_voice": None,
        "desc": "明亮清脆的录音棚女声，咬字清晰通透，适合朗读与日常清晰对话",
    },
    "zh_clear_female": {
        "label": "清澈播音女声（普通话清晰款）",
        "short": "清澈播音女声",
        "engine": "v101",
        "v10_voice": "zh_clear_female",
        "desc": "干净清澈的标准普通话录音棚女声，音色稳定柔和",
    },
    "zh_warm_male": {
        "label": "醇厚播音男声（推荐男声）",
        "short": "醇厚播音男声",
        "engine": "v101",
        "v10_voice": "zh_warm_male_394",
        "desc": "真实录音棚温润男声，彻底消除电子机械感，中文、方言与英语均清晰自然",
    },
    "zh_deep_male": {
        "label": "磁性低沉男声（推荐男声）",
        "short": "磁性低沉男声",
        "engine": "v101",
        "v10_voice": "zh_deep_male",
        "desc": "低沉稳重的录音棚播音男声，胸腔共鸣饱满自然",
    },
    "custom_ref": {
        "label": "自定义音色（上传 5–30 秒清晰原声，实时克隆目标声音）",
        "short": "自定义克隆音色",
        "engine": "v101",
        "v10_voice": "custom_ref",
        "desc": "上传任意 5–30 秒清晰人声（本人过往正常录音或任意男女声），零样本实时构建专属声库并还原",
    },
}

MODE_META: Dict[str, Dict[str, Any]] = {
    "quality": {
        "label": "标准高音质（推荐 · 256 ms 步长）",
        "encoders": "WavLM-base+ L6 + DistilHuBERT L2",
        "default_chunk_ms": 256,
        "desc": "双路因果声学特征 + 真人录音棚检索精修，CPU 实时流畅（RTF ≈ 0.75–0.85）",
    },
    "balanced": {
        "label": "低延迟均衡（200 ms 步长）",
        "encoders": "WavLM-base+ L6 + DistilHuBERT L2",
        "default_chunk_ms": 200,
        "desc": "200 ms 更低延迟分块步长，兼顾响应速度与自然流畅度",
    },
    "fast": {
        "label": "极速低延迟（100 ms 步长）",
        "encoders": "100 ms 小块因果流式",
        "default_chunk_ms": 100,
        "desc": "100 ms 超小分块步长，用于极低延迟实时交互测试",
    },
}


def _ensure_pair3_clip() -> tuple[Optional[Path], Optional[Path]]:
    out_b = PRESET_CACHE_DIR / "pair3_breath_10s.wav"
    out_n = PRESET_CACHE_DIR / "pair3_normal_10s.wav"
    if out_b.exists():
        return out_b, (out_n if out_n.exists() else None)
    src_b = REPO_ROOT / "dataset" / "aidataset" / "audio_breath_3.wav"
    src_n = REPO_ROOT / "dataset" / "aidataset" / "audio_normal_3.wav"
    if not src_b.exists():
        return None, None
    info = sf.info(str(src_b))
    start = int(info.samplerate * 2.0)
    frames = int(info.samplerate * 10.0)
    y, sr = sf.read(str(src_b), start=start, frames=frames, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    sf.write(str(out_b), y, sr, subtype="PCM_16")
    if src_n.exists() and not out_n.exists():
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
            "subtitle": "3.4s 真实男声气声（含正常声对照）",
            "tag": "真实气声",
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

    studio_dir = REPO_ROOT / "dataset" / "studio_eval"
    studio_specs = [
        (
            "studio_zh_aishell3",
            "优质数据集 · 录音棚普通话女声 (AISHELL-3)",
            "4.5s 留出测试女声（可测同性别与女转男！）",
            "优质女声",
        ),
        (
            "studio_tw_male",
            "优质数据集 · 录音棚温润男声 (台湾国语)",
            "6.3s 留出测试男声（可测同性别与男转女！）",
            "优质男声",
        ),
        (
            "studio_expr_male",
            "优质数据集 · 录音棚英文表现力 (Expresso)",
            "5.0s 留出测试英文（跨语种音色还原）",
            "优质英文",
        ),
        (
            "studio_yue_fleurs",
            "优质数据集 · 粤语方言 (FLEURS)",
            "6.2s 留出测试粤语（零文本方言泛化）",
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
    return presets


def _get_shared_backbones():
    """Return already-loaded (enc_wlbp, enc_dh2, vocos) if any engine has loaded them to save RAM."""
    enc_w, enc_d, voc = None, None, None
    for eng in _ENGINE_CACHE.values():
        if hasattr(eng, "enc_wlbp") and enc_w is None:
            enc_w = eng.enc_wlbp
        if hasattr(eng, "enc_dh2") and enc_d is None:
            enc_d = eng.enc_dh2
        if hasattr(eng, "encoders") and isinstance(eng.encoders, dict):
            if "wlbp6" in eng.encoders and enc_w is None:
                enc_w = eng.encoders["wlbp6"]
            if "dh2" in eng.encoders and enc_d is None:
                enc_d = eng.encoders["dh2"]
        if hasattr(eng, "vocos") and voc is None:
            voc = eng.vocos
    return enc_w, enc_d, voc


def _get_engine(mode: str, voice: str) -> Any:
    if mode not in MODE_META:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")
    if voice not in VOICE_META:
        raise HTTPException(status_code=400, detail=f"Unsupported voice: {voice}")

    vmeta = VOICE_META[voice]
    eng_kind = vmeta["engine"]
    ckpt_dir = Path(DEFAULT_CKPT_DIR)
    enc_w, enc_d, voc = _get_shared_backbones()

    if eng_kind == "v8":
        key = f"v8_{mode}"
        if key not in _ENGINE_CACHE:
            shared_encs = {}
            if enc_w is not None:
                shared_encs["wlbp6"] = enc_w
            if enc_d is not None:
                shared_encs["dh2"] = enc_d
            _ENGINE_CACHE[key] = StreamingArtificialLarynx(
                mode=mode,
                voice="studio_female",
                device="cpu",
                shared_encoders=shared_encs or None,
                shared_vocos=voc,
            )
        else:
            _ENGINE_CACHE[key].set_voice("studio_female")
        return _ENGINE_CACHE[key]

    # v10.1 RAG-Larynx Universal Multi-Speaker Engine
    ckpt_p = ckpt_dir / "larynx_v101_rag.pt"
    if not ckpt_p.exists():
        ckpt_p = ckpt_dir / "larynx_v10_rag.pt"
    if "v101" not in _ENGINE_CACHE:
        init_v = vmeta["v10_voice"] if vmeta["v10_voice"] != "custom_ref" else "zh_warm_female"
        _ENGINE_CACHE["v101"] = StreamingArtificialLarynxV10(
            voice=init_v,
            ckpt_path=str(ckpt_p),
            ckpt_dir=str(ckpt_dir),
            device="cpu",
            shared_enc_wlbp=enc_w,
            shared_enc_dh2=enc_d,
            shared_vocos=voc,
        )
    elif vmeta["v10_voice"] != "custom_ref":
        _ENGINE_CACHE["v101"].set_voice(vmeta["v10_voice"])
    return _ENGINE_CACHE["v101"]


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
        "version": "6.0.0-v10.1",
        "loaded_engines": list(_ENGINE_CACHE.keys()),
        "modes": MODE_META,
        "voices": VOICE_META,
        "sample_rate": SR,
    }


@app.get("/api/presets")
def list_presets():
    presets = _get_presets()
    items = [
        {
            "id": pid,
            "title": meta["title"],
            "subtitle": meta["subtitle"],
            "tag": meta["tag"],
            "audio_url": f"/api/presets/{pid}/audio",
            "reference_url": f"/api/presets/{pid}/reference" if meta["ref_path"] else None,
        }
        for pid, meta in presets.items()
    ]
    return {"presets": items, "modes": MODE_META, "voices": VOICE_META}


@app.get("/api/presets/{preset_id}/audio")
def get_preset_audio(preset_id: str):
    presets = _get_presets()
    if preset_id not in presets:
        raise HTTPException(status_code=404, detail="Preset not found")
    return FileResponse(
        str(presets[preset_id]["input_path"]),
        headers={"Cache-Control": "no-transform, public, max-age=3600"},
    )


@app.get("/api/presets/{preset_id}/reference")
def get_preset_reference(preset_id: str):
    presets = _get_presets()
    if preset_id not in presets or presets[preset_id]["ref_path"] is None:
        raise HTTPException(status_code=404, detail="Reference audio not found")
    return FileResponse(
        str(presets[preset_id]["ref_path"]),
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
    custom_ref_wav: Optional[Path] = None,
    custom_ref_name: Optional[str] = None,
) -> Dict[str, Any]:
    if dur_s < 0.08:
        raise HTTPException(status_code=400, detail="音频时长过短（至少需要 0.1 秒）")
    if dur_s > 60.0:
        raise HTTPException(status_code=400, detail="单次测试音频请控制在 60 秒以内")

    t0 = time.perf_counter()
    custom_f0_hz: Optional[float] = None
    with _ENGINE_LOCK:
        engine = _get_engine(mode, voice)
        if voice == "custom_ref":
            if custom_ref_wav is None or not custom_ref_wav.exists():
                raise HTTPException(status_code=400, detail="选择“自定义音色”时，请先上传一段 5–30 秒清晰原声。")
            ref_info = engine.set_reference_audio(str(custom_ref_wav), label="custom_ref")
            custom_f0_hz = ref_info.get("f0_hz")
        eng_ver = getattr(engine, "engine_version", "v10.1_rag")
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

    v_meta = VOICE_META.get(voice, {})
    v_label = v_meta.get("label", voice)
    v_short = v_meta.get("short", voice)
    if voice == "custom_ref" and custom_ref_name:
        hz_s = f" · {custom_f0_hz:.0f}Hz" if custom_f0_hz else ""
        v_label = f"自定义克隆 · {custom_ref_name}{hz_s}"
        v_short = f"克隆:{custom_ref_name[:10]}"

    return {
        "run_id": run_id,
        "source_name": source_name,
        "input_url": f"/api/outputs/{in_wav.name}",
        "output_url": f"/api/outputs/{out_wav.name}",
        "reference_url": ref_url,
        "metrics": {
            "mode": mode,
            "mode_label": MODE_META[mode]["label"],
            "voice": voice,
            "voice_label": v_label,
            "voice_short": v_short,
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
    voice: str = "zh_warm_female",
    chunk_ms: int = 256,
):
    if mode not in MODE_META:
        raise HTTPException(status_code=400, detail=f"Invalid mode: {mode}")
    if voice not in VOICE_META or voice == "custom_ref":
        raise HTTPException(status_code=400, detail=f"Invalid voice for GET preset: {voice}")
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
    voice: str = Form("zh_warm_female"),
    chunk_ms: int = Form(256),
    preset_id: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    ref_file: Optional[UploadFile] = File(None),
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

    custom_ref_wav: Optional[Path] = None
    custom_ref_name: Optional[str] = None
    if voice == "custom_ref":
        if ref_file is None or not ref_file.filename:
            raise HTTPException(status_code=400, detail="请上传一段 5–30 秒清晰参考音频用于实时克隆音色")
        rsuf = Path(ref_file.filename).suffix or ".bin"
        ref_raw = OUTPUT_DIR / f"{run_id}_ref_raw{rsuf}"
        rdata = await ref_file.read()
        if not rdata:
            raise HTTPException(status_code=400, detail="参考音频文件为空")
        ref_raw.write_bytes(rdata)
        custom_ref_wav = OUTPUT_DIR / f"{run_id}_ref.wav"
        try:
            ref_dur = _decode_to_wav_24k(ref_raw, custom_ref_wav)
            if ref_dur < 0.5:
                raise HTTPException(status_code=400, detail="参考音频时长过短（建议 5–30 秒清晰人声）")
        finally:
            ref_raw.unlink(missing_ok=True)
        custom_ref_name = ref_file.filename

    try:
        return _run_streaming_job(
            run_id,
            in_wav,
            out_wav,
            dur_s,
            mode,
            voice,
            chunk_ms,
            source_name,
            ref_url,
            custom_ref_wav=custom_ref_wav,
            custom_ref_name=custom_ref_name,
        )
    finally:
        if custom_ref_wav is not None:
            custom_ref_wav.unlink(missing_ok=True)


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
