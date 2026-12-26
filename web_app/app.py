"""
FastAPI Web Test Workbench for Software Artificial Larynx (软件版人工喉 · Gen-2 Multi-Voice).

Unified Real-Time Streaming Backend sharing ONE frozen SSL + Vocos backbone in RAM:
  - Flagship v8 Pure-Studio Female (`studio_female`: SSB0005, blind eval 4.18/5.0)
  - Gen-2 v9.1 Zero-kNN Multi-Speaker Causal CFM Studio Males (`zh_warm_male` SSB0629 3.79/5.0,
    `zh_deep_male` SSB0623 105Hz, `en_studio_male` LibriTTS-R)
  - Gen-2 v9.2 Zero-kNN Source-Filter Harmonic Refiner (`zh_warm_female` SSB0395,
    `zh_bright_female_v92` SSB0005, `en_studio_female` Expresso, `auto_match` Scheme-C adaptive
    voice matching with anti-drift speaker lock, and `custom_ref` zero-shot 3-10s voice cloning!)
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
from stream_larynx_v9 import StreamingArtificialLarynxV9  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
OUTPUT_DIR = Path(tempfile.gettempdir()) / "larynx_web_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
PRESET_CACHE_DIR = OUTPUT_DIR / "presets"
PRESET_CACHE_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="软件版人工喉 · Gen-2 多音色实时流式测试台", version="5.0.0")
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
    "studio_female": {
        "label": "录音棚清亮女声 · SSB0005（v8 旗舰 · 盲听 4.18/5.0 推荐）",
        "short": "录音棚女声(v8旗舰)",
        "engine": "v8",
        "v9_voice": None,
        "desc": "100% 真人录音棚女声检索增强 + 冻结 Vocos 感知回环精修（Round 7/8 独立盲听 4.18/5.0 全胜，零机械感、通透自然）",
    },
    "zh_warm_male": {
        "label": "录音棚温润男声 · SSB0629（Gen-2 v9.1 零码本 CFM · 盲听 3.79/5.0）",
        "short": "录音棚温润男声(v9.1)",
        "engine": "v91",
        "v9_voice": "zh_warm_male",
        "desc": "全新 16.54h / 1,802 说话人零码本因果 CFM 架构（彻底告别旧 aidataset 音色，台湾男声 4.05 / 跨性别女转男 3.95）",
    },
    "zh_deep_male": {
        "label": "录音棚磁性低沉男声 · SSB0623（Gen-2 v9.1 零码本 CFM · 105Hz）",
        "short": "磁性低沉男声(v9.1)",
        "engine": "v91",
        "v9_voice": "zh_deep_male",
        "desc": "AISHELL-3 录音棚低沉播音男声（105Hz 醇厚胸腔共鸣），同一 27 MB 零码本多说话人模型实时切换",
    },
    "en_studio_male": {
        "label": "录音棚英文播音男声 · LibriTTS-R（Gen-2 v9.1 零码本 CFM）",
        "short": "英文播音男声(v9.1)",
        "engine": "v91",
        "v9_voice": "en_studio_male",
        "desc": "LibriTTS-R 录音棚英文男声（139Hz），跨语种中英/方言均可直接使用",
    },
    "zh_warm_female": {
        "label": "录音棚温柔知性女声 · SSB0395（Gen-2 v9.2 声源滤波 · 198Hz）",
        "short": "温柔知性女声(v9.2)",
        "engine": "v92",
        "v9_voice": "zh_warm_female",
        "desc": "Gen-2 v9.2 解析谐波梳 + 一步确定性因果精修（198Hz 温柔女声，25 MB 全音色统一模型，CPU RTF ≈ 0.61）",
    },
    "zh_bright_female_v92": {
        "label": "录音棚清亮女声 · SSB0005 极速零码本（Gen-2 v9.2 · RTF 0.63）",
        "short": "清亮女声零码本(v9.2)",
        "engine": "v92",
        "v9_voice": "zh_bright_female",
        "desc": "无码本 25 MB 极速因果声源滤波版清亮女声（243Hz 精准基频锁定，无需 135 MB 码本，RTF 降低 25%）",
    },
    "en_studio_female": {
        "label": "录音棚英文表现力女声 · Expresso（Gen-2 v9.2 声源滤波）",
        "short": "英文表现力女声(v9.2)",
        "engine": "v92",
        "v9_voice": "en_studio_female",
        "desc": "Expresso 录音棚表现力女声（240Hz），支持任意中英文与方言实时还原",
    },
    "auto_match": {
        "label": "自动贴合输入声线 · Auto-Match（Gen-2 v9.2 方案 C）",
        "short": "自动贴合声线(v9.2)",
        "engine": "v92",
        "v9_voice": "auto_match",
        "desc": "因果声纹预测网络直接从输入气声判断说话人性别与音高并映射至录音棚声线流形（1.2s 自动锁定防句中跳变）",
    },
    "custom_ref": {
        "label": "自定义参考音频 · 零样本克隆本音 / 任意目标音色（上传 3–10s 原声）",
        "short": "自定义零样本音色(v9.2)",
        "engine": "v92",
        "v9_voice": "custom_ref",
        "desc": "上传任意 3–10 秒干净人声片段（本人过往正常录音或任意男女声），零样本实时克隆该目标音色！",
    },
}

MODE_META: Dict[str, Dict[str, Any]] = {
    "quality": {
        "label": "Quality（推荐 · 双路 SSL 最佳音质）",
        "encoders": "WavLM-base+ L6 + DistilHuBERT L2",
        "default_chunk_ms": 256,
        "desc": "双路滑窗因果 SSL（L=300ms, R=60ms）+ Gen-2 多说话人引擎 / v8 旗舰精修，CPU 稳定 RTF < 0.85",
    },
    "balanced": {
        "label": "Balanced（低延迟均衡 · 200ms 步长）",
        "encoders": "WavLM-base+ L6 + DistilHuBERT L2 / DistilHuBERT",
        "default_chunk_ms": 200,
        "desc": "200ms 步长均衡延迟与顺滑度（v8 旗舰音色切换单路 DistilHuBERT 加速，v9.1/v9.2 保持全双路音质）",
    },
    "fast": {
        "label": "Fast（100ms 低延迟流式）",
        "encoders": "100ms 小块因果流式",
        "default_chunk_ms": 100,
        "desc": "100ms 极速分块步长，适合超低延迟实时交互测试",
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

    if eng_kind == "v8":
        key = f"v8_{mode}"
        if key not in _ENGINE_CACHE:
            _ENGINE_CACHE[key] = StreamingArtificialLarynx(mode=mode, voice="studio_female", device="cpu")
        else:
            _ENGINE_CACHE[key].set_voice("studio_female")
        return _ENGINE_CACHE[key]

    enc_w, enc_d, voc = _get_shared_backbones()
    if eng_kind == "v91":
        ckpt_p = ckpt_dir / "larynx_v91_cfm.pt"
        if not ckpt_p.exists():
            ckpt_p = ckpt_dir / "larynx_v9_cfm.pt"
        if not ckpt_p.exists():
            # Graceful fallback to v9.2 if v9.1 not present
            eng_kind = "v92"
        else:
            if "v91" not in _ENGINE_CACHE:
                _ENGINE_CACHE["v91"] = StreamingArtificialLarynxV9(
                    voice=vmeta["v9_voice"],
                    ckpt_path=str(ckpt_p),
                    voice_bank_path=str(ckpt_dir / "v9_studio_voice_bank.pt"),
                    n_steps=4,
                    cfg_scale=1.0,
                    infer_sigma_0=0.15,
                    device="cpu",
                    shared_enc_wlbp=enc_w,
                    shared_enc_dh2=enc_d,
                    shared_vocos=voc,
                )
            else:
                _ENGINE_CACHE["v91"].set_voice(vmeta["v9_voice"])
            return _ENGINE_CACHE["v91"]

    # v9.2 SF-Harmonic Refiner (female / auto_match / custom_ref)
    ckpt_p = ckpt_dir / "larynx_v92_sf.pt"
    if not ckpt_p.exists():
        ckpt_p = ckpt_dir / "larynx_v91_cfm.pt"
    if "v92" not in _ENGINE_CACHE:
        init_v = vmeta["v9_voice"] if vmeta["v9_voice"] != "custom_ref" else "auto_match"
        _ENGINE_CACHE["v92"] = StreamingArtificialLarynxV9(
            voice=init_v,
            ckpt_path=str(ckpt_p),
            voice_bank_path=str(ckpt_dir / "v9_studio_voice_bank.pt"),
            device="cpu",
            shared_enc_wlbp=enc_w,
            shared_enc_dh2=enc_d,
            shared_vocos=voc,
        )
    elif vmeta["v9_voice"] != "custom_ref":
        _ENGINE_CACHE["v92"].set_voice(vmeta["v9_voice"])
    return _ENGINE_CACHE["v92"]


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
        "version": "5.0.0-gen2",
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
                raise HTTPException(status_code=400, detail="选择“自定义参考音频”时，请先上传一段 3–10 秒干净原声。")
            ref_info = engine.set_reference_audio(str(custom_ref_wav), label="custom_ref")
            custom_f0_hz = ref_info.get("f0_hz")
        eng_ver = getattr(engine, "engine_version", "v9")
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
        v_label = f"自定义零样本克隆 · {custom_ref_name}{hz_s}"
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
    voice: str = "studio_female",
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
    voice: str = Form("studio_female"),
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
            raise HTTPException(status_code=400, detail="请上传一段 3–10 秒干净参考音频用于零样本克隆音色")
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
                raise HTTPException(status_code=400, detail="参考音频时长过短（建议 3–10 秒清晰人声）")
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
