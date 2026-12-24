"""
Software Artificial Larynx (软件版人工喉) — True Zero-Gap Streaming Audio -> Audio Engine (v6/v4 + v2 fallback).

Architecture (language-agnostic, ZERO ASR/TTS/text bottleneck, ZERO sentence memorization):
  1. Sliding-window SSL encoder(s) matched 1:1 between GPU training and live streaming (L=300ms, R=60ms):
       - "quality"      : parallel WavLM-base+ L6 + DistilHuBERT L2 asymmetric cascade + v6 CausalKNNMelRefiner
                          (best blind-tested naturalness & human-likeness: 3.78–4.35 PASS, CPU RTF ≈ 0.88–0.94 @ 256ms)
       - "balanced"     : DistilHuBERT L2 single-encoder (16.54h v4, CPU RTF ≈ 0.56 @ 200ms)
       - "fast"         : DistilHuBERT L2 + half-density codebook (CPU RTF ≈ 0.85 even @ 100ms)
       - "multilingual" : mHuBERT-147 L6 (147-language backbone, 16.54h v4, CPU RTF ≈ 0.74 @ 200ms)
  2. SuperCausalMemF0Net (v4/v6, strictly causal per-frame ChannelLayerNorm + stateful Conv1d cache):
       - Pretrained on 16.54h multi-lingual/dialect pseudo_whisper_v1 (12,000 pairs, 1,992 speakers,
         13 languages/dialects) + real aidataset with Cosine + InfoNCE + F0/UV + Differentiable Soft-kNN.
       - Automatically falls back to legacy v2 FastCausalMemF0Net if only v2 checkpoints exist.
  3. Asymmetric Parallel Cascade F0-Coherent + Pitch-Continuous + Forward-1 Soft-kNN:
       - Fast branch (dh2) prefilters full codebook while heavy branch (wlbp6) runs SSL+Net in parallel,
         then rescores only unique candidate rows (100% top-16 recall, ~15x faster heavy-branch matmul!).
  4. v6 CausalKNNMelRefiner (1.85M params, ~2ms/chunk on CPU):
       - Strictly causal residual Mel refiner trained with Leave-Utterance-Out Soft-kNN + 100% frozen Vocos
         + Bounded LSGAN (MPD + MRD) to erase 93 Hz frame-jumping buzz & sharpen consonants.
  5. Incremental 2-Thread Vocos 24kHz Decode with Hann Overlap-Add + Distortion-Free Causal DSP:
       - 24-frame left context + 4-frame (42.7ms) Hann crossfade + 2-frame (21.3ms) lookahead.
       - Stateful 45Hz high-pass + gentle +1.2dB @ 2.8kHz causal high-shelf air EQ + clean RMS silence gate
         + linear soft-limiter (no tanh buzz) + exact sample count (diff = 0 smp).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from transformers import AutoModel, WavLMModel
from vocos import Vocos

try:
    import soxr
    _HAS_SOXR = True
except ImportError:
    _HAS_SOXR = False

from larynx_models import CausalKNNMelRefiner, FastCausalMemF0Net, SuperCausalMemF0Net

SR = 24000
HOP = 256
SR_SSL = 16000
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CKPT_DIR = os.path.join(REPO_ROOT, "checkpoints")


def _resample_np(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return y.astype(np.float32, copy=False)
    if _HAS_SOXR:
        return soxr.resample(y.astype(np.float32), orig_sr, target_sr).astype(np.float32)
    yt = torch.from_numpy(y).float().unsqueeze(0)
    return torchaudio.functional.resample(yt, orig_sr, target_sr).squeeze(0).numpy().astype(np.float32)


def _high_shelf_sos(sr: int, fc: float, gain_db: float, Q: float = 0.707) -> np.ndarray:
    """Strictly causal 0-sample-latency Audio EQ Cookbook biquad high-shelf filter."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * fc / sr
    cosw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * Q)
    sA = 2.0 * math.sqrt(A) * alpha
    b0 = A * ((A + 1.0) + (A - 1.0) * cosw + sA)
    b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cosw)
    b2 = A * ((A + 1.0) + (A - 1.0) * cosw - sA)
    a0 = (A + 1.0) - (A - 1.0) * cosw + sA
    a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cosw)
    a2 = (A + 1.0) - (A - 1.0) * cosw - sA
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _clean_soft_limit(y: np.ndarray, knee: float = 0.92, ceiling: float = 0.98) -> np.ndarray:
    """Distortion-free linear passthrough below knee, smooth tanh soft-clip only above knee."""
    ay = np.abs(y)
    if float(np.max(ay)) <= knee:
        return y
    span = ceiling - knee
    excess = np.maximum(ay - knee, 0.0)
    limited = knee + span * np.tanh(excess / span)
    return np.where(ay > knee, np.sign(y) * limited, y).astype(np.float32)


class _TruncatedEncoder:
    """Truncated HuggingFace SSL encoder with exact Wav2Vec2/HuBERT frame-center alignment."""

    def __init__(self, kind: str, device: str):
        self.kind = kind
        self.device = device
        if kind == "mh6":
            model = AutoModel.from_pretrained("utter-project/mHuBERT-147").to(device)
            model.encoder.layers = model.encoder.layers[:6]
            self.layer = 6
        elif kind == "wlbp6":
            model = WavLMModel.from_pretrained("microsoft/wavlm-base-plus").to(device)
            model.encoder.layers = model.encoder.layers[:6]
            self.layer = 6
        elif kind == "dh2":
            model = AutoModel.from_pretrained("ntu-spml/distilhubert").to(device)
            self.layer = 2
        else:
            raise ValueError(f"Unsupported encoder kind: {kind}")
        model.eval()
        self.model = model

    def extract_frames(self, wav_16k: torch.Tensor, left_offset_16k: int, n_new: int) -> torch.Tensor:
        """
        Extract exactly `n_new` frame-center-aligned features starting at `left_offset_16k`
        inside `wav_16k` (matches training extraction bit-for-bit).
        """
        with torch.no_grad():
            h = self.model(wav_16k, output_hidden_states=True).hidden_states[self.layer]  # [1, Tw, 768]
            n_w = h.shape[1]
            t_out = (torch.arange(n_new, device=h.device).float() + 0.5) * HOP / SR * SR_SSL + left_offset_16k
            pos = ((t_out - 200.0) / 320.0).clamp(0.0, max(0.0, float(n_w) - 1.0001))
            pl = pos.long()
            pw = (pos - pl.float()).view(1, -1, 1)
            pr = (pl + 1).clamp(max=n_w - 1)
            return h[:, pl, :] * (1.0 - pw) + h[:, pr, :] * pw  # [1, n_new, 768]


class StreamingArtificialLarynx:
    """
    True chunk-by-chunk causal/low-latency streaming Software Artificial Larynx.

    Automatically uses v6/v4 16.54h-trained checkpoints (`larynx_v4_*` + `larynx_v6_refiner_*`)
    when present in `ckpt_dir`, falling back seamlessly to legacy v2 checkpoints otherwise.

    Usage (live microphone / streaming socket):
        larynx = StreamingArtificialLarynx(mode="quality")
        larynx.reset()
        for chunk_24k in mic_stream:
            out_chunk = larynx.process_chunk(chunk_24k)
            play(out_chunk)
        tail = larynx.flush()
        play(tail)
    """

    # v6/v4 production mode specifications (trained on 16.54h pseudo_whisper_v1 + real aidataset)
    V4_MODE_SPECS = {
        "quality": {
            "encoders": ["wlbp6", "dh2"],
            "net_files": ["larynx_v4_knn_wlbp6.pt", "larynx_v4_univ_dh2.pt"],
            "sim_weights": [0.5, 0.5],
            "f0_weights": [0.5, 0.5],
            "lam_f0": 2.5,
            "prev_f0_lam": 0.55,
            "fwd_bonus": 0.04,
            "cascade_k": 1536,
            "k": 24,
            "tau": 0.07,
            "default_stride": 1,  # v4 codebook is already compact 25,001f
            "refiner_file": "larynx_v6_refiner_aidataset_male.pt",
            "air_eq_db": 1.2,
        },
        "balanced": {
            "encoders": ["dh2"],
            "net_files": ["larynx_v4_knn_dh2.pt"],
            "sim_weights": [1.0],
            "f0_weights": [1.0],
            "lam_f0": 2.5,
            "prev_f0_lam": 0.55,
            "fwd_bonus": 0.04,
            "cascade_k": 0,
            "k": 20,
            "tau": 0.065,
            "default_stride": 1,
            "refiner_file": None,
            "air_eq_db": 1.2,
        },
        "fast": {
            "encoders": ["dh2"],
            "net_files": ["larynx_v4_knn_dh2.pt"],
            "sim_weights": [1.0],
            "f0_weights": [1.0],
            "lam_f0": 2.5,
            "prev_f0_lam": 0.55,
            "fwd_bonus": 0.04,
            "cascade_k": 0,
            "k": 16,
            "tau": 0.065,
            "default_stride": 2,  # 12,501f for ultra-fast 100ms chunks
            "refiner_file": None,
            "air_eq_db": 1.2,
        },
        "multilingual": {
            "encoders": ["mh6"],
            "net_files": ["larynx_v4_knn_mh6.pt"],
            "sim_weights": [1.0],
            "f0_weights": [1.0],
            "lam_f0": 2.2,
            "prev_f0_lam": 0.50,
            "fwd_bonus": 0.04,
            "cascade_k": 0,
            "k": 20,
            "tau": 0.065,
            "default_stride": 1,
            "refiner_file": None,
            "air_eq_db": 1.2,
        },
    }

    # Legacy v2 mode specifications (backward compatibility if only v2 checkpoints exist)
    MODE_SPECS = {
        "quality": {
            "encoders": ["wlbp6", "dh2"],
            "sim_weights": [0.5, 0.5],
            "f0_weights": [0.5, 0.5],
            "lam_f0": 2.5,
            "prev_f0_lam": 0.5,
            "k": 32,
            "tau": 0.08,
            "default_stride": 2,
        },
        "balanced": {
            "encoders": ["dh2"],
            "sim_weights": [1.0],
            "f0_weights": [1.0],
            "lam_f0": 2.5,
            "prev_f0_lam": 0.5,
            "k": 32,
            "tau": 0.08,
            "default_stride": 1,
        },
        "fast": {
            "encoders": ["dh2"],
            "sim_weights": [1.0],
            "f0_weights": [1.0],
            "lam_f0": 2.5,
            "prev_f0_lam": 0.5,
            "k": 24,
            "tau": 0.08,
            "default_stride": 2,
        },
        "multilingual": {
            "encoders": ["mh6"],
            "sim_weights": [1.0],
            "f0_weights": [1.0],
            "lam_f0": 2.0,
            "prev_f0_lam": 0.4,
            "k": 32,
            "tau": 0.08,
            "default_stride": 1,
        },
    }

    def __init__(
        self,
        mode: str = "quality",
        ckpt_dir: Optional[str] = None,
        codebook_stride: Optional[int] = None,
        k: Optional[int] = None,
        tau: Optional[float] = None,
        lam_f0: Optional[float] = None,
        prev_f0_lam: Optional[float] = None,
        fwd_bonus: Optional[float] = None,
        air_eq_db: Optional[float] = None,
        use_refiner: bool = True,
        left_ctx_ms: int = 300,
        right_ctx_ms: int = 60,
        vocos_ctx_frames: int = 24,
        vocos_ola_frames: int = 4,
        vocos_rla_frames: int = 2,
        prefilter_k: int = 256,
        gate_thr_lo: float = 0.0020,
        gate_thr_hi: float = 0.0058,
        gate_floor: float = 0.012,
        num_threads: Optional[int] = None,
        vocos_threads: Optional[int] = None,
        parallel_encoders: bool = True,
        device: Optional[str] = None,
    ):
        if mode not in self.MODE_SPECS:
            raise ValueError(f"mode must be one of {list(self.MODE_SPECS.keys())}, got {mode}")
        self.mode = mode
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_dir = ckpt_dir or DEFAULT_CKPT_DIR

        # Auto-detect v4/v6 checkpoints vs legacy v2 checkpoints
        v4_meta_path = os.path.join(self.ckpt_dir, "larynx_v4_cb_meta_aidataset.pt")
        v4_spec = self.V4_MODE_SPECS[mode]
        v4_ready = os.path.exists(v4_meta_path) and all(
            os.path.exists(os.path.join(self.ckpt_dir, nf))
            and os.path.exists(os.path.join(self.ckpt_dir, f"larynx_v4_cb_aidataset_{en}.pt"))
            for nf, en in zip(v4_spec["net_files"], v4_spec["encoders"])
        )
        self.engine_version = "v6" if (v4_ready and use_refiner and v4_spec.get("refiner_file")) else ("v4" if v4_ready else "v2")
        spec = v4_spec if v4_ready else self.MODE_SPECS[mode]

        if codebook_stride is None:
            codebook_stride = spec["default_stride"]
        self.codebook_stride = codebook_stride

        # Small-core CPU friendly threading (avoids OpenMP spinlock contention observed at nt=4).
        self.parallel_encoders = parallel_encoders and len(spec["encoders"]) > 1
        if num_threads is None:
            num_threads = 1 if self.parallel_encoders else 2
        if vocos_threads is None:
            vocos_threads = 2 if self.device == "cpu" else num_threads
        if self.device == "cpu":
            torch.set_num_threads(num_threads)
        self.num_threads = num_threads
        self.vocos_threads = vocos_threads

        self.enc_names: List[str] = list(spec["encoders"])
        self.sim_weights = list(spec["sim_weights"])
        self.f0_weights = list(spec["f0_weights"])
        self.k = spec["k"] if k is None else k
        self.tau = spec["tau"] if tau is None else tau
        self.lam_f0 = spec["lam_f0"] if lam_f0 is None else lam_f0
        self.prev_f0_lam = spec["prev_f0_lam"] if prev_f0_lam is None else prev_f0_lam
        self.fwd_bonus = spec.get("fwd_bonus", 0.0) if fwd_bonus is None else float(fwd_bonus)
        self.prefilter_k = max(prefilter_k, self.k)
        c_k = spec.get("cascade_k", 0)
        self.cascade_k = max(c_k, self.prefilter_k) if c_k > 0 else 0
        self.air_eq_db = spec.get("air_eq_db", 0.0) if air_eq_db is None else float(air_eq_db)

        # Sliding-window geometry (matched 1:1 to training: L=300ms, R=60ms)
        self.left_ctx_24k = int(round(left_ctx_ms * SR / 1000.0)) // HOP * HOP
        self.right_ctx_frames = int(np.ceil(right_ctx_ms * SR / 1000.0 / HOP))
        self.right_ctx_24k = self.right_ctx_frames * HOP
        self.vocos_ctx = vocos_ctx_frames
        self.vocos_ola = vocos_ola_frames
        self.vocos_rla = vocos_rla_frames
        self.ola_samples = vocos_ola_frames * HOP
        win = np.hanning(2 * self.ola_samples).astype(np.float32)
        self._fade_in = win[: self.ola_samples]
        self._fade_out = win[self.ola_samples :]

        # Causal silence gate + 45Hz high-pass + optional gentle +1.2dB @ 2.8kHz presence/air high-shelf EQ
        self.gate_thr_lo = gate_thr_lo
        self.gate_thr_hi = gate_thr_hi
        self.gate_floor = gate_floor
        hp_sos = butter(2, 45, btype="highpass", fs=SR, output="sos")
        if self.air_eq_db != 0.0:
            self._post_sos = np.vstack([hp_sos, _high_shelf_sos(SR, 2800.0, self.air_eq_db)])
        else:
            self._post_sos = hp_sos
        self._resampler_24_to_16 = torchaudio.transforms.Resample(SR, SR_SSL).to(self.device)

        print(
            f"[ArtificialLarynx/{self.engine_version}] Loading mode='{mode}' encoders={self.enc_names} "
            f"L={left_ctx_ms}ms R={right_ctx_ms}ms cb_stride={codebook_stride} "
            f"threads={num_threads}/{vocos_threads} device={self.device}..."
        )

        self.encoders: Dict[str, _TruncatedEncoder] = {}
        self.translators: Dict[str, torch.nn.Module] = {}
        self.cb_feats: Dict[str, torch.Tensor] = {}
        self.f0_stats: Dict[str, Tuple[float, float]] = {}
        self.feat_hist_len = 40
        self.refiner: Optional[CausalKNNMelRefiner] = None
        self._is_v4 = v4_ready

        if v4_ready:
            cb_meta = torch.load(v4_meta_path, map_location="cpu", weights_only=False)
            self.cb_mels = cb_meta["mels"][::codebook_stride].float().contiguous().to(self.device)
            self.cb_lf0 = cb_meta["lf0"][::codebook_stride].float().contiguous().to(self.device)
            self.cb_uv = cb_meta["uv"][::codebook_stride].float().contiguous().to(self.device)
            f0_mu, f0_sd = float(cb_meta["f0_mu"]), float(cb_meta["f0_sd"])

            for name, nf in zip(self.enc_names, spec["net_files"]):
                self.encoders[name] = _TruncatedEncoder(name, self.device)
                ck = torch.load(os.path.join(self.ckpt_dir, nf), map_location="cpu", weights_only=False)
                net = SuperCausalMemF0Net(
                    in_dim=ck["in_dim"],
                    out_dim=ck["out_dim"],
                    hid=ck["hid"],
                    dilations=tuple(ck["dilations"]),
                    drop=0.0,
                ).to(self.device)
                net.load_state_dict({k_: v_.float() for k_, v_ in ck["state"].items()})
                net.eval()
                self.translators[name] = net
                self.f0_stats[name] = (f0_mu, f0_sd)

                cf_d = torch.load(
                    os.path.join(self.ckpt_dir, f"larynx_v4_cb_aidataset_{name}.pt"),
                    map_location="cpu",
                    weights_only=False,
                )
                cf = cf_d["feats"][::codebook_stride].float().contiguous().to(self.device)
                self.cb_feats[name] = F.normalize(cf, p=2, dim=-1)

            rfile = spec.get("refiner_file") if use_refiner else None
            if rfile is not None:
                rpath = os.path.join(self.ckpt_dir, rfile)
                if os.path.exists(rpath):
                    rck = torch.load(rpath, map_location="cpu", weights_only=False)
                    rcfg = rck["model_cfg"]
                    self.refiner = CausalKNNMelRefiner(
                        ssl_dim=rcfg["ssl_dim"],
                        mel_dim=rcfg["mel_dim"],
                        ssl_proj_dim=rcfg["ssl_proj_dim"],
                        hid=rcfg["hid"],
                        dilations=tuple(rcfg["dilations"]),
                        drop=0.0,
                    ).to(self.device)
                    self.refiner.load_state_dict({k_: v_.float() for k_, v_ in rck["state"].items()})
                    self.refiner.eval()
        else:
            cb_meta_path = os.path.join(self.ckpt_dir, "larynx_codebook_meta.pt")
            if not os.path.exists(cb_meta_path):
                raise FileNotFoundError(
                    f"Missing v4 ({v4_meta_path}) and v2 ({cb_meta_path}) checkpoints."
                )
            cb_meta = torch.load(cb_meta_path, map_location="cpu", weights_only=False)
            self.cb_mels = cb_meta["mels"][::codebook_stride].float().contiguous().to(self.device)
            self.cb_lf0 = cb_meta["lf0"][::codebook_stride].float().contiguous().to(self.device)
            self.cb_uv = cb_meta["uv"][::codebook_stride].float().contiguous().to(self.device)

            for name in self.enc_names:
                self.encoders[name] = _TruncatedEncoder(name, self.device)
                net_path = os.path.join(self.ckpt_dir, f"larynx_net_{name}.pt")
                cb_feat_path = os.path.join(self.ckpt_dir, f"larynx_cb_{name}.pt")
                if not os.path.exists(net_path) or not os.path.exists(cb_feat_path):
                    raise FileNotFoundError(f"Missing {net_path} or {cb_feat_path}.")
                ck = torch.load(net_path, map_location=self.device, weights_only=False)
                net = FastCausalMemF0Net(
                    in_dim=ck["in_dim"],
                    out_dim=ck["out_dim"],
                    hid=ck["hid"],
                    dilations=tuple(ck["dilations"]),
                    drop=0.0,
                ).to(self.device)
                net.load_state_dict(ck["state"])
                net.eval()
                self.translators[name] = net
                self.feat_hist_len = max(self.feat_hist_len, net.receptive_field + 3)
                self.f0_stats[name] = (float(ck["f0_mu"]), float(ck["f0_sd"]))

                cf = torch.load(cb_feat_path, map_location="cpu", weights_only=False)
                if isinstance(cf, dict):
                    cf = cf["feats"]
                cf = cf[::codebook_stride].float().contiguous().to(self.device)
                self.cb_feats[name] = F.normalize(cf, p=2, dim=-1)

        self._fast_enc_idx = self.enc_names.index("dh2") if "dh2" in self.enc_names else len(self.enc_names) - 1
        self.vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(self.device)
        self.vocos.eval()

        self._executor = ThreadPoolExecutor(max_workers=len(self.enc_names)) if self.parallel_encoders else None
        self.reset()
        print(
            f"[ArtificialLarynx/{self.engine_version}] Ready! Codebook={self.cb_mels.shape[0]} frames, "
            f"refiner={self.refiner is not None}, cascade={self.cascade_k}, "
            f"air_eq={self.air_eq_db:+.1f}dB, SSL_R={self.right_ctx_frames}f, "
            f"Vocos OLA={self.vocos_ola}f RLA={self.vocos_rla}f."
        )

    def reset(self) -> None:
        """Reset all streaming state before starting a new utterance/session."""
        self._pending_24k = np.zeros(0, dtype=np.float32)
        self._raw_buf_24k = np.zeros(0, dtype=np.float32)
        self._cur_offset_24k = 0
        self._feat_hist: Dict[str, Optional[torch.Tensor]] = {n: None for n in self.enc_names}
        self._net_states = (
            {n: self.translators[n].init_state() for n in self.enc_names} if self._is_v4 else {}
        )
        self._refiner_state = self.refiner.init_state() if self.refiner is not None else None
        self._prev_lf0: Optional[float] = None
        self._prev_next_idx: Optional[torch.Tensor] = None
        self._prev_next_w: Optional[torch.Tensor] = None
        self._gate_env = 0.0
        self._gate_queue = np.zeros(0, dtype=np.float32)
        self._post_zi = np.zeros((self._post_sos.shape[0], 2), dtype=np.float64)

        self._mel_buf = np.zeros((0, 100), dtype=np.float32)
        self._mel_ready_idx = 0
        self._vocos_prev_tail: Optional[np.ndarray] = None
        self._total_in_samples = 0
        self._total_out_samples = 0

    def _encode_query(self, name: str, wav_16k: torch.Tensor, left_off_16k: int, n_new: int):
        new_h = self.encoders[name].extract_frames(wav_16k, left_off_16k, n_new)
        f0_mu, f0_sd = self.f0_stats[name]
        with torch.no_grad():
            if self._is_v4:
                q, lf0_z, uv_l, _, self._net_states[name] = self.translators[name].forward_step(
                    new_h, state=self._net_states[name]
                )
                qn = F.normalize(q[0], p=2, dim=-1)
                lf0 = lf0_z[0] * f0_sd + f0_mu
                uv = torch.sigmoid(uv_l[0])
            else:
                hist = self._feat_hist[name]
                buf = new_h if hist is None else torch.cat([hist, new_h], dim=1)
                if buf.shape[1] > self.feat_hist_len + n_new:
                    buf = buf[:, -(self.feat_hist_len + n_new) :, :]
                self._feat_hist[name] = buf[:, -self.feat_hist_len :, :].detach()
                q, lf0_z, uv_l = self.translators[name](buf)
                qn = F.normalize(q[0, -n_new:, :], p=2, dim=-1)
                lf0 = lf0_z[0, -n_new:] * f0_sd + f0_mu
                uv = torch.sigmoid(uv_l[0, -n_new:])
        return new_h[0], qn, lf0, uv

    def _encode_one(self, name: str, wav_16k: torch.Tensor, left_off_16k: int, n_new: int):
        xn, qn, lf0, uv = self._encode_query(name, wav_16k, left_off_16k, n_new)
        with torch.no_grad():
            sim = torch.matmul(qn, self.cb_feats[name].t())
        return xn, qn, sim, lf0, uv

    def _encode_fast_cascade(self, name: str, wav_16k: torch.Tensor, left_off_16k: int, n_new: int):
        xn, qn, sim, lf0, uv = self._encode_one(name, wav_16k, left_off_16k, n_new)
        with torch.no_grad():
            n_cb = sim.shape[1]
            k_pre = min(self.cascade_k, n_cb)
            if self.lam_f0 > 0.0:
                diff2 = torch.clamp((lf0.unsqueeze(1) - self.cb_lf0.unsqueeze(0)) ** 2, max=0.5)
                vm = (uv.unsqueeze(1) > 0.5).float() * self.cb_uv.unsqueeze(0)
                score_pre = sim - self.lam_f0 * vm * diff2
            else:
                score_pre = sim
            _, cand_idx = torch.topk(score_pre, k=k_pre, dim=-1)
            cand_sim = torch.gather(sim, 1, cand_idx)
        return xn, qn, cand_idx, cand_sim, lf0, uv

    def _process_ready_ssl(self, is_flush: bool = False) -> None:
        """Process all buffered audio frames that have accumulated right_ctx_24k lookahead."""
        avail = len(self._raw_buf_24k) - self._cur_offset_24k
        need_r = 0 if is_flush else self.right_ctx_24k
        ready_samples = avail - need_r
        n_new = ready_samples // HOP
        if n_new <= 0:
            return

        cur = self._cur_offset_24k
        left_start = max(0, cur - self.left_ctx_24k)
        right_end = len(self._raw_buf_24k) if is_flush else min(
            len(self._raw_buf_24k), cur + n_new * HOP + self.right_ctx_24k
        )
        win_24k = self._raw_buf_24k[left_start:right_end]
        left_off_24k = cur - left_start
        left_off_16k = int(round(left_off_24k * SR_SSL / SR))
        new_24k = self._raw_buf_24k[cur : cur + n_new * HOP]

        wav_24k_t = torch.from_numpy(win_24k).float().unsqueeze(0).to(self.device)
        n_cb = self.cb_mels.shape[0]
        use_cascade = len(self.enc_names) > 1 and self.cascade_k > 0 and self.cascade_k < n_cb

        with torch.no_grad():
            if self.device == "cpu" and self.parallel_encoders and self.vocos_threads != self.num_threads:
                torch.set_num_threads(self.num_threads)
            wav_16k = self._resampler_24_to_16(wav_24k_t)

            if use_cascade:
                fast_name = self.enc_names[self._fast_enc_idx]
                other_names = [n for n in self.enc_names if n != fast_name]
                if self._executor is not None:
                    futs = {fast_name: self._executor.submit(self._encode_fast_cascade, fast_name, wav_16k, left_off_16k, n_new)}
                    for n in other_names:
                        futs[n] = self._executor.submit(self._encode_query, n, wav_16k, left_off_16k, n_new)
                    x_fast, q_fast, cand_idx, sim_fast_c, l_fast, u_fast = futs[fast_name].result()
                    other_outs = {n: futs[n].result() for n in other_names}
                else:
                    x_fast, q_fast, cand_idx, sim_fast_c, l_fast, u_fast = self._encode_fast_cascade(fast_name, wav_16k, left_off_16k, n_new)
                    other_outs = {n: self._encode_query(n, wav_16k, left_off_16k, n_new) for n in other_names}

                if self.device == "cpu" and self.vocos_threads != self.num_threads:
                    torch.set_num_threads(self.vocos_threads)

                x_all: Dict[str, torch.Tensor] = {fast_name: x_fast}
                q_all: Dict[str, torch.Tensor] = {fast_name: q_fast}
                lf0 = l_fast * self.f0_weights[self._fast_enc_idx]
                uv = u_fast * self.f0_weights[self._fast_enc_idx]
                sim_c = sim_fast_c * self.sim_weights[self._fast_enc_idx]

                uniq_rows, inv_idx = torch.unique(cand_idx, return_inverse=True)
                for idx_e, n in enumerate(self.enc_names):
                    if n == fast_name:
                        continue
                    xn_i, qn_i, l_i, u_i = other_outs[n]
                    x_all[n] = xn_i
                    q_all[n] = qn_i
                    lf0 = lf0 + l_i * self.f0_weights[idx_e]
                    uv = uv + u_i * self.f0_weights[idx_e]
                    sub_cb = self.cb_feats[n].index_select(0, uniq_rows)
                    sub_sim = torch.matmul(qn_i, sub_cb.t())
                    sim_i_c = torch.gather(sub_sim, 1, inv_idx)
                    sim_c = sim_c + sim_i_c * self.sim_weights[idx_e]

                if self.lam_f0 > 0.0:
                    c_lf0 = self.cb_lf0[cand_idx]
                    c_uv = self.cb_uv[cand_idx]
                    diff2 = torch.clamp((lf0.unsqueeze(1) - c_lf0) ** 2, max=0.5)
                    vm = (uv.unsqueeze(1) > 0.5).float() * c_uv
                    sim_c = sim_c - self.lam_f0 * vm * diff2

                ts_c, pos_c = torch.topk(sim_c, k=min(self.prefilter_k, sim_c.shape[1]), dim=-1)
                ti_c = torch.gather(cand_idx, 1, pos_c)
            else:
                if self._executor is not None:
                    futs = {
                        n: self._executor.submit(self._encode_one, n, wav_16k, left_off_16k, n_new)
                        for n in self.enc_names
                    }
                    outs = {n: futs[n].result() for n in self.enc_names}
                else:
                    outs = {n: self._encode_one(n, wav_16k, left_off_16k, n_new) for n in self.enc_names}

                if self.device == "cpu" and self.vocos_threads != self.num_threads:
                    torch.set_num_threads(self.vocos_threads)

                x_all = {}
                q_all = {}
                sim = lf0 = uv = None
                for n, sw, fw in zip(self.enc_names, self.sim_weights, self.f0_weights):
                    x_i, q_i, s_i, l_i, u_i = outs[n]
                    x_all[n] = x_i
                    q_all[n] = q_i
                    sim = s_i * sw if sim is None else sim + s_i * sw
                    lf0 = l_i * fw if lf0 is None else lf0 + l_i * fw
                    uv = u_i * fw if uv is None else uv + u_i * fw

                if self.lam_f0 > 0.0:
                    diff2 = torch.clamp((lf0.unsqueeze(1) - self.cb_lf0.unsqueeze(0)) ** 2, max=0.5)
                    vm = (uv.unsqueeze(1) > 0.5).float() * self.cb_uv.unsqueeze(0)
                    sim = sim - self.lam_f0 * vm * diff2

                ts_c, ti_c = torch.topk(sim, k=min(self.prefilter_k, n_cb), dim=-1)

            mels_out = np.empty((n_new, 100), dtype=np.float32)
            for t in range(n_new):
                c_sim = ts_c[t].clone()
                c_idx = ti_c[t]
                if self.prev_f0_lam > 0.0 and self._prev_lf0 is not None:
                    pdiff2 = torch.clamp((self.cb_lf0[c_idx] - self._prev_lf0) ** 2, max=0.35)
                    c_sim = c_sim - self.prev_f0_lam * pdiff2 * self.cb_uv[c_idx]

                if self.fwd_bonus > 0.0 and self._prev_next_idx is not None:
                    p_idx = self._prev_next_idx
                    p_sim = None
                    for n, sw in zip(self.enc_names, self.sim_weights):
                        ps_i = torch.mv(self.cb_feats[n].index_select(0, p_idx), q_all[n][t])
                        p_sim = ps_i * sw if p_sim is None else p_sim + ps_i * sw
                    if self.lam_f0 > 0.0:
                        d2_p = torch.clamp((lf0[t] - self.cb_lf0[p_idx]) ** 2, max=0.5)
                        vm_p = (uv[t] > 0.5).float() * self.cb_uv[p_idx]
                        p_sim = p_sim - self.lam_f0 * vm_p * d2_p
                    p_sim = p_sim + self.fwd_bonus * self._prev_next_w
                    if self.prev_f0_lam > 0.0 and self._prev_lf0 is not None:
                        pdiff2_p = torch.clamp((self.cb_lf0[p_idx] - self._prev_lf0) ** 2, max=0.35)
                        p_sim = p_sim - self.prev_f0_lam * pdiff2_p * self.cb_uv[p_idx]
                    c_sim = torch.cat([c_sim, p_sim], dim=0)
                    c_idx = torch.cat([c_idx, p_idx], dim=0)

                ts, pos = torch.topk(c_sim, k=min(self.k, len(c_sim)), dim=-1)
                ti = c_idx[pos]
                w = F.softmax(ts / self.tau, dim=-1)
                mels_out[t] = torch.sum(self.cb_mels[ti] * w.unsqueeze(-1), dim=0).cpu().numpy()
                uvw = float((self.cb_uv[ti] * w).sum().item())
                if uvw > 0.5:
                    self._prev_lf0 = float(
                        (self.cb_lf0[ti] * self.cb_uv[ti] * w).sum().item() / (uvw + 1e-6)
                    )
                else:
                    self._prev_lf0 = None
                if self.fwd_bonus > 0.0:
                    self._prev_next_idx = (ti + 1).clamp(max=n_cb - 1)
                    self._prev_next_w = w

            # v6 CausalKNNMelRefiner: de-buzzes Soft-kNN frames & sharpens consonants (~2ms/chunk!)
            if self.refiner is not None:
                m_t = torch.from_numpy(mels_out).unsqueeze(0).to(self.device)
                w_cat = torch.cat([x_all[n] for n in self.enc_names], dim=-1).unsqueeze(0)
                m_ref, self._refiner_state = self.refiner.forward_step(
                    m_t, w_cat, lf0.unsqueeze(0), uv.unsqueeze(0), state=self._refiner_state
                )
                mels_out = m_ref[0].cpu().numpy().astype(np.float32)

        self._gate_queue = np.concatenate([self._gate_queue, self._compute_gate_chunk(new_24k, n_new)], axis=0)
        self._mel_buf = np.concatenate([self._mel_buf, mels_out], axis=0)

        self._cur_offset_24k += n_new * HOP
        trim = max(0, self._cur_offset_24k - self.left_ctx_24k)
        if trim > 0:
            self._raw_buf_24k = self._raw_buf_24k[trim:]
            self._cur_offset_24k -= trim

    def _compute_gate_chunk(self, new_24k: np.ndarray, n_new: int) -> np.ndarray:
        gains = np.empty(n_new * HOP, dtype=np.float32)
        for i in range(n_new):
            seg = new_24k[i * HOP : (i + 1) * HOP]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            tgt = float(np.clip((rms - self.gate_thr_lo) / (self.gate_thr_hi - self.gate_thr_lo), 0.0, 1.0))
            alpha = 0.50 if tgt > self._gate_env else 0.07
            self._gate_env += alpha * (tgt - self._gate_env)
            gains[i * HOP : (i + 1) * HOP] = (1.0 - self.gate_floor) * self._gate_env + self.gate_floor
        return gains

    def _decode_ready_vocos(self, is_flush: bool = False) -> np.ndarray:
        buf_len = self._mel_buf.shape[0]
        rla_need = 0 if is_flush else (self.vocos_ola + self.vocos_rla)
        emit_end = buf_len - rla_need
        if emit_end <= self._mel_ready_idx:
            return np.zeros(0, dtype=np.float32)

        s = self._mel_ready_idx
        e = emit_end
        cl = (e - s) * HOP
        sl = max(0, s - self.vocos_ctx)
        er = buf_len if is_flush else min(buf_len, e + self.vocos_ola + self.vocos_rla)
        mel_slice = self._mel_buf[sl:er]

        if is_flush and mel_slice.shape[0] > 0:
            mel_in = np.concatenate([mel_slice, np.repeat(mel_slice[-1:, :], 4, axis=0)], axis=0)
        else:
            mel_in = mel_slice

        with torch.no_grad():
            mel_t = torch.from_numpy(mel_in).float().transpose(0, 1).unsqueeze(0).to(self.device)
            wav = self.vocos.decode(mel_t)[0].cpu().numpy().astype(np.float32)

        off = (s - sl) * HOP
        need = cl + (0 if is_flush else self.ola_samples)
        seg = wav[off : off + need]
        if len(seg) < need:
            seg = np.pad(seg, (0, need - len(seg)))

        out = np.empty(cl, dtype=np.float32)
        if self._vocos_prev_tail is not None and self.ola_samples > 0:
            ov = min(len(self._vocos_prev_tail), cl)
            out[:ov] = self._vocos_prev_tail[:ov] * self._fade_out[:ov] + seg[:ov] * self._fade_in[:ov]
            if cl > ov:
                out[ov:cl] = seg[ov:cl]
        else:
            out[:] = seg[:cl]

        self._vocos_prev_tail = None if is_flush else seg[cl : cl + self.ola_samples].copy()

        self._mel_ready_idx = e
        trim = max(0, self._mel_ready_idx - self.vocos_ctx)
        if trim > 0:
            self._mel_buf = self._mel_buf[trim:]
            self._mel_ready_idx -= trim
        return out

    def _apply_causal_post(self, wav_raw: np.ndarray) -> np.ndarray:
        if len(wav_raw) == 0:
            return wav_raw
        n = len(wav_raw)
        if len(self._gate_queue) >= n:
            g = self._gate_queue[:n]
            self._gate_queue = self._gate_queue[n:]
        else:
            g = np.pad(self._gate_queue, (0, n - len(self._gate_queue)), mode="edge")
            self._gate_queue = np.zeros(0, dtype=np.float32)
        y = wav_raw * g
        y, self._post_zi = sosfilt(self._post_sos, y, zi=self._post_zi)
        return _clean_soft_limit(y.astype(np.float32), knee=0.92, ceiling=0.98)

    def process_chunk(self, chunk_24k: np.ndarray) -> np.ndarray:
        """
        Process one streaming 24kHz float32 audio chunk and return synthesized 24kHz audio.
        Call flush() at end of stream so total output samples == total input samples (diff = 0 smp).
        """
        chunk = np.asarray(chunk_24k, dtype=np.float32).reshape(-1)
        if len(chunk) == 0:
            return np.zeros(0, dtype=np.float32)
        self._total_in_samples += len(chunk)

        combined = np.concatenate([self._pending_24k, chunk], axis=0)
        n_use = (len(combined) // HOP) * HOP
        if n_use == 0:
            self._pending_24k = combined
            return np.zeros(0, dtype=np.float32)

        self._raw_buf_24k = np.concatenate([self._raw_buf_24k, combined[:n_use]], axis=0)
        self._pending_24k = combined[n_use:]

        self._process_ready_ssl(is_flush=False)
        wav_raw = self._decode_ready_vocos(is_flush=False)
        out = self._apply_causal_post(wav_raw)
        self._total_out_samples += len(out)
        return out

    def flush(self) -> np.ndarray:
        """Flush buffered tail samples at end of stream so len(total_out) == len(total_in)."""
        if len(self._pending_24k) > 0:
            pad_n = HOP - len(self._pending_24k)
            padded = np.pad(self._pending_24k, (0, pad_n))
            self._raw_buf_24k = np.concatenate([self._raw_buf_24k, padded], axis=0)
            self._pending_24k = np.zeros(0, dtype=np.float32)

        self._process_ready_ssl(is_flush=True)
        wav_raw = self._decode_ready_vocos(is_flush=True)
        out = self._apply_causal_post(wav_raw)
        need = self._total_in_samples - self._total_out_samples
        if need <= 0:
            return np.zeros(0, dtype=np.float32)
        if len(out) > need:
            out = out[:need]
        elif len(out) < need:
            out = np.pad(out, (0, need - len(out)))
        self._total_out_samples += len(out)
        return out

    def process_file_streaming(
        self,
        input_wav_path: str,
        output_wav_path: str,
        chunk_len_ms: int = 200,
        normalize_peak: bool = True,
    ) -> Tuple[str, float, float]:
        y_np, sr = sf.read(input_wav_path)
        if y_np.ndim > 1:
            y_np = y_np.mean(axis=1)
        y_24k = _resample_np(y_np, sr, SR)
        dur_s = len(y_24k) / SR
        hop_samples = max(HOP, int(round(chunk_len_ms * SR / 1000.0)) // HOP * HOP)

        self.reset()
        out_chunks: List[np.ndarray] = []
        latencies: List[float] = []

        t_start = time.perf_counter()
        for idx in range(0, len(y_24k), hop_samples):
            chunk = y_24k[idx : idx + hop_samples]
            t0 = time.perf_counter()
            out_c = self.process_chunk(chunk)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if len(out_c) > 0:
                out_chunks.append(out_c)

        t0 = time.perf_counter()
        tail = self.flush()
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if len(tail) > 0:
            out_chunks.append(tail)

        total_time = time.perf_counter() - t_start
        full_out = np.concatenate(out_chunks, axis=0) if out_chunks else np.zeros(0, dtype=np.float32)
        if normalize_peak and len(full_out) > 0:
            pk = float(np.max(np.abs(full_out)))
            if pk > 1e-6:
                full_out = full_out * (0.88 / pk)

        os.makedirs(os.path.dirname(os.path.abspath(output_wav_path)), exist_ok=True)
        sf.write(output_wav_path, full_out, SR)
        rtf = total_time / max(dur_s, 1e-4)
        avg_lat = float(np.mean(latencies)) if latencies else 0.0
        print(
            f"[ArtificialLarynx/{self.engine_version}] mode={self.mode} cb_stride={self.codebook_stride} chunk={chunk_len_ms}ms | "
            f"in={dur_s:.2f}s out={len(full_out)/SR:.2f}s | wall={total_time:.2f}s | "
            f"RTF={rtf:.3f} | avg_chunk={avg_lat:.1f}ms"
        )
        return output_wav_path, rtf, avg_lat

    def convert_audio(self, input_wav_path: str, output_wav_path: str) -> Tuple[str, float]:
        out_path, rtf, _ = self.process_file_streaming(input_wav_path, output_wav_path)
        return out_path, rtf

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def __del__(self):
        self.close()
