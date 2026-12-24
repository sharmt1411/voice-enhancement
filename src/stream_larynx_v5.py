"""
Software Artificial Larynx v5 — True Causal Streaming Dual-SSL Source-Filter Mel-GAN Engine.

Zero frame-by-frame Soft-kNN jumping (no 93 Hz metallic vocoder buzz!), zero speaker-codebook
mismatch, 100% frozen pretrained Vocos phase coherence, ~9 MB fp16 checkpoint, instant voice
preset switching (`bright_male`, `studio_male_en`, `studio_male_warm`, `bright_female_cn`, ...),
and ultra-fast CPU streaming (`RTF ~ 0.68-0.75` dual `wlbp6+dh2` @ 256ms, `~0.45` single `dh2`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
import torch
import torchaudio
from vocos import Vocos

from larynx_models import CausalSFMelNet
from stream_larynx import HOP, SR, SR_SSL, _TruncatedEncoder, _resample_np
from stream_larynx_v3 import _clean_soft_limit


class StreamingArtificialLarynxV5:
    """
    True chunk-by-chunk causal streaming Software Artificial Larynx v5.
    Supports parallel dual-encoder (`wlbp6 + dh2`) or single-encoder (`dh2` / `wlbp6` / `mh6`)
    with bit-exact stateful `CausalSFMelNet` and incremental 24kHz Vocos Hann OLA.
    """

    def __init__(
        self,
        ckpt_path: str,
        preset: str = "bright_male",
        pitch_scale: float = 1.15,
        pitch_shift_semitones: float = 0.0,
        left_ctx_ms: int = 300,
        right_ctx_ms: int = 60,
        vocos_ctx_frames: int = 24,
        vocos_ola_frames: int = 4,
        vocos_rla_frames: int = 2,
        gate_thr_lo: float = 0.0005,
        gate_thr_hi: float = 0.0022,
        gate_floor: float = 0.012,
        use_gate: bool = True,
        num_threads: Optional[int] = None,
        vocos_threads: Optional[int] = None,
        parallel_encoders: bool = True,
        device: Optional[str] = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.enc_names: List[str] = list(ck["encoders"])
        self.presets: Dict[str, dict] = ck["presets"]
        self.parallel_encoders = parallel_encoders and len(self.enc_names) > 1

        if num_threads is None:
            num_threads = 1 if self.parallel_encoders else 2
        if vocos_threads is None:
            vocos_threads = 2 if self.device == "cpu" else num_threads
        if self.device == "cpu":
            torch.set_num_threads(num_threads)
        self.num_threads = num_threads
        self.vocos_threads = vocos_threads

        self.pitch_scale = float(pitch_scale)
        self.pitch_shift_semitones = float(pitch_shift_semitones)

        # Sliding-window geometry (1:1 match with GPU extraction)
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

        # Distortion-free causal DSP (soft-onset gate preserves quiet nasal /n/ onsets!)
        self.use_gate = use_gate
        self.gate_thr_lo = gate_thr_lo
        self.gate_thr_hi = gate_thr_hi
        self.gate_floor = gate_floor
        self._hp_sos = butter(2, 45, btype="highpass", fs=SR, output="sos")
        self._resampler_24_to_16 = torchaudio.transforms.Resample(SR, SR_SSL).to(self.device)

        self.encoders: Dict[str, _TruncatedEncoder] = {
            n: _TruncatedEncoder(n, self.device) for n in self.enc_names
        }
        cfg = ck["model_cfg"]
        self.model = CausalSFMelNet(
            in_dim=cfg["in_dim"],
            content_dim=cfg["content_dim"],
            spk_dim=cfg["spk_dim"],
            spk_hid=cfg["spk_hid"],
            mel_dim=cfg["mel_dim"],
            content_hid=cfg["content_hid"],
            prosody_hid=cfg["prosody_hid"],
            dec_hid=cfg["dec_hid"],
            content_dilations=tuple(cfg["content_dilations"]),
            prosody_dilations=tuple(cfg["prosody_dilations"]),
            dec_dilations=tuple(cfg["dec_dilations"]),
            drop=0.0,
        ).to(self.device)
        self.model.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        self.model.eval()

        self.vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(self.device)
        self.vocos.eval()

        self.set_preset(preset)
        self._executor = ThreadPoolExecutor(max_workers=len(self.enc_names)) if self.parallel_encoders else None
        self.reset()
        print(
            f"[ArtificialLarynxV5] Ready! enc={self.enc_names} preset={self.preset} "
            f"F0_mu={np.exp(self.f0_mu):.1f}Hz pitch_scale={self.pitch_scale:.2f} "
            f"threads={num_threads}/{vocos_threads}"
        )

    def set_preset(self, preset: str, pitch_shift_semitones: Optional[float] = None) -> None:
        if preset not in self.presets:
            preset = next(iter(self.presets.keys()))
        self.preset = preset
        p = self.presets[preset]
        if pitch_shift_semitones is not None:
            self.pitch_shift_semitones = float(pitch_shift_semitones)
        self.spk_emb = p["spk_emb"].float().unsqueeze(0).to(self.device)
        shift_log = self.pitch_shift_semitones * np.log(2.0) / 12.0
        self.f0_mu = float(p["f0_mu"]) + shift_log
        self.f0_sd = float(p["f0_sd"])

    def reset(self) -> None:
        self._pending_24k = np.zeros(0, dtype=np.float32)
        self._raw_buf_24k = np.zeros(0, dtype=np.float32)
        self._cur_offset_24k = 0
        self._model_state = self.model.init_state()
        self._gate_env = 0.0
        self._gate_queue = np.zeros(0, dtype=np.float32)
        self._hp_zi = np.zeros((self._hp_sos.shape[0], 2), dtype=np.float64)

        self._mel_buf = np.zeros((0, 100), dtype=np.float32)
        self._mel_ready_idx = 0
        self._vocos_prev_tail: Optional[np.ndarray] = None
        self._total_in_samples = 0
        self._total_out_samples = 0

    def _compute_gate_chunk(self, new_24k: np.ndarray, n_new: int) -> np.ndarray:
        if not self.use_gate:
            return np.ones(n_new * HOP, dtype=np.float32)
        gains = np.empty(n_new * HOP, dtype=np.float32)
        for i in range(n_new):
            seg = new_24k[i * HOP : (i + 1) * HOP]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            tgt = float(np.clip((rms - self.gate_thr_lo) / (self.gate_thr_hi - self.gate_thr_lo), 0.0, 1.0))
            alpha = 0.70 if tgt > self._gate_env else 0.06
            self._gate_env += alpha * (tgt - self._gate_env)
            gains[i * HOP : (i + 1) * HOP] = (1.0 - self.gate_floor) * self._gate_env + self.gate_floor
        return gains

    def _process_ready_ssl(self, is_flush: bool = False) -> None:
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
        with torch.no_grad():
            if self.device == "cpu" and self.parallel_encoders and self.vocos_threads != self.num_threads:
                torch.set_num_threads(self.num_threads)
            wav_16k = self._resampler_24_to_16(wav_24k_t)
            if self._executor is not None:
                futs = {
                    n: self._executor.submit(self.encoders[n].extract_frames, wav_16k, left_off_16k, n_new)
                    for n in self.enc_names
                }
                x_new = torch.cat([futs[n].result() for n in self.enc_names], dim=-1)
            else:
                x_new = torch.cat(
                    [self.encoders[n].extract_frames(wav_16k, left_off_16k, n_new) for n in self.enc_names],
                    dim=-1,
                )

            if self.device == "cpu" and self.vocos_threads != self.num_threads:
                torch.set_num_threads(self.vocos_threads)

            mel_pred, _, _, _, _, self._model_state = self.model.forward_step(
                x_new,
                self.spk_emb,
                self.f0_mu,
                self.f0_sd,
                state=self._model_state,
                pitch_scale=self.pitch_scale,
            )
            mels_out = mel_pred[0].cpu().numpy().astype(np.float32)

        self._gate_queue = np.concatenate([self._gate_queue, self._compute_gate_chunk(new_24k, n_new)], axis=0)
        self._mel_buf = np.concatenate([self._mel_buf, mels_out], axis=0)

        self._cur_offset_24k += n_new * HOP
        trim = max(0, self._cur_offset_24k - self.left_ctx_24k)
        if trim > 0:
            self._raw_buf_24k = self._raw_buf_24k[trim:]
            self._cur_offset_24k -= trim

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
        y, self._hp_zi = sosfilt(self._hp_sos, y, zi=self._hp_zi)
        return _clean_soft_limit(y.astype(np.float32), knee=0.92, ceiling=0.98)

    def process_chunk(self, chunk_24k: np.ndarray) -> np.ndarray:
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
        chunk_len_ms: int = 256,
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
            f"[ArtificialLarynxV5] enc={'+'.join(self.enc_names)} preset={self.preset} chunk={chunk_len_ms}ms | "
            f"in={dur_s:.2f}s out={len(full_out)/SR:.2f}s | wall={total_time:.2f}s | "
            f"RTF={rtf:.3f} | avg_chunk={avg_lat:.1f}ms"
        )
        return output_wav_path, rtf, avg_lat

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def __del__(self):
        self.close()
