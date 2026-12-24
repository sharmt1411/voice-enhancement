"""
Software Artificial Larynx v3 — True Zero-Gap Causal Source-Filter Streaming Engine.

Pure Audio -> Audio (ZERO ASR, ZERO TTS, ZERO text bottleneck, language/dialect/non-speech universal):
  1. Sliding-window truncated SSL encoder (L=300ms, R=60ms, exact match to GPU feature extraction):
       - "quality"      : WavLM-base+ L6 (wlbp6)  -> CPU RTF ~0.68 @ 200ms
       - "multilingual" : mHuBERT-147 L6 (mh6)    -> CPU RTF ~0.68 @ 200ms
       - "balanced"     : DistilHuBERT L2 (dh2)   -> CPU RTF ~0.48 @ 200ms
       - "fast"         : DistilHuBERT L2 (dh2)   -> CPU RTF ~0.75 @ 100ms
  2. CausalSFMelNet (strictly causal per-frame LayerNorm + stateful conv ring-buffer cache):
       - Bit-exact chunk-by-chunk equivalence to full causal forward (< 4e-6 max diff).
       - Source-Filter decomposition: speaker-invariant phonetic content + predicted relative log-F0,
         voicing probability & energy -> multi-frequency harmonic excitation + FiLM studio speaker timbre.
       - Trained on 16.54h multi-lingual/dialect pseudo_whisper_v1 + real aidataset with frozen-Vocos
         Multi-Resolution STFT + 2D Mel PatchGAN & MRD adversarial sharpness.
  3. Incremental Vocos 24kHz Hann Overlap-Add + Distortion-Free Stateful Causal DSP:
       - Linear passthrough below |y| <= 0.92 (removes v2 tanh(1.15*y) harmonic distortion).
       - Soft peak limiter only above 0.92 + gentle sub-floor silence gate (preserves soft whisper onsets).
       - Exact sample-accurate streaming alignment (diff = 0 smp).
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
import torch
import torchaudio
from vocos import Vocos

from larynx_models import CausalMelFlowNet, CausalSFMelNet
from stream_larynx import DEFAULT_CKPT_DIR, HOP, SR, SR_SSL, _TruncatedEncoder, _resample_np


def _clean_soft_limit(y: np.ndarray, knee: float = 0.92, ceiling: float = 0.98) -> np.ndarray:
    """100% linear identity for |y| <= knee; smooth asymptotic protection only on peaks."""
    abs_y = np.abs(y)
    over = abs_y > knee
    if not np.any(over):
        return y.astype(np.float32, copy=False)
    out = y.astype(np.float32, copy=True)
    headroom = ceiling - knee
    excess = (abs_y[over] - knee) / headroom
    out[over] = np.sign(y[over]) * (knee + headroom * np.tanh(excess))
    return out


class StreamingArtificialLarynxV3:
    """
    True chunk-by-chunk causal streaming Software Artificial Larynx v3.
    """

    MODE_SPECS = {
        "quality": {"encoders": ["wlbp6"], "ckpt": "larynx_v3_cfm_wlbp6.pt"},
        "multilingual": {"encoders": ["mh6"], "ckpt": "larynx_v3_cfm_mh6.pt"},
        "balanced": {"encoders": ["dh2"], "ckpt": "larynx_v3_cfm_dh2.pt"},
        "fast": {"encoders": ["dh2"], "ckpt": "larynx_v3_cfm_dh2.pt"},
    }

    def __init__(
        self,
        mode: str = "quality",
        ckpt_path: Optional[str] = None,
        ckpt_dir: Optional[str] = None,
        speaker: str = "studio_male_warm",
        pitch_scale: float = 1.0,
        pitch_shift_semitones: float = 0.0,
        flow_steps: int = 6,
        flow_cfg: float = 1.35,
        flow_sigma: Optional[float] = None,
        flow_ctx_frames: int = 24,
        is_studio: float = 1.0,
        left_ctx_ms: int = 300,
        right_ctx_ms: int = 60,
        vocos_ctx_frames: int = 24,
        vocos_ola_frames: int = 4,
        vocos_rla_frames: int = 2,
        gate_thr_lo: float = 0.0004,
        gate_thr_hi: float = 0.0020,
        gate_floor: float = 0.01,
        use_gate: bool = True,
        num_threads: Optional[int] = None,
        device: Optional[str] = None,
    ):
        self.mode = mode
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_dir = ckpt_dir or DEFAULT_CKPT_DIR

        if ckpt_path is None:
            if mode not in self.MODE_SPECS:
                raise ValueError(f"Unknown mode: {mode}")
            ckpt_path = os.path.join(self.ckpt_dir, self.MODE_SPECS[mode]["ckpt"])
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Missing v3 checkpoint: {ckpt_path}")

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.enc_names: List[str] = list(ck["encoders"])
        cfg = ck["config"]

        if num_threads is None:
            num_threads = 1 if len(self.enc_names) > 1 else 2
        if self.device == "cpu":
            torch.set_num_threads(num_threads)
        self.num_threads = num_threads

        # Sliding-window geometry (matched 1:1 to training extraction)
        left_ctx_ms = int(ck.get("left_ctx_ms", left_ctx_ms))
        right_ctx_ms = int(ck.get("right_ctx_ms", right_ctx_ms))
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

        # Gentle causal DSP
        self.use_gate = use_gate
        self.gate_thr_lo = gate_thr_lo
        self.gate_thr_hi = gate_thr_hi
        self.gate_floor = gate_floor
        self._hp_sos = butter(2, 45, btype="highpass", fs=SR, output="sos")
        self._resampler_24_to_16 = torchaudio.transforms.Resample(SR, SR_SSL).to(self.device)

        # Load truncated SSL encoder(s)
        self.encoders: Dict[str, _TruncatedEncoder] = {
            name: _TruncatedEncoder(name, self.device) for name in self.enc_names
        }

        # Load CausalSFMelNet (prior + content + prosody)
        self.net = CausalSFMelNet(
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
        self.net.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        self.net.eval()

        # Optional OT-CFM Mel Refiner (CausalMelFlowNet)
        self.flow_net: Optional[CausalMelFlowNet] = None
        self.flow_steps = int(flow_steps)
        self.flow_cfg = float(flow_cfg)
        self.flow_ctx_frames = int(flow_ctx_frames)
        self.is_studio = float(is_studio)
        if "flow_state" in ck and ck["flow_state"]:
            fcfg = ck["flow_config"]
            self.flow_net = CausalMelFlowNet(
                mel_dim=fcfg["mel_dim"],
                content_dim=fcfg["content_dim"],
                src_dim=fcfg["src_dim"],
                spk_dim=fcfg["spk_dim"],
                hid=fcfg["hid"],
                dilations=tuple(fcfg["dilations"]),
                drop=0.0,
            ).to(self.device)
            self.flow_net.load_state_dict({k: v.float() for k, v in ck["flow_state"].items()})
            self.flow_net.eval()
            self.flow_sigma = float(fcfg.get("sigma_0", 0.85)) if flow_sigma is None else float(flow_sigma)
            self._mel_mean = ck["mel_mean"].float().view(1, 1, -1).to(self.device)
            self._mel_std = ck["mel_std"].float().view(1, 1, -1).to(self.device)

        # Speaker bank
        self.speaker_bank: Dict[str, dict] = ck.get("speaker_bank", {})
        self.pitch_scale = float(pitch_scale)
        self.pitch_shift_semitones = float(pitch_shift_semitones)
        self.set_speaker(speaker)

        # Incremental Vocos 24kHz decoder (loads fine-tuned E2E Vocos weights if present in checkpoint!)
        self.vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(self.device)
        if "vocos_state" in ck and ck["vocos_state"]:
            self.vocos.load_state_dict({k: v.float() for k, v in ck["vocos_state"].items()}, strict=True)
        self.vocos.eval()

        self.reset()
        flow_tag = f"CFM(steps={self.flow_steps},cfg={self.flow_cfg})" if self.flow_net is not None else "DirectMel"
        print(
            f"[ArtificialLarynxV3] Ready! mode={mode} enc={self.enc_names} {flow_tag} speaker={self.speaker_name} "
            f"F0_mu={np.exp(self._target_f0_mu):.1f}Hz L={left_ctx_ms}ms R={right_ctx_ms}ms threads={num_threads}"
        )

    def available_speakers(self) -> List[str]:
        return list(self.speaker_bank.keys())

    def set_speaker(self, speaker: str, pitch_scale: Optional[float] = None, pitch_shift_semitones: Optional[float] = None):
        if speaker not in self.speaker_bank:
            if not self.speaker_bank:
                raise ValueError("Checkpoint has empty speaker_bank")
            speaker = next(iter(self.speaker_bank.keys()))
        self.speaker_name = speaker
        info = self.speaker_bank[speaker]
        self._spk_emb = info["emb"].float().unsqueeze(0).to(self.device)
        if pitch_scale is not None:
            self.pitch_scale = float(pitch_scale)
        if pitch_shift_semitones is not None:
            self.pitch_shift_semitones = float(pitch_shift_semitones)
        shift_log = self.pitch_shift_semitones * np.log(2.0) / 12.0
        self._target_f0_mu = float(info["f0_mu"]) + shift_log
        self._target_f0_sd = float(info["f0_sd"])

    def reset(self) -> None:
        self._pending_24k = np.zeros(0, dtype=np.float32)
        self._raw_buf_24k = np.zeros(0, dtype=np.float32)
        self._cur_offset_24k = 0
        self._net_state = self.net.init_state()
        self._flow_ctx_mel = torch.zeros((1, 0, 100), dtype=torch.float32, device=self.device)
        self._flow_ctx_yp = torch.zeros((1, 0, 100), dtype=torch.float32, device=self.device)
        self._flow_ctx_c = torch.zeros((1, 0, self.net.content_dim), dtype=torch.float32, device=self.device)
        self._flow_ctx_src = torch.zeros((1, 0, 13), dtype=torch.float32, device=self.device)
        self._flow_chunk_idx = 0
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
            alpha = 0.60 if tgt > self._gate_env else 0.06  # fast attack so initial consonants never clip!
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
            wav_16k = self._resampler_24_to_16(wav_24k_t)
            feats = [self.encoders[n].extract_frames(wav_16k, left_off_16k, n_new) for n in self.enc_names]
            x_new = torch.cat(feats, dim=-1) if len(feats) > 1 else feats[0]
            mel_new, lf0_z, uv_l, en_new, c_new, self._net_state = self.net.forward_step(
                x_new,
                self._spk_emb,
                self._target_f0_mu,
                self._target_f0_sd,
                state=self._net_state,
                pitch_scale=self.pitch_scale,
            )

            if self.flow_net is not None:
                yp_new = (mel_new - self._mel_mean) / self._mel_std
                lf0_abs = torch.clamp(lf0_z * (self._target_f0_sd * self.pitch_scale) + self._target_f0_mu, 3.9, 6.1)
                src_new = self.net.encode_source_raw(lf0_abs, torch.sigmoid(uv_l), en_new)

                yp_full = torch.cat([self._flow_ctx_yp, yp_new], dim=1)
                c_full = torch.cat([self._flow_ctx_c, c_new], dim=1)
                src_full = torch.cat([self._flow_ctx_src, src_new], dim=1)

                y_sharp_new = self.flow_net.sample_chunk(
                    self._flow_ctx_mel,
                    yp_full,
                    c_full,
                    src_full,
                    self._spk_emb,
                    n_steps=self.flow_steps,
                    sigma_0=self.flow_sigma,
                    cfg_scale=self.flow_cfg,
                    is_studio=self.is_studio,
                    seed=2025 + self._flow_chunk_idx,
                )
                self._flow_chunk_idx += 1

                L_keep = self.flow_ctx_frames
                self._flow_ctx_mel = torch.cat([self._flow_ctx_mel, y_sharp_new], dim=1)[:, -L_keep:, :]
                self._flow_ctx_yp = yp_full[:, -L_keep:, :]
                self._flow_ctx_c = c_full[:, -L_keep:, :]
                self._flow_ctx_src = src_full[:, -L_keep:, :]

                mel_new = y_sharp_new * self._mel_std + self._mel_mean

            mels_out = mel_new[0].cpu().numpy().astype(np.float32)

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
            f"[ArtificialLarynxV3] mode={self.mode} spk={self.speaker_name} chunk={chunk_len_ms}ms | "
            f"in={dur_s:.2f}s out={len(full_out)/SR:.2f}s | wall={total_time:.2f}s | "
            f"RTF={rtf:.3f} | avg_chunk={avg_lat:.1f}ms"
        )
        return output_wav_path, rtf, avg_lat

    def close(self) -> None:
        pass
