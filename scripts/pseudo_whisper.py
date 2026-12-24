"""
Physically-Calibrated Pseudo-Whisper Synthesizer (Normal Speech -> Pseudo-Whisper).

Generates 0ms-aligned (pseudo-whisper, real-normal) training pairs from any clean
speech corpus (any language, dialect, speaker, emotion, or non-speech vocalization).

Implements three calibrated synthesis modes based on real whisper acoustics:
  1. world_whisper : WORLD source-filter resynthesis with F0=0, AP=1, glottal-coupling
                     F1 upward warp, formant bandwidth widening, and calibrated spectral tilt.
  2. lpc_whisper   : Overlap-add LPC vocal-tract filtering driven by shaped turbulent
                     airflow noise (preserves crisp unvoiced consonant bursts & natural breath).
  3. phone_whisper : Hybrid LPC + near-field phone microphone shaping, subtle breath floor,
                     and mild AGC dynamics (simulating real mobile recordings).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import pyworld as pw
import soundfile as sf
import soxr
from scipy.signal import butter, filtfilt, lfilter, sosfiltfilt

SR = 24000


def load_audio_24k(path: str | Path, start_s: float = 0.0, dur_s: float | None = None) -> np.ndarray:
    info = sf.info(str(path))
    start_frame = int(round(start_s * info.samplerate))
    frames = int(round(dur_s * info.samplerate)) if dur_s is not None else -1
    y, sr = sf.read(str(path), start=start_frame, frames=frames, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        y = soxr.resample(y, sr, SR).astype(np.float32)
    return y


def _spectral_tilt_filter(y: np.ndarray, sr: int = SR, hpf_hz: float = 240.0, pre_emph: float = 0.65) -> np.ndarray:
    """Apply physiological whisper low-frequency roll-off and high-frequency airflow lift."""
    # Remove sub-glottal low frequencies (< 240 Hz, -24 dB/oct)
    sos_hp = butter(4, hpf_hz, btype="highpass", fs=sr, output="sos")
    out = sosfiltfilt(sos_hp, y)
    # Pre-emphasis lift for turbulent airflow presence
    if pre_emph > 0.0:
        out = lfilter([1.0, -pre_emph], [1.0], out)
    # Gentle low-shelf attenuation below 650 Hz to match measured real whisper tilt
    sos_low = butter(2, 650.0, btype="highpass", fs=sr, output="sos")
    out = 0.35 * out + 0.65 * sosfiltfilt(sos_low, out)
    return out.astype(np.float32)


def _warp_f1_spectrum(sp: np.ndarray, sr: int = SR, f1_shift: float = 1.15, widen_lifter: int = 24) -> np.ndarray:
    """
    Simulate glottal-coupling F1 upward shift (+10% to +20% below 1.2 kHz)
    and formant bandwidth broadening in WORLD spectral envelope.
    """
    n_frames, n_bins = sp.shape
    freqs = np.linspace(0.0, sr / 2.0, n_bins)
    # Piecewise smooth frequency warp: shift low frequencies (F1 region) upward,
    # gradually returning to identity above 2.5 kHz.
    alpha = np.exp(-((freqs / 1400.0) ** 2))
    src_freqs = freqs / (1.0 + (f1_shift - 1.0) * alpha)
    src_bins = np.clip(src_freqs / (sr / 2.0) * (n_bins - 1), 0.0, n_bins - 1.0001)
    idx0 = np.floor(src_bins).astype(np.int64)
    frac = (src_bins - idx0)[None, :]
    warped = sp[:, idx0] * (1.0 - frac) + sp[:, idx0 + 1] * frac

    # Mild cepstral liftering to broaden formant bandwidth (open-glottis damping)
    log_sp = np.log(np.maximum(warped, 1e-12))
    ceps = np.fft.irfft(log_sp, axis=1)
    q = np.arange(ceps.shape[1])
    # Symmetric lifter keeping smooth vocal tract, gently damping sharp peaks
    n_c = ceps.shape[1]
    dist = np.minimum(q, n_c - q)
    lifter = np.exp(-0.5 * (dist / float(widen_lifter)) ** 2)
    lifter[0] = 1.0
    broad_log = np.fft.rfft(ceps * lifter[None, :], axis=1).real
    return np.exp(broad_log)


def synth_world_whisper(
    y: np.ndarray,
    sr: int = SR,
    f1_shift: float = 1.15,
    widen_lifter: int = 28,
    voiced_gain: float = 0.72,
    hpf_hz: float = 230.0,
    pre_emph: float = 0.60,
    target_peak: float = 0.45,
    seed: int = 42,
) -> np.ndarray:
    """Mode 1: WORLD source-filter pseudo-whisper (pure turbulent excitation, F0=0)."""
    np.random.seed(seed)
    x = y.astype(np.float64)
    f0, t = pw.dio(x, sr, frame_period=5.0)
    f0 = pw.stonemask(x, f0, t, sr)
    sp = pw.cheaptrick(x, f0, t, sr)
    ap = pw.d4c(x, f0, t, sr)

    voiced = f0 > 1.0
    sp_w = _warp_f1_spectrum(sp, sr=sr, f1_shift=f1_shift, widen_lifter=widen_lifter)

    # Whispered voiced segments lose glottal power relative to unvoiced fricatives
    gain_vec = np.where(voiced, voiced_gain, 1.0)[:, None]
    sp_mod = np.where(voiced[:, None], sp_w * (gain_vec ** 2), sp)

    # Pure aperiodic noise excitation (F0 = 0, AP = 1)
    f0_zero = np.zeros_like(f0)
    ap_full = np.ones_like(ap)

    syn = pw.synthesize(f0_zero, sp_mod, ap_full, sr, frame_period=5.0)
    syn = syn[: len(y)]
    if len(syn) < len(y):
        syn = np.pad(syn, (0, len(y) - len(syn)))

    syn = _spectral_tilt_filter(syn.astype(np.float32), sr=sr, hpf_hz=hpf_hz, pre_emph=pre_emph)
    pk = float(np.max(np.abs(syn))) + 1e-8
    syn = syn * (target_peak / pk)
    return syn.astype(np.float32)


def synth_lpc_whisper(
    y: np.ndarray,
    sr: int = SR,
    lpc_order: int = 26,
    bw_expand: float = 0.965,
    voiced_gain: float = 0.65,
    hpf_hz: float = 250.0,
    pre_emph: float = 0.55,
    airflow_lpf_hz: float = 3200.0,
    target_peak: float = 0.45,
    seed: int = 42,
) -> np.ndarray:
    """
    Mode 2: Frame-wise LPC vocal-tract filter driven by turbulent airflow noise.
    Preserves natural consonant micro-transients & realistic breath texture.
    """
    rng = np.random.default_rng(seed)
    x = y.astype(np.float64)

    # Detect voiced frames via WORLD F0 so unvoiced fricatives stay crisp
    f0, t = pw.dio(x, sr, frame_period=10.0)
    f0 = pw.stonemask(x, f0, t, sr)

    win_len = int(round(0.025 * sr))  # 25 ms
    hop = int(round(0.010 * sr))      # 10 ms
    win = np.hanning(win_len)
    n_frames = max(1, (len(x) - win_len) // hop + 1)

    out = np.zeros(len(x) + win_len, dtype=np.float64)
    w_sum = np.zeros(len(x) + win_len, dtype=np.float64)
    gamma = bw_expand ** np.arange(lpc_order + 1)

    # Pre-generate slightly colored airflow noise (mildly pink-shaped for breath warmth)
    raw_noise = rng.standard_normal(len(x) + win_len + 1024)
    b_pink, a_pink = butter(1, airflow_lpf_hz, btype="lowpass", fs=sr)
    airflow = lfilter(b_pink, a_pink, raw_noise)
    airflow /= np.std(airflow) + 1e-8

    for i in range(n_frames):
        s = i * hop
        frame = x[s : s + win_len] * win
        rms = np.sqrt(np.mean(frame ** 2))
        if rms < 1e-5:
            continue

        f0_i = f0[min(i, len(f0) - 1)]
        is_voiced = f0_i > 1.0

        if not is_voiced:
            # Keep unvoiced fricatives & plosives naturally crisp (blended with slight breath)
            out[s : s + win_len] += frame * win
            w_sum[s : s + win_len] += win ** 2
            continue

        # Fit LPC all-pole vocal tract filter
        try:
            a = librosa.lpc(frame + 1e-7 * rng.standard_normal(win_len), order=lpc_order)
        except Exception:
            continue

        # Bandwidth expansion (open-glottis formant damping)
        a_exp = a * gamma
        # Residual excitation energy
        res = lfilter(a, [1.0], frame)
        res_rms = np.sqrt(np.mean(res ** 2))

        # Turbulent glottal noise excitation filtered by vocal tract
        exc = airflow[s : s + win_len] * res_rms * voiced_gain
        syn_f = lfilter([1.0], a_exp, exc)
        # Guard against rare unstable LPC pole
        if not np.all(np.isfinite(syn_f)) or np.max(np.abs(syn_f)) > 5.0 * (np.max(np.abs(frame)) + 0.05):
            syn_f = np.clip(syn_f, -1.0, 1.0)
        # Match frame energy softly
        syn_rms = np.sqrt(np.mean(syn_f ** 2)) + 1e-8
        syn_f = syn_f * (rms * voiced_gain / syn_rms)

        out[s : s + win_len] += syn_f * win
        w_sum[s : s + win_len] += win ** 2

    syn = out[: len(x)] / np.maximum(w_sum[: len(x)], 1e-6)
    syn = _spectral_tilt_filter(syn.astype(np.float32), sr=sr, hpf_hz=hpf_hz, pre_emph=pre_emph)
    pk = float(np.max(np.abs(syn))) + 1e-8
    syn = syn * (target_peak / pk)
    return syn.astype(np.float32)


def synth_phone_whisper(
    y: np.ndarray,
    sr: int = SR,
    seed: int = 123,
    f1_shift: float = 1.18,
    bw_expand: float = 0.96,
    voiced_gain: float = 0.70,
    hpf_hz: float = 260.0,
    mix_alpha: float = 0.45,
    bp_low: float = 220.0,
    bp_high: float = 7800.0,
    agc_drive: float = 2.2,
    noise_rms: float = 0.0025,
    target_peak: float = 0.48,
) -> np.ndarray:
    """
    Mode 3: Realistic near-field mobile-phone whisper (domain-randomized).
    Blends WORLD F1-warped formants + LPC breath transients + phone mic EQ + soft AGC + air floor.
    """
    rng = np.random.default_rng(seed)
    w1 = synth_world_whisper(
        y, sr=sr, f1_shift=f1_shift, voiced_gain=voiced_gain, hpf_hz=hpf_hz, pre_emph=0.65, seed=seed
    )
    w2 = synth_lpc_whisper(
        y, sr=sr, bw_expand=bw_expand, voiced_gain=voiced_gain * 0.97, hpf_hz=hpf_hz, pre_emph=0.60, seed=seed + 1
    )
    mix = mix_alpha * w1 + (1.0 - mix_alpha) * w2

    # Phone mic band-limit
    sos_bp = butter(3, [bp_low, bp_high], btype="bandpass", fs=sr, output="sos")
    mix = sosfiltfilt(sos_bp, mix).astype(np.float32)

    # Mild soft-knee compression (simulating mobile AGC)
    mix = np.tanh(mix * agc_drive) / np.tanh(agc_drive)

    # Subtle natural room / mic thermal noise floor
    noise = rng.standard_normal(len(mix)).astype(np.float32)
    sos_n = butter(2, [180.0, min(6500.0, bp_high)], btype="bandpass", fs=sr, output="sos")
    noise = sosfiltfilt(sos_n, noise).astype(np.float32)
    noise = noise / (np.sqrt(np.mean(noise ** 2)) + 1e-8) * noise_rms

    out = mix + noise
    pk = float(np.max(np.abs(out))) + 1e-8
    out = out * (target_peak / pk)
    return out.astype(np.float32)


def synth_random_whisper(
    y: np.ndarray,
    mode: str,
    seed: int,
    sr: int = SR,
) -> Tuple[np.ndarray, dict]:
    """
    Domain-randomized physically calibrated pseudo-whisper synthesis for large-scale training.
    Returns (whisper_audio_24k, sampled_params_dict) with exact sample alignment len(out) == len(y).
    """
    rng = np.random.default_rng(seed)
    target_peak = float(rng.uniform(0.28, 0.62))

    if mode == "world_whisper":
        params = {
            "f1_shift": round(float(rng.uniform(1.08, 1.24)), 4),
            "widen_lifter": int(rng.integers(22, 35)),
            "voiced_gain": round(float(rng.uniform(0.55, 0.85)), 4),
            "hpf_hz": round(float(rng.uniform(190.0, 310.0)), 1),
            "pre_emph": round(float(rng.uniform(0.45, 0.78)), 4),
            "target_peak": round(target_peak, 4),
            "seed": int(seed),
        }
        out = synth_world_whisper(y, sr=sr, **params)
    elif mode == "lpc_whisper":
        params = {
            "lpc_order": int(rng.choice([22, 24, 26, 28])),
            "bw_expand": round(float(rng.uniform(0.945, 0.980)), 4),
            "voiced_gain": round(float(rng.uniform(0.50, 0.82)), 4),
            "hpf_hz": round(float(rng.uniform(200.0, 320.0)), 1),
            "pre_emph": round(float(rng.uniform(0.40, 0.72)), 4),
            "airflow_lpf_hz": round(float(rng.uniform(2400.0, 4400.0)), 1),
            "target_peak": round(target_peak, 4),
            "seed": int(seed),
        }
        out = synth_lpc_whisper(y, sr=sr, **params)
    elif mode == "phone_whisper":
        params = {
            "f1_shift": round(float(rng.uniform(1.10, 1.24)), 4),
            "bw_expand": round(float(rng.uniform(0.945, 0.978)), 4),
            "voiced_gain": round(float(rng.uniform(0.55, 0.82)), 4),
            "hpf_hz": round(float(rng.uniform(210.0, 320.0)), 1),
            "mix_alpha": round(float(rng.uniform(0.30, 0.65)), 4),
            "bp_low": round(float(rng.uniform(180.0, 300.0)), 1),
            "bp_high": round(float(rng.uniform(6200.0, 8600.0)), 1),
            "agc_drive": round(float(rng.uniform(1.5, 3.0)), 4),
            "noise_rms": round(float(10.0 ** rng.uniform(-3.1, -2.25)), 6),
            "target_peak": round(target_peak, 4),
            "seed": int(seed),
        }
        out = synth_phone_whisper(y, sr=sr, **params)
    else:
        raise ValueError(f"Unknown pseudo-whisper mode: {mode}")

    if len(out) != len(y):
        out = out[: len(y)] if len(out) > len(y) else np.pad(out, (0, len(y) - len(out)))
    return out.astype(np.float32), params



def main():
    parser = argparse.ArgumentParser(description="Generate calibrated pseudo-whisper audio demos.")
    parser.add_argument("--out_dir", type=str, default="outputs/pseudo_whisper_demo")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sample A: audio_normal_9.wav (with real audio_breath_9.wav counterpart)
    n9 = load_audio_24k("dataset/audio_normal_9.wav")
    b9 = load_audio_24k("dataset/audio_breath_9.wav")
    sf.write(out_dir / "s9_real_normal.wav", n9, SR)
    sf.write(out_dir / "s9_real_whisper.wav", b9, SR)
    sf.write(out_dir / "s9_synth_world.wav", synth_world_whisper(n9), SR)
    sf.write(out_dir / "s9_synth_lpc.wav", synth_lpc_whisper(n9), SR)
    sf.write(out_dir / "s9_synth_phone.wav", synth_phone_whisper(n9), SR)

    # Sample B: 6s clip from audio_normal_3.wav (with real audio_breath_3.wav counterpart)
    n3 = load_audio_24k("dataset/aidataset/audio_normal_3.wav", start_s=2.0, dur_s=6.0)
    b3 = load_audio_24k("dataset/aidataset/audio_breath_3.wav", start_s=2.0, dur_s=6.0)
    sf.write(out_dir / "s3_real_normal.wav", n3, SR)
    sf.write(out_dir / "s3_real_whisper.wav", b3, SR)
    sf.write(out_dir / "s3_synth_world.wav", synth_world_whisper(n3), SR)
    sf.write(out_dir / "s3_synth_lpc.wav", synth_lpc_whisper(n3), SR)
    sf.write(out_dir / "s3_synth_phone.wav", synth_phone_whisper(n3), SR)

    print(f"Generated 10 comparison WAVs in {out_dir}")


if __name__ == "__main__":
    main()
