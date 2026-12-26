"""
Software Artificial Larynx v9 (Gen-2) — True Zero-Gap Multi-Speaker Causal CFM Streaming Engine.

Zero single-speaker kNN codebook! Uses the full 16.54h / 1,992-speaker `larynx_v9_cfm.pt` model:
  1. Sliding-window truncated SSL (`WavLM-base+ L6` + `DistilHuBERT L2`, L=300ms, R=60ms).
  2. `CausalContentProsodyV9`: strictly causal speaker-invariant 64-d phonetic bottleneck +
     relative F0/UV/energy + target-speaker-conditioned coarse Mel prior.
  3. Dual-Mode Timbre Control (Scheme C):
       - Curated studio dataset male & female reference voices (`zh_deep_male`, `zh_warm_male`,
         `zh_warm_female`, `zh_bright_female`, `en_studio_male`, `en_studio_female`).
       - Zero-shot custom reference audio cloning via `set_reference_audio(wav_path)` (3-10s clip).
       - `auto_match`: causal `AdaptiveTimbreNet` estimates speaker timbre & pitch range directly
         from incoming whisper audio and projects onto the clean studio speaker manifold.
  4. `CausalMelCFMV9`: 4-step prefix-conditioned OT-CFM Mel synthesis (`L_ctx=16f`, `is_studio=1.0`).
  5. 100% Frozen `Vocos` 24kHz incremental Hann OLA (`ctx=24f, ola=4f, rla=2f`) + causal silence gate
     + 45Hz high-pass + linear soft-limiter (`diff = 0 smp`, CPU `RTF < 1.0`).
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from vocos import Vocos

from larynx_v9_models import (
    AdaptiveTimbreNet,
    CausalContentProsodyV9,
    CausalMelCFMV9,
    CausalMelRefinerV92,
)
from stream_larynx import (
    DEFAULT_CKPT_DIR,
    HOP,
    SR,
    SR_SSL,
    _TruncatedEncoder,
    _clean_soft_limit,
    _resample_np,
)


def _estimate_f0_stats_np(y_24k: np.ndarray) -> Tuple[float, float]:
    """Fast pitch stats estimator for zero-shot reference audio (uses parselmouth if installed, else autocorr)."""
    try:
        import parselmouth

        snd = parselmouth.Sound(y_24k.astype(np.float64), sampling_frequency=SR)
        pitch = snd.to_pitch_ac(
            time_step=HOP / SR,
            pitch_floor=55,
            pitch_ceiling=420,
            silence_threshold=0.03,
            voicing_threshold=0.35,
        )
        n_f = max(1, len(y_24k) // HOP)
        dt = HOP / SR
        vals = [pitch.get_value_at_time(float((i + 0.5) * dt)) for i in range(n_f)]
        f0 = np.nan_to_num(vals, nan=0.0)
        vf = f0[f0 > 0]
        if len(vf) >= 10:
            lv = np.log(np.clip(vf, 55.0, 400.0))
            return float(lv.mean()), float(np.clip(lv.std(), 0.12, 0.38))
    except Exception:
        pass
    # Pure numpy autocorrelation fallback (no extra deps required)
    win = 1024
    hop = 256
    min_lag = int(SR / 380)
    max_lag = int(SR / 65)
    f0s = []
    for s in range(0, len(y_24k) - win, hop):
        seg = y_24k[s : s + win]
        seg = seg - seg.mean()
        e0 = float(np.dot(seg, seg))
        if e0 < 1e-4:
            continue
        ac = np.correlate(seg, seg, mode="full")[win - 1 :]
        sl = ac[min_lag:max_lag]
        pk = int(np.argmax(sl))
        if sl[pk] / (e0 + 1e-8) > 0.45:
            f0s.append(SR / float(pk + min_lag))
    if len(f0s) >= 8:
        lv = np.log(np.clip(f0s, 60.0, 380.0))
        return float(lv.mean()), float(np.clip(lv.std(), 0.12, 0.38))
    return 5.05, 0.20


class StreamingArtificialLarynxV9:
    """
    True chunk-by-chunk causal streaming Software Artificial Larynx v9
    (Supports v9.2 1-Step Deterministic Source-Filter Causal Refiner & legacy v9.0/v9.1 CFM).
    """

    def __init__(
        self,
        voice: str = "zh_warm_male",
        ckpt_path: Optional[str] = None,
        voice_bank_path: Optional[str] = None,
        ckpt_dir: Optional[str] = None,
        n_steps: int = 4,
        cfg_scale: float = 1.0,
        infer_sigma_0: float = 0.15,
        is_studio: float = 1.0,
        cfm_ctx_frames: int = 16,
        left_ctx_ms: int = 300,
        right_ctx_ms: int = 60,
        vocos_ctx_frames: int = 24,
        vocos_ola_frames: int = 4,
        vocos_rla_frames: int = 2,
        gate_thr_lo: float = 0.0020,
        gate_thr_hi: float = 0.0058,
        gate_floor: float = 0.012,
        num_threads: Optional[int] = None,
        device: Optional[str] = None,
        shared_enc_wlbp=None,
        shared_enc_dh2=None,
        shared_vocos=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_dir = ckpt_dir or DEFAULT_CKPT_DIR
        self.ckpt_path = ckpt_path or os.path.join(self.ckpt_dir, "larynx_v92_sf.pt")
        if not os.path.exists(self.ckpt_path):
            self.ckpt_path = os.path.join(self.ckpt_dir, "larynx_v9_cfm.pt")
        self.voice_bank_path = voice_bank_path or os.path.join(self.ckpt_dir, "v9_studio_voice_bank.pt")
        self.engine_version = "v9"
        self.mode = "quality"

        self.n_steps = int(n_steps)
        self.cfg_scale = float(cfg_scale)
        self.infer_sigma_0 = float(infer_sigma_0)
        self.is_studio = float(is_studio)
        self.cfm_ctx_frames = int(cfm_ctx_frames)

        # Lock-free sequential CPU threading (3 threads on 4+ vCPU, 2 on 2 vCPU)
        n_cpu = os.cpu_count() or 2
        if num_threads is None:
            num_threads = min(3, max(1, n_cpu - 1)) if n_cpu >= 4 else max(1, n_cpu)
        if self.device == "cpu":
            torch.set_num_threads(num_threads)
        self.num_threads = num_threads

        # Sliding-window geometry (1:1 match to training)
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

        self.gate_thr_lo = gate_thr_lo
        self.gate_thr_hi = gate_thr_hi
        self.gate_floor = gate_floor
        self._post_sos = butter(2, 45, btype="highpass", fs=SR, output="sos")
        self._resampler_24_to_16 = torchaudio.transforms.Resample(SR, SR_SSL).to(self.device)

        print(f"[ArtificialLarynx/v9] Loading {self.ckpt_path} on {self.device} (threads={num_threads})...", flush=True)
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.mel_mean = torch.from_numpy(ck["mel_mean"]).float().to(self.device).view(1, 1, 100)
        self.mel_std = torch.from_numpy(ck["mel_std"]).float().to(self.device).view(1, 1, 100)
        self.sigma_0 = self.infer_sigma_0

        self.front = CausalContentProsodyV9(**ck["front_cfg"], drop=0.0).to(self.device)
        self.front.load_state_dict({k: v.float() for k, v in ck["front_state"].items()})
        self.front.eval()

        self.timbre = AdaptiveTimbreNet(drop=0.0).to(self.device)
        self.timbre.load_state_dict({k: v.float() for k, v in ck["timbre_state"].items()})
        self.timbre.eval()

        self.refiner: Optional[CausalMelRefinerV92] = None
        self.cfm: Optional[CausalMelCFMV9] = None
        if "refiner_state" in ck:
            self.refiner = CausalMelRefinerV92(**ck["refiner_cfg"], drop=0.0).to(self.device)
            self.refiner.load_state_dict({k: v.float() for k, v in ck["refiner_state"].items()})
            self.refiner.eval()
            self.engine_version = str(ck.get("version", "v9.2_sf_causal"))
        else:
            self.cfm = CausalMelCFMV9(**ck["cfm_cfg"], drop=0.0).to(self.device)
            self.cfm.load_state_dict({k: v.float() for k, v in ck["cfm_state"].items()})
            self.cfm.eval()
            self.engine_version = str(ck.get("version", "v9_cfm"))

        self.enc_wlbp = shared_enc_wlbp if shared_enc_wlbp is not None else _TruncatedEncoder("wlbp6", self.device)
        self.enc_dh2 = shared_enc_dh2 if shared_enc_dh2 is not None else _TruncatedEncoder("dh2", self.device)
        if shared_vocos is not None:
            self.vocos = shared_vocos
        else:
            self.vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(self.device)
            self.vocos.eval()
        self._sv_model = None  # Lazy-loaded only for custom reference WAV upload

        # Load curated studio voice bank
        self.voice_bank: Dict[str, dict] = {}
        self._studio_embs: Optional[torch.Tensor] = None
        self._studio_f0: Optional[torch.Tensor] = None
        if os.path.exists(self.voice_bank_path):
            vb = torch.load(self.voice_bank_path, map_location="cpu", weights_only=False)
            self.voice_bank = vb.get("voices", {})
            se = vb.get("studio_embs")
            sf0 = vb.get("studio_f0")
            if se is not None and len(se) > 0:
                self._studio_embs = F.normalize(torch.from_numpy(se).float().to(self.device), p=2, dim=-1)
                self._studio_f0 = torch.from_numpy(sf0).float().to(self.device)

        self.voice = "auto_match"
        self._target_spk: Optional[torch.Tensor] = None
        self._target_f0_mu: float = 5.05
        self._target_f0_sd: float = 0.20
        self.set_voice(voice)
        arch_desc = "1-step CausalMelRefinerV92 (SF-Harmonic)" if self.refiner is not None else f"CFM steps={self.n_steps} cfg={self.cfg_scale:.2f}"
        print(
            f"[ArtificialLarynx/{self.engine_version}] Ready! voice='{self.voice}' bank={list(self.voice_bank.keys())} {arch_desc}.",
            flush=True,
        )

    def available_voices(self) -> List[str]:
        return ["auto_match"] + list(self.voice_bank.keys())

    def set_voice(self, voice: str) -> str:
        if voice == "auto_match":
            self.voice = "auto_match"
            self._target_spk = None
            self.reset()
            return self.voice
        if voice in self.voice_bank:
            info = self.voice_bank[voice]
            emb = torch.from_numpy(np.asarray(info["spk_emb"], dtype=np.float32)).to(self.device).view(1, 512)
            self._target_spk = F.normalize(emb, p=2, dim=-1)
            self._target_f0_mu = float(info["f0_mu"])
            self._target_f0_sd = float(info["f0_sd"])
            self.voice = voice
            self.reset()
            return self.voice
        # Fallback to first available studio voice or auto_match
        if self.voice_bank:
            return self.set_voice(next(iter(self.voice_bank.keys())))
        return self.set_voice("auto_match")

    def set_custom_embedding(self, spk_emb: np.ndarray, f0_mu: float, f0_sd: float, label: str = "custom_ref") -> str:
        emb = torch.from_numpy(np.asarray(spk_emb, dtype=np.float32)).to(self.device).view(1, 512)
        self._target_spk = F.normalize(emb, p=2, dim=-1)
        self._target_f0_mu = float(f0_mu)
        self._target_f0_sd = float(np.clip(f0_sd, 0.12, 0.38))
        self.voice = label
        self.reset()
        return self.voice

    @torch.no_grad()
    def set_reference_audio(self, wav_path: str, label: str = "custom_ref") -> dict:
        """Zero-shot clone ANY 3-10s clean reference WAV (studio male/female or user's own voice)."""
        if self._sv_model is None:
            from transformers import WavLMForXVector

            self._sv_model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(self.device)
            self._sv_model.eval()
        y, sr = sf.read(wav_path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        y24 = _resample_np(y, sr, SR)
        # Cap at 12s for fast embedding extraction
        if len(y24) > 12 * SR:
            y24 = y24[: 12 * SR]
        f0_mu, f0_sd = _estimate_f0_stats_np(y24)
        w16 = self._resampler_24_to_16(torch.from_numpy(y24).float().unsqueeze(0).to(self.device))
        emb = F.normalize(self._sv_model(w16).embeddings.float(), p=2, dim=-1)[0].cpu().numpy()
        self.set_custom_embedding(emb, f0_mu, f0_sd, label=label)
        return {"voice": label, "f0_hz": round(float(np.exp(f0_mu)), 1), "f0_mu": f0_mu, "f0_sd": f0_sd}

    def reset(self) -> None:
        self._pending_24k = np.zeros(0, dtype=np.float32)
        self._raw_buf_24k = np.zeros(0, dtype=np.float32)
        self._cur_offset_24k = 0
        self._front_state = self.front.init_state()
        self._timbre_state = self.timbre.init_state()
        self._refiner_state = self.refiner.init_state() if self.refiner is not None else None
        self._auto_h_buf: List[torch.Tensor] = []
        self._auto_lg_buf: List[torch.Tensor] = []
        self._auto_m_buf: List[torch.Tensor] = []
        self._auto_frames_tot = 0
        self._auto_spk: Optional[torch.Tensor] = None
        self._auto_f0_mu: float = 5.05
        self._auto_f0_sd: float = 0.20

        self._ctx_mel_norm = torch.zeros((1, 0, 100), device=self.device)
        self._ctx_yprior = torch.zeros((1, 0, 100), device=self.device)
        self._ctx_content = torch.zeros((1, 0, self.front.content_dim), device=self.device)
        self._ctx_src = torch.zeros((1, 0, 12), device=self.device)
        self._chunk_idx = 0

        self._gate_env = 0.0
        self._gate_queue = np.zeros(0, dtype=np.float32)
        self._post_zi = np.zeros((self._post_sos.shape[0], 2), dtype=np.float64)

        self._mel_buf = np.zeros((0, 100), dtype=np.float32)
        self._mel_ready_idx = 0
        self._vocos_prev_tail: Optional[np.ndarray] = None
        self._total_in_samples = 0
        self._total_out_samples = 0

    def _update_auto_timbre(self, w_ssl: torch.Tensor, new_24k: np.ndarray, n_new: int):
        # Lock voice identity once ~1.2s (110 frames) of active speech has been accumulated
        # to guarantee 100% consistent timbre/gender with zero mid-sentence drift!
        if self._auto_frames_tot >= 110 and self._auto_spk is not None:
            return

        chunk_rms = float(np.sqrt(np.mean(new_24k * new_24k) + 1e-12))
        if chunk_rms < self.gate_thr_hi and self._auto_spk is not None:
            return
        if chunk_rms < self.gate_thr_hi and self._auto_spk is None and self.voice_bank:
            # Neutral studio placeholder until active speech arrives (avoids latching onto phone noise!)
            default_v = "zh_warm_male" if "zh_warm_male" in self.voice_bank else next(iter(self.voice_bank.keys()))
            info = self.voice_bank[default_v]
            self._auto_spk = F.normalize(
                torch.from_numpy(np.asarray(info["spk_emb"], dtype=np.float32)).to(self.device).view(1, 512),
                p=2,
                dim=-1,
            )
            self._auto_f0_mu = float(info["f0_mu"])
            self._auto_f0_sd = float(info["f0_sd"])
            return

        w_t = torch.from_numpy(new_24k).float().unsqueeze(0).to(self.device)
        wm = self.vocos.feature_extractor(w_t)[0].transpose(0, 1)  # [Tm, 100]
        if wm.shape[0] < n_new:
            wm = F.pad(wm, (0, 0, 0, n_new - wm.shape[0]), mode="replicate")
        wm = wm[:n_new].unsqueeze(0)
        wm_norm = (wm - self.mel_mean) / self.mel_std
        h_f, lg_f, self._timbre_state = self.timbre.extract_frame_feats(w_ssl, wm_norm, self._timbre_state)
        sp_mask = (wm_norm.mean(dim=-1) > -0.65).float()

        self._auto_h_buf.append(h_f)
        self._auto_lg_buf.append(lg_f)
        self._auto_m_buf.append(sp_mask)
        self._auto_frames_tot += n_new
        while self._auto_frames_tot > 420 and len(self._auto_h_buf) > 1:
            self._auto_frames_tot -= self._auto_h_buf[0].shape[1]
            self._auto_h_buf.pop(0)
            self._auto_lg_buf.pop(0)
            self._auto_m_buf.pop(0)

        h_cat = torch.cat(self._auto_h_buf, dim=1)
        lg_cat = torch.cat(self._auto_lg_buf, dim=1)
        m_cat = torch.cat(self._auto_m_buf, dim=1)
        pred_spk, pred_mu, pred_sd = self.timbre.pool_and_predict(h_cat, lg_cat, speech_mask=m_cat)

        # Project cleanly onto top-3 studio speaker manifold for full-bodied studio resonance
        if self._studio_embs is not None and self._studio_embs.shape[0] > 0:
            sims = torch.matmul(pred_spk, self._studio_embs.t())
            k_top = min(3, sims.shape[1])
            ts, ti = torch.topk(sims, k=k_top, dim=-1)
            w = F.softmax(ts / 0.04, dim=-1)
            stu_spk = F.normalize(torch.sum(self._studio_embs[ti[0]] * w[0].unsqueeze(-1), dim=0, keepdim=True), p=2, dim=-1)
            pred_spk = F.normalize(0.85 * stu_spk + 0.15 * pred_spk, p=2, dim=-1)
            stu_mu = float((self._studio_f0[ti[0], 0] * w[0]).sum().item())
            stu_sd = float((self._studio_f0[ti[0], 1] * w[0]).sum().item())
            mu_val = 0.75 * stu_mu + 0.25 * float(pred_mu[0].item())
            sd_val = 0.75 * stu_sd + 0.25 * float(pred_sd[0].item())
        else:
            mu_val = float(pred_mu[0].item())
            sd_val = float(pred_sd[0].item())

        if self._auto_frames_tot <= n_new or self._auto_spk is None:
            self._auto_spk = pred_spk
            self._auto_f0_mu = mu_val
            self._auto_f0_sd = sd_val
        else:
            self._auto_spk = F.normalize(0.82 * self._auto_spk + 0.18 * pred_spk, p=2, dim=-1)
            self._auto_f0_mu = 0.82 * self._auto_f0_mu + 0.18 * mu_val
            self._auto_f0_sd = 0.82 * self._auto_f0_sd + 0.18 * sd_val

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

    @torch.no_grad()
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
        left_off_16k = int(round((cur - left_start) * SR_SSL / SR))
        new_24k = self._raw_buf_24k[cur : cur + n_new * HOP]

        wav_24k_t = torch.from_numpy(win_24k).float().unsqueeze(0).to(self.device)
        wav_16k = self._resampler_24_to_16(wav_24k_t)

        hw = self.enc_wlbp.extract_frames(wav_16k, left_off_16k, n_new)  # [1, n_new, 768]
        hd = self.enc_dh2.extract_frames(wav_16k, left_off_16k, n_new)   # [1, n_new, 768]
        w_ssl = torch.cat([hw, hd], dim=-1)  # [1, n_new, 1536]

        if self.voice == "auto_match" or self._target_spk is None:
            self._update_auto_timbre(w_ssl, new_24k, n_new)
            spk_emb = self._auto_spk
            f0_mu_t = torch.tensor([self._auto_f0_mu], device=self.device)
            f0_sd_t = torch.tensor([self._auto_f0_sd], device=self.device)
        else:
            spk_emb = self._target_spk
            f0_mu_t = torch.tensor([self._target_f0_mu], device=self.device)
            f0_sd_t = torch.tensor([self._target_f0_sd], device=self.device)

        stu_t = torch.full((1, 1), self.is_studio, device=self.device)
        fout = self.front.forward_step(
            w_ssl, spk_emb, f0_mu_t, f0_sd_t, stu_t, state=self._front_state, add_noise=False
        )
        self._front_state = fout["state"]

        yp_new = fout["y_prior"]
        ct_new = fout["content"]
        sr_new = fout["src_raw"]
        hc_new = fout["h_comb"]

        if self.refiner is not None:
            gen_norm, self._refiner_state = self.refiner.forward_step(
                yp_new, hc_new, ct_new, sr_new, spk_emb, f0_mu_t, stu_t, state=self._refiner_state
            )
        else:
            yp_full = torch.cat([self._ctx_yprior, yp_new], dim=1) if self._ctx_yprior.shape[1] > 0 else yp_new
            ct_full = torch.cat([self._ctx_content, ct_new], dim=1) if self._ctx_content.shape[1] > 0 else ct_new
            sr_full = torch.cat([self._ctx_src, sr_new], dim=1) if self._ctx_src.shape[1] > 0 else sr_new

            gen_norm = self.cfm.sample_chunk(
                self._ctx_mel_norm,
                yp_full,
                ct_full,
                sr_full,
                spk_emb,
                n_steps=self.n_steps,
                sigma_0=self.sigma_0,
                cfg_scale=self.cfg_scale,
                is_studio=self.is_studio,
                seed=1000 + self._chunk_idx,
            )
            lc = self.cfm_ctx_frames
            mel_full_norm = torch.cat([self._ctx_mel_norm, gen_norm], dim=1) if self._ctx_mel_norm.shape[1] > 0 else gen_norm
            self._ctx_mel_norm = mel_full_norm[:, -lc:, :].detach()
            self._ctx_yprior = yp_full[:, -lc:, :].detach()
            self._ctx_content = ct_full[:, -lc:, :].detach()
            self._ctx_src = sr_full[:, -lc:, :].detach()
        self._chunk_idx += 1

        mel_raw = (gen_norm * self.mel_std + self.mel_mean)[0].cpu().numpy().astype(np.float32)

        self._gate_queue = np.concatenate([self._gate_queue, self._compute_gate_chunk(new_24k, n_new)], axis=0)
        self._mel_buf = np.concatenate([self._mel_buf, mel_raw], axis=0)

        self._cur_offset_24k += n_new * HOP
        trim = max(0, self._cur_offset_24k - self.left_ctx_24k)
        if trim > 0:
            self._raw_buf_24k = self._raw_buf_24k[trim:]
            self._cur_offset_24k -= trim

    @torch.no_grad()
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
        sf.write(output_wav_path, full_out, SR, subtype="PCM_16")
        rtf = total_time / max(dur_s, 1e-4)
        avg_lat = float(np.mean(latencies)) if latencies else 0.0
        print(
            f"[ArtificialLarynx/v9] voice={self.voice} steps={self.n_steps} cfg={self.cfg_scale:.2f} chunk={chunk_len_ms}ms | "
            f"in={dur_s:.2f}s out={len(full_out)/SR:.2f}s | wall={total_time:.2f}s | "
            f"RTF={rtf:.3f} | avg_chunk={avg_lat:.1f}ms",
            flush=True,
        )
        return output_wav_path, rtf, avg_lat

    def close(self) -> None:
        pass
