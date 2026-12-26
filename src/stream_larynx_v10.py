"""
Software Artificial Larynx v10 (RAG-Larynx) — True Zero-Gap Streaming Engine.

Architecture (strictly causal Audio -> Audio, diff = 0 smp, 4-vCPU RTF < 1.0, ZERO ASR/TTS):
  1. Causal 80Hz high-pass input conditioning (removes phone-mic handling/room rumble).
  2. Sliding-window frozen SSL (`WavLM-base+ L6` + `DistilHuBERT L2`, L=300ms, R=60ms).
  3. `DualSSLPhoneticQueryNetV10`: single strictly-causal joint Dual-SSL encoder producing
     speaker-centered phonetic queries `(q_w, q_d)`, 96-d speaker-invariant `c_bot`,
     and relative `(lf0_z, uv_prob, energy)` with bit-exact stateful streaming.
  4. Fast Asymmetric Cascade Soft-kNN over pure real-human studio codebooks (or zero-shot
     5-30s custom reference WAV!) returning BOTH `m_knn_mean` (real-human studio formants)
     and `m_knn_top1` (sharpest single-frame harmonics) + `knn_conf`.
  5. `UniversalRAGMelRefinerV10`: 1-step deterministic strictly-causal multi-speaker
     Source-Filter + Analytical Vocos-Mel Harmonic Comb Mel Refiner (bit-exact `forward_step`).
  6. 100% Frozen `Vocos` 24kHz incremental Hann OLA (`ctx=24f, ola=4f, rla=2f`) +
     neural-assisted causal silence gate + 45Hz high-pass + linear soft-limiter.
"""

from __future__ import annotations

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
from vocos import Vocos

from larynx_v10_models import DualSSLPhoneticQueryNetV10, UniversalRAGMelRefinerV10
from stream_larynx import (
    DEFAULT_CKPT_DIR,
    HOP,
    SR,
    SR_SSL,
    _TruncatedEncoder,
    _clean_soft_limit,
    _high_shelf_sos,
    _resample_np,
)
from stream_larynx_v9 import _estimate_f0_stats_np


class StreamingArtificialLarynxV10:
    """
    True chunk-by-chunk causal streaming Software Artificial Larynx v10 (RAG-Larynx).
    """

    VOICE_SPECS = {
        "zh_warm_female": {
            "label": "温婉播音女声 (SSB0395 · v10.1 旗舰女声)",
            "cb_file": "larynx_v10_cb_zh_warm_female.pt",
            "air_eq_db": 0.4,
        },
        "zh_clear_female": {
            "label": "清澈录音棚女声 (SSB0758 · v10.1 检索精修)",
            "cb_file": "larynx_v10_cb_zh_clear_female.pt",
            "air_eq_db": 0.4,
        },
        "zh_warm_male_394": {
            "label": "醇厚播音男声 (SSB0394 · v10.1 旗舰男声)",
            "cb_file": "larynx_v10_cb_zh_warm_male_394.pt",
            "air_eq_db": 0.5,
        },
        "zh_deep_male": {
            "label": "磁性低沉男声 (SSB0623 · v10.1 旗舰男声)",
            "cb_file": "larynx_v10_cb_zh_deep_male.pt",
            "air_eq_db": 0.5,
        },
        "zh_bright_female": {
            "label": "清亮录音棚女声 (SSB0005 · v10.1 检索精修)",
            "cb_file": "larynx_v10_cb_zh_bright_female.pt",
            "air_eq_db": 0.4,
        },
        "zh_warm_male": {
            "label": "温暖清澈男声 (SSB0139 · v10.1 检索精修)",
            "cb_file": "larynx_v10_cb_zh_warm_male.pt",
            "air_eq_db": 0.5,
        },
        "en_studio_male": {
            "label": "英文录音棚男声 (Expresso · v10.1 检索精修)",
            "cb_file": "larynx_v10_cb_en_studio_male.pt",
            "air_eq_db": 0.4,
        },
        "en_studio_female": {
            "label": "英文录音棚女声 (Expresso · v10.1 检索精修)",
            "cb_file": "larynx_v10_cb_en_studio_female.pt",
            "air_eq_db": 0.4,
        },
    }

    def __init__(
        self,
        voice: str = "zh_warm_female",
        ckpt_path: Optional[str] = None,
        ckpt_dir: Optional[str] = None,
        k: int = 16,
        tau: float = 0.055,
        lam_f0: float = 2.0,
        prev_f0_lam: float = 0.35,
        fwd_bonus: float = 0.035,
        cascade_k: int = 640,
        prefilter_k: int = 128,
        w_sim_weight: float = 0.58,
        silence_prune_thr: float = -3.2,
        max_cb_frames: int = 36000,
        left_ctx_ms: int = 300,
        right_ctx_ms: int = 60,
        vocos_ctx_frames: int = 24,
        vocos_ola_frames: int = 4,
        vocos_rla_frames: int = 2,
        gate_thr_lo: float = 0.0009,
        gate_thr_hi: float = 0.0036,
        gate_floor: float = 0.010,
        num_threads: Optional[int] = None,
        device: Optional[str] = None,
        shared_enc_wlbp=None,
        shared_enc_dh2=None,
        shared_vocos=None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.ckpt_dir = ckpt_dir or DEFAULT_CKPT_DIR
        if ckpt_path is not None:
            self.ckpt_path = ckpt_path
        else:
            p101 = os.path.join(self.ckpt_dir, "larynx_v101_rag.pt")
            self.ckpt_path = p101 if os.path.exists(p101) else os.path.join(self.ckpt_dir, "larynx_v10_rag.pt")
        self.engine_version = "v10.1_rag"
        self.mode = "quality"

        self.k = int(k)
        self.tau = float(tau)
        self.lam_f0 = float(lam_f0)
        self.prev_f0_lam = float(prev_f0_lam)
        self.fwd_bonus = float(fwd_bonus)
        self.cascade_k = int(cascade_k)
        self.prefilter_k = max(int(prefilter_k), self.k)
        self.w_sim_weight = float(w_sim_weight)
        self.d_sim_weight = 1.0 - self.w_sim_weight
        self.silence_prune_thr = float(silence_prune_thr)
        self.max_cb_frames = int(max_cb_frames)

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

        self.gate_thr_lo = float(gate_thr_lo)
        self.gate_thr_hi = float(gate_thr_hi)
        self.gate_floor = float(gate_floor)
        self._in_hp_sos = butter(2, 45.0, btype="highpass", fs=SR, output="sos")
        self._post_sos = self._build_post_sos(0.4)
        self._resampler_24_to_16 = torchaudio.transforms.Resample(SR, SR_SSL).to(self.device)

        print(f"[ArtificialLarynx/v10] Loading {self.ckpt_path} on {self.device} (threads={num_threads})...", flush=True)
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        self.mel_mean = torch.from_numpy(ck["mel_mean"]).float().to(self.device).view(1, 1, 100)
        self.mel_std = torch.from_numpy(ck["mel_std"]).float().to(self.device).view(1, 1, 100)
        self.mel_mean_1d = self.mel_mean.view(1, 100)
        self.mel_std_1d = self.mel_std.view(1, 100)
        self.center_alpha = float(ck.get("center_alpha", ck["query_cfg"].get("center_alpha", 0.85)))
        self.engine_version = str(ck.get("version", "v10.1_rag"))

        self.query_net = DualSSLPhoneticQueryNetV10(**ck["query_cfg"], drop=0.0).to(self.device)
        self.query_net.load_state_dict({k_: v_.float() for k_, v_ in ck["query_state"].items()})
        self.query_net.eval()

        self.refiner = UniversalRAGMelRefinerV10(**ck["refiner_cfg"], drop=0.0).to(self.device)
        self.refiner.load_state_dict({k_: v_.float() for k_, v_ in ck["refiner_state"].items()})
        self.refiner.eval()

        self.enc_wlbp = shared_enc_wlbp if shared_enc_wlbp is not None else _TruncatedEncoder("wlbp6", self.device)
        self.enc_dh2 = shared_enc_dh2 if shared_enc_dh2 is not None else _TruncatedEncoder("dh2", self.device)
        if shared_vocos is not None:
            self.vocos = shared_vocos
        else:
            self.vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(self.device)
            self.vocos.eval()
        self._sv_model = None  # Lazy-loaded only for zero-shot custom WAV cloning

        self._voice_cache: Dict[str, dict] = {}
        self.voice = ""
        self.cb_w: Optional[torch.Tensor] = None
        self.cb_d: Optional[torch.Tensor] = None
        self.cb_mels_norm: Optional[torch.Tensor] = None
        self.cb_lf0: Optional[torch.Tensor] = None
        self.cb_uv: Optional[torch.Tensor] = None
        self.spk_emb: Optional[torch.Tensor] = None
        self.f0_mu: float = 5.05
        self.f0_sd: float = 0.20

        avail = self.available_voices()
        if not avail:
            raise FileNotFoundError(f"No v10 voice codebooks (larynx_v10_cb_*.pt) found in {self.ckpt_dir}")
        chosen = voice if voice in avail else avail[0]
        self.set_voice(chosen)
        print(
            f"[ArtificialLarynx/{self.engine_version}] Ready! voice='{self.voice}' avail={avail} "
            f"cb={self.cb_mels_norm.shape[0]:,}f alpha={self.center_alpha:.2f} cascade={self.cascade_k}.",
            flush=True,
        )

    def _build_post_sos(self, air_eq_db: float) -> np.ndarray:
        hp_sos = butter(2, 45.0, btype="highpass", fs=SR, output="sos")
        if air_eq_db != 0.0:
            return np.vstack([hp_sos, _high_shelf_sos(SR, 2800.0, air_eq_db)])
        return hp_sos

    def available_voices(self) -> List[str]:
        out = []
        for vname, spec in self.VOICE_SPECS.items():
            if os.path.exists(os.path.join(self.ckpt_dir, spec["cb_file"])):
                out.append(vname)
        return out

    def _load_voice_pack(self, voice_name: str) -> dict:
        if voice_name in self._voice_cache:
            return self._voice_cache[voice_name]
        spec = self.VOICE_SPECS[voice_name]
        p = os.path.join(self.ckpt_dir, spec["cb_file"])
        cb = torch.load(p, map_location="cpu", weights_only=False)
        mels_raw = cb["mels"].float()
        w_raw = cb["w_norm"].float()
        d_raw = cb["d_norm"].float()
        lf0_raw = cb["lf0"].float()
        uv_raw = cb["uv"].float()

        # Prune dead digital-silence frames (prevents quiet onset swallowing & speeds up CPU kNN)
        keep = mels_raw.mean(dim=-1) > self.silence_prune_thr
        if int(keep.sum().item()) >= 1000:
            mels_raw = mels_raw[keep]
            w_raw = w_raw[keep]
            d_raw = d_raw[keep]
            lf0_raw = lf0_raw[keep]
            uv_raw = uv_raw[keep]

        # Cap active frames <= max_cb_frames via uniform index selection for steady CPU RTF < 0.85
        if self.max_cb_frames > 0 and mels_raw.shape[0] > self.max_cb_frames:
            idx = torch.linspace(0, mels_raw.shape[0] - 1, self.max_cb_frames).long()
            mels_raw = mels_raw[idx]
            w_raw = w_raw[idx]
            d_raw = d_raw[idx]
            lf0_raw = lf0_raw[idx]
            uv_raw = uv_raw[idx]

        mels_norm = ((mels_raw.to(self.device) - self.mel_mean_1d) / self.mel_std_1d).contiguous()
        pack = {
            "voice": voice_name,
            "w_norm": F.normalize(w_raw.to(self.device), p=2, dim=-1).contiguous(),
            "d_norm": F.normalize(d_raw.to(self.device), p=2, dim=-1).contiguous(),
            "mels_norm": mels_norm,
            "lf0": lf0_raw.to(self.device).contiguous(),
            "uv": uv_raw.to(self.device).contiguous(),
            "spk_emb": F.normalize(
                torch.from_numpy(np.asarray(cb["spk_emb"], dtype=np.float32)).to(self.device).view(1, 512),
                p=2,
                dim=-1,
            ),
            "f0_mu": float(cb["f0_mu"]),
            "f0_sd": float(cb["f0_sd"]),
            "air_eq_db": float(spec.get("air_eq_db", 0.4)),
        }
        self._voice_cache[voice_name] = pack
        return pack

    def set_voice(self, voice: str) -> str:
        avail = self.available_voices()
        target = voice if voice in self._voice_cache or voice in avail else avail[0]
        pack = self._load_voice_pack(target)
        self.voice = target
        self.cb_w = pack["w_norm"]
        self.cb_d = pack["d_norm"]
        self.cb_mels_norm = pack["mels_norm"]
        self.cb_lf0 = pack["lf0"]
        self.cb_uv = pack["uv"]
        self.spk_emb = pack["spk_emb"]
        self.f0_mu = pack["f0_mu"]
        self.f0_sd = pack["f0_sd"]
        self._post_sos = self._build_post_sos(pack["air_eq_db"])
        self.reset()
        return self.voice

    @torch.no_grad()
    def set_reference_audio(self, wav_path: str, label: str = "custom_ref") -> dict:
        """
        Zero-shot RAG clone ANY 5-30s clean reference WAV!
        Extracts a live speaker-centered mini-codebook + WavLM-SV embedding in <0.6s.
        """
        if self._sv_model is None:
            from transformers import WavLMForXVector

            self._sv_model = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").to(self.device)
            self._sv_model.eval()

        y, sr = sf.read(wav_path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        y24 = _resample_np(y, sr, SR)
        if len(y24) > 30 * SR:
            y24 = y24[: 30 * SR]
        nf = max(16, len(y24) // HOP)
        y24 = y24[: nf * HOP]

        f0_mu, f0_sd = _estimate_f0_stats_np(y24)
        # Per-frame F0/UV for codebook F0 coherence
        lf0_arr = np.full(nf, f0_mu, dtype=np.float32)
        uv_arr = np.ones(nf, dtype=np.float32)
        try:
            import parselmouth

            snd = parselmouth.Sound(y24.astype(np.float64), sampling_frequency=SR)
            dt = HOP / SR
            pitch = snd.to_pitch_ac(
                time_step=dt, pitch_floor=55, pitch_ceiling=420, silence_threshold=0.03, voicing_threshold=0.35
            )
            f0 = np.nan_to_num([pitch.get_value_at_time(float((i + 0.5) * dt)) for i in range(nf)], nan=0.0)
            uv_arr = (f0 > 0).astype(np.float32)
            lf0_arr = np.log(np.clip(np.where(f0 > 0, f0, np.exp(f0_mu)), 50.0, 420.0)).astype(np.float32)
        except Exception:
            pass

        w24_t = torch.from_numpy(y24).float().unsqueeze(0).to(self.device)
        w16_t = self._resampler_24_to_16(w24_t)
        cw = self.enc_wlbp.extract_frames(w16_t, 0, nf)[0]  # [nf, 768]
        cd = self.enc_dh2.extract_frames(w16_t, 0, nf)[0]   # [nf, 768]
        cw = F.normalize(cw - self.center_alpha * cw.mean(dim=0, keepdim=True), p=2, dim=-1)
        cd = F.normalize(cd - self.center_alpha * cd.mean(dim=0, keepdim=True), p=2, dim=-1)

        mel = self.vocos.feature_extractor(w24_t)[0].transpose(0, 1)  # [Tm, 100]
        if mel.shape[0] < nf:
            mel = F.pad(mel, (0, 0, 0, nf - mel.shape[0]), mode="replicate")
        mel = mel[:nf]
        mels_norm = (mel - self.mel_mean_1d) / self.mel_std_1d

        w16_sv = w16_t[:, : min(w16_t.shape[1], 12 * SR_SSL)]
        spk_emb = F.normalize(self._sv_model(w16_sv).embeddings.float(), p=2, dim=-1)

        pack = {
            "voice": label,
            "w_norm": cw.contiguous(),
            "d_norm": cd.contiguous(),
            "mels_norm": mels_norm.contiguous(),
            "lf0": torch.from_numpy(lf0_arr).to(self.device),
            "uv": torch.from_numpy(uv_arr).to(self.device),
            "spk_emb": spk_emb,
            "f0_mu": f0_mu,
            "f0_sd": f0_sd,
            "air_eq_db": 0.5,
        }
        self._voice_cache[label] = pack
        self.set_voice(label)
        return {
            "voice": label,
            "f0_hz": round(float(np.exp(f0_mu)), 1),
            "f0_mu": f0_mu,
            "f0_sd": f0_sd,
            "n_frames": int(nf),
        }

    def reset(self) -> None:
        self._pending_24k = np.zeros(0, dtype=np.float32)
        self._raw_buf_24k = np.zeros(0, dtype=np.float32)
        self._cur_offset_24k = 0
        self._in_hp_zi = np.zeros((self._in_hp_sos.shape[0], 2), dtype=np.float64)

        self._query_state = self.query_net.init_state()
        self._refiner_state = self.refiner.init_state()
        self._is_first_chunk = True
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

    def _compute_gate_chunk(
        self,
        new_24k: np.ndarray,
        n_new: int,
        uv_np: np.ndarray,
        en_np: np.ndarray,
    ) -> np.ndarray:
        """
        Onset-friendly neural-assisted causal silence gate: preserves quiet opening syllables
        ('乌' on breath_9) and soft phone-mic speech ('phone_1041') while keeping pauses silent.
        """
        gains = np.empty(n_new * HOP, dtype=np.float32)
        for i in range(n_new):
            seg = new_24k[i * HOP : (i + 1) * HOP]
            rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            rms_g = float(np.clip((rms - self.gate_thr_lo) / (self.gate_thr_hi - self.gate_thr_lo), 0.0, 1.0))
            en_prob = 1.0 / (1.0 + math.exp(-2.2 * (float(en_np[i]) + 1.05)))
            speech_cue = max(float(uv_np[i]), en_prob)
            if rms > 0.0005 and speech_cue > 0.25:
                soft_lift = min(1.0, speech_cue * min(1.0, rms / 0.0014))
                tgt = max(rms_g, soft_lift)
            else:
                tgt = rms_g
            alpha = 0.72 if tgt > self._gate_env else 0.065
            self._gate_env += alpha * (tgt - self._gate_env)
            gains[i * HOP : (i + 1) * HOP] = (1.0 - self.gate_floor) * self._gate_env + self.gate_floor
        return gains

    @torch.no_grad()
    def _retrieve_chunk_knn(
        self,
        q_w: torch.Tensor,
        q_d: torch.Tensor,
        lf0: torch.Tensor,
        uv: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Fast asymmetric cascade F0-coherent + pitch-continuous + forward-1 Soft-kNN.
        q_w, q_d: [T, 768], lf0, uv: [T]
        Returns: m_knn_mean [1, T, 100], m_knn_top1 [1, T, 100], knn_conf [1, T, 2]
        """
        T = q_w.shape[0]
        n_cb = self.cb_mels_norm.shape[0]
        k_use = min(self.k, n_cb)

        if self.cascade_k > 0 and self.cascade_k < n_cb:
            # Stage A: fast dh2 prefilter
            sim_d = torch.matmul(q_d, self.cb_d.t())  # [T, n_cb]
            k_pre = min(self.cascade_k, n_cb)
            if self.lam_f0 > 0.0:
                diff2 = torch.clamp((lf0.unsqueeze(1) - self.cb_lf0.unsqueeze(0)) ** 2, max=0.5)
                vm = (uv.unsqueeze(1) > 0.5).float() * self.cb_uv.unsqueeze(0)
                score_pre = sim_d - self.lam_f0 * vm * diff2
            else:
                score_pre = sim_d
            _, cand_idx = torch.topk(score_pre, k=k_pre, dim=-1)
            sim_d_c = torch.gather(sim_d, 1, cand_idx)

            # Stage B: rescore unique candidates with wlbp6
            uniq_rows, inv_idx = torch.unique(cand_idx, return_inverse=True)
            sub_cb_w = self.cb_w.index_select(0, uniq_rows)
            sub_sim_w = torch.matmul(q_w, sub_cb_w.t())
            sim_w_c = torch.gather(sub_sim_w, 1, inv_idx)

            sim_c = self.w_sim_weight * sim_w_c + self.d_sim_weight * sim_d_c
            if self.lam_f0 > 0.0:
                c_lf0 = self.cb_lf0[cand_idx]
                c_uv = self.cb_uv[cand_idx]
                diff2 = torch.clamp((lf0.unsqueeze(1) - c_lf0) ** 2, max=0.5)
                vm = (uv.unsqueeze(1) > 0.5).float() * c_uv
                sim_c = sim_c - self.lam_f0 * vm * diff2

            ts_c, pos_c = torch.topk(sim_c, k=min(self.prefilter_k, sim_c.shape[1]), dim=-1)
            ti_c = torch.gather(cand_idx, 1, pos_c)
        else:
            sim = self.w_sim_weight * torch.matmul(q_w, self.cb_w.t()) + self.d_sim_weight * torch.matmul(
                q_d, self.cb_d.t()
            )
            if self.lam_f0 > 0.0:
                diff2 = torch.clamp((lf0.unsqueeze(1) - self.cb_lf0.unsqueeze(0)) ** 2, max=0.5)
                vm = (uv.unsqueeze(1) > 0.5).float() * self.cb_uv.unsqueeze(0)
                sim = sim - self.lam_f0 * vm * diff2
            ts_c, ti_c = torch.topk(sim, k=min(self.prefilter_k, n_cb), dim=-1)

        m_mean = torch.empty((1, T, 100), device=self.device, dtype=torch.float32)
        m_top1 = torch.empty((1, T, 100), device=self.device, dtype=torch.float32)
        conf = torch.empty((1, T, 2), device=self.device, dtype=torch.float32)
        log_k = math.log(max(k_use, 2))

        for t in range(T):
            c_sim = ts_c[t].clone()
            c_idx = ti_c[t]
            if self.prev_f0_lam > 0.0 and self._prev_lf0 is not None:
                pdiff2 = torch.clamp((self.cb_lf0[c_idx] - self._prev_lf0) ** 2, max=0.35)
                c_sim = c_sim - self.prev_f0_lam * pdiff2 * self.cb_uv[c_idx]

            if self.fwd_bonus > 0.0 and self._prev_next_idx is not None:
                p_idx = self._prev_next_idx
                p_sim = self.w_sim_weight * torch.mv(
                    self.cb_w.index_select(0, p_idx), q_w[t]
                ) + self.d_sim_weight * torch.mv(self.cb_d.index_select(0, p_idx), q_d[t])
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

            ts, pos = torch.topk(c_sim, k=min(k_use, len(c_sim)), dim=-1)
            ti = c_idx[pos]
            w = F.softmax(ts / self.tau, dim=-1)
            mels_k = self.cb_mels_norm.index_select(0, ti)
            m_mean[0, t] = torch.sum(mels_k * w.unsqueeze(-1), dim=0)
            m_top1[0, t] = mels_k[0]
            ent = float(-(w * torch.log(w.clamp(min=1e-7))).sum().item() / log_k)
            conf[0, t, 0] = float(ts[0].item())
            conf[0, t, 1] = ent

            uvw = float((self.cb_uv[ti] * w).sum().item())
            if uvw > 0.5:
                self._prev_lf0 = float((self.cb_lf0[ti] * self.cb_uv[ti] * w).sum().item() / (uvw + 1e-6))
            else:
                self._prev_lf0 = None
            if self.fwd_bonus > 0.0:
                self._prev_next_idx = (ti + 1).clamp(max=n_cb - 1)
                self._prev_next_w = w

        return m_mean, m_top1, conf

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

        qout = self.query_net.forward_step(w_ssl, state=self._query_state, add_bot_noise=False)
        self._query_state = qout["state"]

        q_w = qout["q_w"][0]
        q_d = qout["q_d"][0]
        c_bot = qout["c_bot"]
        lf0_abs = torch.clamp(qout["lf0_z"] * self.f0_sd + self.f0_mu, 4.0, 6.2)
        uv_prob = qout["uv_prob"]
        energy = qout["energy"]

        m_mean, m_top1, knn_conf = self._retrieve_chunk_knn(q_w, q_d, lf0_abs[0], uv_prob[0])

        f0_mu_t = torch.tensor([self.f0_mu], device=self.device, dtype=torch.float32)
        mel_hat_norm, self._refiner_state = self.refiner.forward_step(
            m_mean,
            m_top1,
            c_bot,
            lf0_abs,
            uv_prob,
            energy,
            knn_conf,
            self.spk_emb,
            f0_mu_t,
            state=self._refiner_state,
            w_ssl=w_ssl,
        )
        mel_raw = (mel_hat_norm * self.mel_std + self.mel_mean)[0].cpu().numpy().astype(np.float32)

        uv_np = uv_prob[0].cpu().numpy()
        en_np = energy[0].cpu().numpy()
        self._gate_queue = np.concatenate(
            [self._gate_queue, self._compute_gate_chunk(new_24k, n_new, uv_np, en_np)], axis=0
        )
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

        # Strictly causal 80Hz high-pass removes phone handling thumps & DC offset
        chunk_hp, self._in_hp_zi = sosfilt(self._in_hp_sos, chunk.astype(np.float64), zi=self._in_hp_zi)
        chunk_hp = chunk_hp.astype(np.float32)

        combined = np.concatenate([self._pending_24k, chunk_hp], axis=0)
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
            f"[ArtificialLarynx/v10] voice={self.voice} chunk={chunk_len_ms}ms | "
            f"in={dur_s:.2f}s out={len(full_out)/SR:.2f}s | wall={total_time:.2f}s | "
            f"RTF={rtf:.3f} | avg_chunk={avg_lat:.1f}ms",
            flush=True,
        )
        return output_wav_path, rtf, avg_lat

    def close(self) -> None:
        pass
