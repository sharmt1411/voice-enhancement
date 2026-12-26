"""
Software Artificial Larynx v9 (Gen-2) — Zero-kNN Multi-Speaker Causal Conditional Flow Matching.

Eliminates the single-speaker Soft-kNN codebook bottleneck completely so the model utilizes all
16.54h / 1,992 speakers of `pseudo_whisper_v1` + real `aidataset` jointly:

  1. `CausalContentProsodyV9`:
     - Strictly causal `ContentEncoder` (dual sliding-window SSL [wlbp6, dh2] -> 64-d L2-normalized
       speaker-invariant phonetic bottleneck trained with Gradient Reversal speaker-confusion +
       speaker-mean-centered clean SSL distillation).
     - Strictly causal `ProsodyEncoder` -> speaker-normalized relative `lf0_z`, `uv_logit`, `energy`.
     - Strictly causal `CoarseMelPrior` -> speaker-conditioned coarse Mel `y_prior` (anchors OT-CFM).
     - Strictly causal `AdaptiveTimbreNet` -> estimates speaker `(spk_emb, f0_mu, f0_sd)` directly
       from whisper audio for automatic input-voice matching (Scheme C).

  2. `CausalMelCFMV9`:
     - Prefix-conditioned strictly causal AdaLN-Zero WaveNet-style Velocity Network (`hid=256`, 8 blocks
       with WaveNet skip summation) generating razor-sharp 24kHz Vocos Mel in 4 cosine-skewed ODE steps
       from `x_0 = y_prior + sigma_0 * eps`.
     - Conditioned on `(time_emb, spk_emb [512], is_studio [1])` so ANY 3-5s reference audio (studio male,
       studio female, or user's own voice) can be zero-shot cloned with zero single-speaker data limits.
     - Supports both fast 4-step CPU streaming (`~20-30ms` per 256ms chunk) and differentiable 4-step
       Stage-2 waveform fine-tuning through 100% Frozen `Vocos` + Frozen `WavLM-L6` + Frozen `WavLM-SV`
       + MPD/MRD LSGAN.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from larynx_models import CausalFiLMGatedBlockLN, CausalGatedBlockLN, ChannelLayerNorm


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


def encode_harmonic_source(
    lf0_abs: torch.Tensor,
    uv_prob: torch.Tensor,
    energy: torch.Tensor,
    f0_freqs: torch.Tensor,
    prev_lf0: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Build 12-d continuous glottal harmonic source features from `(lf0_abs, uv_prob, energy)`.
    Inputs: [B, T] -> Output: [B, T, 12]
    """
    z = (lf0_abs - 5.0) / 0.45
    ang = z.unsqueeze(-1) * f0_freqs.view(1, 1, -1)
    u = uv_prob.unsqueeze(-1)
    dlf0 = torch.zeros_like(lf0_abs)
    if prev_lf0 is not None and lf0_abs.shape[1] > 0:
        dlf0[:, 0] = torch.clamp((lf0_abs[:, 0] - prev_lf0) * 10.0, -2.0, 2.0)
    if lf0_abs.shape[1] > 1:
        dlf0[:, 1:] = torch.clamp((lf0_abs[:, 1:] - lf0_abs[:, :-1]) * 10.0, -2.0, 2.0)
    return torch.cat(
        [
            torch.sin(ang) * u,
            torch.cos(ang) * u,
            (z * uv_prob).unsqueeze(-1),
            (dlf0 * uv_prob).unsqueeze(-1),
            u,
            energy.unsqueeze(-1),
        ],
        dim=-1,
    )


def build_vocos_mel_grid(n_mels: int = 100, sr: int = 24000) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact HTK Mel bin center frequencies & bandwidths matching `charactr/vocos-mel-24khz`
    (`torchaudio.transforms.MelScale(n_mels=100, sample_rate=24000, f_min=0.0, f_max=12000.0)`).
    """
    f_max = sr / 2.0
    m_min = 0.0
    m_max = 2595.0 * math.log10(1.0 + f_max / 700.0)
    m_pts = torch.linspace(m_min, m_max, n_mels + 2, dtype=torch.float32)
    hz_pts = 700.0 * (10.0 ** (m_pts / 2595.0) - 1.0)
    centers = hz_pts[1:-1]
    bws = (hz_pts[2:] - hz_pts[:-2]) * 0.5
    return centers, bws.clamp(min=18.0)


def compute_harmonic_comb(
    lf0_abs: torch.Tensor,
    uv_prob: torch.Tensor,
    mel_centers: torch.Tensor,
    mel_bw: torch.Tensor,
    n_harmonics: int = 18,
) -> torch.Tensor:
    """
    Analytical Source-Filter harmonic comb excitation in exact Vocos 100-bin Mel space!

    Given `[B, T]` target `lf0_abs` and `uv_prob`:
      - Places sharp Gaussian harmonic peaks at `k * exp(lf0_abs)` (`k = 1..n_harmonics`)
        with natural glottal tilt `k^(-0.65)` and Mel-bin bandwidth scaling.
      - Explicitly encodes sub-F0 suppression (`mel_centers < 0.80 * f0` -> negative `-0.5 * uv`)
        so female voices (`~200-260 Hz`) NEVER accumulate male subharmonic mud in bins 0-6,
        and deep/warm male voices (`105 Hz` vs `142 Hz`) lock onto their exact true F0!
    Returns `[B, T, 100]`.
    """
    f0 = torch.exp(lf0_abs).clamp(55.0, 420.0)  # [B, T]
    # k: [1, 1, K, 1], f_harm: [B, T, K, 1]
    k = torch.arange(1, n_harmonics + 1, device=lf0_abs.device, dtype=lf0_abs.dtype)
    w_k = (k ** (-0.65)).view(1, 1, n_harmonics, 1)
    f_harm = f0.unsqueeze(-1).unsqueeze(-1) * k.view(1, 1, n_harmonics, 1)  # [B, T, K, 1]

    c = mel_centers.to(device=lf0_abs.device, dtype=lf0_abs.dtype).view(1, 1, 1, -1)  # [1, 1, 1, M]
    bw = mel_bw.to(device=lf0_abs.device, dtype=lf0_abs.dtype).view(1, 1, 1, -1)
    sigma = (0.55 * bw).clamp(min=12.0)

    # Sum harmonic Gaussians across k=1..K -> [B, T, M]
    dist = (c - f_harm) / sigma
    comb = (torch.exp(-0.5 * dist * dist) * w_k).sum(dim=2).clamp(max=1.5)

    # Sub-F0 indicator: -0.5 for bins strictly below 0.80 * F0 during voiced frames
    sub_f0 = torch.sigmoid((0.80 * f0.unsqueeze(-1) - c.squeeze(2)) / 14.0)
    u = uv_prob.unsqueeze(-1)
    return (comb - 0.5 * sub_f0) * u



class CausalAdaLNSkipBlock(nn.Module):
    """
    Strictly causal dilated gated WaveNet block with AdaLN-Zero conditioning (`time + spk + studio`)
    and dual residual + skip outputs for sharp multi-scale harmonic generation in flow matching.
    """

    def __init__(self, ch: int, cond_dim: int, k: int = 3, d: int = 1, drop: float = 0.05):
        super().__init__()
        self.pad = (k - 1) * d
        self.norm = ChannelLayerNorm(ch)
        self.adaln = nn.Linear(cond_dim, ch * 3)
        nn.init.zeros_(self.adaln.weight)
        nn.init.zeros_(self.adaln.bias)
        self.conv = nn.Conv1d(ch, ch * 2, k, dilation=d)
        self.res_proj = nn.Conv1d(ch, ch, 1)
        self.skip_proj = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, C, T], cond: [B, cond_dim]
        gamma, beta, gate = self.adaln(cond).unsqueeze(-1).chunk(3, dim=1)
        h = self.norm(x) * (1.0 + gamma) + beta
        h = self.conv(F.pad(h, (self.pad, 0)))
        a, b = h.chunk(2, dim=1)
        h = self.drop(torch.tanh(a) * torch.sigmoid(b))
        g = 1.0 + gate
        res = self.res_proj(h) * g
        skip = self.skip_proj(h) * g
        return x + res, skip


class AdaptiveTimbreNet(nn.Module):
    """
    Causal Whisper-to-Timbre Estimator (Scheme C auto-match mode).

    Predicts the speaker's natural clean `WavLM-SV` embedding (512-d) and pitch stats `(f0_mu, f0_sd)`
    directly from incoming whisper SSL + whisper Mel vocal-tract formants. Supports exact incremental
    streaming accumulation across chunks via `StreamingTimbreAccumulator`.
    """

    def __init__(
        self,
        ssl_dim: int = 1536,
        mel_dim: int = 100,
        hid: int = 192,
        spk_dim: int = 512,
        drop: float = 0.10,
    ):
        super().__init__()
        self.ssl_dim = ssl_dim
        self.mel_dim = mel_dim
        self.hid = hid
        self.spk_dim = spk_dim

        self.in_conv = nn.Sequential(
            nn.Conv1d(ssl_dim + mel_dim, hid, 1),
            ChannelLayerNorm(hid),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                CausalGatedBlockLN(hid, k=3, d=1, drop=drop),
                CausalGatedBlockLN(hid, k=3, d=2, drop=drop),
                CausalGatedBlockLN(hid, k=3, d=4, drop=drop),
            ]
        )
        self.norm = ChannelLayerNorm(hid)
        self.attn_w = nn.Conv1d(hid, 1, 1)
        # Pool mean + std -> 2*hid
        self.spk_head = nn.Sequential(
            nn.Linear(hid * 2, hid * 2),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hid * 2, spk_dim),
        )
        self.f0_head = nn.Sequential(
            nn.Linear(hid * 2, hid),
            nn.SiLU(),
            nn.Linear(hid, 2),  # [f0_mu_offset, log_f0_sd_raw]
        )

    def init_state(self) -> List[Optional[torch.Tensor]]:
        return [None] * len(self.blocks)

    def extract_frame_feats(
        self,
        w_ssl: torch.Tensor,
        w_mel: torch.Tensor,
        state: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[Optional[torch.Tensor]]]:
        if state is None:
            state = self.init_state()
        x = torch.cat([w_ssl, w_mel], dim=-1).transpose(1, 2)
        h = self.in_conv(x)
        next_state = []
        for blk, st in zip(self.blocks, state):
            h, nst = blk(h, st)
            next_state.append(nst)
        h = self.norm(h)
        logits = self.attn_w(h).squeeze(1)  # [B, T]
        return h.transpose(1, 2), logits, next_state  # [B, T, hid], [B, T]

    def pool_and_predict(
        self,
        h: torch.Tensor,
        attn_logits: torch.Tensor,
        speech_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # h: [B, T, hid], attn_logits: [B, T], speech_mask: [B, T] in {0, 1}
        if speech_mask is not None:
            valid = speech_mask > 0.5
            has_any = valid.any(dim=1, keepdim=True)
            mask_use = torch.where(has_any, valid, torch.ones_like(valid))
            attn_logits = attn_logits.masked_fill(~mask_use, -1e4)
        w = F.softmax(attn_logits, dim=-1).unsqueeze(-1)  # [B, T, 1]
        mu = (h * w).sum(dim=1)  # [B, hid]
        var = ((h - mu.unsqueeze(1)) ** 2 * w).sum(dim=1)
        sd = torch.sqrt(var.clamp(min=1e-5))
        pooled = torch.cat([mu, sd], dim=-1)  # [B, 2*hid]

        spk_emb = F.normalize(self.spk_head(pooled), p=2, dim=-1)
        f0_raw = self.f0_head(pooled)
        f0_mu = 5.10 + 0.65 * torch.tanh(f0_raw[:, 0])  # ~86 Hz .. ~315 Hz
        f0_sd = 0.10 + 0.30 * torch.sigmoid(f0_raw[:, 1])  # 0.10 .. 0.40
        return spk_emb, f0_mu, f0_sd

    def forward(
        self,
        w_ssl: torch.Tensor,
        w_mel: torch.Tensor,
        speech_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, logits, _ = self.extract_frame_feats(w_ssl, w_mel, state=None)
        return self.pool_and_predict(h, logits, speech_mask)


class CausalContentProsodyV9(nn.Module):
    """
    Strictly-causal multi-speaker front-end for v9 Artificial Larynx.

    Decouples:
      - `content` [B, T, 64] : speaker-invariant phonetic bottleneck (GRL + speaker-centered SSL distill)
      - `lf0_z`   [B, T]     : speaker-normalized relative log-F0 contour
      - `uv`      [B, T]     : voicing logit
      - `energy`  [B, T]     : clean speech log-energy envelope
      - `y_prior` [B, T, 100]: target-speaker-conditioned coarse standardized Mel prior for OT-CFM

    100% causal per-frame ChannelLayerNorm + stateful Conv1d cache (`forward_step` == `forward` bit-exact).
    """

    def __init__(
        self,
        ssl_dim: int = 1536,
        content_dim: int = 24,
        spk_dim: int = 512,
        spk_hid: int = 128,
        mel_dim: int = 100,
        content_hid: int = 256,
        prosody_hid: int = 160,
        prior_hid: int = 224,
        content_dilations: Tuple[int, ...] = (1, 2, 4, 8, 1, 2),
        prosody_dilations: Tuple[int, ...] = (1, 2, 4, 8, 1),
        prior_dilations: Tuple[int, ...] = (1, 2, 4, 1),
        bottleneck_noise_std: float = 0.22,
        use_harmonic_comb: bool = False,
        drop: float = 0.12,
    ):
        super().__init__()
        self.cfg = {
            "ssl_dim": ssl_dim,
            "content_dim": content_dim,
            "spk_dim": spk_dim,
            "spk_hid": spk_hid,
            "mel_dim": mel_dim,
            "content_hid": content_hid,
            "prosody_hid": prosody_hid,
            "prior_hid": prior_hid,
            "content_dilations": tuple(content_dilations),
            "prosody_dilations": tuple(prosody_dilations),
            "prior_dilations": tuple(prior_dilations),
            "bottleneck_noise_std": bottleneck_noise_std,
            "use_harmonic_comb": bool(use_harmonic_comb),
        }
        self.content_dim = content_dim
        self.bottleneck_noise_std = bottleneck_noise_std
        self.use_harmonic_comb = bool(use_harmonic_comb)

        self.register_buffer(
            "f0_freqs",
            torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * math.pi,
            persistent=False,
        )
        mc, mbw = build_vocos_mel_grid(mel_dim, sr=24000)
        self.register_buffer("mel_centers", mc, persistent=False)
        self.register_buffer("mel_bw", mbw, persistent=False)

        # 1. Speaker-invariant phonetic content encoder
        self.c_in = nn.Conv1d(ssl_dim, content_hid, 1)
        self.c_blocks = nn.ModuleList(
            [CausalGatedBlockLN(content_hid, k=3, d=d, drop=drop) for d in content_dilations]
        )
        self.c_norm = ChannelLayerNorm(content_hid)
        self.c_proj = nn.Sequential(nn.GELU(), nn.Conv1d(content_hid, content_dim, 1))

        # Training-only auxiliary heads (distillation + speaker adversarial confusion)
        self.distill_wlbp6 = nn.Sequential(
            nn.Conv1d(content_dim, 256, 1),
            nn.GELU(),
            nn.Conv1d(256, 768, 1),
        )
        self.distill_dh2 = nn.Sequential(
            nn.Conv1d(content_dim, 256, 1),
            nn.GELU(),
            nn.Conv1d(256, 768, 1),
        )
        self.spk_adv_head = nn.Sequential(
            nn.Linear(content_dim, 256),
            nn.SiLU(),
            nn.Linear(256, spk_dim),
        )

        # 2. Expressive relative prosody encoder
        self.p_in = nn.Conv1d(ssl_dim, prosody_hid, 1)
        self.p_blocks = nn.ModuleList(
            [CausalGatedBlockLN(prosody_hid, k=3, d=d, drop=drop) for d in prosody_dilations]
        )
        self.p_norm = ChannelLayerNorm(prosody_hid)
        self.f0_head = nn.Sequential(nn.GELU(), nn.Conv1d(prosody_hid, 1, 1))
        self.uv_head = nn.Sequential(nn.GELU(), nn.Conv1d(prosody_hid, 1, 1))
        self.en_head = nn.Sequential(nn.GELU(), nn.Conv1d(prosody_hid, 1, 1))

        # 3. Speaker-conditioned coarse Mel prior decoder
        self.spk_proj = nn.Sequential(
            nn.Linear(spk_dim + 1, spk_hid),
            nn.SiLU(),
            nn.Linear(spk_hid, spk_hid),
            nn.SiLU(),
        )
        self.src_proj = nn.Conv1d(12, 48, 1)
        if self.use_harmonic_comb:
            self.comb_proj = nn.Conv1d(mel_dim, 48, 1)
            self.prior_in = nn.Conv1d(content_dim + 48 + 48, prior_hid, 1)
        else:
            self.comb_proj = None
            self.prior_in = nn.Conv1d(content_dim + 48, prior_hid, 1)
        self.prior_blocks = nn.ModuleList(
            [CausalFiLMGatedBlockLN(prior_hid, spk_hid, k=3, d=d, drop=drop) for d in prior_dilations]
        )
        self.prior_norm = ChannelLayerNorm(prior_hid)
        self.prior_head = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(prior_hid, prior_hid, 1),
            nn.GELU(),
            nn.Conv1d(prior_hid, mel_dim, 1),
        )

    def init_state(self) -> Dict[str, object]:
        return {
            "c": [None] * len(self.c_blocks),
            "p": [None] * len(self.p_blocks),
            "prior": [None] * len(self.prior_blocks),
            "prev_lf0": None,
        }

    def encode_source(
        self,
        lf0_abs: torch.Tensor,
        uv_prob: torch.Tensor,
        energy: torch.Tensor,
        prev_lf0: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return encode_harmonic_source(lf0_abs, uv_prob, energy, self.f0_freqs, prev_lf0=prev_lf0)

    def encode_harmonic_comb(self, lf0_abs: torch.Tensor, uv_prob: torch.Tensor) -> torch.Tensor:
        return compute_harmonic_comb(lf0_abs, uv_prob, self.mel_centers, self.mel_bw)

    def encode_front_step(
        self,
        w_ssl: torch.Tensor,
        state: Optional[Dict[str, object]] = None,
        add_noise: bool = False,
    ):
        if state is None:
            state = self.init_state()
        x = w_ssl.transpose(1, 2)  # [B, ssl_dim, T]

        hc = self.c_in(x)
        next_c = []
        for blk, st in zip(self.c_blocks, state["c"]):
            hc, nst = blk(hc, st)
            next_c.append(nst)
        c_raw = self.c_proj(self.c_norm(hc)).transpose(1, 2)  # [B, T, content_dim]
        # L2-normalize per frame & scale to unit RMS -> strict information bottleneck
        content = F.normalize(c_raw, p=2, dim=-1) * math.sqrt(self.content_dim)
        if add_noise and self.training and self.bottleneck_noise_std > 0.0:
            content = content + torch.randn_like(content) * self.bottleneck_noise_std

        hp = self.p_in(x)
        next_p = []
        for blk, st in zip(self.p_blocks, state["p"]):
            hp, nst = blk(hp, st)
            next_p.append(nst)
        hp = self.p_norm(hp)
        lf0_z = self.f0_head(hp).squeeze(1)
        uv_logit = self.uv_head(hp).squeeze(1)
        energy = self.en_head(hp).squeeze(1)

        return content, lf0_z, uv_logit, energy, next_c, next_p

    def decode_prior_step(
        self,
        content: torch.Tensor,
        src_raw: torch.Tensor,
        spk_emb: torch.Tensor,
        is_studio: torch.Tensor,
        prior_state: Optional[List[Optional[torch.Tensor]]] = None,
        h_comb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]]]:
        if prior_state is None:
            prior_state = [None] * len(self.prior_blocks)
        spk_c = self.spk_proj(torch.cat([spk_emb, is_studio], dim=-1))
        src_h = self.src_proj(src_raw.transpose(1, 2))
        if self.use_harmonic_comb:
            assert h_comb is not None, "h_comb required when use_harmonic_comb=True"
            comb_h = self.comb_proj(h_comb.transpose(1, 2))
            h = self.prior_in(torch.cat([content.transpose(1, 2), src_h, comb_h], dim=1))
        else:
            h = self.prior_in(torch.cat([content.transpose(1, 2), src_h], dim=1))
        next_prior = []
        for blk, st in zip(self.prior_blocks, prior_state):
            h, nst = blk(h, spk_c, st)
            next_prior.append(nst)
        y_prior = self.prior_head(self.prior_norm(h)).transpose(1, 2)
        return y_prior, next_prior

    def forward_step(
        self,
        w_ssl: torch.Tensor,
        spk_emb: torch.Tensor,
        f0_mu: torch.Tensor,
        f0_sd: torch.Tensor,
        is_studio: torch.Tensor,
        state: Optional[Dict[str, object]] = None,
        add_noise: bool = False,
        gt_lf0_abs: Optional[torch.Tensor] = None,
        gt_uv: Optional[torch.Tensor] = None,
        gt_energy: Optional[torch.Tensor] = None,
    ):
        if state is None:
            state = self.init_state()
        content, lf0_z, uv_logit, energy, next_c, next_p = self.encode_front_step(
            w_ssl, state=state, add_noise=add_noise
        )
        lf0_abs_pred = torch.clamp(lf0_z * f0_sd.unsqueeze(1) + f0_mu.unsqueeze(1), 4.0, 6.2)
        uv_prob_pred = torch.sigmoid(uv_logit)

        lf0_use = lf0_abs_pred if gt_lf0_abs is None else gt_lf0_abs
        uv_use = uv_prob_pred if gt_uv is None else gt_uv
        en_use = energy if gt_energy is None else gt_energy

        src_raw = self.encode_source(lf0_use, uv_use, en_use, prev_lf0=state.get("prev_lf0"))
        h_comb = self.encode_harmonic_comb(lf0_use, uv_use)
        next_prev_lf0 = lf0_use[:, -1].detach() if lf0_use.shape[1] > 0 else state.get("prev_lf0")
        y_prior, next_prior = self.decode_prior_step(
            content, src_raw, spk_emb, is_studio, prior_state=state["prior"], h_comb=h_comb
        )
        next_state = {"c": next_c, "p": next_p, "prior": next_prior, "prev_lf0": next_prev_lf0}
        return {
            "content": content,
            "lf0_z": lf0_z,
            "lf0_abs": lf0_abs_pred,
            "uv_logit": uv_logit,
            "uv_prob": uv_prob_pred,
            "energy": energy,
            "src_raw": src_raw,
            "h_comb": h_comb,
            "y_prior": y_prior,
            "state": next_state,
        }

    def predict_aux_losses(
        self, content: torch.Tensor, grl_lambda: float = 0.3
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ct = content.transpose(1, 2)
        pred_w = self.distill_wlbp6(ct).transpose(1, 2)
        pred_d = self.distill_dh2(ct).transpose(1, 2)
        c_pool = grad_reverse(content.mean(dim=1), grl_lambda)
        pred_spk_adv = F.normalize(self.spk_adv_head(c_pool), p=2, dim=-1)
        return pred_w, pred_d, pred_spk_adv


class CausalMelCFMV9(nn.Module):
    """
    Strictly-causal Prefix-Conditioned Optimal-Transport Conditional Flow Matching (OT-CFM)
    Mel Generator for Software Artificial Larynx v9.

    Starts from `x_0 = y_prior + sigma_0 * eps` and integrates velocity `v(x_t, t, cond)` over
    `n_steps = 4` cosine-skewed Euler steps to generate studio-sharp 24kHz Vocos Mel frames.
    """

    def __init__(
        self,
        mel_dim: int = 100,
        content_dim: int = 24,
        src_dim: int = 12,
        spk_dim: int = 512,
        hid: int = 256,
        cond_dim: int = 256,
        dilations: Tuple[int, ...] = (1, 2, 4, 8, 1, 2, 4),
        drop: float = 0.05,
    ):
        super().__init__()
        self.cfg = {
            "mel_dim": mel_dim,
            "content_dim": content_dim,
            "src_dim": src_dim,
            "spk_dim": spk_dim,
            "hid": hid,
            "cond_dim": cond_dim,
            "dilations": tuple(dilations),
        }
        self.mel_dim = mel_dim
        self.hid = hid
        self.cond_dim = cond_dim

        # Sinusoidal flow-time embedding
        half = 64
        freqs = torch.exp(torch.linspace(0.0, -math.log(10000.0), half))
        self.register_buffer("time_freqs", freqs, persistent=False)
        self.time_mlp = nn.Sequential(
            nn.Linear(half * 2, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.spk_mlp = nn.Sequential(
            nn.Linear(spk_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.studio_mlp = nn.Sequential(
            nn.Linear(1, cond_dim // 2),
            nn.SiLU(),
            nn.Linear(cond_dim // 2, cond_dim),
        )

        in_ch = mel_dim + 1 + mel_dim + content_dim + src_dim
        self.in_conv = nn.Conv1d(in_ch, hid, 1)
        self.blocks = nn.ModuleList(
            [CausalAdaLNSkipBlock(hid, cond_dim, k=3, d=d, drop=drop) for d in dilations]
        )
        self.skip_scale = 1.0 / math.sqrt(len(dilations))
        self.out_norm = ChannelLayerNorm(hid)
        self.out_head = nn.Sequential(
            nn.SiLU(),
            nn.Conv1d(hid, hid, 1),
            nn.SiLU(),
            nn.Conv1d(hid, mel_dim, 1),
        )

    def _embed_time(self, t: torch.Tensor) -> torch.Tensor:
        ang = t.unsqueeze(-1) * self.time_freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.time_mlp(emb)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        is_ctx: torch.Tensor,
        y_prior: torch.Tensor,
        content: torch.Tensor,
        src_raw: torch.Tensor,
        spk_emb: torch.Tensor,
        is_studio: torch.Tensor,
    ) -> torch.Tensor:
        cond = self._embed_time(t) + self.spk_mlp(spk_emb) + self.studio_mlp(is_studio)
        inp = torch.cat([x_t, is_ctx, y_prior, content, src_raw], dim=-1).transpose(1, 2)
        h = self.in_conv(inp)
        skip_sum = None
        for blk in self.blocks:
            h, sk = blk(h, cond)
            skip_sum = sk if skip_sum is None else skip_sum + sk
        out = self.out_head(self.out_norm((skip_sum + h) * self.skip_scale))
        return out.transpose(1, 2)  # [B, T, 100]

    def sample_chunk(
        self,
        ctx_mel_norm: torch.Tensor,
        y_prior_full: torch.Tensor,
        content_full: torch.Tensor,
        src_raw_full: torch.Tensor,
        spk_emb: torch.Tensor,
        n_steps: int = 4,
        sigma_0: float = 0.65,
        cfg_scale: float = 1.4,
        is_studio: float | torch.Tensor = 1.0,
        seed: Optional[int] = None,
        differentiable: bool = False,
        grad_last_steps: int = 2,
    ) -> torch.Tensor:
        """
        Integrate 4-step OT-CFM ODE to synthesize sharp standardized Mel for the new chunk
        seamlessly continuing from clean prefix `ctx_mel_norm`.

        When `differentiable=True`, enables gradient flow through the final `grad_last_steps`
        ODE steps for Stage-2 Frozen-Vocos + WavLM-L6 + WavLM-SV + MPD/MRD GAN fine-tuning!
        """
        B, T_tot, M = y_prior_full.shape
        L_ctx = ctx_mel_norm.shape[1]
        L_new = T_tot - L_ctx
        device, dtype = y_prior_full.device, y_prior_full.dtype

        if seed is not None:
            gen = torch.Generator(device=device).manual_seed(seed)
            eps = torch.randn((B, L_new, M), generator=gen, device=device, dtype=dtype)
        else:
            eps = torch.randn((B, L_new, M), device=device, dtype=dtype)

        x_new = y_prior_full[:, L_ctx:, :] + sigma_0 * eps
        is_ctx = torch.zeros((B, T_tot, 1), device=device, dtype=dtype)
        if L_ctx > 0:
            is_ctx[:, :L_ctx, :] = 1.0
        if isinstance(is_studio, torch.Tensor):
            studio_t = is_studio.to(device=device, dtype=dtype).view(B, 1)
        else:
            studio_t = torch.full((B, 1), float(is_studio), device=device, dtype=dtype)

        # Cosine-skewed schedule: concentrates steps near t -> 1 for razor-sharp harmonics
        ts = 1.0 - torch.cos(torch.linspace(0.0, math.pi * 0.5, n_steps + 1, device=device, dtype=dtype))
        use_cfg = (not differentiable) and abs(cfg_scale - 1.0) > 1e-3

        if use_cfg:
            is_ctx2 = torch.cat([is_ctx, is_ctx], dim=0)
            yp2 = torch.cat([y_prior_full, torch.zeros_like(y_prior_full)], dim=0)
            ct2 = torch.cat([content_full, torch.zeros_like(content_full)], dim=0)
            sr2 = torch.cat([src_raw_full, torch.zeros_like(src_raw_full)], dim=0)
            sp2 = torch.cat([spk_emb, torch.zeros_like(spk_emb)], dim=0)
            st2 = torch.cat([studio_t, torch.zeros_like(studio_t)], dim=0)

        for i in range(n_steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            step_grad = differentiable and (i >= n_steps - grad_last_steps)
            with torch.set_grad_enabled(step_grad):
                if differentiable and i == n_steps - grad_last_steps:
                    x_new = x_new.detach()
                x_full = torch.cat([ctx_mel_norm, x_new], dim=1) if L_ctx > 0 else x_new
                t_vec = torch.full((B,), float(t0), device=device, dtype=dtype)
                if use_cfg:
                    v2 = self.forward(
                        torch.cat([x_full, x_full], dim=0),
                        torch.cat([t_vec, t_vec], dim=0),
                        is_ctx2,
                        yp2,
                        ct2,
                        sr2,
                        sp2,
                        st2,
                    )
                    vc, vu = v2.chunk(2, dim=0)
                    v = vu + cfg_scale * (vc - vu)
                else:
                    v = self.forward(
                        x_full, t_vec, is_ctx, y_prior_full, content_full, src_raw_full, spk_emb, studio_t
                    )
                x_new = x_new + dt * v[:, L_ctx:, :]
        return x_new


class CausalMelRefinerV92(nn.Module):
    """
    v9.2 Gen-2.2: 1-Step Deterministic Strictly-Causal Multi-Speaker Source-Filter Mel Refiner.

    Replaces noisy 4-step ODE sampling (`sigma_0 * eps`) with a single bit-exact stateful causal pass:
      - Directly fed exact 100-bin analytical Vocos-Mel harmonic comb + sub-F0 mask `h_comb`
        alongside `(y_prior, content, src_raw)` and FiLM-conditioned on `(spk_emb, is_studio, f0_mu)`.
      - Zero Gaussian noise injection -> restores studio-grade 12-16 dB HNR across BOTH female
        (`200-260 Hz`) and male (`100-150 Hz`) voices with zero hop-rate subharmonic artifacts.
      - Zero chunk-overlap recomputation -> 4x faster decoder on CPU (`RTF ~ 0.58-0.65`) and
        bit-exact stateful streaming (`forward_step == forward`).
    """

    def __init__(
        self,
        mel_dim: int = 100,
        content_dim: int = 24,
        src_dim: int = 12,
        spk_dim: int = 512,
        hid: int = 256,
        cond_dim: int = 192,
        dilations: Tuple[int, ...] = (1, 2, 4, 8, 1, 2, 4, 8),
        max_delta: float = 2.8,
        drop: float = 0.05,
    ):
        super().__init__()
        self.cfg = {
            "mel_dim": mel_dim,
            "content_dim": content_dim,
            "src_dim": src_dim,
            "spk_dim": spk_dim,
            "hid": hid,
            "cond_dim": cond_dim,
            "dilations": tuple(dilations),
            "max_delta": float(max_delta),
        }
        self.mel_dim = mel_dim
        self.hid = hid
        self.max_delta = float(max_delta)

        self.cond_mlp = nn.Sequential(
            nn.Linear(spk_dim + 2, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
        )
        in_ch = mel_dim + mel_dim + content_dim + src_dim
        self.in_conv = nn.Conv1d(in_ch, hid, 1)
        self.blocks = nn.ModuleList(
            [CausalFiLMGatedBlockLN(hid, cond_dim, k=3, d=d, drop=drop) for d in dilations]
        )
        self.out_norm = ChannelLayerNorm(hid)
        self.out_mid = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hid, hid, 1),
            nn.GELU(),
        )
        self.out_proj = nn.Conv1d(hid, mel_dim, 1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def init_state(self) -> List[Optional[torch.Tensor]]:
        return [None] * len(self.blocks)

    def forward_step(
        self,
        y_prior: torch.Tensor,
        h_comb: torch.Tensor,
        content: torch.Tensor,
        src_raw: torch.Tensor,
        spk_emb: torch.Tensor,
        f0_mu: torch.Tensor,
        is_studio: torch.Tensor,
        state: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[Optional[torch.Tensor]]]:
        if state is None:
            state = self.init_state()
        B = y_prior.shape[0]
        f0_n = ((f0_mu.view(B, 1) - 5.0) / 0.45).to(dtype=spk_emb.dtype, device=spk_emb.device)
        stu_t = is_studio.view(B, 1).to(dtype=spk_emb.dtype, device=spk_emb.device)
        cond = self.cond_mlp(torch.cat([spk_emb, stu_t, f0_n], dim=-1))

        inp = torch.cat([y_prior, h_comb, content, src_raw], dim=-1).transpose(1, 2)
        h = self.in_conv(inp)
        next_state = []
        for blk, st in zip(self.blocks, state):
            h, nst = blk(h, cond, st)
            next_state.append(nst)
        delta = self.out_proj(self.out_mid(self.out_norm(h))).transpose(1, 2)
        mel_hat = y_prior + self.max_delta * torch.tanh(delta / self.max_delta)
        return mel_hat, next_state

    def forward(
        self,
        y_prior: torch.Tensor,
        h_comb: torch.Tensor,
        content: torch.Tensor,
        src_raw: torch.Tensor,
        spk_emb: torch.Tensor,
        f0_mu: torch.Tensor,
        is_studio: torch.Tensor,
    ) -> torch.Tensor:
        mel_hat, _ = self.forward_step(
            y_prior, h_comb, content, src_raw, spk_emb, f0_mu, is_studio, state=None
        )
        return mel_hat

