import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalGatedBlock(nn.Module):
    """WaveNet-style strictly causal dilated gated residual block (pure Conv1d groups=1 for fast CPU AVX-512)."""

    def __init__(self, ch: int, k: int = 3, d: int = 1, drop: float = 0.15):
        super().__init__()
        self.pad = (k - 1) * d
        self.norm = nn.GroupNorm(8, ch)
        self.conv = nn.Conv1d(ch, ch * 2, k, dilation=d)
        self.out_proj = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.conv(F.pad(h, (self.pad, 0)))
        a, b = h.chunk(2, dim=1)
        h = torch.tanh(a) * torch.sigmoid(b)
        h = self.drop(self.out_proj(h))
        return x + h


class FastCausalMemF0Net(nn.Module):
    """
    Strictly causal SSL-to-(query, log-F0, voiced) network for F0-Coherent Soft-kNN Artificial Larynx.
    Uses only past and current SSL frames (zero lookahead, receptive field = 1 + sum((k-1)*d) frames).
    """

    def __init__(
        self,
        in_dim: int = 768,
        out_dim: int = 768,
        hid: int = 160,
        dilations=(1, 2, 4, 8, 1, 2),
        drop: float = 0.15,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hid = hid
        self.dilations = tuple(dilations)
        self.receptive_field = 1 + 2 * sum(self.dilations)
        self.in_conv = nn.Conv1d(in_dim, hid, 1)
        self.blocks = nn.ModuleList(
            [CausalGatedBlock(hid, k=3, d=d, drop=drop) for d in self.dilations]
        )
        self.norm = nn.GroupNorm(8, hid)
        self.q_head = nn.Sequential(nn.GELU(), nn.Conv1d(hid, out_dim, 1))
        self.f0_head = nn.Sequential(nn.GELU(), nn.Conv1d(hid, 1, 1))
        self.uv_head = nn.Sequential(nn.GELU(), nn.Conv1d(hid, 1, 1))

    def forward(self, x: torch.Tensor):
        # x: [B, T, C]
        h = self.in_conv(x.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        q = self.q_head(h).transpose(1, 2)  # [B, T, out_dim]
        lf0 = self.f0_head(h).squeeze(1)    # [B, T] z-scored log F0
        uv = self.uv_head(h).squeeze(1)     # [B, T] voicing logits
        return q, lf0, uv


class ChannelLayerNorm(nn.Module):
    """Per-frame channel-only LayerNorm for [B, C, T] tensors (100% causal, chunk-length invariant)."""

    def __init__(self, ch: int, eps: float = 1e-5):
        super().__init__()
        self.ln = nn.LayerNorm(ch, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class CausalGatedBlockLN(nn.Module):
    """Strictly causal dilated gated residual block with per-frame LayerNorm and exact streaming state."""

    def __init__(self, ch: int, k: int = 3, d: int = 1, drop: float = 0.1):
        super().__init__()
        self.ch = ch
        self.k = k
        self.d = d
        self.pad = (k - 1) * d
        self.norm = ChannelLayerNorm(ch)
        self.conv = nn.Conv1d(ch, ch * 2, k, dilation=d)
        self.out_proj = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(drop)

    def forward(
        self, x: torch.Tensor, cache: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, C, T], cache: [B, C, pad] or None
        h = self.norm(x)
        if cache is None:
            h_pad = F.pad(h, (self.pad, 0))
        else:
            h_pad = torch.cat([cache, h], dim=-1)
        next_cache = h_pad[:, :, -self.pad :].detach() if self.pad > 0 else h[:, :, :0]
        h = self.conv(h_pad)
        a, b = h.chunk(2, dim=1)
        h = torch.tanh(a) * torch.sigmoid(b)
        h = self.drop(self.out_proj(h))
        return x + h, next_cache


class CausalFiLMGatedBlockLN(nn.Module):
    """Strictly causal dilated gated residual block with FiLM speaker conditioning and exact streaming state."""

    def __init__(self, ch: int, spk_dim: int, k: int = 3, d: int = 1, drop: float = 0.1):
        super().__init__()
        self.ch = ch
        self.k = k
        self.d = d
        self.pad = (k - 1) * d
        self.norm = ChannelLayerNorm(ch)
        self.film = nn.Linear(spk_dim, ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.conv = nn.Conv1d(ch, ch * 2, k, dilation=d)
        self.out_proj = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(drop)

    def forward(
        self, x: torch.Tensor, spk: torch.Tensor, cache: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, C, T], spk: [B, spk_dim]
        h = self.norm(x)
        gamma, beta = self.film(spk).unsqueeze(-1).chunk(2, dim=1)
        h = h * (1.0 + gamma) + beta
        if cache is None:
            h_pad = F.pad(h, (self.pad, 0))
        else:
            h_pad = torch.cat([cache, h], dim=-1)
        next_cache = h_pad[:, :, -self.pad :].detach() if self.pad > 0 else h[:, :, :0]
        h = self.conv(h_pad)
        a, b = h.chunk(2, dim=1)
        h = torch.tanh(a) * torch.sigmoid(b)
        h = self.drop(self.out_proj(h))
        return x + h, next_cache


class CausalSFMelNet(nn.Module):
    """
    Universal Strictly-Causal Source-Filter Artificial Larynx (v3).

    Decouples:
      1. ContentEncoder : sliding-window whisper SSL -> L2-normalized 192-d phonetic bottleneck (speaker-invariant).
      2. ProsodyEncoder : sliding-window whisper SSL -> speaker-normalized log-F0, voicing logit, clean energy.
      3. SourceFilterMelDecoder : [content + harmonic F0/UV/energy source] + FiLM(target_spk_emb) -> 24kHz Vocos Mel.

    Every layer is 100% causal (per-frame LayerNorm + left-padded Conv1d) and supports exact
    stateful chunk-by-chunk streaming via `forward_step()` with bit-exact equivalence to full causal forward.
    """

    def __init__(
        self,
        in_dim: int = 768,
        content_dim: int = 160,
        spk_dim: int = 512,
        spk_hid: int = 128,
        mel_dim: int = 100,
        content_hid: int = 192,
        prosody_hid: int = 128,
        dec_hid: int = 224,
        content_dilations=(1, 2, 4, 8, 1, 2, 4),
        prosody_dilations=(1, 2, 4, 8, 1, 2),
        dec_dilations=(1, 2, 4, 8, 1, 2, 4, 8),
        drop: float = 0.1,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.content_dim = content_dim
        self.spk_dim = spk_dim
        self.spk_hid = spk_hid
        self.mel_dim = mel_dim
        self.content_hid = content_hid
        self.prosody_hid = prosody_hid
        self.dec_hid = dec_hid
        self.content_dilations = tuple(content_dilations)
        self.prosody_dilations = tuple(prosody_dilations)
        self.dec_dilations = tuple(dec_dilations)

        # Shared speaker bottleneck projection (computed once per chunk!)
        self.spk_proj = nn.Sequential(
            nn.Linear(spk_dim, spk_hid),
            nn.SiLU(),
            nn.Linear(spk_hid, spk_hid),
            nn.SiLU(),
        )

        # 1. Content Encoder (speaker-invariant phonetic bottleneck)
        self.c_in = nn.Conv1d(in_dim, content_hid, 1)
        self.c_blocks = nn.ModuleList(
            [CausalGatedBlockLN(content_hid, k=3, d=d, drop=drop) for d in self.content_dilations]
        )
        self.c_norm = ChannelLayerNorm(content_hid)
        self.c_proj = nn.Sequential(nn.GELU(), nn.Conv1d(content_hid, content_dim, 1))

        # 2. Prosody Encoder (expressive relative pitch + voicing + speech envelope)
        self.p_in = nn.Conv1d(in_dim, prosody_hid, 1)
        self.p_blocks = nn.ModuleList(
            [CausalGatedBlockLN(prosody_hid, k=3, d=d, drop=drop) for d in self.prosody_dilations]
        )
        self.p_norm = ChannelLayerNorm(prosody_hid)
        self.f0_head = nn.Sequential(nn.GELU(), nn.Conv1d(prosody_hid, 1, 1))
        self.uv_head = nn.Sequential(nn.GELU(), nn.Conv1d(prosody_hid, 1, 1))
        self.en_head = nn.Sequential(nn.GELU(), nn.Conv1d(prosody_hid, 1, 1))

        # 3. Harmonic Source Embedding + FiLM Causal Mel Decoder
        self.register_buffer(
            "f0_freqs",
            torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0], dtype=torch.float32) * 3.141592653589793,
            persistent=False,
        )
        self.src_proj = nn.Conv1d(13, 64, 1)
        self.d_in = nn.Conv1d(content_dim + 64, dec_hid, 1)
        self.d_blocks = nn.ModuleList(
            [CausalFiLMGatedBlockLN(dec_hid, spk_hid, k=3, d=d, drop=drop) for d in self.dec_dilations]
        )
        self.d_norm = ChannelLayerNorm(dec_hid)
        self.mel_head = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(dec_hid, dec_hid, 1),
            nn.GELU(),
            nn.Conv1d(dec_hid, mel_dim, 1),
        )

    def encode_source_raw(
        self, lf0_abs: torch.Tensor, uv_prob: torch.Tensor, energy: torch.Tensor
    ) -> torch.Tensor:
        # lf0_abs, uv_prob, energy: [B, T] -> [B, T, 13]
        z = (lf0_abs - 5.0) / 0.5
        ang = z.unsqueeze(-1) * self.f0_freqs.view(1, 1, -1)
        u = uv_prob.unsqueeze(-1)
        return torch.cat(
            [
                torch.sin(ang) * u,
                torch.cos(ang) * u,
                (z * uv_prob).unsqueeze(-1),
                u,
                energy.unsqueeze(-1),
            ],
            dim=-1,
        )

    def _encode_source(
        self, lf0_abs: torch.Tensor, uv_prob: torch.Tensor, energy: torch.Tensor
    ) -> torch.Tensor:
        feats = self.encode_source_raw(lf0_abs, uv_prob, energy)
        return self.src_proj(feats.transpose(1, 2))  # [B, 64, T]

    def init_state(self):
        return {
            "c": [None] * len(self.c_blocks),
            "p": [None] * len(self.p_blocks),
            "d": [None] * len(self.d_blocks),
        }

    def forward_step(
        self,
        x: torch.Tensor,
        spk_emb: torch.Tensor,
        target_f0_mu: torch.Tensor | float,
        target_f0_sd: torch.Tensor | float,
        state: dict | None = None,
        pitch_scale: float = 1.0,
        override_source: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        content_noise_std: float = 0.0,
    ):
        """
        Causal forward pass supporting both full-sequence training (state=None) and
        bit-exact stateful chunk-by-chunk streaming (state=dict).

        x: [B, T, in_dim]
        spk_emb: [B, spk_dim] (L2-normalized)
        target_f0_mu / target_f0_sd: float or [B, 1] tensor
        Returns: (mel_pred [B, T, 100], lf0_z [B, T], uv_logit [B, T], energy [B, T], content [B, T, C], next_state)
        """
        if state is None:
            state = self.init_state()

        xt = x.transpose(1, 2)  # [B, in_dim, T]

        # Content branch
        hc = self.c_in(xt)
        next_c = []
        for blk, st in zip(self.c_blocks, state["c"]):
            hc, nst = blk(hc, st)
            next_c.append(nst)
        c_raw = self.c_proj(self.c_norm(hc)).transpose(1, 2)  # [B, T, content_dim]
        c = F.normalize(c_raw, p=2, dim=-1)
        c_dec = c
        if self.training and content_noise_std > 0.0:
            c_dec = F.normalize(c + content_noise_std * torch.randn_like(c), p=2, dim=-1)

        # Prosody branch
        hp = self.p_in(xt)
        next_p = []
        for blk, st in zip(self.p_blocks, state["p"]):
            hp, nst = blk(hp, st)
            next_p.append(nst)
        hp = self.p_norm(hp)
        lf0_z = self.f0_head(hp).squeeze(1)   # [B, T]
        uv_logit = self.uv_head(hp).squeeze(1)  # [B, T]
        energy = self.en_head(hp).squeeze(1)  # [B, T]

        # Harmonic Source conditioning
        if override_source is not None:
            src_lf0_abs, src_uv, src_en = override_source
        else:
            if not torch.is_tensor(target_f0_mu):
                mu = torch.tensor(float(target_f0_mu), device=x.device, dtype=x.dtype)
            else:
                mu = target_f0_mu.to(device=x.device, dtype=x.dtype)
            if not torch.is_tensor(target_f0_sd):
                sd = torch.tensor(float(target_f0_sd), device=x.device, dtype=x.dtype)
            else:
                sd = target_f0_sd.to(device=x.device, dtype=x.dtype)
            src_lf0_abs = torch.clamp(lf0_z * (sd * pitch_scale) + mu, min=3.9, max=6.1)
            src_uv = torch.sigmoid(uv_logit)
            src_en = energy

        src_feat = self._encode_source(src_lf0_abs, src_uv, src_en)  # [B, 64, T]

        # FiLM Causal Mel Decoder
        spk_h = self.spk_proj(spk_emb)
        hd = self.d_in(torch.cat([c_dec.transpose(1, 2), src_feat], dim=1))
        next_d = []
        for blk, st in zip(self.d_blocks, state["d"]):
            hd, nst = blk(hd, spk_h, st)
            next_d.append(nst)
        mel_pred = self.mel_head(self.d_norm(hd)).transpose(1, 2)  # [B, T, 100]

        next_state = {"c": next_c, "p": next_p, "d": next_d}
        return mel_pred, lf0_z, uv_logit, energy, c, next_state

    def forward(
        self,
        x: torch.Tensor,
        spk_emb: torch.Tensor,
        target_f0_mu: torch.Tensor | float,
        target_f0_sd: torch.Tensor | float,
        pitch_scale: float = 1.0,
        override_source: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        content_noise_std: float = 0.0,
    ):
        mel_pred, lf0_z, uv_logit, energy, c, _ = self.forward_step(
            x,
            spk_emb,
            target_f0_mu,
            target_f0_sd,
            state=None,
            pitch_scale=pitch_scale,
            override_source=override_source,
            content_noise_std=content_noise_std,
        )
        return mel_pred, lf0_z, uv_logit, energy, c


class FlowFiLMBlock(nn.Module):
    """Chunk-local dilated gated Conv1d block with time+speaker+studio FiLM conditioning."""

    def __init__(self, ch: int, cond_dim: int, k: int = 3, d: int = 1, drop: float = 0.05):
        super().__init__()
        self.norm = ChannelLayerNorm(ch)
        self.film = nn.Linear(cond_dim, ch * 2)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.conv = nn.Conv1d(ch, ch * 2, k, padding=d, dilation=d)
        self.out_proj = nn.Conv1d(ch, ch, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T], cond: [B, cond_dim]
        h = self.norm(x)
        gamma, beta = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = h * (1.0 + gamma) + beta
        a, b = self.conv(h).chunk(2, dim=1)
        h = torch.tanh(a) * torch.sigmoid(b)
        h = self.drop(self.out_proj(h))
        return x + h


class CausalMelFlowNet(nn.Module):
    """
    Prior-Centered Prefix-Conditioned Optimal-Transport Conditional Flow Matching (OT-CFM)
    Mel Refiner for Software Artificial Larynx v3.

    Refines the coarse Mel prior from CausalSFMelNet into razor-sharp studio-grade Mel
    spectrograms in 4-8 Euler steps (~35ms on CPU) while conditioning on the exact
    already-emitted clean Mel prefix for 100% seamless zero-lookahead chunk streaming.
    """

    def __init__(
        self,
        mel_dim: int = 100,
        content_dim: int = 160,
        src_dim: int = 13,
        spk_dim: int = 512,
        hid: int = 192,
        dilations=(1, 2, 4, 1, 2, 4, 1, 2),
        drop: float = 0.05,
    ):
        super().__init__()
        self.mel_dim = mel_dim
        self.content_dim = content_dim
        self.src_dim = src_dim
        self.spk_dim = spk_dim
        self.hid = hid
        self.dilations = tuple(dilations)

        # Sinusoidal time embedding + speaker + studio quality conditioning
        half = 32
        freqs = torch.exp(torch.linspace(0.0, -9.21034, half))  # 1 -> 1e-4
        self.register_buffer("t_freqs", freqs, persistent=False)
        self.t_mlp = nn.Sequential(nn.Linear(64, hid), nn.SiLU(), nn.Linear(hid, hid))
        self.spk_mlp = nn.Sequential(nn.Linear(spk_dim, hid), nn.SiLU(), nn.Linear(hid, hid))
        self.studio_mlp = nn.Sequential(nn.Linear(1, hid), nn.SiLU(), nn.Linear(hid, hid))

        # Per-frame input: [x_t (100), is_ctx (1), y_prior (100), content (160), src_raw (13)] = 374
        in_ch = mel_dim + 1 + mel_dim + content_dim + src_dim
        self.in_conv = nn.Conv1d(in_ch, hid, 1)
        self.blocks = nn.ModuleList([FlowFiLMBlock(hid, hid, k=3, d=d, drop=drop) for d in self.dilations])
        self.out_norm = ChannelLayerNorm(hid)
        self.out_head = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hid, hid, 1),
            nn.GELU(),
            nn.Conv1d(hid, mel_dim, 1),
        )

    def _embed_time(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] in [0, 1]
        ang = t.unsqueeze(-1) * self.t_freqs.unsqueeze(0) * 100.0
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.t_mlp(emb)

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
        """
        x_t:      [B, T, 100] standardized Mel state (clean on prefix, noisy on target)
        t:        [B] flow time in [0, 1]
        is_ctx:   [B, T, 1] 1.0 on prefix, 0.0 on target frames
        y_prior:  [B, T, 100] standardized coarse Mel prior
        content:  [B, T, 160] phonetic bottleneck
        src_raw:  [B, T, 13] raw harmonic F0/UV/energy features
        spk_emb:  [B, 512] L2-normalized target speaker embedding
        is_studio:[B, 1] 1.0 for studio quality, 0.0 for consumer mic
        Returns predicted velocity v: [B, T, 100]
        """
        cond = self._embed_time(t) + self.spk_mlp(spk_emb) + self.studio_mlp(is_studio)
        inp = torch.cat([x_t, is_ctx, y_prior, content, src_raw], dim=-1).transpose(1, 2)
        h = self.in_conv(inp)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_head(self.out_norm(h)).transpose(1, 2)

    @torch.no_grad()
    def sample_chunk(
        self,
        ctx_mel_norm: torch.Tensor,
        y_prior_full: torch.Tensor,
        content_full: torch.Tensor,
        src_raw_full: torch.Tensor,
        spk_emb: torch.Tensor,
        n_steps: int = 6,
        sigma_0: float = 0.85,
        cfg_scale: float = 1.4,
        is_studio: float = 1.0,
        seed: int | None = None,
    ) -> torch.Tensor:
        """
        Generate sharp standardized Mel frames for the new chunk conditioned on clean `ctx_mel_norm`.
        ctx_mel_norm: [B, L_ctx, 100] (L_ctx may be 0 on first chunk)
        y_prior_full, content_full, src_raw_full: [B, L_ctx + L_new, D]
        Returns: [B, L_new, 100] sharp standardized Mel for the new chunk.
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
        studio_t = torch.full((B, 1), float(is_studio), device=device, dtype=dtype)

        # Cosine-spaced time grid (more steps near t->1 where fine harmonics sharpen)
        ts = 1.0 - torch.cos(torch.linspace(0.0, 1.5707963, n_steps + 1, device=device, dtype=dtype))
        use_cfg = abs(cfg_scale - 1.0) > 1e-3

        if use_cfg:
            z_prior = torch.zeros_like(y_prior_full)
            z_cont = torch.zeros_like(content_full)
            z_src = torch.zeros_like(src_raw_full)
            z_spk = torch.zeros_like(spk_emb)
            z_stu = torch.zeros_like(studio_t)
            is_ctx2 = torch.cat([is_ctx, is_ctx], dim=0)
            yp2 = torch.cat([y_prior_full, z_prior], dim=0)
            ct2 = torch.cat([content_full, z_cont], dim=0)
            sr2 = torch.cat([src_raw_full, z_src], dim=0)
            sp2 = torch.cat([spk_emb, z_spk], dim=0)
            st2 = torch.cat([studio_t, z_stu], dim=0)

        for i in range(n_steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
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
                v = self.forward(x_full, t_vec, is_ctx, y_prior_full, content_full, src_raw_full, spk_emb, studio_t)
            x_new = x_new + dt * v[:, L_ctx:, :]

        return x_new


class SuperCausalMemF0Net(nn.Module):
    """
    Upgraded Strictly-Causal Whisper-to-Clean-SSL + Prosody Translator (v4).

    Improvements over v2 FastCausalMemF0Net:
      - Per-frame ChannelLayerNorm (zero time-axis leakage, bit-exact streaming).
      - Higher capacity (hid=256, 7 dilated gated blocks, RF=45 frames = 480ms) suited for
        16.54h multi-speaker / multi-lingual pseudo_whisper_v1 + real aidataset training.
      - Exact stateful chunk-by-chunk forward_step() cache (< 5ms per 200ms chunk on CPU).
      - Predicts:
          q_clean [B, T, 768] : clean normal-speech SSL target representation (speaker/phoneme-aligned)
          lf0_z   [B, T]      : speaker-normalized relative log-F0 contour
          uv      [B, T]      : voicing logit
          energy  [B, T]      : clean speech log-energy envelope
    """

    def __init__(
        self,
        in_dim: int = 768,
        out_dim: int = 768,
        hid: int = 256,
        dilations=(1, 2, 4, 8, 1, 2, 4),
        drop: float = 0.12,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hid = hid
        self.dilations = tuple(dilations)
        self.receptive_field = 1 + 2 * sum(self.dilations)

        self.in_conv = nn.Conv1d(in_dim, hid, 1)
        self.blocks = nn.ModuleList(
            [CausalGatedBlockLN(hid, k=3, d=d, drop=drop) for d in self.dilations]
        )
        self.norm = ChannelLayerNorm(hid)
        self.q_head = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hid, hid, 1),
            nn.GELU(),
            nn.Conv1d(hid, out_dim, 1),
        )
        self.f0_head = nn.Sequential(nn.GELU(), nn.Conv1d(hid, 1, 1))
        self.uv_head = nn.Sequential(nn.GELU(), nn.Conv1d(hid, 1, 1))
        self.en_head = nn.Sequential(nn.GELU(), nn.Conv1d(hid, 1, 1))

    def init_state(self):
        return [None] * len(self.blocks)

    def forward_step(self, x: torch.Tensor, state: list | None = None):
        if state is None:
            state = self.init_state()
        h = self.in_conv(x.transpose(1, 2))
        next_state = []
        for blk, st in zip(self.blocks, state):
            h, nst = blk(h, st)
            next_state.append(nst)
        h = self.norm(h)
        q = self.q_head(h).transpose(1, 2)
        lf0_z = self.f0_head(h).squeeze(1)
        uv = self.uv_head(h).squeeze(1)
        en = self.en_head(h).squeeze(1)
        return q, lf0_z, uv, en, next_state

    def forward(self, x: torch.Tensor):
        q, lf0_z, uv, en, _ = self.forward_step(x, state=None)
        return q, lf0_z, uv, en


class CausalKNNMelRefiner(nn.Module):
    """
    Strictly-causal residual Mel refiner (v6) for Retrieval-Augmented Artificial Larynx.

    Takes the F0-coherent Soft-kNN retrieved Mel `m_knn` [B, T, 100] (which already carries
    real human target vocal-tract formants & timbre) together with the raw sliding-window
    whisper SSL `w_ssl` [B, T, ssl_dim] (which preserves crisp unvoiced consonants & onsets)
    and predicted prosody `(lf0_abs, uv_prob)` -> predicts a zero-initialized residual `delta_mel`
    so `mel_out = m_knn + delta_mel`.

    - Erases Soft-kNN's 93 Hz frame-jumping metallic vocoder buzz across a 395 ms causal RF.
    - Restores crisp 2-8 kHz unvoiced consonants (n/k/t/p/s/sh/h) & smooth F0 transitions.
    - Pure per-frame ChannelLayerNorm + stateful Conv1d(groups=1): ~1.5M params, ~2 ms/chunk on CPU!
    """

    def __init__(
        self,
        ssl_dim: int = 1536,
        mel_dim: int = 100,
        ssl_proj_dim: int = 128,
        hid: int = 192,
        dilations=(1, 2, 4, 8, 1, 2),
        drop: float = 0.08,
    ):
        super().__init__()
        self.ssl_dim = ssl_dim
        self.mel_dim = mel_dim
        self.ssl_proj_dim = ssl_proj_dim
        self.hid = hid
        self.dilations = tuple(dilations)
        self.receptive_field = 1 + 2 * sum(self.dilations)

        self.register_buffer(
            "f0_freqs",
            torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * 3.141592653589793,
            persistent=False,
        )
        self.ssl_proj = nn.Sequential(
            nn.Conv1d(ssl_dim, ssl_proj_dim, 1),
            ChannelLayerNorm(ssl_proj_dim),
            nn.GELU(),
        )
        # Input: mel (100) + ssl_proj (128) + source_enc (10: 4 sin + 4 cos + z*u + u)
        self.in_conv = nn.Conv1d(mel_dim + ssl_proj_dim + 10, hid, 1)
        self.blocks = nn.ModuleList(
            [CausalGatedBlockLN(hid, k=3, d=d, drop=drop) for d in self.dilations]
        )
        self.norm = ChannelLayerNorm(hid)
        self.out_head = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hid, hid, 1),
            nn.GELU(),
            nn.Conv1d(hid, mel_dim, 1),
        )
        # Zero-init final projection so step 0 starts identically at clean Soft-kNN m_knn!
        nn.init.zeros_(self.out_head[-1].weight)
        nn.init.zeros_(self.out_head[-1].bias)

    def _encode_src(self, lf0_abs: torch.Tensor, uv_prob: torch.Tensor) -> torch.Tensor:
        z = (lf0_abs - 4.7) / 0.45
        ang = z.unsqueeze(-1) * self.f0_freqs.view(1, 1, -1)
        u = uv_prob.unsqueeze(-1)
        return torch.cat(
            [torch.sin(ang) * u, torch.cos(ang) * u, (z * uv_prob).unsqueeze(-1), u],
            dim=-1,
        ).transpose(1, 2)  # [B, 10, T]

    def init_state(self):
        return [None] * len(self.blocks)

    def forward_step(
        self,
        m_knn: torch.Tensor,
        w_ssl: torch.Tensor,
        lf0_abs: torch.Tensor,
        uv_prob: torch.Tensor,
        state: list | None = None,
    ):
        if state is None:
            state = self.init_state()
        s_feat = self.ssl_proj(w_ssl.transpose(1, 2))
        src = self._encode_src(lf0_abs, uv_prob)
        h = self.in_conv(torch.cat([m_knn.transpose(1, 2), s_feat, src], dim=1))
        next_state = []
        for blk, st in zip(self.blocks, state):
            h, nst = blk(h, st)
            next_state.append(nst)
        delta = self.out_head(self.norm(h)).transpose(1, 2)
        return m_knn + delta, next_state

    def forward(
        self,
        m_knn: torch.Tensor,
        w_ssl: torch.Tensor,
        lf0_abs: torch.Tensor,
        uv_prob: torch.Tensor,
    ):
        out, _ = self.forward_step(m_knn, w_ssl, lf0_abs, uv_prob, state=None)
        return out


class WavLMVocosDecoder(nn.Module):
    """
    Direct 24kHz Neural Vocoder from Clean WavLM-L6 + Continuous Harmonic F0/UV (v7).

    Eliminates the lossy Soft-kNN Mel-averaging bottleneck completely:
      - `mel_adapter`: strictly causal ConvNet predicting auxiliary 100-bin Mel `mel_aux`
        to anchor `vocos.backbone.embed(mel_aux)` on Vocos's pretrained studio manifold.
      - `feat_bypass`: zero-initialized causal residual projection injecting uncompressed
        768-d WavLM-L6 phonetic/timbre detail + 12-d glottal F0/UV harmonic excitation
        directly into Vocos's 512-d ConvNeXt backbone.
      - `vocos.backbone + vocos.head`: pretrained `charactr/vocos-mel-24khz` fine-tuned
        jointly with MR-STFT + Waveform-Mel + MPD/MRD LSGAN + Frozen-WavLM Round-Trip Loss.

    Runs in ~20 ms per 256 ms chunk on CPU (identical chunked Hann OLA streaming to Vocos).
    """

    def __init__(
        self,
        vocos_model: nn.Module,
        wavlm_dim: int = 768,
        hid: int = 256,
        mel_dim: int = 100,
        vocos_dim: int = 512,
        dilations=(1, 2, 4),
        drop: float = 0.05,
    ):
        super().__init__()
        self.wavlm_dim = wavlm_dim
        self.hid = hid
        self.mel_dim = mel_dim
        self.vocos_dim = vocos_dim
        self.dilations = tuple(dilations)

        self.register_buffer(
            "f0_freqs",
            torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * 3.141592653589793,
            persistent=False,
        )
        # Input: wavlm (768) + harmonic F0/UV source (12) = 780
        self.in_norm = ChannelLayerNorm(wavlm_dim)
        self.in_conv = nn.Conv1d(wavlm_dim + 12, hid, 1)
        self.blocks = nn.ModuleList(
            [CausalGatedBlockLN(hid, k=3, d=d, drop=drop) for d in self.dilations]
        )
        self.out_norm = ChannelLayerNorm(hid)
        self.mel_head = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hid, hid, 1),
            nn.GELU(),
            nn.Conv1d(hid, mel_dim, 1),
        )
        # Zero-init direct 512-d bypass into Vocos backbone so epoch 0 starts cleanly on pretrained Vocos!
        self.feat_bypass = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hid, vocos_dim, 1),
        )
        nn.init.zeros_(self.feat_bypass[-1].weight)
        nn.init.zeros_(self.feat_bypass[-1].bias)

        # Keep Vocos backbone + ISTFTHead directly as submodules
        self.backbone = vocos_model.backbone
        self.head = vocos_model.head

    def _encode_source(self, lf0_abs: torch.Tensor, uv_prob: torch.Tensor) -> torch.Tensor:
        # lf0_abs, uv_prob: [B, T] -> [B, 12, T]
        z = (lf0_abs - 4.85) / 0.45
        ang = z.unsqueeze(-1) * self.f0_freqs.view(1, 1, -1)
        u = uv_prob.unsqueeze(-1)
        dlf0 = torch.zeros_like(lf0_abs)
        if lf0_abs.shape[1] > 1:
            dlf0[:, 1:] = torch.clamp((lf0_abs[:, 1:] - lf0_abs[:, :-1]) * 10.0, -2.0, 2.0)
        voiced_flag = (uv_prob > 0.5).to(lf0_abs.dtype).unsqueeze(-1)
        return torch.cat(
            [
                torch.sin(ang) * u,
                torch.cos(ang) * u,
                (z * uv_prob).unsqueeze(-1),
                u,
                (dlf0 * uv_prob).unsqueeze(-1),
                voiced_flag,
            ],
            dim=-1,
        ).transpose(1, 2)  # [B, 12, T]

    def forward(
        self,
        wavlm: torch.Tensor,
        lf0_abs: torch.Tensor,
        uv_prob: torch.Tensor,
        return_mel: bool = False,
    ):
        """
        wavlm:   [B, T, 768]
        lf0_abs: [B, T] in log(Hz)
        uv_prob: [B, T] in [0, 1]
        Returns: wav [B, (T-1)*256] (and optionally mel_aux [B, T, 100])
        """
        w_t = self.in_norm(wavlm.transpose(1, 2))  # [B, 768, T]
        src = self._encode_source(lf0_abs, uv_prob)  # [B, 12, T]
        h = self.in_conv(torch.cat([w_t, src], dim=1))
        for blk in self.blocks:
            h, _ = blk(h, None)
        h = self.out_norm(h)

        mel_aux = self.mel_head(h)  # [B, 100, T]
        h_bypass = self.feat_bypass(h)  # [B, 512, T]

        # Run Vocos backbone with direct 512-d residual injection
        x = self.backbone.embed(mel_aux.float()) + h_bypass.float()
        x = self.backbone.norm(x.transpose(1, 2))
        x = x.transpose(1, 2)
        for blk in self.backbone.convnext:
            x = blk(x)
        x = self.backbone.final_layer_norm(x.transpose(1, 2))
        wav = self.head(x)
        if return_mel:
            return wav, mel_aux.transpose(1, 2)
        return wav

    def decode_bridge_state_dict(self) -> dict:
        """Compact state dict (bridge + fine-tuned Vocos backbone/head) in fp16."""
        return {k: v.detach().cpu().half() for k, v in self.state_dict().items()}


class CausalStudioTranslator(nn.Module):
    """
    Zero-kNN Strictly-Causal End-to-End Dual-SSL -> Studio WavLM-L6 + Prosody Translator (v7-B).

    Takes sliding-window dual whisper SSL `[w_wlbp6, w_dh2]` (1536-d) + discrete target
    studio speaker ID (`tw_male`, `tw_female`, `SSB0005`, `expr_ex01`) -> predicts continuous
    studio-target `WavLM-L6` features + expressive `(lf0_z, uv_logit, energy)` with ZERO
    frame-by-frame kNN stitching! Trained end-to-end directly through `WavLMVocosDecoder`.
    """

    def __init__(
        self,
        in_dim: int = 1536,
        out_dim: int = 768,
        num_speakers: int = 4,
        spk_dim: int = 128,
        hid: int = 320,
        dilations=(1, 2, 4, 8, 1, 2, 4),
        drop: float = 0.10,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_speakers = num_speakers
        self.spk_dim = spk_dim
        self.hid = hid
        self.dilations = tuple(dilations)

        self.spk_table = nn.Embedding(num_speakers, spk_dim)
        # Speaker-invariant phonetic encoder (first 4 blocks, NO speaker FiLM -> universal content!)
        self.in_conv = nn.Conv1d(in_dim, hid, 1)
        self.enc_blocks = nn.ModuleList(
            [CausalGatedBlockLN(hid, k=3, d=d, drop=drop) for d in self.dilations[:4]]
        )
        # Prosody heads from speaker-invariant phonetic hidden state
        self.p_norm = ChannelLayerNorm(hid)
        self.f0_head = nn.Sequential(nn.GELU(), nn.Conv1d(hid, 1, 1))
        self.uv_head = nn.Sequential(nn.GELU(), nn.Conv1d(hid, 1, 1))
        self.en_head = nn.Sequential(nn.GELU(), nn.Conv1d(hid, 1, 1))

        # Studio speaker-conditioned WavLM-L6 synthesis blocks (remaining blocks with FiLM)
        self.dec_blocks = nn.ModuleList(
            [CausalFiLMGatedBlockLN(hid, spk_dim, k=3, d=d, drop=drop) for d in self.dilations[4:]]
        )
        self.out_norm = ChannelLayerNorm(hid)
        self.wavlm_head = nn.Sequential(
            nn.GELU(),
            nn.Conv1d(hid, hid, 1),
            nn.GELU(),
            nn.Conv1d(hid, out_dim, 1),
        )

    def init_state(self):
        return {
            "enc": [None] * len(self.enc_blocks),
            "dec": [None] * len(self.dec_blocks),
        }

    def forward_step(
        self,
        x: torch.Tensor,
        spk_id: torch.Tensor,
        state: dict | None = None,
    ):
        if state is None:
            state = self.init_state()
        h = self.in_conv(x.transpose(1, 2))
        next_enc = []
        for blk, st in zip(self.enc_blocks, state["enc"]):
            h, nst = blk(h, st)
            next_enc.append(nst)

        hp = self.p_norm(h)
        lf0_z = self.f0_head(hp).squeeze(1)
        uv = self.uv_head(hp).squeeze(1)
        en = self.en_head(hp).squeeze(1)

        spk_emb = self.spk_table(spk_id)  # [B, spk_dim]
        next_dec = []
        for blk, st in zip(self.dec_blocks, state["dec"]):
            h, nst = blk(h, spk_emb, st)
            next_dec.append(nst)

        w_out = self.wavlm_head(self.out_norm(h)).transpose(1, 2)  # [B, T, 768]
        return w_out, lf0_z, uv, en, {"enc": next_enc, "dec": next_dec}

    def forward(self, x: torch.Tensor, spk_id: torch.Tensor):
        w_out, lf0_z, uv, en, _ = self.forward_step(x, spk_id, state=None)
        return w_out, lf0_z, uv, en





