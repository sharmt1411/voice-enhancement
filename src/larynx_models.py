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
