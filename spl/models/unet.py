"""
Shared generator backbone: one U-Net for all four generative families (WS4).

    UNet(in_ch, width, cond)  maps  (x, t, y[, g]) -> (B, 1, 128, 235)

- CFM / diffusion: x = noisy spectrogram, t ∈ [0, 1] → velocity / v-prediction
- GAN generator:   x = Gaussian noise image, t = 0      → sample (one step)
- CVAE decoder:    x = upsampled latent map (in_ch = latent channels), t = 0 → reconstruction

Patch-size-2 U-Net: the (128×240) input is pixel-unshuffled into 4 channels at 64×120 and
pixel-shuffled back at the output, so the output keeps full resolution. 4 resolution levels
(64×120 → 32×60 → 16×30 → 8×15), 2 residual blocks per level on the way down and 3 on the way
up, self-attention at 8×15 (level 3) and in the bottleneck. Measured on the A40 at batch 64
(width 64, 26.5M params): 294 ms/step, 11.6 GB; the unpatched version needed 1.43 s/step and
25 GB even with activation checkpointing (2026-11-12).
Conditioning = class embedding (+ optional genus embedding) + time embedding, applied as
adaptive GroupNorm scale/shift in every residual block. Index `num_classes` is the null class
for classifier-free guidance. The last conv is zero-initialised.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

H, W, W_PAD = 128, 235, 240


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    a = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int, dropout: float = 0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(32, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(32, cout)
        self.film = nn.Linear(emb, 2 * cout)
        self.drop = nn.Dropout(dropout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        nn.init.zeros_(self.c2.weight); nn.init.zeros_(self.c2.bias)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.film(F.silu(e))[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + s) + b
        h = self.c2(self.drop(F.silu(h)))
        return self.skip(x) + h


class Attention(nn.Module):
    def __init__(self, c: int, heads: int = 8):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(32, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.out = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        B, C, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, self.heads, C // self.heads, h * w).unbind(1)
        o = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.out(o.transpose(-1, -2).reshape(B, C, h, w))


class UNet(nn.Module):
    def __init__(self, num_classes: int = 459, in_ch: int = 1, width: int = 64,
                 mults: tuple = (1, 2, 4, 4), attn_levels: tuple = (3,), num_genera: int = 0,
                 dropout: float = 0.0, checkpoint_levels: tuple = (), patch: int = 2):
        super().__init__()
        # patch=2: pixel-unshuffle the (128×240) input into 4 channels at 64×120 and shuffle back
        # at the output (patch-size-2 U-Net). Keeps full output resolution at ~¼ the top-level cost.
        self.patch = patch
        # Activation checkpointing on the two full/half-resolution levels: their activations
        # dominate memory (batch 64 × 64 ch × 128 × 240 per tensor) while their compute is cheap
        # to redo. Pure memory/compute trade-off — outputs and gradients are identical.
        self.checkpoint_levels = set(checkpoint_levels)
        self.num_classes = num_classes
        self.null_class = num_classes
        self.num_genera = num_genera
        emb = 4 * width
        self.time = nn.Sequential(nn.Linear(width, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.cls = nn.Embedding(num_classes + 1, emb)
        self.genus = nn.Embedding(num_genera + 1, emb) if num_genera else None
        self.width = width

        chs = [width * m for m in mults]
        self.inp = nn.Conv2d(in_ch * patch * patch, chs[0], 3, padding=1)
        self.down, self.downsample = nn.ModuleList(), nn.ModuleList()
        skips, c = [chs[0]], chs[0]
        for lvl, co in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(2):
                blocks.append(ResBlock(c, co, emb, dropout)); c = co
                blocks.append(Attention(c) if lvl in attn_levels else nn.Identity())
                skips.append(c)
            self.down.append(blocks)
            self.downsample.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if lvl < len(chs) - 1 else nn.Identity())
            if lvl < len(chs) - 1:
                skips.append(c)
        self.mid1, self.mid_attn, self.mid2 = ResBlock(c, c, emb, dropout), Attention(c), ResBlock(c, c, emb, dropout)
        self.up, self.upsample = nn.ModuleList(), nn.ModuleList()
        for lvl, co in reversed(list(enumerate(chs))):
            blocks = nn.ModuleList()
            for _ in range(3):
                blocks.append(ResBlock(c + skips.pop(), co, emb, dropout)); c = co
                blocks.append(Attention(c) if lvl in attn_levels else nn.Identity())
            self.up.append(blocks)
            self.upsample.append(nn.Conv2d(c, c, 3, padding=1) if lvl > 0 else nn.Identity())
        self.out_norm = nn.GroupNorm(32, c)
        self.out = nn.Conv2d(c, patch * patch, 3, padding=1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def set_genera(self, class_to_genus: torch.Tensor) -> None:
        """Enable genus conditioning: genus is looked up from the class id (null class → null genus)."""
        lut = torch.full((self.num_classes + 1,), self.num_genera, dtype=torch.long)
        lut[: len(class_to_genus)] = class_to_genus.long()
        self.register_buffer("class_to_genus", lut.to(self.cls.weight.device))

    def embed(self, t, y, g=None):
        e = self.time(timestep_embedding(t, self.width)) + self.cls(y)
        if self.genus is not None:
            e = e + self.genus(g if g is not None else self.class_to_genus[y])
        return e

    def _run(self, block, attn, h, e, lvl):
        if self.training and lvl in self.checkpoint_levels and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            return attn(checkpoint(block, h, e, use_reentrant=False))
        return attn(block(h, e))

    def forward(self, x, t, y, g=None):
        e = self.embed(t, y, g)
        x = F.pad(x, (0, W_PAD - x.shape[-1], 0, 0), mode="replicate")
        if self.patch > 1:
            x = F.pixel_unshuffle(x, self.patch)
        h = self.inp(x)
        hs = [h]
        for lvl, blocks in enumerate(self.down):
            for i in range(0, len(blocks), 2):
                h = self._run(blocks[i], blocks[i + 1], h, e, lvl); hs.append(h)
            if lvl < len(self.down) - 1:
                h = self.downsample[lvl](h); hs.append(h)
        h = self.mid2(self.mid_attn(self.mid1(h, e)), e)
        n_lvl = len(self.up)
        for k, blocks in enumerate(self.up):
            lvl = n_lvl - 1 - k
            for i in range(0, len(blocks), 2):
                h = self._run(blocks[i], blocks[i + 1], torch.cat([h, hs.pop()], 1), e, lvl)
            if k < len(self.up) - 1:
                h = self.upsample[k](F.interpolate(h, scale_factor=2, mode="nearest"))
        out = self.out(F.silu(self.out_norm(h)))
        if self.patch > 1:
            out = F.pixel_shuffle(out, self.patch)
        return out[..., :W]


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
