"""
Non-shared parts of the generative families: GAN discriminator and CVAE encoder.
Their parameter counts are reported separately from the shared U-Net.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

from spl.models.unet import W_PAD


class _Down(nn.Module):
    def __init__(self, cin, cout, sn: bool):
        super().__init__()
        f = spectral_norm if sn else (lambda m: m)
        self.c1 = f(nn.Conv2d(cin, cout, 3, padding=1))
        self.c2 = f(nn.Conv2d(cout, cout, 4, stride=2, padding=1))
        self.skip = f(nn.Conv2d(cin, cout, 1))

    def forward(self, x):
        h = self.c2(F.leaky_relu(self.c1(F.leaky_relu(x, 0.2)), 0.2))
        return h + F.avg_pool2d(self.skip(x), 2)


class ProjectionDiscriminator(nn.Module):
    """Spectral-norm residual discriminator with class projection (Miyato & Koyama 2018)."""

    def __init__(self, num_classes: int = 459, width: int = 64, mults=(1, 2, 4, 8, 8)):
        super().__init__()
        chs = [width * m for m in mults]
        self.inp = spectral_norm(nn.Conv2d(1, chs[0], 3, padding=1))
        pairs = list(zip(chs[:-1], chs[1:])) + [(chs[-1], chs[-1])]
        self.blocks = nn.ModuleList(_Down(a, b, True) for a, b in pairs)
        self.lin = spectral_norm(nn.Linear(chs[-1], 1))
        self.emb = spectral_norm(nn.Embedding(num_classes, chs[-1]))

    def forward(self, x, y):
        x = F.pad(x, (0, W_PAD - x.shape[-1], 0, 0), mode="replicate")
        h = self.inp(x)
        for b in self.blocks:
            h = b(h)
        h = F.leaky_relu(h, 0.2).sum(dim=(2, 3))
        return self.lin(h).squeeze(1) + (self.emb(y) * h).sum(1)


class CVAEEncoder(nn.Module):
    """q(z | x, y): conv encoder to a latent map (latent_ch, 16, 30)."""

    def __init__(self, num_classes: int = 459, width: int = 64, latent_ch: int = 8):
        super().__init__()
        self.cls = nn.Embedding(num_classes, 16)
        chs = [width, 2 * width, 4 * width]
        self.inp = nn.Conv2d(1 + 16, chs[0], 3, padding=1)
        self.blocks = nn.ModuleList([_Down(chs[0], chs[0], False), _Down(chs[0], chs[1], False),
                                     _Down(chs[1], chs[2], False)])
        self.head = nn.Conv2d(chs[2], 2 * latent_ch, 1)

    def forward(self, x, y):
        x = F.pad(x, (0, W_PAD - x.shape[-1], 0, 0), mode="replicate")
        c = self.cls(y)[:, :, None, None].expand(-1, -1, x.shape[2], x.shape[3])
        h = self.inp(torch.cat([x, c], 1))
        for b in self.blocks:
            h = b(h)
        mu, logvar = self.head(F.silu(h)).chunk(2, 1)
        return mu, logvar.clamp(-10, 10)
