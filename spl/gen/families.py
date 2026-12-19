"""
The four generative families, each trained on the SAME U-Net backbone (spl.models.unet).

Every family implements:
    train_step(x, y, step)  -> dict of scalar losses   (owns its optimisers)
    sample(y, cfg_w, steps, gen) -> (B,1,128,235) in model (normalised) space
    modules()               -> dict of nn.Modules to checkpoint
    ema                     -> EMA copy of the generator network used for sampling

Conventions
  CFM:        t=0 noise, t=1 data; x_t = (1-t)·x0 + t·x1; target u = x1 − x0.
              ot=True pairs noise to data by exact minibatch optimal transport (Hungarian on
              squared Euclidean cost), i.e. OT-CFM of Tong et al. 2024; ot=False is I-CFM.
  Diffusion:  continuous cosine schedule α=cos(πt/2), σ=sin(πt/2), v-prediction
              (Salimans & Ho 2022); deterministic DDIM sampler on the SAME schedule.
  GAN:        U-Net generator fed a Gaussian noise image; hinge loss; spectral-norm projection
              discriminator; lazy R1 penalty on real data.
  CVAE:       conv encoder → latent map (8×16×30) → nearest-upsampled → U-Net decoder; β-ELBO
              with linear KL warm-up.
CFG (label dropout + guidance) applies to CFM and diffusion only; GAN/CVAE use the same class
embedding without guidance, which is inherent to those families.
"""
import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from spl.models.aux import CVAEEncoder, ProjectionDiscriminator
from spl.models.unet import UNet


class EMA:
    """EMA with the usual warm-up: effective decay min(decay, (1+n)/(10+n)), so early
    checkpoints and probes reflect training instead of the initial (zero-output) weights."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.n = 0
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        self.n += 1
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.lerp_(p.detach(), 1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)


def _opt(params, lr, betas=(0.9, 0.999), wd=0.0):
    return torch.optim.AdamW(params, lr=lr, betas=betas, weight_decay=wd)


class _Base:
    uses_cfg = False

    def __init__(self, net: UNet, lr: float, ema_decay: float, cfg_p: float, amp: bool):
        self.net = net
        self.ema = EMA(net, ema_decay)
        self.cfg_p = cfg_p
        self.amp = amp
        self.lr = lr

    def _drop(self, y):
        if not self.uses_cfg or self.cfg_p <= 0:
            return y
        m = torch.rand(len(y), device=y.device) < self.cfg_p
        return torch.where(m, torch.full_like(y, self.net.null_class), y)

    def _step(self, opt, loss, params, clip=1.0):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()

    def _guided(self, net, x, t, y, w):
        if w == 1.0 or not self.uses_cfg:
            return net(x, t, y)
        both = net(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, net.null_class)]))
        c, u = both.chunk(2)
        return u + w * (c - u)

    def modules(self):
        return {"net": self.net, "ema": self.ema.model}

    def schedulers(self):
        return []


# ── flow matching ────────────────────────────────────────────────────────────────────────
def ot_pair(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Permutation of x0 minimising Σ‖x0_π(i) − x1_i‖² (exact, Hungarian). Returns x0 reordered."""
    cost = torch.cdist(x1.flatten(1).float(), x0.flatten(1).float()).pow(2).cpu().numpy()
    _, col = linear_sum_assignment(cost)
    return x0[torch.as_tensor(col, device=x0.device)]


class CFM(_Base):
    uses_cfg = True

    def __init__(self, net, lr, ema_decay=0.9999, cfg_p=0.1, amp=True, ot=True, sigma_min=1e-4):
        super().__init__(net, lr, ema_decay, cfg_p, amp)
        self.ot, self.sigma_min = ot, sigma_min
        self.opt = _opt(net.parameters(), lr)

    def loss(self, net, x1, y):
        x0 = torch.randn_like(x1)
        if self.ot:
            x0 = ot_pair(x0, x1)
        t = torch.rand(len(x1), device=x1.device)
        tt = t.view(-1, 1, 1, 1)
        xt = (1 - (1 - self.sigma_min) * tt) * x0 + tt * x1
        u = x1 - (1 - self.sigma_min) * x0
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            v = net(xt, t, self._drop(y))
        return F.mse_loss(v.float(), u)

    def train_step(self, x, y, step):
        loss = self.loss(self.net, x, y)
        self._step(self.opt, loss, self.net.parameters())
        self.ema.update(self.net)
        return {"loss": loss.item()}

    @torch.no_grad()
    def sample(self, y, cfg_w=2.0, steps=50, gen=None, x0=None, t0=0.0, method="heun"):
        """Integrate t: t0 → 1. With x0=None start from noise at t0=0 (pure generation);
        with x0 given (already at time t0) this is the partial round trip used in WS2c."""
        net = self.ema.model
        x = torch.randn((len(y), 1, 128, 235), device=y.device, generator=gen) if x0 is None else x0
        ts = torch.linspace(t0, 1.0, steps + 1, device=y.device)
        for a, b in zip(ts[:-1], ts[1:]):
            ta = a.expand(len(y))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                va = self._guided(net, x, ta, y, cfg_w).float()
            if method == "heun" and b < 1.0:
                xe = x + (b - a) * va
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                    vb = self._guided(net, xe, b.expand(len(y)), y, cfg_w).float()
                x = x + (b - a) * 0.5 * (va + vb)
            else:
                x = x + (b - a) * va
        return x

    @staticmethod
    def noise_to(x1, t0, gen=None):
        """Real sample x1 → point on its path at time t0 (t0=1: x1 itself, t0=0: pure noise)."""
        x0 = torch.randn(x1.shape, device=x1.device, generator=gen)
        return (1 - t0) * x0 + t0 * x1


# ── diffusion (v-prediction, cosine) ─────────────────────────────────────────────────────
def _ab(t):
    return torch.cos(0.5 * math.pi * t), torch.sin(0.5 * math.pi * t)


class Diffusion(_Base):
    uses_cfg = True

    def __init__(self, net, lr, ema_decay=0.9999, cfg_p=0.1, amp=True):
        super().__init__(net, lr, ema_decay, cfg_p, amp)
        self.opt = _opt(net.parameters(), lr)

    def loss(self, net, x, y):
        t = torch.rand(len(x), device=x.device).clamp(1e-4, 1 - 1e-4)
        a, s = (z.view(-1, 1, 1, 1) for z in _ab(t))
        eps = torch.randn_like(x)
        xt = a * x + s * eps
        v_target = a * eps - s * x
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            v = net(xt, t, self._drop(y))
        return F.mse_loss(v.float(), v_target)

    def train_step(self, x, y, step):
        loss = self.loss(self.net, x, y)
        self._step(self.opt, loss, self.net.parameters())
        self.ema.update(self.net)
        return {"loss": loss.item()}

    @torch.no_grad()
    def sample(self, y, cfg_w=2.0, steps=50, gen=None, x0=None, t0=1.0):
        """DDIM (η=0) from t0 down to 0. x0=None: start from pure noise at t0=1."""
        net = self.ema.model
        x = torch.randn((len(y), 1, 128, 235), device=y.device, generator=gen) if x0 is None else x0
        ts = torch.linspace(t0, 0.0, steps + 1, device=y.device)
        for a_t, b_t in zip(ts[:-1], ts[1:]):
            tt = a_t.expand(len(y))
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                v = self._guided(net, x, tt, y, cfg_w).float()
            al, si = _ab(a_t)
            x0_hat = al * x - si * v
            eps_hat = si * x + al * v
            al2, si2 = _ab(b_t)
            x = al2 * x0_hat + si2 * eps_hat
        return x

    @staticmethod
    def noise_to(x, t0, gen=None):
        a, s = _ab(torch.as_tensor(t0))
        return a * x + s * torch.randn(x.shape, device=x.device, generator=gen)


# ── GAN ──────────────────────────────────────────────────────────────────────────────────
class GAN(_Base):
    def __init__(self, net, lr, ema_decay=0.999, amp=True, d_width=64, r1_gamma=1.0, r1_every=4,
                 lr_d=None):
        super().__init__(net, lr, ema_decay, 0.0, amp)
        self.D = ProjectionDiscriminator(net.num_classes, d_width).to(next(net.parameters()).device)
        self.opt_g = _opt(net.parameters(), lr, betas=(0.0, 0.99))
        self.opt_d = _opt(self.D.parameters(), lr_d or lr, betas=(0.0, 0.99))
        self.r1_gamma, self.r1_every = r1_gamma, r1_every

    def _g(self, net, y, gen=None):
        z = torch.randn((len(y), 1, 128, 235), device=y.device, generator=gen)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            return net(z, torch.zeros(len(y), device=y.device), y).float()

    def train_step(self, x, y, step):
        # discriminator
        with torch.no_grad():                       # D step needs no generator graph
            fake = self._g(self.net, y)
        x_r = x.detach().requires_grad_(step % self.r1_every == 0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            d_real = self.D(x_r, y).float()
            d_fake = self.D(fake, y).float()
        d_loss = F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
        r1 = torch.zeros((), device=x.device)
        if x_r.requires_grad:
            g, = torch.autograd.grad(d_real.sum(), x_r, create_graph=True)
            r1 = g.pow(2).flatten(1).sum(1).mean()
            d_loss = d_loss + 0.5 * self.r1_gamma * self.r1_every * r1
        self._step(self.opt_d, d_loss, self.D.parameters(), clip=10.0)
        # generator
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            g_loss = -self.D(self._g(self.net, y), y).float().mean()
        self._step(self.opt_g, g_loss, self.net.parameters(), clip=10.0)
        self.ema.update(self.net)
        return {"d_loss": d_loss.item(), "g_loss": g_loss.item(), "r1": r1.item(),
                "d_real": d_real.mean().item(), "d_fake": d_fake.mean().item()}

    @torch.no_grad()
    def sample(self, y, cfg_w=1.0, steps=1, gen=None):
        return self._g(self.ema.model, y, gen)

    def modules(self):
        return {"net": self.net, "ema": self.ema.model, "D": self.D}


# ── CVAE ─────────────────────────────────────────────────────────────────────────────────
class CVAE(_Base):
    LATENT_CH, LH, LW = 8, 16, 30

    def __init__(self, net, lr, ema_decay=0.999, amp=True, beta=1.0, warmup_steps=20_000):
        super().__init__(net, lr, ema_decay, 0.0, amp)
        assert net.inp.in_channels == self.LATENT_CH * net.patch ** 2, "CVAE decoder U-Net needs in_ch=8"
        self.E = CVAEEncoder(net.num_classes, 64, self.LATENT_CH).to(next(net.parameters()).device)
        self.opt = _opt(list(net.parameters()) + list(self.E.parameters()), lr)
        self.beta, self.warmup = beta, warmup_steps

    def _decode(self, net, z, y):
        zu = F.interpolate(z, size=(128, 240), mode="nearest")[..., :235]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            return net(zu, torch.zeros(len(y), device=y.device), y).float()

    def train_step(self, x, y, step):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
            mu, logvar = self.E(x, y)
        mu, logvar = mu.float(), logvar.float()
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        rec = self._decode(self.net, z, y)
        rec_loss = F.mse_loss(rec, x)
        kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean()
        beta = self.beta * min(1.0, step / max(1, self.warmup))
        loss = rec_loss + beta * kl * (self.LATENT_CH * self.LH * self.LW) / (128 * 235)
        self._step(self.opt, loss, list(self.net.parameters()) + list(self.E.parameters()))
        self.ema.update(self.net)
        return {"loss": loss.item(), "rec": rec_loss.item(), "kl": kl.item(), "beta": beta}

    @torch.no_grad()
    def sample(self, y, cfg_w=1.0, steps=1, gen=None):
        z = torch.randn((len(y), self.LATENT_CH, self.LH, self.LW), device=y.device, generator=gen)
        return self._decode(self.ema.model, z, y)

    def modules(self):
        return {"net": self.net, "ema": self.ema.model, "E": self.E}


FAMILIES = {"otcfm": lambda net, lr, **k: CFM(net, lr, ot=True, **k),
            "icfm": lambda net, lr, **k: CFM(net, lr, ot=False, **k),
            "diffusion": Diffusion, "gan": GAN, "cvae": CVAE}


def build(family: str, width: int, lr: float, device, num_genera: int = 0, **kw):
    in_ch = CVAE.LATENT_CH if family == "cvae" else 1
    from spl.data.dataset import n_classes
    net = UNet(num_classes=n_classes(), width=width, in_ch=in_ch, num_genera=num_genera).to(device)
    if num_genera:
        from spl.data.dataset import species
        net.set_genera(torch.as_tensor(species().sort_index()["genus_id"].to_numpy()))
    return FAMILIES[family](net, lr, **kw)
