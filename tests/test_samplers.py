"""
Sampler correctness, independent of any training (GPU_PLAN A3).

For data x1 ~ N(μ, c²I) the exact CFM velocity and exact diffusion v-prediction are known in
closed form. Plugging them in as the "network", each sampler must reproduce N(μ, c²).
v1's DDPM sampler (wrong schedule at evaluation) would fail this immediately.
"""
import math
import types

import pytest
import torch

from spl.gen.families import CFM, Diffusion, ot_pair, _ab

MU, C = 1.5, 0.4
SHAPE = (1, 128, 235)


class ExactCFM(torch.nn.Module):
    null_class = 459

    def forward(self, x, t, y):
        t = t.view(-1, 1, 1, 1).float()
        var = (1 - t) ** 2 + (t * C) ** 2
        r = x - t * MU
        e_x1 = MU + t * C ** 2 / var * r
        e_x0 = (1 - t) / var * r
        return e_x1 - e_x0


class ExactV(torch.nn.Module):
    null_class = 459

    def forward(self, x, t, y):
        a, s = (z.view(-1, 1, 1, 1) for z in _ab(t.float()))
        var = (a * C) ** 2 + s ** 2
        x0 = MU + a * C ** 2 / var * (x - a * MU)
        eps = (x - a * x0) / s.clamp_min(1e-6)
        return a * eps - s * x0


def _wrap(family_cls, net, **kw):
    f = family_cls.__new__(family_cls)
    f.ema = types.SimpleNamespace(model=net)
    f.amp, f.cfg_p = False, 0.0
    for k, v in kw.items():
        setattr(f, k, v)
    return f


@pytest.mark.parametrize("method,steps", [("euler", 200), ("heun", 50)])
def test_cfm_sampler_recovers_gaussian(method, steps):
    f = _wrap(CFM, ExactCFM(), ot=False, sigma_min=0.0)
    y = torch.zeros(16, dtype=torch.long)
    x = f.sample(y, cfg_w=1.0, steps=steps, method=method, gen=torch.Generator().manual_seed(0))
    assert abs(x.mean().item() - MU) < 0.02
    assert abs(x.std().item() - C) < 0.02


def test_ddim_sampler_recovers_gaussian():
    f = _wrap(Diffusion, ExactV())
    y = torch.zeros(16, dtype=torch.long)
    x = f.sample(y, cfg_w=1.0, steps=100, gen=torch.Generator().manual_seed(0))
    assert abs(x.mean().item() - MU) < 0.02
    assert abs(x.std().item() - C) < 0.03


def test_partial_round_trip_identity_at_t1():
    """CFM: noising to t0=1 is the data itself, and integrating from t0=1 is a no-op."""
    x1 = torch.randn(4, *SHAPE)
    xt = CFM.noise_to(x1, 1.0)
    assert torch.allclose(xt, x1)
    f = _wrap(CFM, ExactCFM(), ot=False, sigma_min=0.0)
    out = f.sample(torch.zeros(4, dtype=torch.long), cfg_w=1.0, steps=10, x0=xt, t0=1.0)
    assert torch.allclose(out, x1)


def test_ot_pairing_is_a_cost_reducing_permutation():
    g = torch.Generator().manual_seed(0)
    x0, x1 = torch.randn(64, 1, 8, 8, generator=g), torch.randn(64, 1, 8, 8, generator=g) + 3
    p = ot_pair(x0, x1)
    assert sorted(p.flatten(1).sum(1).tolist()) == pytest.approx(sorted(x0.flatten(1).sum(1).tolist()))
    before = (x0 - x1).pow(2).sum()
    after = (p - x1).pow(2).sum()
    assert after < before


def test_schedule_mismatch_is_detected():
    """Negative control: a network that sees the wrong timestep (v1's DDPM bug) must fail."""
    class Mismatched(ExactV):
        def forward(self, x, t, y):
            return super().forward(x, t * 0.05, y)
    f = _wrap(Diffusion, Mismatched())
    x = f.sample(torch.zeros(16, dtype=torch.long), cfg_w=1.0, steps=100, gen=torch.Generator().manual_seed(0))
    assert abs(x.mean().item() - MU) > 0.1 or abs(x.std().item() - C) > 0.1
