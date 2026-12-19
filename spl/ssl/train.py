"""
Judge J3 / fidelity embedding: a label-free encoder trained with BYOL (Grill et al. 2020) on
train spectrograms, using BYOL-A-style audio augmentations (Niizumi et al. 2021). It never
sees species labels, so the kNN judge built on it and the fidelity metrics computed in its
space are independent of every classifier in the study.

  python -m spl.ssl.train --norm global --seed 0 --epochs 30 --out checkpoints/v2/judges/ssl_byol_s0.pt
"""
import argparse
import copy
import math
import os

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from spl.common import Run, device, git_sha, set_seed
from spl.data.dataset import Normaliser, Split


class Encoder(nn.Module):
    def __init__(self, arch: str = "resnet18", pretrained: bool = True):
        super().__init__()
        self.arch = arch
        self.net = timm.create_model(arch, pretrained=pretrained, in_chans=1, num_classes=0)
        self.dim = self.net.num_features

    def forward(self, x):
        return self.net(x)


def mlp(i, h=2048, o=256):
    return nn.Sequential(nn.Linear(i, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Linear(h, o))


def augment(x: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    """Mix with a random other chunk (λ ≤ 0.4, log-domain-ish linear in normalised space),
    random-resize-crop in time and frequency, small gain change and noise."""
    B, _, Fq, T = x.shape
    lam = torch.rand(B, 1, 1, 1, device=x.device) * 0.4
    x = (1 - lam) * x + lam * pool[torch.randint(0, len(pool), (B,), device=x.device)]
    out = torch.empty_like(x)
    for i in range(B):
        fh = int(Fq * np.random.uniform(0.6, 1.0)); tw = int(T * np.random.uniform(0.6, 1.0))
        f0 = np.random.randint(0, Fq - fh + 1); t0 = np.random.randint(0, T - tw + 1)
        out[i] = F.interpolate(x[i:i + 1, :, f0:f0 + fh, t0:t0 + tw], size=(Fq, T), mode="bilinear",
                               align_corners=False)[0]
    out = out + 0.3 * torch.randn(B, 1, 1, 1, device=x.device)
    return out + 0.05 * torch.randn_like(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--norm", choices=["chunk", "global"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--chunks-per-rec", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--debug-rows", type=int, default=0)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()
    set_seed(args.seed)
    dev = device()
    norm = Normaliser(args.norm)
    tr = Split("train", np.sort(np.random.default_rng(0).choice(174_000, args.debug_rows, replace=False))
               if args.debug_rows else None)
    bank = tr.bank()
    rec = tr.index["recording_idx"].to_numpy()

    online = Encoder(args.arch).to(dev)
    proj, pred = mlp(online.dim).to(dev), mlp(256, 1024, 256).to(dev)
    t_enc, t_proj = copy.deepcopy(online).requires_grad_(False), copy.deepcopy(proj).requires_grad_(False)
    params = list(online.parameters()) + list(proj.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    run = Run("ssl", vars(args), run_id=args.run_name)

    def rows():
        r = rng.permutation(len(rec))
        rank = pd.Series(r).groupby(rec[r]).cumcount().to_numpy()
        return np.sort(r[rank < args.chunks_per_rec])

    steps_total = args.epochs * (len(rows()) // args.batch)
    step = 0
    for ep in range(args.epochs):
        tot, nb = 0.0, 0
        for x, _, _ in bank.batches(args.batch, rng, dev, norm, rows=rows()):
            pool = x.detach()
            v1, v2 = augment(x, pool), augment(x, pool)
            lr = args.lr * 0.5 * (1 + math.cos(math.pi * step / steps_total))
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p1, p2 = pred(proj(online(v1))), pred(proj(online(v2)))
                with torch.no_grad():
                    z1, z2 = t_proj(t_enc(v1)), t_proj(t_enc(v2))
            loss = (2 - 2 * F.cosine_similarity(p1.float(), z2.float()).mean()) + \
                   (2 - 2 * F.cosine_similarity(p2.float(), z1.float()).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tau = 1 - (1 - 0.99) * (math.cos(math.pi * step / steps_total) + 1) / 2
            with torch.no_grad():
                for a, b in zip(list(t_enc.parameters()) + list(t_proj.parameters()),
                                list(online.parameters()) + list(proj.parameters())):
                    a.lerp_(b, 1 - tau)
            step += 1; tot += loss.item(); nb += 1
        run.epoch(epoch=ep + 1, loss=tot / max(nb, 1))
        print(f"[ssl] ep {ep+1} loss {tot/max(nb,1):.4f}", flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save({"kind": "ssl", "arch": args.arch, "norm_mode": args.norm, "run_id": run.id,
                    "git_sha": git_sha(), "state_dict": online.state_dict(), "dim": online.dim}, args.out)
    run.finish("completed", checkpoint=args.out)


if __name__ == "__main__":
    main()
