"""
Run judges over sources → per-sample logits (and optionally penultimate embeddings).

Sources:  real:validation | real:train | syn:<path.npz> | ctrl:<path.npz>
  (real:test is refused until results/v2/FREEZE exists)

  python -m spl.eval.judge --judges checkpoints/v2/judges/*.pt \
      --sources real:validation syn:data/v2/syn/otcfm_s0_k0.npz [--embed]

Writes results/v2/per_sample/<source_tag>__<judge_tag>.logits.npy (float16, N×459)
       results/v2/per_sample/<source_tag>__<judge_tag>.emb.npy     (float16, N×D, --embed)
       results/v2/per_sample/<source_tag>.meta.csv
Real sources are normalised with the judge's own normalisation mode; synthetic sources are
already in model space and are only accepted by judges with the matching mode.
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch

from spl.common import RESULTS, device
from spl.data.dataset import Normaliser, Split, synthetic_bank
from spl.models.classifier import load_classifier

OUT = f"{RESULTS}/per_sample"


def tag(path_or_name: str) -> str:
    return os.path.splitext(os.path.basename(path_or_name))[0]


def load_source(src: str):
    kind, ref = src.split(":", 1)
    if kind == "real":
        s = Split(ref)
        return f"real_{ref}", s.bank(), s.index
    b = synthetic_bank(ref)
    return f"{kind}_{tag(ref)}", b, b.meta


@torch.no_grad()
def run(model, bank, dev, norm, embed: bool, bs: int = 512):
    logits, embs = [], []
    for x, _, _ in bank.batches(bs, None, dev, norm, drop_last=False):
        x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model.features(x)
            logits.append(model.head()(f).float().cpu())
            if embed:
                embs.append(f.float().cpu())
    return torch.cat(logits).numpy(), (torch.cat(embs).numpy() if embed else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", required=True)
    ap.add_argument("--sources", nargs="+", required=True)
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = device()
    judges = [(tag(j), *load_classifier(j, dev)) for j in args.judges]
    for src in args.sources:
        stag, bank, meta = load_source(src)
        meta.to_csv(os.path.join(OUT, f"{stag}.meta.csv"), index=False)
        for jtag, model, jm in judges:
            if bank.normalised and src.split(":")[0] != "real":
                syn_norm = meta["norm_mode"].iloc[0] if "norm_mode" in meta else jm["norm_mode"]
                if syn_norm != jm["norm_mode"]:
                    raise ValueError(f"{stag} is in '{syn_norm}' space but judge {jtag} expects '{jm['norm_mode']}'")
            dst = os.path.join(OUT, f"{stag}__{jtag}.logits.npy")
            if os.path.exists(dst) and not args.overwrite:
                print(f"[judge] skip {dst}")
                continue
            lg, em = run(model, bank, dev, Normaliser(jm["norm_mode"]), args.embed)
            np.save(dst, lg.astype(np.float16))
            if em is not None:
                np.save(dst.replace(".logits.", ".emb."), em.astype(np.float16))
            y = meta["class_id"].to_numpy()
            print(f"[judge] {stag} × {jtag}: n={len(y)} top-1={(lg.argmax(1) == y).mean():.4f}")


if __name__ == "__main__":
    main()
