"""
WS8 instrument controls: inputs where the correct answer is known.

  python -m spl.eval.controls --norm global --seed 0

Writes data/v2/ctrl/<name>.npz (+ .meta.csv), all in model (normalised) space, built from a
half of the REAL Validation recordings (split within species); the other half is the
fidelity reference (spl.eval.fidelity drops the source recordings automatically). Then run
  spl.eval.judge --sources ctrl:data/v2/ctrl/<name>.npz ...   and   spl.eval.identity / fidelity.

| control            | expected identity (rSIPR)     | shows                                   |
|--------------------|-------------------------------|-----------------------------------------|
| real               | ≈ 1                           | metric doesn't penalise real data        |
| swap_p{10..50}     | ≈ 1 − p (dose–response)       | resolution of the identity metric        |
| shuffled           | ≈ chance                      | detects identity loss                    |
| noise_gauss        | ≈ chance                      | not fooled by energy                     |
| noise_spectral     | ≈ chance                      | not fooled by matched long-term spectrum |
| blur / quant8 / maskrows / timeshuffle | measured drop | calibrates texture penalties       |
Fidelity metrics on the same table: pooled MMD²/FD are invariant to swap_p and shuffled by
construction (the label-permutation proposition), which is the empirical "fidelity lies".
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from spl.common import DATA
from spl.data.dataset import Normaliser, Split, species

OUT = f"{DATA}/ctrl"


def swap_labels(y, tiers, p, rng):
    """Reassign a fraction p of labels to a random OTHER species of the same tier."""
    y2 = y.copy()
    by_tier = {t: np.array(tiers.index[tiers == t]) for t in tiers.unique()}
    for i in np.nonzero(rng.random(len(y)) < p)[0]:
        pool = by_tier[tiers[y[i]]]
        y2[i] = rng.choice(pool[pool != y[i]])
    return y2


def blur(x, sigma=1.5):
    k = int(2 * round(3 * sigma) + 1)
    g = torch.exp(-((torch.arange(k) - k // 2) ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="replicate"), g.view(1, 1, 1, k))
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="replicate"), g.view(1, 1, k, 1))


def quantise(x, levels=8):
    lo, hi = x.amin(dim=(1, 2, 3), keepdim=True), x.amax(dim=(1, 2, 3), keepdim=True)
    q = torch.round((x - lo) / (hi - lo + 1e-6) * (levels - 1)) / (levels - 1)
    return q * (hi - lo) + lo


def mask_rows(x, frac, rng):
    """Zero a random 3–20-bin frequency band in a fraction of samples, matching the v1
    generator's artifact rate (2.44% of rows) when frac is chosen accordingly."""
    x = x.clone()
    for i in np.nonzero(rng.random(len(x)) < frac)[0]:
        w = rng.integers(3, 21); s = rng.integers(0, 128 - w)
        x[i, :, s:s + w, :] = 0
    return x


def time_shuffle(x, rng):
    return x[..., torch.as_tensor(rng.permutation(x.shape[-1]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--norm", choices=["chunk", "global"], required=True)
    ap.add_argument("--n", type=int, default=0, help="0 = all chunks of half A")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    sp = species()
    tiers = sp["tier_v1"]
    # Controls come from half A of the Validation RECORDINGS (split within each species; every
    # species has ≥ 2), so half B stays an untouched reference with the same species mix: the
    # "real" control is then a genuine real-vs-real comparison for fidelity metrics.
    vidx = pd.read_csv(f"{DATA}/validation_index.csv")
    if "recording_id" not in vidx:                            # InsectSet459: one species per recording
        recs = vidx.drop_duplicates("recording_idx")
        half_a = set()
        for _, g in recs.groupby("class_id"):
            r = rng.permutation(g.recording_idx.to_numpy())
            half_a.update(r[: len(r) // 2].tolist())
        rows = vidx.loc[vidx.recording_idx.isin(half_a), "row"].to_numpy()
    else:                                                     # multi-taxon field recordings: split PHYSICAL
        side = {}                                             # recordings, balanced per species, greedily
        for _, g in vidx.drop_duplicates(["recording_id", "class_id"]).groupby("class_id"):
            r = rng.permutation(g.recording_id.to_numpy())
            na = sum(side.get(x) == "A" for x in r); nb = sum(side.get(x) == "B" for x in r)
            for x in r:
                if x not in side:
                    side[x] = "A" if na < nb else "B"        # ties → B (a 1-recording species stays in B)
                    na, nb = na + (side[x] == "A"), nb + (side[x] == "B")
        rows = vidx.loc[vidx.recording_id.map(side).eq("A"), "row"].to_numpy()
    if args.n and args.n < len(rows):                         # uniform subsample keeps the mix
        rows = np.sort(rng.choice(rows, args.n, replace=False))
    s = Split("validation", rows)
    norm = Normaliser(args.norm)
    x = norm(s.x.float())                                     # (n,1,128,235) model space
    y = s.index["class_id"].to_numpy()
    os.makedirs(OUT, exist_ok=True)
    stats = (x.mean(dim=(0, 3), keepdim=True), x.std(dim=(0, 3), keepdim=True))

    def save(name, xc, yc):
        np.savez(os.path.join(OUT, f"{name}.npz"), x=xc.half().numpy(), y=yc.astype(np.int64))
        pd.DataFrame({"class_id": yc, "true_class": y, "val_row": s.index["row"].to_numpy(),
                      "recording_idx": s.index["recording_idx"].to_numpy(), "control": name,
                      "norm_mode": args.norm}).to_csv(os.path.join(OUT, f"{name}.meta.csv"), index=False)
        print(f"[controls] {name}: {len(yc)}")

    save("real", x, y)
    for p in (0.1, 0.2, 0.3, 0.4, 0.5):
        save(f"swap_p{int(p*100)}", x, swap_labels(y, tiers, p, rng))
    yt = y.copy()
    for t in tiers.unique():                                   # within-tier shuffle
        m = tiers[y].to_numpy() == t
        yt[m] = rng.permutation(y[m])
    save("shuffled", x, yt)
    g = torch.Generator().manual_seed(args.seed)
    save("noise_gauss", torch.randn(x.shape, generator=g), y)
    save("noise_spectral", stats[0] + stats[1] * torch.randn(x.shape, generator=g), y)
    save("blur", blur(x), y)
    save("quant8", quantise(x), y)
    save("maskrows", mask_rows(x, 0.33, rng), y)              # ≈ v1 artifact rate of zeroed rows
    save("timeshuffle", time_shuffle(x, rng), y)


if __name__ == "__main__":
    main()
