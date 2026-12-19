"""
Partial-noise round trip analysis (WS2c): texture penalty vs identity loss.

  python -m spl.eval.roundtrip --src syn_otcfm_s0_rt_true --judges effv2s_s0 knn_ssl_s0 --name otcfm_s0

For each kept-real fraction t0 and tier: agreement of the judge with the TRUE class of the
real chunk the sample was made from. At t0 → 1 the identity is real and only texture is the
generator's, so the drop from real accuracy there is the texture penalty; the further drop as
t0 → 0 is identity the generator fails to supply. For the shuffled-label variant, agreement
with the CONDITIONING label shows whether the generator follows its conditioning.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from spl.data.dataset import species
from spl.common import RESULTS

PS = f"{RESULTS}/per_sample"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--judges", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tier", default="tier_v1")
    args = ap.parse_args()
    tier_of = species()[args.tier]
    meta = pd.read_csv(f"{PS}/{args.src}.meta.csv")
    real_meta = pd.read_csv(f"{PS}/real_validation.meta.csv")
    res = {"src": args.src, "judges": {}}
    for j in args.judges:
        lg = np.load(f"{PS}/{args.src}__{j}.logits.npy")
        pred = lg.argmax(1)
        real_pred = np.load(f"{PS}/real_validation__{j}.logits.npy").argmax(1)
        assert (real_meta.set_index("row").class_id.loc[meta.val_row].to_numpy() == meta.true_class.to_numpy()).all(), \
            "val_row does not point at the source chunk"
        real_ok = pd.Series(real_pred == real_meta.class_id.to_numpy(), index=real_meta.row)
        d = meta.assign(tier=meta.true_class.map(tier_of),
                        ok_true=pred == meta.true_class.to_numpy(),
                        ok_cond=pred == meta.class_id.to_numpy(),
                        real_ok=real_ok.loc[meta.val_row].to_numpy())
        tab = d.groupby(["t0", "tier"])[["ok_true", "ok_cond", "real_ok"]].mean().reset_index()
        res["judges"][j] = tab.to_dict("records")
        print(f"\n== {args.src} | {j}  (agreement with true class; real = same chunks unmodified)")
        print(tab.pivot(index="t0", columns="tier", values="ok_true").round(3).to_string())
        print("real:", d.groupby("tier").real_ok.mean().round(3).to_dict())
    os.makedirs(f"{RESULTS}/analysis", exist_ok=True)
    json.dump(res, open(f"{RESULTS}/analysis/roundtrip_{args.name}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
