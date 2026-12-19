"""
Aggregate classifier runs and compare conditions (WS5/WS6/WS10, and CAS in F1).

Run naming convention (the queue's job files follow it):
    <stage>__<condition>__c<cache>__s<seed>        e.g.  G2__gen_classadaptive_d1__c1__s3
    non-generative conditions use c0:              G2__specaug__c0__s3

  python -m spl.eval.downstream --stage G2 --metric rec_tier_f1.T4 \
      --reference specaug --also-reference raw --margin 0.01 --name G2_T4

Score of a run = the metric at its best epoch (max Validation recording macro-F1, the
selection rule used by the trainer). Comparisons are paired by seed and use the hierarchical
bootstrap over caches and seeds (spl.eval.stats). Holm across all conditions vs each reference.
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

from spl.eval.stats import compare, holm
from spl.common import RESULTS

RUNS = f"{RESULTS}/runs"
PAT = re.compile(r"^(?P<stage>[^_]+(?:_[^_]+)*)__(?P<cond>.+)__c(?P<cache>\d+)__s(?P<seed>\d+)$")


def get(d: dict, dotted: str):
    for k in dotted.split("."):
        d = d[k]
    return d


def load_runs(stage: str, metric: str, split: str = "validation") -> pd.DataFrame:
    rows = []
    for f in glob.glob(f"{RUNS}/{stage}__*.json"):
        r = json.load(open(f))
        m = PAT.match(r["run_id"])
        if not m or r.get("status") != "completed":
            continue
        if split == "test":
            tf = f"{RESULTS}/test/{r['run_id']}.json"
            if not os.path.exists(tf):
                continue
            score = get(json.load(open(tf)), metric)
        else:
            hist = r["history"]
            if any(e.get("head_only") for e in hist):              # cRT: selection restarts in phase 2
                hist = [e for e in hist if e.get("head_only")]
            best = max(hist, key=lambda e: e["rec_macro_f1"])      # = the saved checkpoint
            score = get(best, metric)
        rows.append({**m.groupdict(), "score": float(score), "run_id": r["run_id"]})
    df = pd.DataFrame(rows)
    if len(df):
        df["cache"] = df.cache.astype(int); df["seed"] = df.seed.astype(int)
    return df


def nest(df: pd.DataFrame) -> dict:
    return {int(c): dict(zip(g.seed, g.score)) for c, g in df.groupby("cache")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--metric", default="rec_tier_f1.T4")
    ap.add_argument("--reference", default="specaug")
    ap.add_argument("--also-reference", nargs="*", default=["raw"])
    ap.add_argument("--margin", type=float, default=None)
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--base-stage", default=None,
                    help="also load this stage; conditions of --stage get the prefix 'X:' (X = --stage) and are "
                         "compared with the same condition of the base stage (paired by cache and seed)")
    args = ap.parse_args()
    df = load_runs(args.stage, args.metric, args.split)
    if args.base_stage:
        df["cond"] = args.stage + ":" + df.cond
        df = pd.concat([df, load_runs(args.base_stage, args.metric, args.split)], ignore_index=True)
    assert len(df), f"no completed runs for stage {args.stage}"
    summ = df.groupby("cond").score.agg(["mean", "std", "count"]).sort_values("mean", ascending=False)
    print(summ.round(4).to_string())
    out = {"stage": args.stage, "metric": args.metric, "split": args.split, "summary": summ.reset_index().to_dict("records"),
           "comparisons": {}}
    for ref in [args.reference] + args.also_reference:
        if ref not in set(df.cond):
            continue
        b = nest(df[df.cond == ref])
        comps = {c: compare(nest(df[df.cond == c]), b, args.margin) for c in sorted(set(df.cond) - {ref})}
        adj = holm({c: v["p"] for c, v in comps.items()})
        for c in comps:
            comps[c]["p_holm"] = adj[c]
        out["comparisons"][ref] = comps
        print(f"\nvs {ref}:")
        for c, v in sorted(comps.items(), key=lambda kv: -kv[1]["mean_diff"]):
            print(f"  {c:40s} Δ={v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] "
                  f"p_holm={v['p_holm']:.3g}" + (f" equiv={v['tost']['equivalent']}" if "tost" in v else ""))
    if args.base_stage:
        pre = args.stage + ":"
        comps = {c: compare(nest(df[df.cond == c]), nest(df[df.cond == c[len(pre):]]), args.margin)
                 for c in sorted(set(df.cond)) if c.startswith(pre) and c[len(pre):] in set(df.cond)}
        adj = holm({c: v["p"] for c, v in comps.items()})
        for c in comps:
            comps[c]["p_holm"] = adj[c]
        out["comparisons"]["base_stage"] = comps
        print(f"\n{args.stage} vs {args.base_stage} (same condition):")
        for c, v in comps.items():
            print(f"  {c:40s} Δ={v['mean_diff']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] p_holm={v['p_holm']:.3g}")
    os.makedirs(f"{RESULTS}/analysis", exist_ok=True)
    json.dump(out, open(f"{RESULTS}/analysis/downstream_{args.name}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
