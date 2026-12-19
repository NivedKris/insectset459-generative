"""
Open the test split exactly once (GPU_PLAN G3).

  # 1) freeze: records the git SHA and the frozen configuration; after this, no new runs count
  python -m spl.eval.test_once freeze --note "all G2 configs final; prereg <OSF link>"
  # 2) evaluate every frozen checkpoint on test
  python -m spl.eval.test_once run --ckpts checkpoints/v2/downstream/G2__*.pt checkpoints/v2/judges/*.pt

`freeze` refuses to run with uncommitted changes in spl/. `run` refuses without FREEZE, and
refuses checkpoints created after the freeze time (so nothing can be tuned on test).
Outputs results/v2/test/<run_id>.json (summary) and results/v2/per_sample/real_test__<tag>.logits.npy.
"""
import argparse
import datetime as dt
import glob
import json
import os
import subprocess

import numpy as np
import torch

from spl.common import RESULTS, FREEZE_FILE, assert_test_allowed, device, git_sha
from spl.data.dataset import Normaliser, Split, species
from spl.eval.cls_metrics import summary
from spl.eval.judge import run as run_judge, tag
from spl.models.classifier import load_classifier


def freeze(args):
    if subprocess.call(["git", "diff", "--quiet", "--", "spl"]) != 0:
        raise SystemExit("commit spl/ before freezing")
    if os.path.exists(FREEZE_FILE):
        raise SystemExit(f"already frozen: {open(FREEZE_FILE).read()}")
    os.makedirs(os.path.dirname(FREEZE_FILE), exist_ok=True)
    rec = {"utc": dt.datetime.utcnow().isoformat(), "git_sha": git_sha(), "note": args.note}
    json.dump(rec, open(FREEZE_FILE, "w"), indent=1)
    os.chmod(FREEZE_FILE, 0o444)
    print("[test_once] frozen:", rec)


def run(args):
    assert_test_allowed()
    frozen_at = os.path.getmtime(FREEZE_FILE)
    dev = device()
    test = Split("test")
    bank = test.index
    tb = test.bank()
    tiers = species()["tier_v1"]
    os.makedirs(f"{RESULTS}/test", exist_ok=True)
    paths = sorted({p for pat in args.ckpts for p in glob.glob(pat)})
    for p in paths:
        if os.path.getmtime(p) > frozen_at:
            raise SystemExit(f"{p} was modified after the freeze; refusing")
    for p in paths:
        model, meta = load_classifier(p, dev)
        lg, _ = run_judge(model, tb, dev, Normaliser(meta["norm_mode"]), embed=False)
        np.save(f"{RESULTS}/per_sample/real_test__{tag(p)}.logits.npy", lg.astype(np.float16))
        s = summary(lg, bank.class_id.to_numpy(), bank.recording_idx.to_numpy(), tiers)
        s["recordist_disjoint"] = summary(lg[~bank.recordist_in_train.to_numpy()],
                                          bank.class_id.to_numpy()[~bank.recordist_in_train.to_numpy()],
                                          bank.recording_idx.to_numpy()[~bank.recordist_in_train.to_numpy()], tiers)
        json.dump({"checkpoint": p, "run_id": meta["run_id"], **s}, open(f"{RESULTS}/test/{meta['run_id']}.json", "w"),
                  indent=1, default=float)
        print(f"[test_once] {meta['run_id']}: rec macro-F1 {s['rec_macro_f1']:.4f}, rec acc {s['rec_acc']:.4f}")
    test.index.to_csv(f"{RESULTS}/per_sample/real_test.meta.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.add_argument("--note", required=True)
    r = sub.add_parser("run"); r.add_argument("--ckpts", nargs="+", required=True)
    a = ap.parse_args()
    {"freeze": freeze, "run": run}[a.cmd](a)


if __name__ == "__main__":
    main()
