"""
Decision rules between stages. Each rule is written here BEFORE its inputs exist, so every
choice is mechanical and auditable. Decisions accumulate in configs/decisions.json, each with
the evidence that produced it.

  python -m spl.select a      # from results/v2/bench.json: generator width, classifier epoch definition
  python -m spl.select b1     # normalisation mode from the two B1 runs
  python -m spl.select d1     # best LR per generator family from the D1 screen
  python -m spl.select e      # controlled-scarcity species and levels (writes configs/scarcity/*.json)
  python -m spl.select show

Rules
  a   width  = largest of {128, 96, 64} whose OT-CFM step time gives ≥ 50,000 steps within the
               5 GPU-hour D2 budget (≤ 0.36 s/step) and whose peak VRAM ≤ 20 GB (so 2 generators fit
               beside a classifier). [Revised 2026-11-12, before any generator was trained: the
               original "≤ 5 min per epoch" bar is unreachable for pixel-space generation.]
      cls_chunks_per_rec = 0 (all chunks) if a full EfficientNetV2-S epoch ≤ 6 min, else 8.
  b1  norm   = mode with the higher Validation recording macro-F1; if |Δ| < 0.005, "global"
               (default: keeps absolute level information and doesn't inflate silent windows).
  d1  per family, LR with the highest final probe_sipr_all; ties (< 0.01) → lower val_loss
      (CFM/diffusion) or lower LR (GAN/CVAE). A family whose best run has probe_sipr_T1 below
      half the judge's real-data T1 accuracy is flagged "failed competence gate".
  e   species = up to 60 Tier-1 species with ≥ 100 train recordings (seeded choice); levels
      n ∈ {100, 30, 10}; "full" = the D2 models. If < 30 species qualify, levels {50, 20, 10}
      over species with ≥ 50 recordings.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from spl.common import DATA, RESULTS

PATH = "configs/decisions.json"


def load() -> dict:
    return json.load(open(PATH)) if os.path.exists(PATH) else {}


def save(d: dict) -> None:
    os.makedirs("configs", exist_ok=True)
    json.dump(d, open(PATH, "w"), indent=1)


def runs(prefix: str) -> list[dict]:
    return [json.load(open(f)) for f in sorted(glob.glob(f"{RESULTS}/runs/{prefix}*.json"))]


def rule_a(d):
    b = json.load(open(f"{RESULTS}/bench.json"))
    ok = [g for g in b["gen"] if g["family"] == "otcfm" and not g.get("oom")
          and g["s_per_step"] <= 5 * 3600 / 50_000 and g["peak_vram_gb"] <= 20]
    width = max([g["width"] for g in ok], default=64)
    eff = next(c for c in b["cls"] if c["arch"] == "effv2s")
    cpr = 0 if eff["epoch_min_full"] <= 6 else 8
    d["a"] = {"gen_width": width, "cls_chunks_per_rec": cpr, "evidence": {"gen": b["gen"], "cls": b["cls"]}}


def rule_b1(d):
    best = {}
    for r in runs("B1__"):
        if r["status"] == "completed":
            best[r["config"]["norm"]] = r["final"]["best_val_rec_macro_f1"]
    assert set(best) == {"chunk", "global"}, f"B1 incomplete: {best}"
    norm = "global" if abs(best["global"] - best["chunk"]) < 0.005 else max(best, key=best.get)
    d["b1"] = {"norm": norm, "evidence": best}


def competence_threshold() -> dict:
    """Competence gate threshold = ½ the probe judge's real T1 accuracy. Primary definition (fixed
    2026-11-13, see prereg/DEVIATIONS.md): accuracy on the SAME T1 probe species, species-weighted
    (equal samples per species), i.e. the rSIPR convention. Secondary: chunk accuracy over all T1."""
    from spl.gen.train import probe_species
    from spl.common import RESULTS
    sp = pd.read_csv(f"{DATA}/species.csv").set_index("class_id")
    m = pd.read_csv(f"{RESULTS}/per_sample/real_validation.meta.csv")
    ok = np.load(f"{RESULTS}/per_sample/real_validation__effv2s_s2.logits.npy").argmax(1) == m.class_id.to_numpy()
    tier = m.class_id.map(sp.tier_v1).to_numpy()
    ps = probe_species()
    t1 = ps[sp.tier_v1.reindex(ps).to_numpy() == "T1"]
    per = pd.Series(ok).groupby(m.class_id.to_numpy()).mean()
    return {"probe_species": 0.5 * float(per.reindex(t1).mean()), "all_T1_chunks": 0.5 * float(ok[tier == "T1"].mean())}


def rule_d1(d):
    out = {}
    for fam in ("otcfm", "diffusion", "gan", "cvae"):
        rs = [r for r in runs(f"D1__{fam}__") if r["status"] == "completed"]
        if not rs:
            continue
        final = [(r["config"]["lr"], r["history"][-1]) for r in rs]
        top = max(f[1].get("probe_sipr_all", -1) for f in final)
        tied = [f for f in final if f[1].get("probe_sipr_all", -1) >= top - 0.01]
        if fam in ("otcfm", "diffusion"):
            lr, h = min(tied, key=lambda f: f[1].get("val_loss", np.inf))
        else:
            lr, h = min(tied, key=lambda f: f[0])
        out[fam] = {"lr": lr, "probe_sipr_all": h.get("probe_sipr_all"), "probe_sipr_T1": h.get("probe_sipr_T1"),
                    "screen": {str(f[0]): {k: f[1].get(k) for k in ("probe_sipr_all", "probe_sipr_T1", "val_loss",
                                                                     "syn_zero_row_frac")} for f in final}}
    gate = competence_threshold()
    for fam, v in out.items():
        t1 = v["probe_sipr_T1"]
        v["competence"] = {k: {"threshold": th, "passed": bool(t1 is not None and t1 >= th)} for k, th in gate.items()}
        v["competence_passed"] = v["competence"]["probe_species"]["passed"]       # primary definition
    # best family (carries WS3 scarcity, WS2c round trip, WS5 banks): highest probe_sipr_all,
    # OT-CFM on ties (< 0.01) because it is the paper's primary model.
    top = max(v["probe_sipr_all"] or -1 for v in out.values())
    best = "otcfm" if (out.get("otcfm", {}).get("probe_sipr_all") or -1) >= top - 0.01 else \
        max(out, key=lambda f: out[f]["probe_sipr_all"] or -1)
    d["d1"] = {"families": out, "best_family": best}


def rule_g1(d):
    """G2 configs: every non-generative condition, plus for generative augmentation
    (a) the (strategy, dose) with the highest mean G1 T4 recording F1,
    (b) `random` at that dose (unfiltered control), (c) `hard_top1` at that dose (v1's filter)."""
    from spl.eval.downstream import load_runs
    df = load_runs("G1", "rec_tier_f1.T4")
    m = df.groupby("cond").score.mean()
    gen = m[m.index.str.startswith("gen_")]
    best = gen.idxmax()
    dose = best.rsplit("_d", 1)[1]
    configs = sorted({best, f"gen_random_d{dose}", f"gen_hard_top1_d{dose}"})
    d["g1"] = {"generative_configs": configs, "best": best, "evidence": m.round(4).to_dict()}


def rule_e(d):
    sp = pd.read_csv(f"{DATA}/species.csv").set_index("class_id")
    rng = np.random.default_rng(0)
    t1 = sp[sp.tier_v1 == "T1"]
    elig = t1[t1.n_train_rec >= 100]
    levels = [100, 30, 10]
    if len(elig) < 30:
        elig, levels = t1[t1.n_train_rec >= 50], [50, 20, 10]
    chosen = sorted(rng.choice(elig.index.to_numpy(), min(60, len(elig)), replace=False).tolist())
    os.makedirs("configs/scarcity", exist_ok=True)
    json.dump(chosen, open("configs/scarcity/species.json", "w"))
    for n in levels:
        json.dump({str(c): n for c in chosen}, open(f"configs/scarcity/max_rec_{n}.json", "w"))
    d["e"] = {"species": chosen, "levels": levels, "n_eligible": int(len(elig)),
              "min_train_rec": int(sp.loc[chosen, "n_train_rec"].min())}


def main():
    cmd = sys.argv[1]
    d = load()
    if cmd == "show":
        print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "evidence"} for k, v in d.items()}, indent=1))
        return
    {"a": rule_a, "b1": rule_b1, "d1": rule_d1, "e": rule_e, "g1": rule_g1}[cmd](d)
    save(d)
    print(json.dumps({k: v for k, v in d[cmd].items() if k not in ("evidence", "species")}, indent=1, default=str))


if __name__ == "__main__":
    main()
