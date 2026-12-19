"""
Generate queue job files (jobs/<stage>.jsonl) for every GPU_PLAN stage.

  python -m spl.jobs make A            (no decisions needed)
  python -m spl.jobs make B            (needs decision a; B1 then, after `select b1`, B2–B6)
  python -m spl.jobs make C|D1|D2|E|F|G1|G2

Stages that depend on a decision read configs/decisions.json (spl.select) and refuse to
generate until the decision exists. Generator budgets are MATCHED GPU-HOURS: each family's
step count = hours × 3600 / its measured step time (bench), with --max-hours as a hard cap.

Judge roles (fixed, preregistered):
  effv2s_s0  SIPR judge        effv2s_s1  FILTER judge      effv2s_s2  generator probe judge
  convnext_t_s0  2nd architecture (SIPR)                    knn_ssl_s0  label-free kNN judge (SIPR)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from spl.data.dataset import species
from spl.select import load
from spl.common import CKPT, DATA, RESULTS

PY = "python -m"
J = f"{CKPT}/judges"
SYN = f"{DATA}/syn"
SIPR_JUDGES = ["effv2s_s0", "effv2s_s1", "effv2s_s2", "convnext_t_s0"]
LR_GRID = {"otcfm": [1e-4, 2e-4, 4e-4], "diffusion": [1e-4, 2e-4, 4e-4],
           "gan": [5e-5, 1e-4, 2e-4], "cvae": [1e-4, 3e-4, 1e-3]}
FAMILIES = list(LR_GRID)
HOURS = {"D1": 1.0, "D2": 5.0, "D3": 5.0, "E1": 5.0}
STRATEGIES = ["random", "hard_top1", "top5", "class_adaptive", "calibrated", "soft"]
DOSES = ["0.25", "1", "2"]
CLS_EPOCHS_JUDGE, CLS_EPOCHS_DOWN = 30, 20
G1_SEEDS, G2_SEEDS, G2_CACHES = [0, 1], [0, 1, 2, 3], [0, 1, 2]
DOWN_CPR = 8   # downstream/CAS: ≤ 8 random chunks per recording per epoch (fresh draw each epoch)


def need(d, key):
    if key not in d:
        raise SystemExit(f"decision '{key}' missing — run `python -m spl.select {key}` first")
    return d[key]


def job(id, cmd, vram=10, deps=(), est=0.5, cpu=False, shell=False):
    j = {"id": id, "cmd": cmd, "vram_gb": 0 if cpu else vram, "deps": list(deps), "est_h": round(est, 2), "cpu": cpu}
    if shell:
        j["shell"] = True
    return j


def bench():
    return json.load(open(f"{RESULTS}/bench.json"))


def cls_est(d, epochs, evals, cpr=None):
    b = next(c for c in bench()["cls"] if c["arch"] == "effv2s")
    cpr = need(d, "a")["cls_chunks_per_rec"] if cpr is None else cpr
    ep = b["epoch_min_cap8"] if cpr else b["epoch_min_full"]
    return (epochs * ep * 1.25 + evals * b["val_eval_min"]) / 60


def gen_steps(fam, width, hours):
    g = next(x for x in bench()["gen"] if x["family"] == fam and x["width"] == width and not x.get("oom"))
    return int(hours * 3600 / (g["s_per_step"] * 1.15)), g["peak_vram_gb"]


def cls_cmd(d, run, out, norm, epochs, extra="", eval_every=1, arch="effv2s", cpr=None):
    cpr = need(d, "a")["cls_chunks_per_rec"] if cpr is None else cpr
    return (f"{PY} spl.cls.train --arch {arch} --norm {norm} --seed {run.rsplit('__s', 1)[1]} --epochs {epochs} "
            f"--chunks-per-rec {cpr} --eval-every {eval_every} --run-name {run} --out {out} {extra}").strip()


def tail_classes(tiers=("T3", "T4")):
    sp = pd.read_csv(f"{DATA}/species.csv")
    cls = sp[sp.tier_v1.isin(tiers)].class_id.tolist()
    os.makedirs("configs", exist_ok=True)
    path = f"configs/classes_{''.join(tiers)}.json"
    json.dump(cls, open(path, "w"))
    return path


# ── stages ───────────────────────────────────────────────────────────────────────────────
def A(d):
    return [job("A_tests", f"{PY} pytest -q tests_v2", cpu=True, est=0.1),
            job("A_bench", f"{PY} spl.bench", vram=30, est=0.3, deps=["A_tests"])]


def B(d):
    a = need(d, "a")
    if "b1" not in d:
        return [job(f"B1__{m}", cls_cmd(d, f"B1__{m}__c0__s0", f"{J}/B1_{m}.pt", m, 12, "--specaug --weighting published", 2),
                    vram=12, est=cls_est(d, 12, 6)) for m in ("chunk", "global")]
    n = d["b1"]["norm"]
    jobs = [job(f"B2__effv2s__s{s}", cls_cmd(d, f"B2__effv2s__c0__s{s}", f"{J}/effv2s_s{s}.pt", n, CLS_EPOCHS_JUDGE,
                                            "--specaug --weighting published"), vram=12, est=cls_est(d, 30, 30))
            for s in (0, 1, 2)]
    jobs.append(job("B3__convnext_t__s0", cls_cmd(d, "B3__convnext_t__c0__s0", f"{J}/convnext_t_s0.pt", n, CLS_EPOCHS_JUDGE,
                                                 "--specaug --weighting published", arch="convnext_t"),
                    vram=14, est=1.3 * cls_est(d, 30, 30)))
    jobs.append(job("B4__ssl", f"{PY} spl.ssl.train --norm {n} --seed 0 --epochs 30 --out {J}/ssl_byol_s0.pt",
                    vram=14, est=6))
    jobs.append(job("B5__embed", f"{PY} spl.eval.knn embed --encoder {J}/ssl_byol_s0.pt --tag ssl_s0 "
                                 f"--sources real:train real:validation", vram=6, deps=["B4__ssl"], est=0.3))
    jobs.append(job("B6__judge_val", f"{PY} spl.eval.judge --judges " + " ".join(f"{J}/{j}.pt" for j in SIPR_JUDGES)
                    + " --sources real:validation", vram=8, deps=[f"B2__effv2s__s{s}" for s in (0, 1, 2)] + ["B3__convnext_t__s0"],
                    est=0.2))
    jobs.append(job("B6__knn_val", f"{PY} spl.eval.knn judge --tag ssl_s0 --sources real_validation", vram=6,
                    deps=["B5__embed"], est=0.1))
    return jobs


def C(d):
    n = need(d, "b1")["norm"]
    ctrls = ["real", "swap_p10", "swap_p20", "swap_p30", "swap_p40", "swap_p50", "shuffled", "noise_gauss",
             "noise_spectral", "blur", "quant8", "maskrows", "timeshuffle"]
    src = " ".join(f"ctrl:{DATA}/ctrl/{c}.npz" for c in ctrls)
    jobs = [job("C1__build", f"{PY} spl.eval.controls --norm {n} --seed 0", cpu=True, est=0.3),
            job("C1__judge", f"{PY} spl.eval.judge --judges " + " ".join(f"{J}/{j}.pt" for j in SIPR_JUDGES)
                + f" --sources {src}", vram=8, deps=["C1__build"], est=0.3),
            job("C1__embed", f"{PY} spl.eval.knn embed --encoder {J}/ssl_byol_s0.pt --tag ssl_s0 --sources {src}",
                vram=6, deps=["C1__build"], est=0.1),
            job("C1__knn", f"{PY} spl.eval.knn judge --tag ssl_s0 --sources " + " ".join(f"ctrl_{c}" for c in ctrls),
                vram=6, deps=["C1__embed"], est=0.1)]
    for c in ctrls:
        jobs.append(job(f"C1__identity_{c}", f"{PY} spl.eval.identity --syn ctrl_{c} --judges {' '.join(SIPR_JUDGES)} "
                        f"knn_ssl_s0 --name ctrl_{c} --no-gee", cpu=True, deps=["C1__judge", "C1__knn"], est=0.05))
        jobs.append(job(f"C1__fidelity_{c}", f"{PY} spl.eval.fidelity --embed-tag ssl_s0 --syn ctrl_{c} --name ctrl_{c}",
                        vram=4, deps=["C1__embed"], est=0.05))
    return jobs


def _gen_cmd(d, fam, lr, seed, hours, run, extra=""):
    # Matched compute = matched STEPS, with steps = budget / the family's SOLO step time (gen_steps,
    # from the bench). Jobs share the GPU, so wall-clock time depends on co-tenants; --max-hours is
    # only a hang guard (4× budget) and must never bind, or compute would depend on scheduling.
    w = need(d, "a")["gen_width"]
    n = need(d, "b1")["norm"]
    steps, vram = gen_steps(fam if fam != "icfm" else "otcfm", w, hours)
    cmd = (f"{PY} spl.gen.train --family {fam} --width {w} --lr {lr} --steps {steps} --max-hours {hours * 4:.2f} "
           f"--seed {seed} --norm {n} --eval-every {max(1000, steps // 20)} --probe-judge {J}/effv2s_s2.pt "
           f"--run-name {run} {extra}").strip()
    return cmd, vram + 2


def D1(d):
    jobs = []
    for fam, lrs in LR_GRID.items():
        for lr in lrs:
            cmd, v = _gen_cmd(d, fam, lr, 0, HOURS["D1"], f"D1__{fam}__lr{lr}")
            jobs.append(job(f"D1__{fam}__lr{lr}", cmd, vram=v, est=HOURS["D1"]))
    return jobs


def _sample(src_run, out, seed, n=50, classes=None, extra=""):
    c = f" --classes-json {classes}" if classes else ""
    return f"{PY} spl.gen.sample --ckpt {CKPT}/gen/{src_run}/last.pt --out {out} --seed {seed} --n-per-class {n}{c} {extra}".strip()


def _analyse(tag, deps, est_vram=8):
    """judge logits + kNN + identity + fidelity + memorisation for one synthetic cache."""
    src = f"syn:{SYN}/{tag}.npz"
    st = f"syn_{tag}"
    return [
        job(f"J__{tag}", f"{PY} spl.eval.judge --judges " + " ".join(f"{J}/{j}.pt" for j in SIPR_JUDGES) + f" --sources {src}",
            vram=est_vram, deps=deps, est=0.1),
        job(f"K__{tag}", f"{PY} spl.eval.knn embed --encoder {J}/ssl_byol_s0.pt --tag ssl_s0 --sources {src}",
            vram=6, deps=deps, est=0.05),
        job(f"KJ__{tag}", f"{PY} spl.eval.knn judge --tag ssl_s0 --sources {st}", vram=6, deps=[f"K__{tag}"], est=0.05),
        job(f"I__{tag}", f"{PY} spl.eval.identity --syn {st} --judges {' '.join(SIPR_JUDGES)} knn_ssl_s0 --name {tag}",
            cpu=True, deps=[f"J__{tag}", f"KJ__{tag}"], est=0.05),
        job(f"F__{tag}", f"{PY} spl.eval.fidelity --embed-tag ssl_s0 --syn {st} --name {tag}", vram=4,
            deps=[f"K__{tag}"], est=0.05),
        job(f"M__{tag}", f"{PY} spl.eval.knn memo --tag ssl_s0 --syn {st} --name {tag}", vram=6,
            deps=[f"K__{tag}"], est=0.05),
        job(f"DA__{tag}", f"{PY} spl.eval.disc_auc --embed-tag ssl_s0 --syn {st} --name {tag}",
            cpu=True, deps=[f"K__{tag}"], est=0.05),          # F4: real-vs-synthetic AUC per tier
    ]


def D2(d):
    d1 = need(d, "d1")
    best = d1["best_family"]
    tail = tail_classes()
    jobs = []
    for fam in FAMILIES:
        lr = d1["families"][fam]["lr"]
        for s in (0, 1, 2):
            run = f"D2__{fam}__s{s}"
            cmd, v = _gen_cmd(d, fam, lr, s, HOURS["D2"], run)
            jobs.append(job(run, cmd, vram=v, est=HOURS["D2"]))
            for k in (0, 1, 2):
                tag = f"{fam}_s{s}_k{k}"
                jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 100 * s + k), vram=8, deps=[run], est=0.3))
                jobs += _analyse(tag, [f"S__{tag}"])
            if fam == best:                                     # oversample bank for WS5
                tag = f"bank_{fam}_s{s}"
                jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 1000 + s, n=500, classes=tail),
                                vram=8, deps=[run], est=1.0))
                jobs.append(job(f"J__{tag}", f"{PY} spl.eval.judge --judges {J}/effv2s_s0.pt {J}/effv2s_s1.pt "
                                f"--sources syn:{SYN}/{tag}.npz", vram=8, deps=[f"S__{tag}"], est=0.3))
    # D3 ablations on the best family, seed 0
    lr = d1["families"][best]["lr"]
    abl = {"icfm": ("icfm", ""), "maskinputs": (best, "--mask-inputs"), "genus": (best, "--genus"),
           "nocfg": (best, "--cfg-p 0")}
    if best != "otcfm":
        abl.pop("icfm")
    for name, (fam, extra) in abl.items():
        run = f"D3__{name}__s0"
        cmd, v = _gen_cmd(d, fam, lr, 0, HOURS["D3"], run, extra)
        jobs.append(job(run, cmd, vram=v, est=HOURS["D3"]))
        tag = f"abl_{name}_k0"
        cfg = " --cfg-w 1.0" if name == "nocfg" else ""
        jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 0, extra=cfg), vram=8, deps=[run], est=0.3))
        jobs += _analyse(tag, [f"S__{tag}"])
    return jobs


def D4(d):
    """Convergence check (exploratory, added 2026-11-13 before any D result; prereg/DEVIATIONS.md):
    best family, 4× the D2 budget, seed 0, full analysis. Own stage/queue so it runs beside D2–G2
    instead of blocking them."""
    d1 = need(d, "d1")
    best = d1["best_family"]
    jobs = []
    run = f"D4__{best}__long__s0"
    cmd, v = _gen_cmd(d, best, d1["families"][best]["lr"], 0, 4 * HOURS["D2"], run)
    jobs.append(job(run, cmd, vram=v, est=4 * HOURS["D2"]))
    tag = f"long_{best}_s0_k0"
    jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 0), vram=8, deps=[run], est=0.3))
    jobs += _analyse(tag, [f"S__{tag}"])
    return jobs


def D4b(d):
    """Convergence replication (exploratory, added 2026-11-22 AFTER seeing the D4 seed-0 result;
    prereg/DEVIATIONS.md): 4× budget for seeds 1 and 2, and a 2× budget run (seed 0) for the trend."""
    d1 = need(d, "d1")
    best = d1["best_family"]
    jobs = []
    for mult, s, name in [(4, 1, "long"), (4, 2, "long"), (2, 0, "x2")]:
        run = f"D4__{best}__{name}__s{s}"
        cmd, v = _gen_cmd(d, best, d1["families"][best]["lr"], s, mult * HOURS["D2"], run)
        jobs.append(job(run, cmd, vram=v, est=mult * HOURS["D2"]))
        tag = f"{name}_{best}_s{s}_k0"
        jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 100 * s), vram=8, deps=[run], est=3.0))
        jobs += _analyse(tag, [f"S__{tag}"])
    return jobs


def D5(d):
    """Class-count check (exploratory, added 2026-11-13 before any D result; prereg/DEVIATIONS.md).
    Same scarcity species, same per-species data, same step budget; the generator is trained on
    only K classes: K = the scarcity species alone, and K = 150 (scarcity species + a fixed random
    draw of others). rSIPR on the scarcity species vs the 459-class D2 models (scar_full)."""
    e, d1 = need(d, "e"), need(d, "d1")
    best = d1["best_family"]
    lr = d1["families"][best]["lr"]
    scar = list(e["species"])
    rest = sorted(set(species().index.tolist()) - set(scar))
    extra = np.random.default_rng(0).choice(rest, 150 - len(scar), replace=False).tolist()
    os.makedirs("configs/classcount", exist_ok=True)
    sets = {len(scar): scar, 150: sorted(scar + extra)}
    jobs = []
    for K, cls in sets.items():
        path = f"configs/classcount/classes_K{K}.json"
        json.dump([int(c) for c in cls], open(path, "w"))
        for s in (0, 1, 2):
            run = f"D5__K{K}__s{s}"
            cmd, v = _gen_cmd(d, best, lr, s, HOURS["D2"], run, f"--classes-json {path}")
            jobs.append(job(run, cmd, vram=v, est=HOURS["D2"]))
            tag = f"kcls_K{K}_s{s}"
            jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 200 + s, classes="configs/scarcity/species.json"),
                            vram=8, deps=[run], est=0.1))
            jobs += _analyse(tag, [f"S__{tag}"])
    deps = [j["id"] for j in jobs if j["id"].startswith("I__kcls_")] + [f"I__scar_full_s{s}" for s in (0, 1, 2)]
    jobs.append(job("SC__classcount", f"{PY} spl.eval.scarcity --prefix kcls_K --levels {' '.join(map(str, sets))} "
                    f"--seeds 0 1 2 --name classcount", cpu=True, deps=deps, est=0.05))
    return jobs


def D6(d):
    """Guidance sweep (exploratory, added 2026-11-13 before any D result): the best family's D2 seed-0
    model sampled at cfg_w ∈ {1, 1.5, 3, 4} (2 = the D2 default, cache k0, same sampling seed)."""
    best = need(d, "d1")["best_family"]
    jobs = []
    if best not in ("otcfm", "diffusion"):
        return jobs
    for w in ("1", "1.5", "3", "4"):
        tag = f"cfgw{w.replace('.', 'p')}_{best}_s0"
        jobs.append(job(f"S__{tag}", _sample(f"D2__{best}__s0", f"{SYN}/{tag}.npz", 0, extra=f"--cfg-w {w}"),
                        vram=8, deps=[f"D2__{best}__s0"], est=0.3))
        jobs += _analyse(tag, [f"S__{tag}"])
    return jobs


def E2(d):
    """Exposure-matched scarcity (exploratory, added 2026-11-30 AFTER seeing H2; prereg/DEVIATIONS.md): the
    n = 10 recordings of each scarcity species repeated to the species' full chunk count, so per-epoch
    exposure, corpus size and steps equal the full run and only the number of recordings differs."""
    d1 = need(d, "d1")
    best = d1["best_family"]
    jobs = []
    for s in (0, 1, 2):
        run = f"E2__n10x__s{s}"
        cmd, v = _gen_cmd(d, best, d1["families"][best]["lr"], s, HOURS["E1"], run,
                          "--max-rec-json configs/scarcity/max_rec_10.json --match-exposure")
        jobs.append(job(run, cmd, vram=v, est=HOURS["E1"]))
        tag = f"scarx_n10_s{s}"
        jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 200 + s, classes="configs/scarcity/species.json"),
                        vram=8, deps=[run], est=0.1))
        jobs += _analyse(tag, [f"S__{tag}"])
    jobs.append(job("SC__exposure", f"{PY} spl.eval.scarcity --prefix scarx_n --levels 10 --seeds 0 1 2 --name exposure",
                    cpu=True, deps=[f"I__scarx_n10_s{s}" for s in (0, 1, 2)], est=0.05))
    return jobs


def E3(d):
    """Scarcity at 4x budget (exploratory, added 2026-11-30 AFTER seeing H2 and D4/D4b): n = 10, natural
    sampling, 4x steps, against the existing 4x full-data runs (D4/D4b) on the same species."""
    d1 = need(d, "d1")
    best = d1["best_family"]
    jobs, I = [], []
    for s in (0, 1, 2):                                  # full-data 4x models already exist
        tag = f"scarL_full_s{s}"
        jobs.append(job(f"S__{tag}", _sample(f"D4__{best}__long__s{s}", f"{SYN}/{tag}.npz", 200 + s,
                                             classes="configs/scarcity/species.json"), vram=8, est=0.1))
        jobs += _analyse(tag, [f"S__{tag}"])
    for s in (0, 1, 2):
        run = f"E3__n10__s{s}"
        cmd, v = _gen_cmd(d, best, d1["families"][best]["lr"], s, 4 * HOURS["E1"], run,
                          "--max-rec-json configs/scarcity/max_rec_10.json")
        jobs.append(job(run, cmd, vram=v, est=4 * HOURS["E1"]))
        tag = f"scarL_n10_s{s}"
        jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 200 + s, classes="configs/scarcity/species.json"),
                        vram=8, deps=[run], est=0.1))
        jobs += _analyse(tag, [f"S__{tag}"])
    I = [f"I__scarL_{l}_s{s}" for l in ("full", "n10") for s in (0, 1, 2)]
    jobs.append(job("SC__long", f"{PY} spl.eval.scarcity --prefix scarL_n --full-tag scarL_full --levels 10 "
                    "--seeds 0 1 2 --name long", cpu=True, deps=I, est=0.05))
    return jobs


def D7(d):
    """CVAE conditioning diagnostic (exploratory, added 2026-11-14; prereg/DEVIATIONS.md) on the D2 CVAE runs."""
    return [job(f"CD__cvae_s{s}", f"{PY} spl.eval.cvae_diag --ckpt {CKPT}/gen/D2__cvae__s{s}/last.pt --name cvae_s{s}",
                vram=10, deps=[f"D2__cvae__s{s}"], est=0.1) for s in (0, 1, 2)]


def E(d):
    e, d1 = need(d, "e"), need(d, "d1")
    best = d1["best_family"]
    lr = d1["families"][best]["lr"]
    jobs = []
    for n in e["levels"]:
        for s in (0, 1, 2):
            run = f"E1__n{n}__s{s}"
            cmd, v = _gen_cmd(d, best, lr, s, HOURS["E1"], run, f"--max-rec-json configs/scarcity/max_rec_{n}.json")
            jobs.append(job(run, cmd, vram=v, est=HOURS["E1"]))
            tag = f"scar_n{n}_s{s}"
            jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 200 + s, classes="configs/scarcity/species.json"),
                            vram=8, deps=[run], est=0.1))
            jobs += _analyse(tag, [f"S__{tag}"])
    for s in (0, 1, 2):                                          # "full" level = D2 models, same species
        tag = f"scar_full_s{s}"
        jobs.append(job(f"S__{tag}", _sample(f"D2__{best}__s{s}", f"{SYN}/{tag}.npz", 200 + s,
                                             classes="configs/scarcity/species.json"), vram=8,
                        deps=[f"D2__{best}__s{s}"], est=0.1))
        jobs += _analyse(tag, [f"S__{tag}"])
    scar = [j["id"] for j in jobs if j["id"].startswith("I__scar_")]          # H2 primary test
    jobs.append(job("SC__main", f"{PY} spl.eval.scarcity --levels {' '.join(map(str, e['levels']))} --seeds 0 1 2 "
                    f"--name main", cpu=True, deps=scar, est=0.05))
    return jobs


def F(d):
    d1 = need(d, "d1")
    n = need(d, "b1")["norm"]
    best = d1["best_family"]
    jobs = []
    for fam in FAMILIES:                                         # CAS: synthetic only
        for s in (0, 1, 2):
            run = f"F1__cas_{fam}__c{s}__s0"
            jobs.append(job(run, cls_cmd(d, run, f"{CKPT}/cas/{run}.pt", n, CLS_EPOCHS_DOWN,
                                         f"--syn-only --syn {SYN}/{fam}_s{s}_k0.npz --specaug --weighting none", 2, cpr=DOWN_CPR),
                            vram=12, deps=[f"S__{fam}_s{s}_k0"], est=0.5))
    for s in (0, 1, 2):                                          # matched-n real baseline
        run = f"F1__real50__c0__s{s}"
        jobs.append(job(run, cls_cmd(d, run, f"{CKPT}/cas/{run}.pt", n, CLS_EPOCHS_DOWN,
                                     "--real-per-class 50 --specaug --weighting none", 2, cpr=DOWN_CPR), vram=12, est=0.5))
    rt_fams = [f for f in ("otcfm", "diffusion") if f in FAMILIES]
    for fam in rt_fams:
        for lab in ("true", "shuffled"):
            tag = f"rt_{fam}_s0_{lab}"
            jobs.append(job(f"S__{tag}", f"{PY} spl.gen.sample --ckpt {CKPT}/gen/D2__{fam}__s0/last.pt "
                            f"--out {SYN}/{tag}.npz --seed 7 --roundtrip --rt-label {lab} --rt-chunks 3000", vram=10,
                            deps=[f"D2__{fam}__s0"], est=1.0))
            jobs.append(job(f"J__{tag}", f"{PY} spl.eval.judge --judges " + " ".join(f"{J}/{j}.pt" for j in SIPR_JUDGES)
                            + f" --sources syn:{SYN}/{tag}.npz", vram=8, deps=[f"S__{tag}"], est=0.2))
            jobs.append(job(f"R__{tag}", f"{PY} spl.eval.roundtrip --src syn_{tag} --judges {' '.join(SIPR_JUDGES)} --name {tag}",
                            cpu=True, deps=[f"J__{tag}"], est=0.05))
    return jobs


def F2(d):
    """CAS for the 4x-budget models and for guidance w = 1 (exploratory, added 2026-11-30; prereg/DEVIATIONS.md).
    Same recipe as F1."""
    n = need(d, "b1")["norm"]
    best = need(d, "d1")["best_family"]
    srcs = [(f"cas_long_{best}", s, f"long_{best}_s{s}_k0") for s in (0, 1, 2)]
    if os.path.exists(f"{SYN}/cfgw1_{best}_s0.npz"):
        srcs.append((f"cas_cfgw1_{best}", 0, f"cfgw1_{best}_s0"))
    jobs = []
    for cond, c, tag in srcs:
        run = f"F1__{cond}__c{c}__s0"
        jobs.append(job(run, cls_cmd(d, run, f"{CKPT}/cas/{run}.pt", n, CLS_EPOCHS_DOWN,
                                     f"--syn-only --syn {SYN}/{tag}.npz --specaug --weighting none", 2, cpr=DOWN_CPR),
                        vram=12, est=0.5))
    return jobs


NONGEN = {"raw": "", "specaug": "--specaug", "mixup": "--specaug --mixup 0.4", "noisemix": "--specaug --noisemix",
          "balanced": "--specaug --balanced", "logitadj": "--specaug --logit-adjust 1.0", "crt": "--specaug --crt 5"}


def _filter_jobs(fam, c):
    out = []
    for st in STRATEGIES:
        for dose in DOSES:
            name = f"bank_{fam}_s{c}__{st}_d{dose}"
            out.append(job(f"FL__{name}", f"{PY} spl.eval.filters --syn syn_bank_{fam}_s{c} --judge effv2s_s1 "
                           f"--strategy {st} --dose {dose} --tiers T4 --seed {c} --name {name}", cpu=True,
                           deps=[f"J__bank_{fam}_s{c}"], est=0.02))
    return out


def _gen_cond(d, stage, fam, c, s, st, dose, n, extra_aug="--specaug", cond=None):
    cond = cond or f"gen_{st}_d{dose}"
    run = f"{stage}__{cond}__c{c}__s{s}"
    name = f"bank_{fam}_s{c}__{st}_d{dose}"
    cmd = cls_cmd(d, run, f"{CKPT}/downstream/{run}.pt", n, CLS_EPOCHS_DOWN,
                  f"{extra_aug} --weighting published --syn {SYN}/bank_{fam}_s{c}.npz --syn-weights {DATA}/filters/{name}.npy", 2,
                  cpr=DOWN_CPR)
    return job(run, cmd, vram=12, deps=[f"FL__{name}"], est=cls_est(d, CLS_EPOCHS_DOWN, 10, DOWN_CPR))


def G1(d):
    n = need(d, "b1")["norm"]
    fam = need(d, "d1")["best_family"]
    jobs = _filter_jobs(fam, 0)
    for s in G1_SEEDS:
        for cond, extra in NONGEN.items():
            run = f"G1__{cond}__c0__s{s}"
            jobs.append(job(run, cls_cmd(d, run, f"{CKPT}/downstream/{run}.pt", n, CLS_EPOCHS_DOWN,
                                         f"{extra} --weighting published", 2, cpr=DOWN_CPR), vram=12,
                             est=cls_est(d, CLS_EPOCHS_DOWN, 10, DOWN_CPR)))
        for st in STRATEGIES:
            for dose in DOSES:
                jobs.append(_gen_cond(d, "G1", fam, 0, s, st, dose, n))
    return jobs


def G2(d):
    n = need(d, "b1")["norm"]
    fam = need(d, "d1")["best_family"]
    g1 = need(d, "g1")
    jobs = []
    for c in G2_CACHES:
        jobs += _filter_jobs(fam, c)
    for s in G2_SEEDS:
        for cond, extra in NONGEN.items():
            run = f"G2__{cond}__c0__s{s}"
            jobs.append(job(run, cls_cmd(d, run, f"{CKPT}/downstream/{run}.pt", n, CLS_EPOCHS_DOWN,
                                         f"{extra} --weighting published", 2, cpr=DOWN_CPR), vram=12,
                             est=cls_est(d, CLS_EPOCHS_DOWN, 10, DOWN_CPR)))
        for cfg in g1["generative_configs"]:
            st, dose = cfg[len("gen_"):].rsplit("_d", 1)
            for c in G2_CACHES:
                jobs.append(_gen_cond(d, "G2", fam, c, s, st, dose, n))
                if cfg == g1["best"]:                            # generative alone (no SpecAugment) vs raw
                    jobs.append(_gen_cond(d, "G2", fam, c, s, st, dose, n, extra_aug="", cond=f"nospec_{cfg}"))
    return jobs


# ── G2L: downstream test with the 4×-budget models (exploratory, added 2026-11-22 after D4;
# prereg/DEVIATIONS.md). Same banks (500 per T3/T4 species), filter judge, strategies, doses,
# classifier seeds and G1-selected configurations as G2; cache c = D4 4× model seed c, paired
# with G2's cache c (D2 model seed c). Only the generator's training budget differs.
def _long_runs(d):
    best = need(d, "d1")["best_family"]
    return best, [c for c in G2_CACHES if os.path.exists(f"results/v2/queue/D4__{best}__long__s{c}.done")]


def G2Lbank(d):
    best, ready = _long_runs(d)
    jobs = []
    for c in ready:
        run, tag = f"D4__{best}__long__s{c}", f"bank_long_{best}_s{c}"
        jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 1000 + c, n=500, classes="configs/classes_T3T4.json"),
                        vram=8, deps=[run], est=12.0))
        jobs.append(job(f"J__{tag}", f"{PY} spl.eval.judge --judges {J}/effv2s_s0.pt {J}/effv2s_s1.pt "
                        f"--sources syn:{SYN}/{tag}.npz", vram=8, deps=[f"S__{tag}"], est=0.3))
    return jobs


def G2L(d):
    n = need(d, "b1")["norm"]
    best = need(d, "d1")["best_family"]
    g1 = need(d, "g1")
    fam = f"long_{best}"
    jobs = []
    for c in G2_CACHES:
        jobs += _filter_jobs(fam, c)
    for s in G2_SEEDS:
        for cfg in g1["generative_configs"]:
            st, dose = cfg[len("gen_"):].rsplit("_d", 1)
            for c in G2_CACHES:
                jobs.append(_gen_cond(d, "G2L", fam, c, s, st, dose, n))
    return jobs


def G2O(d):
    """Exploratory (DEVIATIONS 2026-12-12): downstream with OT-CFM banks, preregistered winner config only."""
    n = need(d, "b1")["norm"]
    g1 = need(d, "g1")
    fam, tail = "otcfm", tail_classes()
    jobs = []
    for c in G2_CACHES:
        tag = f"bank_{fam}_s{c}"
        jobs.append(job(f"S__{tag}", _sample(f"D2__{fam}__s{c}", f"{SYN}/{tag}.npz", 1000 + c, n=500, classes=tail),
                        vram=14, deps=[f"D2__{fam}__s{c}"], est=1.0))
        jobs.append(job(f"J__{tag}", f"{PY} spl.eval.judge --judges {J}/effv2s_s0.pt {J}/effv2s_s1.pt "
                        f"--sources syn:{SYN}/{tag}.npz", vram=8, deps=[f"S__{tag}"], est=0.3))
        jobs += _filter_jobs(fam, c)
    st, dose = g1["best"][len("gen_"):].rsplit("_d", 1)
    for s in G2_SEEDS:
        for c in G2_CACHES:
            jobs.append(_gen_cond(d, "G2O", fam, c, s, st, dose, n))
    return jobs


BAL_ARMS = {"a0": 0.0, "a05": 0.5}


def D8(d):
    """Exploratory (DEVIATIONS 2026-12-12): class-balanced generator training at the D2 budget."""
    d1 = need(d, "d1")
    n = need(d, "b1")["norm"]
    best = d1["best_family"]
    lr = d1["families"][best]["lr"]
    jobs = []
    for arm, alpha in BAL_ARMS.items():
        for s in (0, 1, 2):
            run = f"D8__{best}__{arm}__s{s}"
            cmd, v = _gen_cmd(d, best, lr, s, HOURS["D2"], run, f"--balance-alpha {alpha}")
            jobs.append(job(run, cmd, vram=v, est=HOURS["D2"]))
            tag = f"bal{arm}_{best}_s{s}_k0"
            jobs.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 100 * s), vram=10, deps=[run], est=0.3))
            jobs += _analyse(tag, [f"S__{tag}"])
            cas = f"F1__cas_bal{arm}_{best}__c{s}__s0"
            jobs.append(job(cas, cls_cmd(d, cas, f"{CKPT}/cas/{cas}.pt", n, CLS_EPOCHS_DOWN,
                                         f"--syn-only --syn {SYN}/{tag}.npz --specaug --weighting none", 2, cpr=DOWN_CPR),
                            vram=12, deps=[f"S__{tag}"], est=0.5))
    return jobs


def G2B(d):
    """Exploratory (DEVIATIONS 2026-12-12/17): downstream with the class-balanced (alpha = 0) diffusion banks."""
    n = need(d, "b1")["norm"]
    g1 = need(d, "g1")
    best = need(d, "d1")["best_family"]
    fam, tail = f"bala0_{best}", tail_classes()
    jobs = []
    for c in G2_CACHES:
        tag = f"bank_{fam}_s{c}"
        jobs.append(job(f"S__{tag}", _sample(f"D8__{best}__a0__s{c}", f"{SYN}/{tag}.npz", 1000 + c, n=500, classes=tail),
                        vram=14, deps=[f"D8__{best}__a0__s{c}"], est=1.0))
        jobs.append(job(f"J__{tag}", f"{PY} spl.eval.judge --judges {J}/effv2s_s0.pt {J}/effv2s_s1.pt "
                        f"--sources syn:{SYN}/{tag}.npz", vram=8, deps=[f"S__{tag}"], est=0.3))
        jobs += _filter_jobs(fam, c)
    st, dose = g1["best"][len("gen_"):].rsplit("_d", 1)
    for s in G2_SEEDS:
        for c in G2_CACHES:
            jobs.append(_gen_cond(d, "G2B", fam, c, s, st, dose, n))
    return jobs


# ── stage H: replication on a second dataset (EcoSoundSet, built by spl.data.build_eco) ─────
# Pure replication: every decision (width, normalisation, best family, its LR) is taken from
# InsectSet459 as-is; nothing is re-tuned on the second dataset. Scarcity rule (fixed before any
# H model exists): Tier-1 taxa with ≥ 30 train recordings (15 qualify), n ∈ {10, 3}; "full" =
# the H generators. Smaller corpus (15.6k train segments), so 3 GPU-h per generator.
H_ENV = {"SPL_DATA": "data/h_eco", "SPL_RESULTS": "results/h_eco", "SPL_CKPT": "checkpoints/h_eco"}
H_HOURS, H_SCAR_MIN_REC, H_SCAR_LEVELS, H_SEEDS = 3.0, 30, (10, 3), (0, 1)


def _h_scarcity() -> tuple[str, dict]:
    sp = pd.read_csv(f"{H_ENV['SPL_DATA']}/species.csv").set_index("class_id")
    chosen = sorted(sp[(sp.tier_v1 == "T1") & (sp.n_train_rec >= H_SCAR_MIN_REC)].index.tolist())
    os.makedirs("configs/h_scarcity", exist_ok=True)
    json.dump(chosen, open("configs/h_scarcity/species.json", "w"))
    paths = {}
    for n in H_SCAR_LEVELS:
        paths[n] = f"configs/h_scarcity/max_rec_{n}.json"
        json.dump({str(c): n for c in chosen}, open(paths[n], "w"))
    return "configs/h_scarcity/species.json", paths


def H(d):
    global J, SYN, DATA, CKPT
    saved = (J, SYN, DATA, CKPT)
    DATA, CKPT = H_ENV["SPL_DATA"], H_ENV["SPL_CKPT"]
    J, SYN = f"{CKPT}/judges", f"{DATA}/syn"
    try:
        ready = ["B6__judge_val", "B6__knn_val", "B5__embed"]
        # judges ×3 seeds, ConvNeXt, SSL, then controls (which need the judges: one job file, so explicit deps)
        base = B(d) + [j if j["id"] == "C1__build" else dict(j, deps=j["deps"] + ready) for j in C(d)]
        gen = []
        if "d1" not in d:                       # before the generator decisions: judges + controls only
            return _h_namespace(base)
        d1 = d["d1"]
        best, lr = d1["best_family"], d1["families"][d1["best_family"]]["lr"]
        for s in H_SEEDS:
            run = f"D2__{best}__s{s}"
            cmd, v = _gen_cmd(d, best, lr, s, H_HOURS, run)
            gen.append(job(run, cmd, vram=v, deps=ready, est=H_HOURS))
            for k in (0, 1, 2):
                tag = f"{best}_s{s}_k{k}"
                gen.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 100 * s + k), vram=8, deps=[run], est=0.1))
                gen += _analyse(tag, [f"S__{tag}"] + ready)
        classes, max_rec = _h_scarcity()
        for n, path in max_rec.items():
            for s in H_SEEDS:
                run = f"E1__n{n}__s{s}"
                cmd, v = _gen_cmd(d, best, lr, s, H_HOURS, run, f"--max-rec-json {path}")
                gen.append(job(run, cmd, vram=v, deps=ready, est=H_HOURS))
                tag = f"scar_n{n}_s{s}"
                gen.append(job(f"S__{tag}", _sample(run, f"{SYN}/{tag}.npz", 200 + s, classes=classes), vram=8,
                               deps=[run], est=0.05))
                gen += _analyse(tag, [f"S__{tag}"] + ready)
        for s in H_SEEDS:
            tag = f"scar_full_s{s}"
            gen.append(job(f"S__{tag}", _sample(f"D2__{best}__s{s}", f"{SYN}/{tag}.npz", 200 + s, classes=classes),
                           vram=8, deps=[f"D2__{best}__s{s}"], est=0.05))
            gen += _analyse(tag, [f"S__{tag}"] + ready)
        scar = [j["id"] for j in gen if j["id"].startswith("I__scar_")]
        gen.append(job("SC__h", f"{PY} spl.eval.scarcity --levels {' '.join(map(str, H_SCAR_LEVELS))} "
                       f"--seeds {' '.join(map(str, H_SEEDS))} --name h", cpu=True, deps=scar, est=0.05))
    finally:
        J, SYN, DATA, CKPT = saved
    return _h_namespace(base + gen)


def _h_namespace(jobs):
    env = "env " + " ".join(f"{k}={v}" for k, v in H_ENV.items()) + " "
    py = lambda c: ".venv/bin/python " + c[len("python "):] if c.startswith("python ") else c   # queue only maps a LEADING python
    return [dict(j, id=f"H__{j['id']}", deps=[f"H__{x}" for x in j["deps"]], cmd=env + py(j["cmd"])) for j in jobs]


STAGES = {"A": A, "B": B, "C": C, "D1": D1, "D2": D2, "D4": D4, "D4b": D4b, "G2Lbank": G2Lbank, "G2L": G2L, "G2O": G2O, "D8": D8, "G2B": G2B, "D5": D5, "D6": D6, "D7": D7, "E": E, "E2": E2, "E3": E3, "F": F, "F2": F2, "G1": G1, "G2": G2, "H": H}


def main():
    assert sys.argv[1] == "make", "usage: python -m spl.jobs make <stage>"
    stage = sys.argv[2]
    d = load()
    jobs = STAGES[stage](d)
    os.makedirs("jobs", exist_ok=True)
    suffix = "_B1" if stage == "B" and "b1" not in d else ""
    path = f"jobs/{stage}{suffix}.jsonl"
    with open(path, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"[jobs] {path}: {len(jobs)} jobs, est {sum(j['est_h'] for j in jobs):.1f} GPU-h "
          f"({sum(j['est_h'] for j in jobs if not j['cpu']):.1f} on GPU)")


if __name__ == "__main__":
    main()
