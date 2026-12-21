"""
Every number in the paper and the response letter comes from here — nothing is typed by hand
(v1's Table I FAD values were literals; this is the fix).

  python -m spl.report                    # collect → paper/v2/numbers.{json,tex}, render templates
  python -m spl.report --check            # exit 1 if any template placeholder is still unfilled

Collectors read result files under results/v2 (and results/h_eco for stage H); a collector whose
inputs don't exist yet contributes nothing, so the report can be run at any stage. Templates
(*.tmpl.md / *.tmpl.tex under paper/v2) use {{key}}; rendering writes the file without
".tmpl", with missing keys shown as ⟦key⟧ so nothing pending can pass for a number.
LaTeX: \\newcommand{\\nKey}{value} for every key (key "judge.effv2s_s0.f1" → \\nJudgeEffvsSF).
"""
import argparse
import glob
import json
import os
import re
import sys

ROOTS = {"main": "results/v2", "h": "results/h_eco"}
OUT = "paper/v2"
NUM = {}
SRC = {}


def put(key, value, src, fmt="{:.3f}"):
    NUM[key] = fmt.format(value) if isinstance(value, (int, float)) and fmt else str(value)
    SRC[key] = src


def jl(path):
    return json.load(open(path)) if os.path.exists(path) else None


# ── collectors ───────────────────────────────────────────────────────────────────────────
def judges(root, pre):
    for f in sorted(glob.glob(f"{root}/runs/B[23]__*.json")):
        r = json.load(open(f))
        if r.get("status") != "completed":
            continue
        tag = r["run_id"].split("__")[1] + "_s" + r["run_id"].rsplit("__s", 1)[1]
        h = [e for e in r["history"] if e.get("rec_macro_f1", -1) >= 0]
        b = max(h, key=lambda e: e["rec_macro_f1"])
        put(f"{pre}judge.{tag}.rec_f1", b["rec_macro_f1"], f)
        put(f"{pre}judge.{tag}.chunk_acc", 100 * b["chunk_acc"], f, "{:.1f}")
        for t, v in b["rec_tier_f1"].items():
            put(f"{pre}judge.{tag}.rec_f1.{t}", v, f)


def identity(root, pre):
    for f in sorted(glob.glob(f"{root}/analysis/identity_*.json")):
        name = os.path.basename(f)[len("identity_"):-5]
        r = json.load(open(f))
        for j, subsets in r["judges"].items():
            for sub, tab in subsets.items():
                for t, v in tab.items():
                    if t.startswith("gee"):
                        if "wald_p" in v and v["wald_p"] == v["wald_p"]:
                            put(f"{pre}id.{name}.{j}.{sub}.gee_p", v["wald_p"], f, "{:.2g}")
                            m = re.fullmatch(r"(.+)_s\d_k0", name)
                            if m:   # largest p over generator seeds, per family/judge/subset
                                kmax = f"{pre}geemax.{m.group(1)}.{j}.{sub}"
                                GEE.setdefault(kmax, []).append((v["wald_p"], f))
                        continue
                    k = f"{pre}id.{name}.{j}.{sub}.{t}"
                    m3 = re.fullmatch(r"(.+)_s\d_k0", name)
                    if m3 and not pre:
                        ID3.setdefault(f"id3.{m3.group(1)}.{j}.{sub}.{t}", []).append((v["rsipr"], f))
                    put(f"{k}.rsipr", v["rsipr"], f, "{:.2f}")
                    put(f"{k}.rsipr_lo", v["rsipr_ci"][0], f, "{:.2f}")
                    put(f"{k}.rsipr_hi", v["rsipr_ci"][1], f, "{:.2f}")
                    put(f"{k}.sipr", 100 * v["sipr"], f, "{:.1f}")
                    put(f"{k}.acc", 100 * v["acc_real"], f, "{:.1f}")


GEE = {}
ID3 = {}


def id3():
    for k, vals in ID3.items():
        x = [v for v, _ in vals]
        f = vals[0][1]
        put(k + ".mean", sum(x) / len(x), f, "{:.2f}")
        put(k + ".min", min(x), f, "{:.2f}")
        put(k + ".max", max(x), f, "{:.2f}")
        put(k + ".n", len(x), f, "{}")


def gee_max():
    for k, vals in GEE.items():
        p, f = max(vals)
        put(k, p, f, "{:.1e}" if p < 1e-3 else "{:.2g}")
        q, _ = min(vals)
        put(k.replace("geemax.", "geemin.", 1), q, f, "{:.1e}" if q < 1e-3 else "{:.2g}")
        put(k + ".n", len(vals), f, "{}")


def memo_tier():
    f = "results/v2/analysis/memo_tier.json"
    r = jl(f)
    if not r:
        return
    for key, srcs in r.items():
        for src, tiers in srcs.items():
            for t, v in tiers.items():
                for m, x in v.items():
                    put(f"memotier.{key}.{src.replace('syn_', '')}.{t}.{m}", 100 * x if m.startswith("share") else x, f,
                        "{:.1f}" if m.startswith("share") else "{:.3f}")


def species_gain():
    f = "results/v2/analysis/species_identity_gain.json"
    r = jl(f)
    if not r:
        return
    put("spg.n_species", r["n_species"], f, "{}")
    put("spg.mean_gain", r["mean_gain"], f, "{:+.3f}")
    for k in ("sipr_vs_gain", "rsipr_vs_gain", "ntrain_vs_gain"):
        put(f"spg.{k}.rho", r[k]["rho"], f, "{:+.2f}")
        put(f"spg.{k}.lo", r[k]["ci95"][0], f, "{:+.2f}")
        put(f"spg.{k}.hi", r[k]["ci95"][1], f, "{:+.2f}")
        put(f"spg.{k}.n", r[k]["n"], f, "{}")


def fidelity(root, pre):
    for f in sorted(glob.glob(f"{root}/analysis/fidelity_*.json")):
        name = os.path.basename(f)[len("fidelity_"):-5]
        for t, v in json.load(open(f))["tiers"].items():
            k = f"{pre}fid.{name}.{t}"
            for m in ("mmd2", "mmd2_real_floor", "fd", "precision", "recall", "density", "coverage"):
                if m in v and v[m] == v[m]:
                    put(f"{k}.{m}", v[m], f, "{:.4f}" if m.startswith("mmd") else "{:.2f}")


def simple(root, pre, kind, fields):
    for f in sorted(glob.glob(f"{root}/analysis/{kind}_*.json")):
        name = os.path.basename(f)[len(kind) + 1:-5]
        r = json.load(open(f))
        for path, fmt in fields:
            v = r
            try:
                for p in path.split("."):
                    v = v[p]
            except (KeyError, TypeError):
                continue
            if isinstance(v, (int, float)):
                put(f"{pre}{kind}.{name}.{path}", v, f, fmt)


def downstream(root, pre):
    for f in sorted(glob.glob(f"{root}/analysis/downstream_*.json")):
        name = os.path.basename(f)[len("downstream_"):-5]
        r = json.load(open(f))
        for row in r.get("summary") or []:
            put(f"{pre}down.{name}.mean.{row['cond']}", row["mean"], f, "{:.3f}")
            put(f"{pre}down.{name}.n.{row['cond']}", row["count"], f, "{}")
        for ref, comps in (r.get("comparisons") or {}).items():       # {reference: {condition: result}}
            for cond, v in comps.items():
                k = f"{pre}down.{name}.{ref}.{cond}"
                put(f"{k}.diff", v["mean_diff"], f, "{:+.3f}")
                put(f"{k}.abs", abs(v["mean_diff"]), f, "{:.3f}")
                if "tost" in v:
                    put(f"{k}.lo90", v["tost"]["ci90"][0], f, "{:+.4f}"); put(f"{k}.hi90", v["tost"]["ci90"][1], f, "{:+.4f}")
                put(f"{k}.lo", v["ci95"][0], f, "{:+.3f}")
                put(f"{k}.hi", v["ci95"][1], f, "{:+.3f}")
                put(f"{k}.p_holm", v["p_holm"], f, "{:.2g}")
                if "tost" in v:
                    put(f"{k}.equiv", "equivalent" if v["tost"]["equivalent"] else "not equivalent", f, None)


def scarcity(root, pre):
    for f in sorted(glob.glob(f"{root}/analysis/scarcity_*.json")):
        name = os.path.basename(f)[len("scarcity_"):-5]
        r = json.load(open(f))
        k0 = f"{pre}scar.{name}"
        if "primary" in r:
            put(f"{k0}.h2_holds", "holds" if r["primary"]["h2_holds"] else "not supported", f, None)
            put(f"{k0}.n_families_reduced", sum(r["primary"]["families_reduced"].values()), f, "{}")
        for j, v in r["judges"].items():
            put(f"{k0}.{j}.n_species", v["n_species"], f, "{}")
            for lev, x in v["rsipr"].items():
                put(f"{k0}.{j}.{lev}.rsipr", x, f, "{:.2f}")
            for lev, t in v["vs_full"].items():
                put(f"{k0}.{j}.{lev}.diff", t["diff"], f, "{:+.2f}")
                put(f"{k0}.{j}.{lev}.abs", abs(t["diff"]), f, "{:.2f}")
                put(f"{k0}.{j}.{lev}.lo", t["ci95"][0], f, "{:+.2f}")
                put(f"{k0}.{j}.{lev}.hi", t["ci95"][1], f, "{:+.2f}")
                put(f"{k0}.{j}.{lev}.p", t["p"], f, "{:.2g}")


def roundtrip(root, pre):
    for f in sorted(glob.glob(f"{root}/analysis/roundtrip_*.json")):
        name = os.path.basename(f)[len("roundtrip_"):-5]
        for j, rows in json.load(open(f))["judges"].items():
            for r in rows:
                k = f"{pre}rt.{name}.{j}.{r['tier']}.t{r['t0']:g}"
                for m in ("ok_true", "ok_cond", "real_ok"):
                    put(f"{k}.{m}", r[m], f, "{:.2f}")


def cas(root, pre):
    """CAS (train on synthetic only, test on real Validation): per-condition mean over runs."""
    import collections
    acc = collections.defaultdict(list)
    for f in sorted(glob.glob(f"{root}/runs/F1__*.json")):
        r = json.load(open(f))
        if r.get("status") != "completed":
            continue
        b = max((e for e in r["history"] if e.get("rec_macro_f1", -1) >= 0), key=lambda e: e["rec_macro_f1"])
        acc[r["run_id"].split("__")[1]].append((b, f))
    for cond, bs in acc.items():
        put(f"{pre}cas.{cond}.n", len(bs), bs[0][1], "{}")
        put(f"{pre}cas.{cond}.all", sum(b["rec_macro_f1"] for b, _ in bs) / len(bs), bs[0][1], "{:.2f}")
        for t in ("T1", "T2", "T3", "T4"):
            put(f"{pre}cas.{cond}.{t}", sum(b["rec_tier_f1"][t] for b, _ in bs) / len(bs), bs[0][1], "{:.2f}")


def fewer(root, pre):
    """Filter outcomes (species with zero samples used) for the best family's 1x bank, per strategy and dose."""
    for f in sorted(glob.glob("data/v2/filters/*.json")) if not pre else []:
        r = json.load(open(f))
        k = "filt." + os.path.basename(f)[:-5]
        for m in ("species_zero_used", "species_below_quota", "n_species_targeted"):
            put(f"{k}.{m}", r[m], f, "{}")
        put(f"{k}.mean_used", r["mean_used_per_species"], f, "{:.1f}")
        put(f"{k}.mean_retained", r["mean_retained_per_species"], f, "{:.1f}")


def acoustic(root, pre):
    for f in sorted(glob.glob(f"{root}/analysis/acoustic_*.json")):
        r = json.load(open(f))
        for src, tiers in r.get("sources", {}).items():
            for t, v in tiers.items():
                for h in ("h10", "h1"):
                    if h in v:
                        k = f"{pre}acoustic.{src}.{t}.{h}"
                        put(f"{k}.ratio", v[h]["ratio"], f, "{:.2f}")
                        put(f"{k}.lo", v[h]["ci"][0], f, "{:.2f}")
                        put(f"{k}.hi", v[h]["ci"][1], f, "{:.2f}")
                        put(f"{k}.real", v[h]["real"], f, "{:.2f}")


def decisions():
    d = jl("configs/decisions.json") or {}
    if "a" in d:
        put("dec.gen_width", d["a"]["gen_width"], "configs/decisions.json", "{}")
    if "b1" in d:
        put("dec.norm", d["b1"]["norm"], "configs/decisions.json", None)
        for m, v in d["b1"]["evidence"].items():
            put(f"dec.b1.{m}", v, "configs/decisions.json")
    if "d1" in d:
        put("dec.best_family", d["d1"]["best_family"], "configs/decisions.json", None)
        for fam, v in d["d1"]["families"].items():
            put(f"gate.{fam}", "passed" if v["competence_passed"] else "failed to train", "configs/decisions.json", None)
            put(f"gate.{fam}.probe_T1", v["probe_sipr_T1"], "configs/decisions.json", "{:.2f}")
        for fam in d["d1"]["families"]:                       # the same gate read on the full-budget runs (secondary record)
            fs = sorted(glob.glob(f"results/v2/runs/D2__{fam}__s?.json"))
            x = [json.load(open(f))["history"][-1]["probe_sipr_T1"] for f in fs]
            if x:
                put(f"gate.{fam}.full_min", min(x), fs[0], "{:.2f}"); put(f"gate.{fam}.full_max", max(x), fs[0], "{:.2f}")
        th = next(iter(d["d1"]["families"].values()))["competence"]["probe_species"]["threshold"]
        put("gate.threshold", th, "configs/decisions.json", "{:.2f}"); put("gate.real_acc", 2 * th, "configs/decisions.json", "{:.2f}")
        alt = next(iter(d["d1"]["families"].values()))["competence"]["all_T1_chunks"]["threshold"]
        put("gate.threshold_alt", alt, "configs/decisions.json", "{:.2f}")
    if "g1" in d:                                              # downstream screen that picks the configuration
        for c, v in d["g1"]["evidence"].items():
            fs = sorted(glob.glob(f"results/v2/runs/G1__{c}__c?__s?.json"))      # unrounded; the evidence has 4 decimals
            x = [max((e for e in json.load(open(f))["history"] if e.get("rec_macro_f1", -1) >= 0 and (e.get("head_only") or c != "crt")),
                     key=lambda e: e["rec_macro_f1"])["rec_tier_f1"]["T4"] for f in fs]
            assert abs(sum(x) / len(x) - v) < 1e-4, c
            put(f"screen.{c}", sum(x) / len(x), fs[0])
    if "e" in d:
        put("dec.scarcity_n_species", len(d["e"]["species"]), "configs/decisions.json", "{}")


def data_facts():
    import pandas as pd
    for pre, data in (("", "data/v2"), ("h.", "data/h_eco")):
        p = f"{data}/species.csv"
        if not os.path.exists(p):
            continue
        sp = pd.read_csv(p)
        put(f"{pre}data.n_classes", len(sp), p, "{}")
        for t, n in sp.tier_v1.value_counts().items():
            put(f"{pre}data.tier_size.{t}", n, p, "{}")
        c = sp.n_train_chunks
        put(f"{pre}data.imbalance", c.max() / c.min(), p, "{:.0f}")
        ex = c.groupby(sp.tier_v1).mean()          # natural sampling: a species' draw rate ∝ its chunk count
        if {"T1", "T4"} <= set(ex.index):
            put(f"{pre}data.exposure_ratio_T1_T4", ex["T1"] / ex["T4"], p, "{:.0f}")
        for split in ("train", "validation"):
            ip = f"{data}/{split}_index.csv"
            if os.path.exists(ip):
                idx = pd.read_csv(ip, usecols=lambda col: col in ("row", "recordist_in_train"))
                put(f"{pre}data.n_{split}", len(idx), ip, "{:,}")
                if "recordist_in_train" in idx:
                    put(f"{pre}data.{split}.recordist_overlap_pct", 100 * idx.recordist_in_train.mean(), ip, "{:.0f}")


def v1_rsipr():
    """v1 cache × v1 judges, species-weighted rSIPR (same definition as spl.eval.identity)."""
    import numpy as np
    import pandas as pd
    ps = "results/per_sample"
    if not os.path.exists(f"{ps}/syn_v1.meta.csv"):
        return
    tier = pd.read_csv("data/v2/species.csv").set_index("class_id").tier_v1
    sm, vm = pd.read_csv(f"{ps}/syn_v1.meta.csv"), pd.read_csv(f"{ps}/real_val.meta.csv")

    def pc(m, lg):
        d = pd.DataFrame({"c": m.class_id, "ok": lg.argmax(1) == m.class_id})
        return d.groupby("c").ok.agg(["sum", "count"])
    for j in ("effv2_s0", "effv2_s1", "effv2_s2"):
        f = f"{ps}/syn_v1__{j}.logits.npy"
        b = pc(sm, np.load(f)).join(pc(vm, np.load(f"{ps}/real_val__{j}.logits.npy")), lsuffix="_s", rsuffix="_r")
        b["t"] = tier.reindex(b.index).values
        for t in ("T1", "T2", "T3", "T4"):
            x = b[b.t == t]
            sipr = x.sum_s.sum() / x.count_s.sum()
            acc = (x.count_s * x.sum_r / x.count_r).sum() / x.count_s.sum()
            put(f"v1.{j}.rsipr.{t}", sipr / acc, f, "{:.2f}")
            if j == "effv2_s0":                                  # the SIPR-role judge
                put(f"v1.rsipr.{t}", sipr / acc, f, "{:.2f}")


def collect():
    v1_rsipr()
    for pre, root in (("", ROOTS["main"]), ("h.", ROOTS["h"])):
        if not os.path.isdir(root):
            continue
        judges(root, pre); identity(root, pre); scarcity(root, pre); fidelity(root, pre); downstream(root, pre)
        simple(root, pre, "memo", [("near_copy_rate", "{:.4f}"), ("threshold_p1_real", "{:.4f}")])
        simple(root, pre, "disc", [(f"tiers.{t}.auc", "{:.2f}") for t in ("all", "T1", "T2", "T3", "T4")]
               + [(f"tiers.{t}.floor_real_vs_real", "{:.2f}") for t in ("all", "T1", "T2", "T3", "T4")])
        roundtrip(root, pre); cas(root, pre); fewer(root, pre); acoustic(root, pre)
        simple(root, pre, "cvaediag", [("label_effect", "{:.2f}")]
               + [(f"identity.{k}.{t}.{j}", "{:.2f}") for k in ("real", "recon", "prior", "swap_recon")
                  for t in ("all", "T1", "T4") for j in ("effv2s_s0", "convnext_t_s0")])
    gee_max(); id3(); memo_tier(); species_gain(); decisions(); data_facts()


# ── output ───────────────────────────────────────────────────────────────────────────────
def macro(key):
    parts = re.split(r"[^A-Za-z0-9]+", key)
    words = []
    for p in parts:
        p = re.sub(r"\d", lambda m: "ZOTHRFVSEGN"[int(m.group())], p)   # LaTeX names: letters only
        words.append(p[:1].upper() + p[1:])
    return "\\n" + "".join(words)


def tex_escape(v):
    v = re.sub(r"(\d(?:\.\d+)?)e-0*(\d+)", r"\\ensuremath{\1{\\times}10^{{-}\2}}", v)
    v = v.replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")
    return re.sub(r"(?<![\w.])-(?=\d)", lambda m: r"\textminus{}", v)   # typographic minus for negative numbers


def render(src):
    pending = set()

    tex = src.endswith(".tex")

    def sub(m):
        k = m.group(1).strip()
        if k in NUM:
            return tex_escape(NUM[k]) if tex else NUM[k]
        pending.add(k)
        return f"\\fbox{{\\texttt{{PENDING:{tex_escape(k)}}}}}" if tex else f"⟦{k}⟧"
    out = re.sub(r"\{\{([^}]+)\}\}", sub, open(src).read())
    dst = src.replace(".tmpl", "")
    open(dst, "w").write(out)
    return dst, pending


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    collect()
    os.makedirs(OUT, exist_ok=True)
    json.dump({"numbers": NUM, "sources": SRC}, open(f"{OUT}/numbers.json", "w"), indent=1, sort_keys=True)
    seen = {}
    with open(f"{OUT}/numbers.tex", "w") as f:
        f.write("% generated by `python -m spl.report` — do not edit\n")
        for k in sorted(NUM):
            m = macro(k)
            if m in seen:
                raise SystemExit(f"macro clash: {k} and {seen[m]} → {m}")
            seen[m] = k
            f.write(f"\\newcommand{{{m}}}{{{tex_escape(NUM[k])}}}  % {k}\n")
    all_pending = {}
    for t in sorted(glob.glob(f"{OUT}/**/*.tmpl.*", recursive=True)):
        dst, pend = render(t)
        all_pending[dst] = sorted(pend)
        print(f"[report] {dst}: {len(pend)} placeholders pending")
    print(f"[report] {len(NUM)} numbers → {OUT}/numbers.json, {OUT}/numbers.tex")
    if args.check and any(all_pending.values()):
        for d, p in all_pending.items():
            for k in p:
                print(f"  pending in {d}: {k}")
        sys.exit(1)


if __name__ == "__main__":
    main()
