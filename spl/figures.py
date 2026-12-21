"""
Paper figures for v2, drawn only from paper/v2/numbers.json (written by spl.report) and
results/v2/analysis/downstream_*.json, so no number in a figure is typed by hand.

  python -m spl.figures            # → paper/v2/figs/fig{1,2,3}.pdf (+ .png previews)

fig1  identity vs. utility: rSIPR (EffNetV2-S judge s0) and CAS recording F1, by frequency tier
fig2  scarcity: rSIPR change, n = 10 recordings minus full data, under three training regimes
fig3  downstream: rare-tier (T4) recording F1 minus SpecAugment, with 95% CIs
fig4  partial-noise round trip: texture vs identity, true and wrong conditioning label
supp_spectrograms  real vs generated log-mel examples, one Tier-1 and one Tier-4 species (supplementary)
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = "paper/v2/figs"
N = json.load(open("paper/v2/numbers.json"))["numbers"]
TIERS = ["T1", "T2", "T3", "T4"]
# validated categorical order (dataviz palette, light): blue, orange, aqua, yellow, magenta
C = {"otcfm": "#257de0", "diffusion": "#f47230", "long_diffusion": "#00b894", "gan": "#f2a600", "cvae": "#ee7fac",
     "bala05_diffusion": "#ee7fac", "bala0_diffusion": "#f2a600"}
LABEL = {"otcfm": "OT-CFM", "diffusion": "Diffusion", "long_diffusion": "Diffusion 4×", "gan": "GAN", "cvae": "CVAE",
         "bala05_diffusion": "Diff., √-balanced", "bala0_diffusion": "Diff., uniform"}
MARK = {"otcfm": "o", "diffusion": "s", "long_diffusion": "D", "gan": "^", "cvae": "v", "bala05_diffusion": "v", "bala0_diffusion": "^"}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "axes.axisbelow": True, "lines.linewidth": 1.2, "pdf.fonttype": 42,
})


def num(key):
    v = N.get(key)
    return float(v) if v not in (None, "") else np.nan


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def fig1():
    fams = ["otcfm", "diffusion", "long_diffusion", "bala05_diffusion", "bala0_diffusion"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.85), sharex=True)
    x = np.arange(4)
    for f in fams:
        seeds = [f"{f}_s{s}_k0" for s in range(3)]
        r = np.array([[num(f"id.{t}.effv2s_s0.all.{tier}.rsipr") for tier in TIERS] for t in seeds])
        m = np.nanmean(r, 0)
        a.plot(x, m, color=C[f], marker=MARK[f], ms=3.5, label=LABEL[f])
        a.fill_between(x, np.nanmin(r, 0), np.nanmax(r, 0), color=C[f], alpha=0.15, lw=0)
        cas = [num(f"cas.cas_{f}.{tier}") for tier in TIERS]
        b.plot(x, cas, color=C[f], marker=MARK[f], ms=3.5)
    a.axhline(1, color=INK2, lw=0.8, ls="--", label="real (rSIPR = 1)")
    b.plot(x, [num(f"cas.real50.{tier}") for tier in TIERS], color=INK2, ls="--", marker="x", ms=3.5)
    b.text(0, num("cas.real50.T1") + 0.03, "real, 50/class", color=INK2, fontsize=6, va="bottom")
    a.set_ylabel("rSIPR (identity)")
    b.set_ylabel("CAS recording F1 (utility)")
    for ax, t in ((a, "(a)"), (b, "(b)")):
        ax.set_xticks(x, ["T1\ncommon", "T2", "T3", "T4\nrare"])
        ax.set_title(t, loc="left", color=INK)
    a.set_ylim(bottom=0); b.set_ylim(0, 0.8)
    fig.legend(*a.get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.17), handlelength=1.5, columnspacing=0.8)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig1_identity_vs_utility")


def fig2():
    regimes = [("main", "1×, natural sampling\n(H2, preregistered)"),
               ("exposure", "1×, exposure matched\n(exploratory)"), ("long", "4×, natural sampling\n(exploratory)")]
    judges = [("effv2s_s0", "EffNetV2-S", "o"), ("convnext_t_s0", "ConvNeXt-T", "s"), ("knn_ssl_s0", "SSL kNN", "D")]
    jc = ["#257de0", "#f47230", "#00b894"]
    fig, ax = plt.subplots(figsize=(3.5, 1.75))
    for i, (reg, _) in enumerate(regimes):
        for j, (jn, jl, mk) in enumerate(judges):
            k = f"scar.{reg}.{jn}.n10"
            d, lo, hi = num(k + ".diff"), num(k + ".lo"), num(k + ".hi")
            y = i + (j - 1) * 0.22
            ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt=mk, color=jc[j], ms=3.5, elinewidth=1, capsize=0,
                        label=jl if i == 0 else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(3), [r[1] for r in regimes])
    ax.invert_yaxis()
    ax.set_xlabel("rSIPR, n = 10 recordings − full data (36 species, 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False, handletextpad=0.2)
    ax.set_xlim(-1.0, 0.6)
    fig.tight_layout()
    save(fig, "fig2_scarcity")


def fig3():
    def load(name):
        p = f"results/v2/analysis/downstream_{name}.json"
        return json.load(open(p))["comparisons"]["specaug"] if os.path.exists(p) else {}
    split = {"validation": (load("G2_T4_validation"), load("G2L_T4_validation")),
             "test": (load("G2_T4_test"), load("G2L_T4_test"))}
    extra = {"OT-CFM + soft": ("G2O_T4_validation", "G2O:gen_soft_d0.25"),
             "uniform diffusion + soft": ("G2B_T4_validation", "G2B:gen_soft_d0.25")}
    base = [("mixup", "mixup"), ("noise mixing", "noisemix"), ("cRT", "crt"), ("logit adjustment", "logitadj"),
            ("no augmentation", "raw"), ("class-balanced sampling", "balanced")]
    gen = [("soft", "soft_d0.25"), ("unfiltered", "random_d0.25"), ("hard top-1", "hard_top1_d0.25")]
    names = [n for n, _ in base] + [f"diffusion + {n}" for n, _ in gen] + [f"diffusion 4× + {n}" for n, _ in gen]
    names += [n for n, (f, _) in extra.items() if load(f)]

    def get(sp, i):
        if names[i] in extra:
            f, key = extra[names[i]]
            return load(f).get(key) if sp == "validation" else None
        g2, g2l = split[sp]
        if i < len(base):
            return g2.get(base[i][1])
        k = i - len(base)
        return g2.get(f"gen_{gen[k][1]}") if k < 3 else g2l.get(f"G2L:gen_{gen[k - 3][1]}")
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    style = {"test": dict(fmt="o", ms=3.6, off=-0.17, mfc=None), "validation": dict(fmt="o", ms=3.2, off=0.17, mfc="white")}
    for sp in ("validation", "test"):
        st = style[sp]
        for i, n in enumerate(names):
            v = get(sp, i)
            if not v:
                continue
            col = (C["long_diffusion"] if "4×" in n else C["otcfm"] if n.startswith("OT-CFM") else C["gan"] if n.startswith("uniform")
                   else C["diffusion"] if n.startswith("diffusion") else INK2)
            lo, hi = v["ci95"]
            ax.errorbar(v["mean_diff"], i + st["off"], xerr=[[v["mean_diff"] - lo], [hi - v["mean_diff"]]], fmt=st["fmt"],
                        color=col, mfc=st["mfc"] or col, ms=st["ms"], elinewidth=1, capsize=0,
                        label=sp if i == 0 else None)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("T4 recording F1 − SpecAugment (95% CI)")
    ax.set_xticks([-0.06, -0.03, 0, 0.03, 0.06])
    leg = ax.legend(loc="upper left", fontsize=6.5, frameon=False, handletextpad=0.2)
    for h in leg.legend_handles:
        h.set_color(INK2)
    fig.tight_layout()
    save(fig, "fig3_downstream")


def fig4():
    from matplotlib.lines import Line2D
    T = ["0.1", "0.3", "0.5", "0.7", "0.9"]
    x = [float(t) for t in T]
    tc = {"T1": "#257de0", "T4": "#f47230"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.85), sharey=True)
    for fam, ls, mk in (("diffusion", "-", "s"), ("otcfm", "--", "o")):
        for t in ("T1", "T4"):
            y = [num(f"rt.rt_{fam}_s0_true.effv2s_s0.{t}.t{k}.ok_true") for k in T]
            a.plot(x, y, ls=ls, marker=mk, ms=2.6, color=tc[t])
    for t in ("T1", "T4"):
        a.axhline(num(f"rt.rt_diffusion_s0_true.effv2s_s0.{t}.t0.9.real_ok"), color=tc[t], lw=0.8, ls=":")
    a.text(0.1, 0.80, "Tier 1", color=tc["T1"], fontsize=6.5)
    a.text(0.1, 0.17, "Tier 4", color=tc["T4"], fontsize=6.5)
    a.legend([Line2D([], [], color=INK2, ls="-", marker="s", ms=2.6), Line2D([], [], color=INK2, ls="--", marker="o", ms=2.6),
              Line2D([], [], color=INK2, ls=":")], ["diffusion", "OT-CFM", "real chunk"],
             loc="lower right", frameon=False, fontsize=5.6, handlelength=2.0)
    a.set_title("(a) true label", loc="left")
    a.set_ylabel("judge agreement")
    for t in ("T1", "T4"):
        b.plot(x, [num(f"rt.rt_diffusion_s0_shuffled.effv2s_s0.{t}.t{k}.ok_true") for k in T], "-", marker="s", ms=2.6, color=tc[t])
        b.plot(x, [num(f"rt.rt_diffusion_s0_shuffled.effv2s_s0.{t}.t{k}.ok_cond") for k in T], ":", marker="x", ms=3, color=tc[t])
    b.text(0.52, 0.45, "Tier 1", color=tc["T1"], fontsize=6.5)
    b.text(0.62, 0.25, "Tier 4", color=tc["T4"], fontsize=6.5)
    b.legend([Line2D([], [], color=INK2, ls="-", marker="s", ms=2.6), Line2D([], [], color=INK2, ls=":", marker="x", ms=3)],
             ["source class", "conditioning label"], loc="upper left", frameon=False, fontsize=5.6, handlelength=2.0)
    b.set_title("(b) wrong label, diffusion", loc="left")
    for ax in (a, b):
        ax.set_xticks([0.1, 0.5, 0.9])
        ax.set_ylim(0, 0.9)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    fig.supxlabel("fraction of the real chunk kept", fontsize=7.5, y=0.02)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig4_roundtrip")

def supp_spectrograms():
    """Species rule (fixed): in Tier 1 and Tier 4, the species whose diffusion seed-0 SIPR (EfficientNet s0) is
    closest to its tier's median. Real: the validation chunk of that species with the highest mean level.
    Generated: the first sample of that species in cache k0 of each model. All shown in model (normalised) space."""
    import pandas as pd
    import torch
    from spl.data.dataset import Normaliser, Split, select_rows
    PS = "results/v2/per_sample"
    sp = pd.read_csv("data/v2/species.csv").set_index("class_id")
    m = pd.read_csv(f"{PS}/syn_diffusion_s0_k0.meta.csv")
    pred = np.load(f"{PS}/syn_diffusion_s0_k0__effv2s_s0.logits.npy").argmax(1)
    sipr = pd.Series(pred == m.class_id.to_numpy()).groupby(m.class_id.to_numpy()).mean()
    chosen = {}
    for t in ("T1", "T4"):
        s_t = sipr[sp.tier_v1.reindex(sipr.index) == t]
        chosen[t] = int((s_t - s_t.median()).abs().idxmin())
    srcs = [("real", None), ("OT-CFM", "otcfm_s0_k0"), ("diffusion", "diffusion_s0_k0"), ("diffusion 4×", "long_diffusion_s0_k0")]
    norm = Normaliser(json.load(open("configs/decisions.json"))["b1"]["norm"])
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 2.9), sharex=True, sharey=True)
    for r, (t, c) in enumerate(chosen.items()):
        rows = select_rows("validation", [c])
        real = Split("validation", rows)
        xr = real.x.float()
        k = int(xr.mean(dim=(1, 2, 3)).argmax())
        for j, (name, tag) in enumerate(srcs):
            if tag is None:
                img = norm(xr[k:k + 1])[0, 0].numpy()
            else:
                z = np.load(f"data/v2/syn/{tag}.npz")
                i = int(np.nonzero(z["y"] == c)[0][0])
                img = z["x"][i, 0].astype(np.float32)
            ax = axes[r, j]
            ax.imshow(img, origin="lower", aspect="auto", cmap="magma", vmin=-2.5, vmax=3.0, extent=[0, 5, 0, 128])
            ax.grid(False)
            if r == 0:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel("mel band")
                ax.text(0.1, 6, "Tier {}: {}. {}".format(t[1], *(lambda g: (g[0][0], g[1]))(sp.loc[c, "species_name"].split("_"))), color="white", fontsize=6.5,
                        style="italic", va="bottom")
    for ax in axes[1]:
        ax.set_xlabel("time (s)")
    fig.tight_layout(h_pad=0.4, w_pad=0.3)
    save(fig, "supp_spectrograms")
    json.dump({t: {"class_id": c, "species": sp.loc[c, "species_name"], "sipr_diffusion_s0": float(sipr[c])}
               for t, c in chosen.items()}, open(f"{OUT}/supp_spectrograms.json", "w"), indent=1)


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4()
    if "--supp" in __import__("sys").argv:
        supp_spectrograms()
    print(f"[figures] written to {OUT}/")
