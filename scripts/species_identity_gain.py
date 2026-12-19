"""Exploratory (DEVIATIONS 2026-12-12): does a species' synthetic identity predict its downstream gain?"""
import glob, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from spl.eval.cls_metrics import recording_level, per_class_f1

PS = "results/v2/per_sample"
sp = pd.read_csv("data/v2/species.csv").set_index("class_id")
t4 = np.array(sp.index[sp.tier_v1 == "T4"])
K = len(sp)
real = pd.read_csv(f"{PS}/real_validation.meta.csv")
y, rec = real.class_id.to_numpy(), real.recording_idx.to_numpy()

acc = pd.Series(real.class_id.to_numpy() == np.load(f"{PS}/real_validation__effv2s_s0.logits.npy").argmax(1)).groupby(y).mean()
sipr = []
for c in range(3):
    m = pd.read_csv(f"{PS}/syn_bank_diffusion_s{c}.meta.csv")
    p = np.load(f"{PS}/syn_bank_diffusion_s{c}__effv2s_s0.logits.npy").argmax(1)
    sipr.append(pd.Series(p == m.class_id.to_numpy()).groupby(m.class_id.to_numpy()).mean())
sipr = pd.concat(sipr, axis=1).mean(1)

def rec_f1(path):
    _, yr, pr = recording_level(np.load(path).astype(np.float32), rec, y)
    return per_class_f1(yr, pr.argmax(1), K)
gen = np.mean([rec_f1(f) for f in sorted(glob.glob(f"{PS}/G2__gen_soft_d0.25__c*__s*__validation.npy"))], 0)
spec = np.mean([rec_f1(f) for f in sorted(glob.glob(f"{PS}/G2__specaug__c0__s*__validation.npy"))], 0)
n_gen = len(glob.glob(f"{PS}/G2__gen_soft_d0.25__c*__s*__validation.npy")); n_spec = len(glob.glob(f"{PS}/G2__specaug__c0__s*__validation.npy"))

cls = np.array([c for c in t4 if c in sipr.index and (y == c).any()])
df = pd.DataFrame({"sipr": sipr.loc[cls].to_numpy(), "acc": acc.reindex(cls).to_numpy(),
                   "gain": gen[cls] - spec[cls], "n_train": sp.loc[cls, "n_train_chunks"].to_numpy()}, index=cls)
df["rsipr"] = np.where(df.acc > 0, df.sipr / df.acc.where(df.acc > 0), np.nan)

rng = np.random.default_rng(0)
def rho(a, b):
    d = df[[a, b]].dropna(); r = spearmanr(d[a], d[b]).statistic
    bs = []
    for _ in range(10000):
        i = rng.integers(0, len(d), len(d)); bs.append(spearmanr(d[a].to_numpy()[i], d[b].to_numpy()[i]).statistic)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return {"rho": float(r), "ci95": [float(lo), float(hi)], "n": int(len(d))}

out = {"n_gen_runs": n_gen, "n_specaug_runs": n_spec, "n_species": int(len(df)),
       "mean_gain": float(df.gain.mean()),
       "sipr_vs_gain": rho("sipr", "gain"), "rsipr_vs_gain": rho("rsipr", "gain"), "ntrain_vs_gain": rho("n_train", "gain")}
json.dump(out, open("results/v2/analysis/species_identity_gain.json", "w"), indent=1)
print(json.dumps(out, indent=1))
