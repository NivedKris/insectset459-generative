"""Classifier-free acoustic identity check (prereg/DEVIATIONS.md, 2026-12-01, exploratory). CPU only.
  python -m spl.eval.acoustic --name main
"""
import argparse, json, os
import numpy as np
import pandas as pd
from spl.common import DATA, RESULTS
from spl.data.dataset import species

SYN = f"{DATA}/syn"
B = 2000


def feats(x):
    """x: (n, 128, T) raw log-mel → (n, 320)"""
    x = x.astype(np.float32)
    e = x.mean(1)
    e = e - e.mean(1, keepdims=True)
    ps = np.abs(np.fft.rfft(e, axis=1)) ** 2
    edges = np.linspace(1, ps.shape[1], 65).astype(int)
    m = np.stack([np.log(ps[:, a:max(b, a + 1)].mean(1) + 1e-6) for a, b in zip(edges[:-1], edges[1:])], 1)
    m -= m.mean(1, keepdims=True)
    return np.concatenate([x.mean(2), x.std(2), m], 1)


def batched(arr, rows=None, inv=None, bs=2000):
    rows = np.arange(len(arr)) if rows is None else rows
    out = []
    for s in range(0, len(rows), bs):
        x = np.asarray(arr[rows[s:s + bs]]).reshape(-1, 128, arr.shape[-1]).astype(np.float32)
        if inv is not None:
            x = x * inv[1][None, :, None] + inv[0][None, :, None]
        out.append(feats(x))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); a = ap.parse_args()
    st = json.load(open(f"{DATA}/norm_stats.json"))
    inv = (np.array(st["per_bin_mean"], np.float32).ravel(), np.array(st["per_bin_std"], np.float32).ravel() + 1e-6)
    sp = species(); K = len(sp); tier = sp.tier_v1.to_numpy()
    rng = np.random.default_rng(0)
    ti = pd.read_csv(f"{DATA}/train_index.csv", usecols=["class_id"]).class_id.to_numpy()
    rows = np.sort(np.concatenate([rng.permutation(np.where(ti == c)[0])[:300] for c in range(K)]))
    Ft = batched(np.load(f"{DATA}/train_logmel.npy", mmap_mode="r"), rows); yt = ti[rows]
    mu, sd = Ft.mean(0), Ft.std(0) + 1e-6
    w = np.concatenate([np.full(128, 128 ** -.5), np.full(128, 128 ** -.5), np.full(64, 64 ** -.5)])
    z = lambda f: (f - mu) / sd * w
    Ft = z(Ft); C = np.stack([Ft[yt == c].mean(0) for c in range(K)])

    def hits(F, y):
        F = z(F); d = (F ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None] - 2 * F @ C.T
        r = (d < d[np.arange(len(y)), y][:, None]).sum(1)
        return pd.DataFrame({"c": y, "h10": r < 10, "h1": r < 1}).groupby("c").agg(["sum", "count"])

    vi = pd.read_csv(f"{DATA}/validation_index.csv", usecols=["class_id"]).class_id.to_numpy()
    R = hits(batched(np.load(f"{DATA}/validation_logmel.npy", mmap_mode="r")), vi)
    res = {"real_acc": {}, "sources": {}}
    def table(tags, shuffle=False):
        Hs = []
        for t in tags:
            d = np.load(f"{SYN}/{t}.npz"); y = d["y"].astype(int)
            if shuffle: y = np.random.default_rng(1).permutation(y)
            Hs.append(hits(batched(d["x"], inv=inv), y))
        H = sum(h[[(m, f) for m in ("h10", "h1") for f in ("sum", "count")]].reindex(range(K)).fillna(0) for h in Hs)
        out = {}
        for t in ("all", "T1", "T2", "T3", "T4"):
            c = np.array([k for k in range(K) if H.loc[k, ("h10", "count")] > 0 and k in R.index and (t == "all" or tier[k] == t)])
            if len(c) < 5: continue
            o = {"n_species": len(c)}
            for m in ("h10", "h1"):
                n = H.loc[c, (m, "count")].to_numpy(float); k = H.loc[c, (m, "sum")].to_numpy(float)
                acc = (R.loc[c, (m, "sum")] / R.loc[c, (m, "count")]).to_numpy(float)
                g = np.random.default_rng(0); idx = g.integers(0, len(c), (B, len(c)))
                b = k[idx].sum(1) / (n[idx] * acc[idx]).sum(1)
                o[m] = {"syn": k.sum() / n.sum(), "real": (n * acc).sum() / n.sum(), "ratio": k.sum() / (n * acc).sum(),
                        "ci": np.percentile(b, [2.5, 97.5]).tolist()}
            out[t] = o
        return out
    S3 = range(3)
    srcs = {"otcfm": [f"otcfm_s{s}_k0" for s in S3], "diffusion": [f"diffusion_s{s}_k0" for s in S3],
            "diffusion_4x": [f"long_diffusion_s{s}_k0" for s in S3], "scar_full": [f"scar_full_s{s}" for s in S3],
            "scar_n10": [f"scar_n10_s{s}" for s in S3]}
    for k, t in srcs.items():
        res["sources"][k] = table(t)
        print(k, {q: (round(v["h10"]["syn"], 3), round(v["h10"]["real"], 3), round(v["h10"]["ratio"], 2), [round(x, 2) for x in v["h10"]["ci"]]) for q, v in res["sources"][k].items()}, flush=True)
    res["sources"]["shuffled"] = table(["diffusion_s0_k0"], True)
    print("shuffled", {q: (round(v["h10"]["syn"], 3), round(v["h10"]["ratio"], 2)) for q, v in res["sources"]["shuffled"].items()})
    print("top1 ratio", {k: {q: round(v["h1"]["ratio"], 2) for q, v in t.items()} for k, t in res["sources"].items()})
    print("real top1 by tier", {q: round(v["h1"]["real"], 3) for q, v in res["sources"]["diffusion"].items()})
    json.dump(res, open(f"{RESULTS}/analysis/acoustic_{a.name}.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
