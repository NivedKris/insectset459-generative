"""
Label-free embeddings → kNN judge (J3) and memorisation check (WS2d).

  # 1) embed sources with the SSL encoder (writes <src>__<tag>.emb.npy)
  python -m spl.eval.knn embed --encoder checkpoints/v2/judges/ssl_byol_s0.pt --tag ssl_s0 \
      --sources real:train real:validation syn:data/v2/syn/otcfm_s0_k0.npz
  # 2) kNN judge: votes of the k nearest TRAIN chunks (cosine) → <src>__knn_ssl_s0.logits.npy
  python -m spl.eval.knn judge --tag ssl_s0 --sources real_validation syn_otcfm_s0_k0 --k 10
  # 3) memorisation: distance from each sample to its nearest train chunk, vs the same for real
  #    held-out Validation chunks; "near copy" = closer than the 1st percentile of real→train
  python -m spl.eval.knn memo --tag ssl_s0 --syn syn_otcfm_s0_k0 --name otcfm_s0

The train reference excludes nothing: a synthetic sample that copies a train chunk is exactly
what the memorisation check must catch. Logits files are vote fractions (+1e-6, log), so
identity.py treats the kNN judge like any other judge.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from spl.common import RESULTS, device
from spl.data.dataset import Normaliser, n_classes
from spl.eval.judge import load_source
from spl.ssl.train import Encoder

PS = f"{RESULTS}/per_sample"


def load_encoder(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck.get("kind") == "ssl", path
    enc = Encoder(ck["arch"], pretrained=False)
    enc.load_state_dict(ck["state_dict"])
    return enc.to(dev).eval(), ck


@torch.no_grad()
def embed(args):
    dev = device()
    enc, ck = load_encoder(args.encoder, dev)
    norm = Normaliser(ck["norm_mode"])
    for src in args.sources:
        stag, bank, meta = load_source(src)
        meta.to_csv(f"{PS}/{stag}.meta.csv", index=False)
        out = []
        for x, _, _ in bank.batches(512, None, dev, norm, drop_last=False):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(enc(x).float().cpu())
        np.save(f"{PS}/{stag}__{args.tag}.emb.npy", torch.cat(out).numpy().astype(np.float16))
        print(f"[knn] embedded {stag}: {sum(len(o) for o in out)}")


def _nn(q, ref, k, dev, bs=2048):
    R = F.normalize(torch.as_tensor(ref, device=dev).float(), dim=1)
    sims, idxs = [], []
    for s in range(0, len(q), bs):
        Q = F.normalize(torch.as_tensor(q[s:s + bs], device=dev).float(), dim=1)
        v, i = (Q @ R.T).topk(k, dim=1)
        sims.append(v.cpu()); idxs.append(i.cpu())
    return torch.cat(sims).numpy(), torch.cat(idxs).numpy()


def judge(args):
    dev = device()
    ref = np.load(f"{PS}/real_train__{args.tag}.emb.npy")
    y_ref = pd.read_csv(f"{PS}/real_train.meta.csv", usecols=["class_id"]).class_id.to_numpy()
    for s in args.sources:
        q = np.load(f"{PS}/{s}__{args.tag}.emb.npy")
        sim, idx = _nn(q, ref, args.k, dev)
        votes = np.zeros((len(q), n_classes()), np.float32)
        np.add.at(votes, (np.repeat(np.arange(len(q)), args.k), y_ref[idx].ravel()), np.exp(sim.ravel() / 0.07))
        votes /= votes.sum(1, keepdims=True)
        np.save(f"{PS}/{s}__knn_{args.tag}.logits.npy", np.log(votes + 1e-6).astype(np.float16))
        y = pd.read_csv(f"{PS}/{s}.meta.csv", usecols=["class_id"]).class_id.to_numpy()
        print(f"[knn] {s}: top-1 = {(votes.argmax(1) == y).mean():.4f}")


def memo(args):
    dev = device()
    ref = np.load(f"{PS}/real_train__{args.tag}.emb.npy")
    d_real, _ = _nn(np.load(f"{PS}/real_validation__{args.tag}.emb.npy"), ref, 1, dev)
    d_syn, idx = _nn(np.load(f"{PS}/{args.syn}__{args.tag}.emb.npy"), ref, 1, dev)
    d_real, d_syn = 1 - d_real[:, 0], 1 - d_syn[:, 0]                    # cosine distance
    thr = float(np.percentile(d_real, 1))
    ms = pd.read_csv(f"{PS}/{args.syn}.meta.csv")
    near = d_syn < thr
    res = {"syn": args.syn, "tag": args.tag, "threshold_p1_real": thr,
           "near_copy_rate": float(near.mean()),
           "real_nn_dist_quantiles": np.percentile(d_real, [1, 5, 25, 50]).tolist(),
           "syn_nn_dist_quantiles": np.percentile(d_syn, [1, 5, 25, 50]).tolist()}
    np.save(f"{PS}/{args.syn}__{args.tag}.nn_dist.npy", d_syn.astype(np.float32))
    os.makedirs(f"{RESULTS}/analysis", exist_ok=True)
    json.dump(res, open(f"{RESULTS}/analysis/memo_{args.name}.json", "w"), indent=1)
    print(f"[knn] {args.syn}: near-copy rate {100*res['near_copy_rate']:.2f}% (threshold {thr:.4f})")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("embed"); a.add_argument("--encoder", required=True); a.add_argument("--tag", required=True)
    a.add_argument("--sources", nargs="+", required=True)
    b = sub.add_parser("judge"); b.add_argument("--tag", required=True); b.add_argument("--sources", nargs="+", required=True)
    b.add_argument("--k", type=int, default=10)
    c = sub.add_parser("memo"); c.add_argument("--tag", required=True); c.add_argument("--syn", required=True)
    c.add_argument("--name", required=True)
    args = ap.parse_args()
    {"embed": embed, "judge": judge, "memo": memo}[args.cmd](args)


if __name__ == "__main__":
    main()
