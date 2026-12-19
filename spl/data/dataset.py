"""
In-memory data access for every v2 job.

Bank        — a set of spectrograms + labels + per-sample loss weights, held in (pinned) RAM.
              Real banks hold raw log-mel and are normalised on the GPU at batch time;
              synthetic banks hold model-space samples (already normalised) and are passed through.
load_split  — read a packed split, optionally restricted (species subset, nested max-recordings).
Normaliser  — "chunk" (z-score per chunk, v1 convention) or "global" (per-mel-bin train stats).

    norm = Normaliser("global")
    bank = load_split("train").bank()
    for x, y, w in bank.batches(64, rng, dev, norm):   # x float32 (B,1,128,235) normalised
"""
import json
import os
from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np
import pandas as pd
import torch

from spl.common import DATA, assert_test_allowed
EPS = 1e-6


class Normaliser:
    def __init__(self, mode: str, stats_path: str = os.path.join(DATA, "norm_stats.json")):
        assert mode in ("chunk", "global"), mode
        self.mode = mode
        if mode == "global":
            s = json.load(open(stats_path))
            self.mean = torch.tensor(s["per_bin_mean"], dtype=torch.float32).view(1, 1, -1, 1)
            self.std = torch.tensor(s["per_bin_std"], dtype=torch.float32).view(1, 1, -1, 1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if self.mode == "chunk":
            m = x.mean(dim=(-2, -1), keepdim=True)
            s = x.std(dim=(-2, -1), keepdim=True)
            return (x - m) / (s + EPS)
        return (x - self.mean.to(x.device)) / (self.std.to(x.device) + EPS)

    def config(self) -> dict:
        return {"mode": self.mode}


@dataclass
class Bank:
    x: torch.Tensor                       # (N,1,128,235) float16, CPU
    y: torch.Tensor                       # (N,) long
    w: torch.Tensor                       # (N,) float32 loss weights
    normalised: bool                      # True for synthetic (model-space) samples
    meta: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __len__(self) -> int:
        return len(self.y)

    @staticmethod
    def concat(banks: list["Bank"]) -> "MixedBank":
        return MixedBank([b for b in banks if len(b)])

    def batches(self, *args, **kwargs):
        return MixedBank([self]).batches(*args, **kwargs)


class MixedBank:
    """Several banks treated as one index space; normalisation applied per source."""

    def __init__(self, banks: list[Bank]):
        self.banks = banks
        self.offsets = np.cumsum([0] + [len(b) for b in banks])
        self.y = torch.cat([b.y for b in banks])
        self.w = torch.cat([b.w for b in banks])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def gather(self, idx: np.ndarray, dev, norm: Normaliser) -> torch.Tensor:
        out = torch.empty((len(idx), 1, 128, 235), dtype=torch.float32, device=dev)
        for k, b in enumerate(self.banks):
            sel = np.nonzero((idx >= self.offsets[k]) & (idx < self.offsets[k + 1]))[0]
            if len(sel) == 0:
                continue
            xs = b.x[torch.from_numpy(idx[sel] - self.offsets[k])].to(dev, non_blocking=True)
            # Synthetic samples are already in model space. In "chunk" mode we still re-apply the
            # (idempotent) per-chunk z-score, so a judge never sees mean/std differences that
            # real chunks cannot have; "global" mode cannot be re-applied.
            out[torch.from_numpy(sel).to(dev)] = norm(xs) if (not b.normalised or norm.mode == "chunk") else xs.float()
        return out

    def batches(self, bs: int, rng: Optional[np.random.Generator], dev, norm: Normaliser,
                sample_p: Optional[np.ndarray] = None, drop_last: bool = True,
                rows: Optional[np.ndarray] = None
                ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """rows: restrict this epoch to these indices (shuffled, without replacement).
        sample_p: draw len(rows or all) indices WITH replacement in proportion to sample_p."""
        pool = np.arange(len(self)) if rows is None else np.asarray(rows)
        if rng is None:
            order = pool
        elif sample_p is not None:
            p = sample_p[pool]
            order = rng.choice(pool, size=len(pool), replace=True, p=p / p.sum())
        else:
            order = rng.permutation(pool)
        n = len(order)
        stop = n - n % bs if (drop_last and rng is not None) else n
        for s in range(0, stop, bs):
            idx = order[s:s + bs]
            t = torch.from_numpy(idx)
            yield self.gather(idx, dev, norm), self.y[t].to(dev), self.w[t].to(dev)


class Split:
    def __init__(self, name: str, rows: Optional[np.ndarray] = None, in_memory: bool = True):
        assert name in ("train", "validation", "test"), name
        if name == "test":
            assert_test_allowed()
        self.name = name
        idx = pd.read_csv(os.path.join(DATA, f"{name}_index.csv"))
        arr = np.load(os.path.join(DATA, f"{name}_logmel.npy"), mmap_mode="r")
        if rows is not None:
            rows = np.sort(np.asarray(rows))
            idx = idx.iloc[rows].reset_index(drop=True)
            arr = np.asarray(arr[rows])               # plain in-RAM copy of the subset
        self.index = idx
        self._arr = arr
        self.in_memory = in_memory
        self._x = None

    @property
    def x(self) -> torch.Tensor:
        """Full splits stay memory-mapped, so concurrent jobs share one copy via the OS page
        cache; restricted subsets (already copied by arr[rows]) are pinned in RAM."""
        if self._x is None:
            if isinstance(self._arr, np.memmap) or not self.in_memory:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    self._x = torch.from_numpy(self._arr)
            else:
                t = torch.from_numpy(np.ascontiguousarray(self._arr))
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    pass
                self._x = t
        return self._x

    def bank(self, weights: Optional[np.ndarray] = None) -> Bank:
        y = torch.as_tensor(self.index["class_id"].to_numpy(), dtype=torch.long)
        w = torch.ones(len(y)) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
        return Bank(self.x, y, w, normalised=False, meta=self.index)


def species() -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA, "species.csv")).set_index("class_id")


def n_classes() -> int:
    return len(species())


def select_rows(split: str, classes: Optional[list[int]] = None,
                max_recordings: Optional[dict[int, int]] = None, seed: int = 0) -> np.ndarray:
    """Row indices for a restricted split.

    max_recordings: {class_id: n} keeps the first n recordings of a fixed per-species random
    order (seeded), so subsets are NESTED: n=10 ⊂ n=30 ⊂ n=100. Species not in the dict keep all.
    """
    idx = pd.read_csv(os.path.join(DATA, f"{split}_index.csv"), usecols=["row", "class_id", "recording_idx"])
    keep = np.ones(len(idx), bool)
    if classes is not None:
        keep &= idx["class_id"].isin(classes).to_numpy()
    if max_recordings:
        rng = np.random.default_rng(seed)
        allowed = set()
        for cid, n in max_recordings.items():
            recs = np.sort(idx.loc[idx.class_id == cid, "recording_idx"].unique())
            allowed.update(rng.permutation(recs)[:n].tolist() if n < len(recs) else recs.tolist())
        limited = idx["class_id"].isin(list(max_recordings)).to_numpy()
        keep &= ~limited | idx["recording_idx"].isin(allowed).to_numpy()
    return idx.loc[keep, "row"].to_numpy()


def synthetic_bank(path: str, weights: Optional[np.ndarray] = None,
                   keep: Optional[np.ndarray] = None) -> Bank:
    """Load a v2 synthetic cache written by spl.gen.sample (npz: x float16, y, plus meta csv)."""
    z = np.load(path)
    meta = pd.read_csv(path.replace(".npz", ".meta.csv"))
    x, y = z["x"], z["y"].astype(np.int64)
    w = np.ones(len(y), np.float32) if weights is None else weights.astype(np.float32)
    if keep is not None:
        x, y, w, meta = x[keep], y[keep], w[keep], meta[keep].reset_index(drop=True)
    return Bank(torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(y), torch.from_numpy(w),
                normalised=True, meta=meta)


def match_exposure(rows: np.ndarray, full_rows: np.ndarray, class_of: np.ndarray, seed: int = 0) -> np.ndarray:
    """Repeat the rows of every class reduced below its full size so that it has exactly as many rows
    (hence as many training exposures per epoch) as in full_rows; unreduced classes are untouched."""
    rng = np.random.default_rng(seed)
    out = []
    full_n = np.bincount(class_of[full_rows], minlength=class_of.max() + 1)
    for c in np.unique(class_of[rows]):
        r = rows[class_of[rows] == c]
        k, rem = divmod(int(full_n[c]), len(r))
        out.append(np.concatenate([np.tile(r, k), rng.choice(r, rem, replace=False)]))
    return np.sort(np.concatenate(out))


def train_classes() -> np.ndarray:
    """class_id of every row of the train split."""
    return pd.read_csv(os.path.join(DATA, "train_index.csv"), usecols=["class_id"]).class_id.to_numpy()
