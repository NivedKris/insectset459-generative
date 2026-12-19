"""
Build the v2 dataset from raw audio: one canonical path, no hidden normalisation.

  raw audio ─► mono 48 kHz ─► 5 s windows, 50% overlap (canonical rule below)
            ─► log-mel power, 128 bands, 0–24 kHz, n_fft 4096 / hop 1024  (NOT normalised)
            ─► data/v2/{train,validation,test}_logmel.npy  float16 (N, 1, 128, 235)
               data/v2/{split}_index.csv   one row per chunk (recording, recordist, activity…)
               data/v2/species.csv         per species: counts, genus, both tier schemes
               data/v2/norm_stats.json     per-mel-bin mean/std over TRAIN chunks

Normalisation is applied at load time (spl.data.dataset), so "per-chunk z" vs "global" is a
measured choice (GPU_PLAN B1), not something baked into the cache.

Windowing rule: clips < 5 s are reflect-padded (zero-padded if shorter than half a window);
longer clips are cut every 2.5 s, and a final window aligned to the end is added when ≥ 1 s of
audio would otherwise be dropped.

Usage:  python -m spl.data.build --workers 32
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torchaudio
import torchaudio.transforms as T
from tqdm import tqdm

SR = 48_000
WIN_S, OVERLAP = 5.0, 0.5
N_FFT, HOP, N_MELS = 4096, 1024, 128
LOG_EPS = 1e-5
DB = 10.0 / np.log(10.0)            # natural-log power → dB

ANNOTATION = "data/insectset459/metadata/InsectSet459_Train_Val_Test_Annotation.csv"
AUDIO_DIR = "data/insectset459/raw_audio"
OUT = "data/v2"
CACHE = os.path.join(OUT, "cache")
SPLITS = {"Train": "train", "Validation": "validation", "Test": "test"}


# ── audio ────────────────────────────────────────────────────────────────────────────────
def load_mono(path: str) -> tuple[torch.Tensor, int]:
    try:
        wav, sr = torchaudio.load(path)
    except Exception:
        import librosa
        a, sr = librosa.load(path, sr=None, mono=True)
        wav = torch.from_numpy(a).unsqueeze(0)
    src_sr = int(sr)
    wav = wav.float().mean(0)
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    return wav, src_sr


def windows(wav: torch.Tensor) -> torch.Tensor:
    n = int(WIN_S * SR)
    total = wav.shape[0]
    if total < n:
        pad = n - total
        mode = "reflect" if 1 < total and pad < total else "constant"
        return torch.nn.functional.pad(wav.view(1, 1, -1), (0, pad), mode=mode).view(1, n)
    stride = int(n * (1 - OVERLAP))
    starts = list(range(0, total - n + 1, stride))
    w = [wav[s:s + n] for s in starts]
    if total - (starts[-1] + n) >= SR:          # ≥ 1 s left over → add end-aligned window
        w.append(wav[-n:])
    return torch.stack(w)


_MEL = None


def _mel():
    global _MEL
    if _MEL is None:
        torch.set_num_threads(1)
        _MEL = T.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, win_length=N_FFT, hop_length=HOP,
                                n_mels=N_MELS, f_min=0.0, f_max=SR / 2, power=2.0)
    return _MEL


def _process(args):
    fname, path = args
    out = os.path.join(CACHE, os.path.splitext(fname)[0] + ".pt")
    try:
        wav, src_sr = load_mono(path)
        dur = wav.shape[0] / SR
        if not os.path.exists(out):
            with torch.no_grad():
                spec = torch.log(_mel()(windows(wav)) + LOG_EPS).unsqueeze(1).half()
            torch.save(spec, out)
        n = torch.load(out, mmap=True, weights_only=True).shape[0]
        return fname, n, dur, src_sr, ""
    except Exception as e:                      # reported, never swallowed
        return fname, 0, 0.0, 0, f"{type(e).__name__}: {e}"


# ── metadata ─────────────────────────────────────────────────────────────────────────────
def annotation() -> pd.DataFrame:
    df = pd.read_csv(ANNOTATION)
    species = sorted(df["species_name"].unique())
    genera = sorted({s.split("_")[0] for s in species})
    df["class_id"] = df["species_name"].map({s: i for i, s in enumerate(species)})
    df["genus"] = df["species_name"].str.split("_").str[0]
    df["genus_id"] = df["genus"].map({g: i for i, g in enumerate(genera)})
    # continuity with v1 checkpoints: class ids must equal the v1 derived mapping
    v1 = pd.read_csv("data/insectset459/derived/train.csv")[["species_name", "class_id"]].drop_duplicates()
    assert (v1.set_index("species_name")["class_id"]
            == df.drop_duplicates("species_name").set_index("species_name")["class_id"].loc[v1.species_name]).all()
    return df


def activity(spec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per chunk: mean level (dB) and within-chunk contrast = p95 − p20 of frame energy (dB)."""
    frame = np.log(np.exp(spec.astype(np.float32)).sum(axis=2) + LOG_EPS)[:, 0, :] * DB  # (n, frames)
    return frame.mean(1), np.percentile(frame, 95, axis=1) - np.percentile(frame, 20, axis=1)


def pack(df: pd.DataFrame, info: pd.DataFrame, subset: str) -> pd.DataFrame:
    d = df[df["subset"] == subset].merge(info, on="file_name", how="left")
    bad = d[d["n_windows"].fillna(0) == 0]
    if len(bad):
        raise RuntimeError(f"{subset}: {len(bad)} recordings failed, e.g. {bad.file_name.head(3).tolist()}")
    n_total = int(d["n_windows"].sum())
    path = os.path.join(OUT, f"{SPLITS[subset]}_logmel.npy")
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n_total, 1, N_MELS, 235))
    rows, pos = [], 0
    for rec_idx, r in enumerate(tqdm(d.itertuples(), total=len(d), desc=f"pack {subset}")):
        x = torch.load(os.path.join(CACHE, os.path.splitext(r.file_name)[0] + ".pt"), weights_only=True).numpy()
        assert x.shape[1:] == (1, N_MELS, 235), x.shape
        n = len(x)
        arr[pos:pos + n] = x
        lv, ct = activity(x)
        for c in range(n):
            rows.append((pos + c, r.file_name, rec_idx, r.species_name, r.class_id, r.genus_id, c, n,
                         r.contributor, r.observation, r.source_sr, round(r.duration, 3),
                         float(lv[c]), float(ct[c])))
        pos += n
    arr.flush()
    idx = pd.DataFrame(rows, columns=["row", "file_name", "recording_idx", "species_name", "class_id",
                                      "genus_id", "chunk_idx", "n_chunks_file", "contributor",
                                      "observation", "source_sr", "duration_s", "level_db", "contrast_db"])
    idx.to_csv(os.path.join(OUT, f"{SPLITS[subset]}_index.csv"), index=False)
    print(f"[build] {subset}: {len(d)} recordings → {n_total} chunks ({os.path.getsize(path)/1e9:.2f} GB)")
    return idx


def norm_stats() -> dict:
    arr = np.load(os.path.join(OUT, "train_logmel.npy"), mmap_mode="r")
    s = np.zeros(N_MELS); s2 = np.zeros(N_MELS); n = 0
    for i in range(0, len(arr), 4096):
        x = arr[i:i + 4096, 0].astype(np.float64)          # (b, mels, frames)
        s += x.sum((0, 2)); s2 += (x ** 2).sum((0, 2)); n += x.shape[0] * x.shape[2]
    mean = s / n
    std = np.sqrt(s2 / n - mean ** 2)
    stats = {"per_bin_mean": mean.tolist(), "per_bin_std": std.tolist(),
             "scalar_mean": float(mean.mean()), "scalar_std": float(np.sqrt((s2.sum() / (n * N_MELS)) - mean.mean() ** 2)),
             "n_frames": int(n)}
    json.dump(stats, open(os.path.join(OUT, "norm_stats.json"), "w"), indent=1)
    return stats


def species_table(df: pd.DataFrame, idx: dict) -> pd.DataFrame:
    tr = idx["Train"]
    sp = df.drop_duplicates("species_name")[["class_id", "species_name", "genus", "genus_id"]].set_index("class_id").sort_index()
    sp["n_train_rec"] = tr.groupby("class_id")["recording_idx"].nunique()
    sp["n_train_chunks"] = tr.groupby("class_id").size()
    sp["n_val_rec"] = idx["Validation"].groupby("class_id")["recording_idx"].nunique()
    sp["n_test_rec"] = idx["Test"].groupby("class_id")["recording_idx"].nunique()
    c = sp["n_train_chunks"]
    rule = lambda n: np.select([n <= 118, n <= 250, n <= 600], ["T4", "T3", "T2"], "T1")
    # tier_v1: EXACTLY the submitted paper's tier membership (v1 chunk counts, thresholds 118/250/600),
    # so every v2 number is comparable with the v1 paper and the reviews. tier_v2: same thresholds on
    # the v2 chunk counts (v2 keeps end-aligned final windows, ≈5% more chunks), reported as robustness.
    v1 = pd.read_csv("data/packed/species_counts.csv").set_index("class_id")["n_train_chunks"]
    sp["n_train_chunks_v1"] = v1
    sp["tier_v1"] = rule(v1.loc[sp.index].to_numpy())
    sp["tier_v2"] = rule(c.to_numpy())
    rank = c.rank(method="first", ascending=False)
    sp["tier_q"] = pd.qcut(rank, 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str)          # equal-size quartiles
    sp.reset_index().to_csv(os.path.join(OUT, "species.csv"), index=False)
    return sp


def recordist_flags(idx: dict) -> None:
    """Flag val/test chunks whose (species, recordist) pair also occurs in train."""
    seen = set(map(tuple, idx["Train"][["class_id", "contributor"]].astype(str).values))
    for subset in ("Validation", "Test"):
        d = idx[subset]
        d["recordist_in_train"] = [tuple(p) in seen for p in d[["class_id", "contributor"]].astype(str).values]
        d.to_csv(os.path.join(OUT, f"{SPLITS[subset]}_index.csv"), index=False)
        print(f"[build] {subset}: {100*d['recordist_in_train'].mean():.1f}% of chunks share species+recordist with train")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    df = annotation()
    files = {}
    for root, _, names in os.walk(AUDIO_DIR):
        for n in names:
            files[n] = os.path.join(root, n)
    missing = sorted(set(df.file_name) - set(files))
    assert not missing, f"{len(missing)} annotated files not on disk, e.g. {missing[:3]}"
    tasks = [(f, files[f]) for f in df.file_name]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(tqdm(ex.map(_process, tasks, chunksize=32), total=len(tasks), desc="decode"))
    info = pd.DataFrame(res, columns=["file_name", "n_windows", "duration", "source_sr", "error"])
    errs = info[info.error != ""]
    for r in errs.itertuples():
        print(f"[build] FAILED {r.file_name}: {r.error}")
    assert errs.empty, f"{len(errs)} files failed to decode"
    idx = {s: pack(df, info, s) for s in SPLITS}
    stats = norm_stats()
    print(f"[build] train log-mel mean {stats['scalar_mean']:.3f}, std {stats['scalar_std']:.3f}")
    sp = species_table(df, idx)
    print(sp.groupby("tier_v1").size().to_dict(), sp.groupby("tier_q")["n_train_chunks"].agg(["min", "max"]).to_dict())
    recordist_flags(idx)
    for f in ("test_logmel.npy", "test_index.csv"):            # sealed until FREEZE
        os.chmod(os.path.join(OUT, f), 0o444)


if __name__ == "__main__":
    main()
