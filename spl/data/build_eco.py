"""
Stage H0: build the second dataset (EcoSoundSet) in exactly the v2 format, so every v2 job
runs on it unchanged with  SPL_DATA=data/h_eco SPL_RESULTS=results/h_eco SPL_CKPT=checkpoints/h_eco.

Selection (fixed before any model is trained):
  - insect segments only (label_category Orthoptera or Hemiptera), as in InsectSet459;
  - SINGLE-TAXON segments: exactly one biotic label in the 4 s segment (abiotic labels such as
    wind or traffic may co-occur — that is field reality, and it is label-independent);
  - taxa with ≥ 4 train, ≥ 1 validation and ≥ 1 test segments (official EcoSoundSet subsets,
    which are disjoint by recording).
Features: the v2 front end (mono 48 kHz, log-mel power, 128 bands 0–24 kHz, n_fft 4096), with
hop 816 so a 4 s segment gives 235 frames of REAL audio (no padding) and the (1, 128, 235)
shape of every v2 model is kept. One chunk per segment; "recording" = EcoSoundSet recording_id.
Tiers: the InsectSet459 thresholds don't transfer, so tier_v1 = equal-size quartiles of train
segment counts (T1 = most data). Test files are chmod read-only (sealed until FREEZE).

  python -m spl.data.build_eco --workers 32
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
import torchaudio.transforms as T
from tqdm import tqdm

from spl.data.build import LOG_EPS, N_FFT, N_MELS, SR, activity, load_mono

ROOT = "data/ecosoundset"
META = f"{ROOT}/zenodo/meta_official"          # Zenodo 15043893 v1.0 CSVs (match the zip's file names)
OUT = "data/h_eco"
HOP = 816
SEG_S = 4.0
INSECTS = ("Orthoptera", "Hemiptera")
NON_BIOTIC = ("Geophony", "Anthropophony")
SPLITS = {"train": "train", "val": "validation", "test": "test"}
_MEL = None


def _mel():
    global _MEL
    if _MEL is None:
        torch.set_num_threads(1)
        _MEL = T.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, win_length=N_FFT, hop_length=HOP,
                                n_mels=N_MELS, f_min=0.0, f_max=SR / 2, power=2.0)
    return _MEL


def _process(path):
    try:
        wav, src_sr = load_mono(path)
        n = int(SEG_S * SR)
        wav = wav[:n] if wav.shape[0] >= n else torch.nn.functional.pad(wav, (0, n - wav.shape[0]))
        with torch.no_grad():
            spec = torch.log(_mel()(wav.view(1, -1)) + LOG_EPS)[..., :235]
        assert spec.shape == (1, N_MELS, 235), spec.shape
        return spec.half().numpy(), src_sr, ""
    except Exception as e:                       # reported, never swallowed
        return None, 0, f"{type(e).__name__}: {e}"


def select_segments(meta_dir: str = META, available: set | None = None) -> pd.DataFrame:
    a = pd.read_csv(f"{meta_dir}/annotated_audio_segments.csv")
    if available is not None:                    # audio not in the public zip (encrypted, unlicensed subset)
        n0 = a.audio_segment_file_name.nunique()
        a = a[a.audio_segment_file_name.isin(available)]
        print(f"[build_eco] {n0 - a.audio_segment_file_name.nunique()} of {n0} segments have no public audio; dropped")
    biotic = a[~a.label_category.isin(NON_BIOTIC)]
    per_seg = biotic.groupby("audio_segment_file_name").agg(n_taxa=("label", "nunique"), label=("label", "first"),
                                                            cat=("label_category", "first"))
    single = per_seg[(per_seg.n_taxa == 1) & per_seg.cat.isin(INSECTS)]
    seg = a.drop_duplicates("audio_segment_file_name").set_index("audio_segment_file_name")
    df = single.join(seg[["recording_id", "subset"]]).reset_index().rename(columns={"audio_segment_file_name": "file_name"})
    c = df.groupby(["label", "subset"]).size().unstack(fill_value=0)
    keep = c[(c.get("train", 0) >= 4) & (c.get("val", 0) >= 1) & (c.get("test", 0) >= 1)].index
    df = df[df.label.isin(keep)].copy()
    labels = sorted(keep)
    df["species_name"] = df.label.str.replace(" ", "_")
    df["class_id"] = df.label.map({l: i for i, l in enumerate(labels)})
    df["genus"] = df.label.str.split(" ").str[0]
    genera = sorted(df.genus.unique())
    df["genus_id"] = df.genus.map({g: i for i, g in enumerate(genera)})
    meta = pd.read_csv(f"{meta_dir}/recording_metadata.csv").set_index("recording_id")
    df["contributor"] = df.recording_id.map(meta.author_name)
    df["observation"] = df.recording_id.map(meta.recording_file_name)
    return df.sort_values(["subset", "class_id", "recording_id", "file_name"]).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--meta-dir", default=META)
    ap.add_argument("--audio-dirs", nargs="+", default=[f"{ROOT}/extracted", f"{ROOT}/raw_audio"])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    files = {}
    for d in args.audio_dirs:
        for root, _, names in os.walk(d):
            for n in names:
                if n.endswith(".wav"):
                    files.setdefault(n, os.path.join(root, n))
    df = select_segments(args.meta_dir, set(files))
    missing = sorted(set(df.file_name) - set(files))
    assert not missing, f"{len(missing)} selected segments not on disk, e.g. {missing[:3]}"
    idx = {}
    for sub, name in SPLITS.items():
        d = df[df.subset == sub].reset_index(drop=True)
        with ProcessPoolExecutor(args.workers) as ex:
            res = list(tqdm(ex.map(_process, [files[f] for f in d.file_name], chunksize=64), total=len(d), desc=name))
        errs = [(f, r[2]) for f, r in zip(d.file_name, res) if r[2]]
        for f, e in errs:
            print(f"[build_eco] FAILED {f}: {e}")
        assert not errs, f"{len(errs)} segments failed to decode"
        x = np.stack([r[0] for r in res])                            # (n, 1, 128, 235) float16
        np.save(f"{OUT}/{name}_logmel.npy", x)
        lv, ct = activity(x)
        # A field recording can hold several taxa (one taxon per SEGMENT). The recording-level unit is
        # therefore one taxon's segments within one recording ("track"); recording_id keeps the
        # physical file for anything that must keep data apart (control halves, fidelity reference).
        track = list(zip(d.recording_id, d.class_id))
        rec_ids = {r: i for i, r in enumerate(dict.fromkeys(track))}
        d = d.assign(track=[rec_ids[t] for t in track])
        idx[name] = pd.DataFrame({
            "row": np.arange(len(d)), "file_name": d.file_name, "recording_idx": d.track,
            "species_name": d.species_name, "class_id": d.class_id, "genus_id": d.genus_id,
            "chunk_idx": d.groupby("track").cumcount(), "n_chunks_file": d.groupby("track").file_name.transform("size"),
            "contributor": d.contributor, "observation": d.observation, "source_sr": [r[1] for r in res],
            "duration_s": SEG_S, "level_db": lv, "contrast_db": ct, "recording_id": d.recording_id})
        print(f"[build_eco] {name}: {len(d)} segments, {d.recording_id.nunique()} recordings, {len(rec_ids)} taxon tracks, "
              f"{d.class_id.nunique()} taxa")
    # normalisation stats over train
    tr = np.load(f"{OUT}/train_logmel.npy", mmap_mode="r")[:, 0].astype(np.float64)
    mean, std = tr.mean((0, 2)), tr.std((0, 2))
    json.dump({"per_bin_mean": mean.tolist(), "per_bin_std": std.tolist(), "scalar_mean": float(tr.mean()),
               "scalar_std": float(tr.std()), "n_frames": int(tr.shape[0] * tr.shape[2])},
              open(f"{OUT}/norm_stats.json", "w"), indent=1)
    # species table: counts and quartile tiers
    sp = df.drop_duplicates("class_id")[["class_id", "species_name", "genus", "genus_id"]].set_index("class_id").sort_index()
    t = idx["train"]
    sp["n_train_rec"] = t.groupby("class_id").recording_idx.nunique()
    sp["n_train_chunks"] = t.groupby("class_id").size()
    sp["n_val_rec"] = idx["validation"].groupby("class_id").recording_idx.nunique()
    sp["n_test_rec"] = idx["test"].groupby("class_id").recording_idx.nunique()
    rank = sp.n_train_chunks.rank(method="first", ascending=False)
    q = pd.qcut(rank, 4, labels=["1", "2", "3", "4"]).astype(str)
    sp["tier_v1"] = "T" + q
    sp["tier_v2"] = sp["tier_v1"]
    sp["tier_q"] = "Q" + q
    sp["n_train_chunks_v1"] = sp.n_train_chunks
    sp.reset_index().to_csv(f"{OUT}/species.csv", index=False)
    print("[build_eco] tiers:", sp.groupby("tier_v1").n_train_chunks.agg(["size", "min", "max"]).to_dict("index"))
    seen = set(map(tuple, t[["class_id", "contributor"]].astype(str).values))
    for name in ("validation", "test"):
        d = idx[name]
        d["recordist_in_train"] = [tuple(p) in seen for p in d[["class_id", "contributor"]].astype(str).values]
        print(f"[build_eco] {name}: {100 * d.recordist_in_train.mean():.1f}% share species+recordist with train")
    for name, d in idx.items():
        d.to_csv(f"{OUT}/{name}_index.csv", index=False)
    for f in ("test_logmel.npy", "test_index.csv"):
        os.chmod(f"{OUT}/{f}", 0o444)


if __name__ == "__main__":
    main()
