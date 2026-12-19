"""
Stage A (GPU_PLAN A1, A2): measure before spending.

  python -m spl.bench            → results/v2/bench.json and a printed table

A1  generator step time + peak VRAM for widths {64, 96, 128} × families, batch 64
A2  classifier step time for effv2s / convnext_t / resnet18(ssl), bf16 + channels_last,
    and projected epoch time for full epochs vs ≤ 8 chunks per recording
Uses synthetic tensors of the right shape, so it runs before the dataset finishes building.
"""
import json
import os
import time

import numpy as np
import torch

from spl.gen.families import build
from spl.models.classifier import Classifier
from spl.models.unet import n_params
from spl.common import DATA, RESULTS

TRAIN_CHUNKS = 174_461
CAP8_CHUNKS = 15_788 * 8 * 0.62          # ≈ chunks kept with ≤8 per recording (refined from the index if present)


def timeit(fn, n=20, warm=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n


def main():
    dev = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    res = {"gpu": torch.cuda.get_device_name(), "gen": [], "cls": []}
    idx_path = f"{DATA}/train_index.csv"
    cap8 = CAP8_CHUNKS
    if os.path.exists(idx_path):
        import pandas as pd
        per_rec = pd.read_csv(idx_path, usecols=["recording_idx"]).recording_idx.value_counts().to_numpy()
        cap8 = int(np.minimum(per_rec, 8).sum())
    res["cap8_chunks"] = cap8
    x = torch.randn(64, 1, 128, 235, device=dev)
    y = torch.randint(0, 459, (64,), device=dev)
    for width in (64, 96, 128):
        for fam_name in ("otcfm", "diffusion", "gan", "cvae"):
            torch.cuda.reset_peak_memory_stats()
            try:
                fam = build(fam_name, width, 1e-4, dev)
                step = [0]
                def f():
                    fam.train_step(x, y, step[0]); step[0] += 1
                dt = timeit(f, n=10, warm=3)
                rec = {"family": fam_name, "width": width, "params_unet_M": n_params(fam.net) / 1e6,
                       "s_per_step": dt, "epoch_min_full": dt * TRAIN_CHUNKS / 64 / 60,
                       "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9}
            except torch.OutOfMemoryError:
                rec = {"family": fam_name, "width": width, "oom": True}
            res["gen"].append(rec); print("[bench] gen", rec, flush=True)
            del fam
            torch.cuda.empty_cache()
    xb = torch.randn(128, 1, 128, 235, device=dev).contiguous(memory_format=torch.channels_last)
    yb = torch.randint(0, 459, (128,), device=dev)
    for arch in ("effv2s", "convnext_t"):
        torch.cuda.reset_peak_memory_stats()
        m = Classifier(arch, pretrained=False).to(dev).to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(m.parameters(), 1e-3)
        def f():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = torch.nn.functional.cross_entropy(m(xb).float(), yb)
            opt.zero_grad(); loss.backward(); opt.step()
        dt = timeit(f)
        with torch.no_grad():
            inf = timeit(lambda: m(xb), n=20)
        rec = {"arch": arch, "s_per_step_b128": dt, "epoch_min_full": dt * TRAIN_CHUNKS / 128 / 60,
               "epoch_min_cap8": dt * cap8 / 128 / 60, "val_eval_min": inf * 58_834 / 128 / 60,
               "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9}
        res["cls"].append(rec); print("[bench] cls", rec, flush=True)
        del m, opt
        torch.cuda.empty_cache()
    os.makedirs(f"{RESULTS}", exist_ok=True)
    json.dump(res, open(f"{RESULTS}/bench.json", "w"), indent=1)


if __name__ == "__main__":
    main()
