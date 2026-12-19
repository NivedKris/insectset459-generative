"""
Shared infrastructure for every v2 entry point: seeding, run records, test-set guard.

Every run writes results/v2/runs/<run_id>.json with its full config, git SHA, environment,
per-epoch history and final metrics. A run without a record didn't happen.
"""
import datetime as _dt
import json
import os
import platform
import random
import subprocess
import time
import uuid
from dataclasses import asdict, is_dataclass
from typing import Any, Optional

import numpy as np
import torch

RESULTS = os.environ.get("SPL_RESULTS", "results/v2")   # smoke test points this elsewhere
# Dataset roots: InsectSet459 by default; stage H (second dataset) sets all three.
DATA = os.environ.get("SPL_DATA", "data/v2")
CKPT = os.environ.get("SPL_CKPT", "checkpoints/v2")
FREEZE_FILE = "results/v2/FREEZE"   # canonical root even under SPL_RESULTS; written once at G3


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python/numpy/torch. deterministic=True also pins cuDNN (slower; use for judges)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def git_sha() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "--", "spl"]) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def assert_test_allowed() -> None:
    """The test split may only be read after the freeze commit (GPU_PLAN rule)."""
    if not os.path.exists(FREEZE_FILE):
        raise PermissionError("Test split is sealed until results/v2/FREEZE exists (GPU_PLAN G3).")


def _jsonable(x: Any) -> Any:
    if is_dataclass(x):
        return asdict(x)
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


class Run:
    """Run record. Use as: run = Run("judge", cfg); ...; run.epoch(...); run.finish(...)."""

    def __init__(self, kind: str, config: dict, run_id: Optional[str] = None):
        stamp = _dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        self.id = run_id or f"{kind}_{stamp}_{uuid.uuid4().hex[:6]}"
        self.dir = os.path.join(RESULTS, "runs")
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, f"{self.id}.json")
        self.t0 = time.time()
        self.rec = {
            "run_id": self.id, "kind": kind, "status": "running", "started_utc": stamp,
            "git_sha": git_sha(), "config": _jsonable(config),
            "env": {"python": platform.python_version(), "torch": torch.__version__,
                    "cuda": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                    "host": platform.node()},
            "history": [], "final": {},
        }
        self._save()

    def epoch(self, **metrics) -> None:
        metrics["wall_s"] = round(time.time() - self.t0, 1)
        self.rec["history"].append(_jsonable(metrics))
        self._save()

    def finish(self, status: str = "completed", **final) -> None:
        self.rec["status"] = status
        self.rec["final"] = _jsonable(final)
        self.rec["wall_s"] = round(time.time() - self.t0, 1)
        if torch.cuda.is_available():
            self.rec["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        self._save()

    def _save(self) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.rec, f, indent=2)
        os.replace(tmp, self.path)


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
