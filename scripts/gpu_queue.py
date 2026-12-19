#!/usr/bin/env python3
"""
VRAM-aware job queue for the shared A40 (GPU_PLAN).

  python scripts/gpu_queue.py jobs/A.jsonl jobs/B.jsonl --max-concurrent 3
  python scripts/gpu_queue.py --status jobs/*.jsonl

Job line (JSONL): {"id": "B2_effv2s_s0", "cmd": "python -m ...", "vram_gb": 10,
                   "deps": ["B1_norm_global"], "est_h": 3.0, "cpu": false}
- A job starts when all deps succeeded AND (vram_gb reserved by ALL queues' running jobs, from the
  shared ledger results/v2/queue/gpu_ledger + its own) ≤ --vram-budget
  AND nvidia-smi reports at least vram_gb + --reserve free (other users' jobs are respected).
- cpu: true jobs ignore VRAM (still count toward --max-concurrent-cpu).
- Resume-safe: results/v2/queue/<id>.done marks success; re-running skips it. Failures write
  <id>.failed (exit code + log tail) and block only their dependents.
- Logs: results/v2/logs/<id>.log. Each command runs from the repo root under the project venv.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QDIR = os.path.join(ROOT, "results/v2/queue")
LDIR = os.path.join(ROOT, "results/v2/logs")
PY = os.path.join(ROOT, ".venv/bin/python")


LEDGER = os.path.join(QDIR, "gpu_ledger")        # shared by ALL queues: one file per running GPU job


def ledger_used_gb() -> float:
    """VRAM reserved by every queue's running GPU jobs (entries of dead processes are dropped).
    Needed because a job's memory grows after launch, so nvidia-smi alone lets two queues
    launch into the same gap and run the GPU out of memory."""
    used = 0.0
    for f in os.listdir(LEDGER) if os.path.isdir(LEDGER) else []:
        try:
            pid = int(f.split(".")[0])
            os.kill(pid, 0)
            used += json.load(open(os.path.join(LEDGER, f)))["vram_gb"]
        except (ProcessLookupError, ValueError):
            try:
                os.remove(os.path.join(LEDGER, f))
            except FileNotFoundError:
                pass
        except (PermissionError, json.JSONDecodeError, FileNotFoundError):
            pass
    return used


def free_vram_gb() -> float:
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
        return float(out.strip().splitlines()[0]) / 1024
    except Exception:
        return 0.0


def load_jobs(files):
    jobs = {}
    for f in files:
        for line in open(f):
            line = line.strip()
            if line and not line.startswith("#"):
                j = json.loads(line)
                assert j["id"] not in jobs, f"duplicate job id {j['id']}"
                j.setdefault("deps", []); j.setdefault("vram_gb", 8); j.setdefault("cpu", False); j.setdefault("est_h", 0)
                jobs[j["id"]] = j
    for j in jobs.values():
        for d in j["deps"]:
            if d not in jobs and not os.path.exists(os.path.join(QDIR, f"{d}.done")):
                raise SystemExit(f"{j['id']}: unknown dependency {d} (not in these files and not done)")
    return jobs


def state(jid):
    if os.path.exists(os.path.join(QDIR, f"{jid}.done")):
        return "done"
    if os.path.exists(os.path.join(QDIR, f"{jid}.failed")):
        return "failed"
    return "pending"


def status(jobs):
    tot = {"done": 0, "failed": 0, "pending": 0}
    for j in jobs.values():
        s = state(j["id"]); tot[s] += 1
        print(f"{s:8s} {j['id']:45s} est {j['est_h']:5.1f}h  vram {j['vram_gb']:>4}GB  deps {','.join(j['deps'])}")
    left = sum(j["est_h"] for j in jobs.values() if state(j["id"]) == "pending")
    print(f"\n{tot}  remaining est. {left:.1f} GPU-h")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--max-concurrent", type=int, default=3)
    ap.add_argument("--max-concurrent-cpu", type=int, default=2)
    ap.add_argument("--vram-budget", type=float, default=44.0)
    ap.add_argument("--reserve", type=float, default=1.5)
    ap.add_argument("--poll", type=float, default=15.0)
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()
    os.makedirs(QDIR, exist_ok=True); os.makedirs(LDIR, exist_ok=True)
    jobs = load_jobs(args.files)
    if args.status:
        return status(jobs)
    if args.retry_failed:
        for j in jobs:
            p = os.path.join(QDIR, f"{j}.failed")
            if os.path.exists(p):
                os.remove(p)
    running = {}                                  # id -> (Popen, job, logfile)
    print(f"[queue] {len(jobs)} jobs, {sum(state(j) == 'done' for j in jobs)} already done", flush=True)
    while True:
        for jid, (p, j, lf) in list(running.items()):
            rc = p.poll()
            if rc is None:
                continue
            lf.close()
            del running[jid]
            if rc == 0:
                open(os.path.join(QDIR, f"{jid}.done"), "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
                print(f"[queue] ✔ {jid}", flush=True)
            else:
                tail = open(os.path.join(LDIR, f"{jid}.log")).read()[-3000:]
                json.dump({"exit": rc, "tail": tail}, open(os.path.join(QDIR, f"{jid}.failed"), "w"))
                print(f"[queue] ✘ {jid} (exit {rc}) — see results/v2/logs/{jid}.log", flush=True)
        pending = [j for j in jobs.values() if state(j["id"]) == "pending" and j["id"] not in running]
        blocked = [j for j in pending if any(state(d) == "failed" for d in j["deps"])]
        ready = [j for j in pending if j not in blocked and all(state(d) == "done" for d in j["deps"])]
        if not running and not ready:
            print(f"[queue] finished. blocked by failures: {[j['id'] for j in blocked]}", flush=True)
            status(jobs)
            failed = [j for j in jobs if state(j) == "failed"]
            return 1 if (failed or blocked) else 0
        gpu_running = [r for r in running.values() if not r[1]["cpu"]]
        cpu_running = [r for r in running.values() if r[1]["cpu"]]
        import fcntl
        os.makedirs(LEDGER, exist_ok=True)
        lock = open(os.path.join(LEDGER, ".lock"), "w")
        fcntl.flock(lock, fcntl.LOCK_EX)          # check-and-launch is atomic across queues
        used = ledger_used_gb()
        for j in ready:
            if j["cpu"]:
                if len(cpu_running) >= args.max_concurrent_cpu:
                    continue
            else:
                if len(gpu_running) >= args.max_concurrent:
                    continue
                if used + j["vram_gb"] > args.vram_budget or free_vram_gb() < j["vram_gb"] + args.reserve:
                    continue
            lf = open(os.path.join(LDIR, f"{j['id']}.log"), "w")
            cmd = j["cmd"].replace("python ", f"{PY} ", 1) if j["cmd"].startswith("python ") else j["cmd"]
            lf.write(f"# {time.strftime('%Y-%m-%dT%H:%M:%S')}  {cmd}\n"); lf.flush()
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
            argv = ["bash", "-c", cmd] if j.get("shell") else shlex.split(cmd)   # shell: globs, &&
            p = subprocess.Popen(argv, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT, env=env)
            running[j["id"]] = (p, j, lf)
            print(f"[queue] ▶ {j['id']} (vram {j['vram_gb']} GB, est {j['est_h']} h)", flush=True)
            if j["cpu"]:
                cpu_running.append(running[j["id"]])
            else:
                json.dump({"vram_gb": j["vram_gb"], "id": j["id"]}, open(os.path.join(LEDGER, f"{p.pid}.json"), "w"))
                gpu_running.append(running[j["id"]]); used += j["vram_gb"]
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        time.sleep(args.poll)


if __name__ == "__main__":
    sys.exit(main())
