#!/usr/bin/env bash
# usage: scripts/queue_guard.sh <jobs.jsonl> [max concurrent]
# Runs one queue until EVERY job in the file is done. A job that failed only because GPU memory ran out (another
# user took the GPU) has its marker cleared and is retried, at most 5 times; after a retry at most 2 jobs run at
# once. Any other failure stops here for a human. Exit 0 only if all jobs are done.
cd "$(dirname "$0")/.."
JOBS=$1; MC=${2:-1}; NAME=$(basename "$JOBS" .jsonl)
Q=results/v2/queue; mkdir -p $Q/oom_retries
mapfile -t IDS < <(.venv/bin/python -c "import json,sys; [print(json.loads(l)['id']) for l in open(sys.argv[1]) if l.strip()]" "$JOBS")
(( ${#IDS[@]} > 0 )) || { echo "[$NAME] no jobs read"; exit 1; }
left() { local n=0 i; for i in "${IDS[@]}"; do [[ -f $Q/$i.done ]] || n=$((n + 1)); done; echo $n; }
while (( $(left) > 0 )); do
  for id in "${IDS[@]}"; do
    f=$Q/$id.failed; [[ -e "$f" ]] || continue
    n=$(cat $Q/oom_retries/$id 2>/dev/null || echo 0)
    if grep -qE "OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED" "$f" && (( n < 5 )); then
      echo $((n + 1)) > $Q/oom_retries/$id; rm "$f"; (( MC > 2 )) && MC=2
      echo "[$NAME] $(date '+%F %T') GPU-memory retry $((n + 1)) for $id (max concurrent now $MC)"
    else
      echo "[$NAME] $(date '+%F %T') failure needing a human: $id"; exit 1
    fi
  done
  .venv/bin/python scripts/gpu_queue.py "$JOBS" --max-concurrent "$MC" --vram-budget 52
  sleep 30
done
echo "[$NAME] all ${#IDS[@]} jobs done $(date '+%F %T')"
