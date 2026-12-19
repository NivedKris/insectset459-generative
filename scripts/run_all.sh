#!/usr/bin/env bash
# Run the whole v2 GPU plan, stage by stage, applying each preregistered decision rule
# between stages. Resume-safe: re-running skips finished jobs. Stops at the first stage
# with a failed job (fix it, then `python scripts/gpu_queue.py --retry-failed jobs/<stage>.jsonl`).
#
#   scripts/run_all.sh                # everything, from where it left off
#   scripts/run_all.sh --until C      # stop after stage C (e.g. to post the OSF preregistration)
#   MAXC=4 scripts/run_all.sh         # more concurrent GPU jobs if the whole A40 is ours
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
MAXC=${MAXC:-3}
UNTIL=${2:-ZZ}; [[ "${1:-}" == "--until" ]] || UNTIL=ZZ
Q() { $PY scripts/gpu_queue.py "$@" --max-concurrent "$MAXC"; }
stage() { echo; echo "════════ stage $1 ════════"; }
stop_if() { if [[ "$1" == "$UNTIL" ]]; then echo "stopping after $1 as requested"; exit 0; fi; }

[[ -f data/v2/norm_stats.json ]] || { echo "data/v2 missing: run  $PY -m spl.data.build"; exit 1; }

stage A;  $PY -m spl.jobs make A;  Q jobs/A.jsonl;  $PY -m spl.select a;  stop_if A
stage B1; $PY -m spl.jobs make B;  Q jobs/B_B1.jsonl; $PY -m spl.select b1
stage B;  $PY -m spl.jobs make B;  Q jobs/B.jsonl;  stop_if B
stage C;  $PY -m spl.jobs make C;  Q jobs/C.jsonl;  stop_if C
if [[ ! -f configs/PREREGISTERED ]]; then
  echo
  echo "Post the OSF preregistration now (prereg/PREREGISTRATION.md), then:"
  echo "  echo '<OSF URL> <date>' > configs/PREREGISTERED && scripts/run_all.sh"
  exit 0
fi
stage D1; $PY -m spl.jobs make D1; Q jobs/D1.jsonl; $PY -m spl.select d1; $PY -m spl.select e; stop_if D1
stage D2; $PY -m spl.jobs make D2; $PY -m spl.jobs make E
          Q jobs/D2.jsonl jobs/E.jsonl;                               stop_if D2
stage F;  $PY -m spl.jobs make F;  Q jobs/F.jsonl;                     stop_if F
stage G1; $PY -m spl.jobs make G1; Q jobs/G1.jsonl; $PY -m spl.select g1; stop_if G1
stage G2; $PY -m spl.jobs make G2; Q jobs/G2.jsonl
if [[ -f data/h_eco/species.csv ]]; then
  stage H;  $PY -m spl.jobs make H;  Q jobs/H.jsonl;                     stop_if H
else
  echo "stage H skipped: build the second dataset first ($PY -m spl.data.build_eco)"
fi
$PY -m spl.eval.downstream --stage G2 --metric rec_tier_f1.T4 --reference specaug --also-reference raw \
    --margin 0.01 --name G2_T4_validation
echo
echo "All validation-stage work done. Freeze and open the test set ONCE:"
echo "  git commit -am 'v2 final' && $PY -m spl.eval.test_once freeze --note '<OSF link>'"
echo "  $PY -m spl.eval.test_once run --ckpts 'checkpoints/v2/downstream/G2__*.pt' 'checkpoints/v2/judges/effv2s_s*.pt' checkpoints/v2/judges/convnext_t_s0.pt"
