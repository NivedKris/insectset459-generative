#!/usr/bin/env bash
# Stage H0 → H judges/controls, unattended:
#   wait for the Zenodo download → verify MD5 → unzip → build data/h_eco → queue H (pre-gate part).
# Resume-safe: each step is skipped if its output already exists.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
Z=data/ecosoundset/zenodo
ZIP="$Z/Split recordings.zip"
MD5=04603b3ca97351a3ce7e944f3572cfde       # from the Zenodo record 15043893

while pgrep -f "curl.*15043893" > /dev/null; do sleep 60; done
echo "[h] download finished: $(du -h "$ZIP" | cut -f1)"
got=$(md5sum "$ZIP" | cut -d' ' -f1)
[[ "$got" == "$MD5" ]] || { echo "[h] MD5 mismatch: $got (expected $MD5) — re-run the download with curl -C -"; exit 1; }
echo "[h] MD5 ok"
if [[ ! -f "$Z/unzipped.ok" ]]; then
  mkdir -p "$Z/unzipped"
  $PY - "$ZIP" "$Z/unzipped" <<'PY'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1]); bad = z.testzip()
assert bad is None, f"corrupt member: {bad}"
z.extractall(sys.argv[2]); print(f"[h] unzipped {len(z.namelist())} members")
PY
  touch "$Z/unzipped.ok"
fi
if [[ ! -f data/h_eco/species.csv ]]; then
  $PY -m spl.data.build_eco --workers 32 --audio-dirs "$Z/unzipped"
fi
$PY -m spl.jobs make H
$PY scripts/gpu_queue.py jobs/H.jsonl --max-concurrent "${MAXC:-3}"
echo "[h] stage H judges + controls done"
