#!/bin/bash
# Optional INT4 DFlash2 preparation for GLM-5.3-Flash TP=1, then the base image entrypoint.
set -euo pipefail

if [[ "${DFLASH_INT4:-0}" == "1" && "${DFLASH:-1}" != "0" && -z "${DFLASH_DIR:-}" && -n "${DRAFTER:-}" ]]; then
  dflash_dir="$(
    G6LOAD=/opt/gr8/bin/g6load python3 - <<'PY'
import os
import sys

sys.path.insert(0, "/opt/gr8/tools/launch")
import hfsource

url = os.environ["DRAFTER"]
cache = os.environ.get("MODEL_CACHE", "/var/lib/gr8/cache")
tp = int(os.environ.get("TP", "1"))
repo, rev = hfsource.parse_url(url)
drafter = hfsource.Drafter(cache, repo, rev, log=lambda m: print(m, file=sys.stderr, flush=True), tp=tp, int4=True)
if drafter.check(0):
    drafter.fetch_rank(0)
print(drafter.out)
PY
  )"
  export DFLASH_DIR="$dflash_dir"
  export DRAFTER=""
fi

exec /opt/glm53f-1x/entrypoint.sh "$@"
