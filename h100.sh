#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=python3
if [[ -x .venv/bin/python ]]; then py=.venv/bin/python; fi
case "${1:-tune}" in
  tune)
    "$py" -u tune_rf.py --compare-bf16 "${@:2}"
    ;;
  smoke)
    "$py" -u a100.py reproduce --fast --smoke --batch 2048 --bf16
    ;;
  train)
    key=${2:-51200_fp32}
    if [[ ! "$key" =~ ^(512|2048|8192|51200)_(fp32|bf16)$ ]]; then echo "Invalid preset"; exit 2; fi
    group=$("$py" - "$key" <<'PY'
import json,sys
from pathlib import Path
preset=sys.argv[1]
cfg=Path("results")/preset/"rf/config.json"
if cfg.exists():
    print(json.loads(cfg.read_text())["group"])
else:
    data=json.loads(Path("results/tuning.json").read_text())
    row=data["best"][preset]
    if not row["graph"]:
        sys.exit("Rerun tune without --eager")
    print(row["group"])
PY
)
    flags=()
    if [[ "$key" == *_bf16 ]]; then flags+=(--bf16); fi
    echo "$key group=$group"
    "$py" -u a100.py reproduce --fast --batch "${key%_*}" --group "$group" "${flags[@]}" --out "results/$key" --until eval
    ;;
  *) echo "Use bash h100.sh tune|smoke|train [2048_bf16|51200_fp32]"; exit 2 ;;
esac
