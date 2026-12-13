#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=python3
if [[ -x .venv/bin/python ]]; then py=.venv/bin/python; fi
case "${1:-all}" in
  resize) "$py" -u rf_audit.py --resize-only ;;
  compare) "$py" -u rf_audit.py ;;
  replay) "$py" -u rf_audit.py --replay ;;
  all)
    "$py" -u rf_audit.py
    "$py" -u rf_audit.py --replay
    "$py" -m zipfile -c rf-report.zip results/palette/audit results/palette/replay
    ;;
  *) echo "Use bash audit.sh [resize|compare|replay|all]"; exit 2 ;;
esac
