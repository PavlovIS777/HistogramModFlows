#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=python3
if [[ -x .venv/bin/python ]]; then py=.venv/bin/python; fi
if [[ "${1:-}" == setup ]]; then
    python3 -m venv --system-site-packages .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -c 'import torch, torchvision; print(torch.__version__, torch.cuda.get_device_name(0))'
    exit 0
fi
exec "$py" -u study.py "$@"
