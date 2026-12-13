# Training DIV2K teachers

Use the repository environment and the intact DIV2K training archive at
data/train.zip. All commands work from the checkout root in PowerShell and
bash. The trainer requires an explicit image count. Each run writes into
one directory under results/. Keep one writer per directory.

Download and verify the training archive first with

    uv run --no-project python prepare.py --train

## Smoke test

    uv run --no-project python train_teachers.py --count 1 --steps 2 --batch 8 --device cpu --out results/smoke
    uv run --no-project python -m unittest -q test_teachers

For a device with less VRAM, lower --group before starting. This changes
the RNG stream for groups and requires a separate directory. --batch is
the number of colors sampled per image per update.

## Full run examples

Choose one recipe after the pilot. These examples use 50,000 total updates
per teacher. They reproduce the first pilot group when the seed, backend,
batch size and group match. Use --first to start a separate range (1-based).

RF only, with a matched Adam restart at 25,000 steps:

    uv run --no-project python train_teachers.py --count 800 --device cuda --group 8 --batch 512 --steps 50000 --restart-at 25000 --out results/rf

RF followed by Reflow:

    uv run --no-project python train_teachers.py --count 800 --device cuda --group 8 --batch 512 --steps 25000 --reflow 25000 --out results/reflow

--steps counts ordinary updates. --reflow adds paired updates after generating
fixed targets using 100 Euler steps over all pixels. Reflow resets Adam.
Omit --restart-at for uninterrupted RF. Neither command trains an encoder.

## Progress and recovery

- Watch the JSON lines in the terminal or inspect status.json. Updates
  are cumulative within the active group. The ETA in seconds uses completed
  image-updates since this invocation, so it will be optimistic before the
  first target generation and exports. Loss is the most recent batch mean.
  The RF and Reflow losses use different couplings.
- Run the same command after interruption. Checkpoints are replaced
  atomically every --every updates (default 1000) and at stage boundaries.
  The active group stores weights, Adam state and CPU/CUDA RNG state.
  A separate active_*.pairs.pt holds immutable Reflow targets once per group.
  If stopped during target generation it will be repeated. Completed groups
  with all teacher files are skipped. Do not mix outputs from different runs.
- Keep the entire output folder until finished. The device backend,
  PyTorch version, archive index fingerprint and training settings must
  match config.json for resumption. --every can be changed. CPU tests
  compare interrupted and uninterrupted runs exactly for both stages.
  Different GPUs and software versions may differ numerically.
- metrics.csv is refreshed after each group. cube_sw1 compares the forward
  map with uniform RGB, cycle_rmse measures forward/inverse reconstruction,
  and outside is the fraction of outputs outside the cube before clipping.
  The metrics use fixed draws and 8 Euler steps per direction.

## Using exported weights

Each teacher file contains an 8195-value FP32 vector in upstream parameter
order, per-image metrics and normalized joint RGB histograms of the 528×528
resized teacher input. Histogram index = (r * bins + g) * bins + b.
The 800 files require roughly 150 MB in total.

~~~python
import torch
from vendor.modflows.neural_ode import NeuralODE

item = torch.load("results/reflow/0001.pt", map_location="cpu", weights_only=True)
flow = NeuralODE(3, "cpu", hidden=1024)
flow.set_weights(item["theta"])
h = item["hist"][16]  # 4096 entries
~~~
