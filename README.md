# Parallel rectified flows for color transfer

One independent RGB flow per image. Benchmark for the teacher training stage of
[ModFlows](https://github.com/maria-larchenko/modflows). No image files or checkpoints are distributed.

## Quick start on Windows or Linux

Install Python 3.12 and uv, then run from the repository root in PowerShell or bash.
Use separate checkouts or virtual environments on different operating systems.

    uv venv --python 3.12
    uv pip install --torch-backend=auto -r requirements.txt
    uv run --no-project python -m unittest -v
    uv run --no-project python bench.py --device cuda --flows 1 4 8 16 --pixels 512 2048 --out results/sweep.json

Alternatively activate your existing Python environment with CUDA PyTorch, NumPy and Pillow
and use python directly. If auto selection fails, install the wheel matching your driver
from https://pytorch.org/get-started/installation/locally/. For a CPU smoke test use
python bench.py --device cpu --flows 1 2 --hidden 64 --pixels 32 --steps 5 --warmup 2.

## Measure a complete pilot

Put at least eight RGB photographs under data/ or change --images. The first eight
sorted paths are used. With no --images the script creates synthetic mixtures instead.
Each command writes a JSON file, replacing the same output path on rerun.

    python bench.py --device cuda --images data --flows 8 --pixels 512 --quality 1000 10000 50000 --reflow 50000 --hours 8 --reserve 0.2 --out results/pilot.json

Use the activated environment or prefix python with uv run --no-project.
For a large pixel batch start small to avoid running out of VRAM:

    python bench.py --device cuda --images data --flows 1 4 --pixels 51200 --hidden 64 1024 --steps 20 --warmup 5 --out results/large.json

## What the numbers mean

- FP32, 4 → H → 3 with tanh. The leading dimension indexes independent parameters.
  Adam at 0.0005 uses a sum of per-model mean losses. Tests compare four updates
  with independently optimized Linear layers. The one-flow baseline uses the same kernels.
- Timing mode samples pixels with replacement and fresh uniform targets. Median wall
  time over synchronized repeats includes random sampling, forward, backward and Adam.
  updates_s counts individual flow updates. peak_MiB is PyTorch peak allocated memory,
  including the resident input bank for the largest group. capacity counts complete
  groups in the requested hours after reserve, assuming --budget steps per flow.
  This mode excludes Reflow pair generation. Use the complete pilot for planning.
- Quality mode trains to cumulative checkpoints. Optional Reflow uses the resulting
  field to create fixed pairs for all 528² pixels via 100 Euler steps, resets Adam,
  and continues training on matching indices. elapsed_s includes evaluations and
  target generation, excludes file loading, setup, saving and downstream encoders.
  Final capacity uses actual elapsed_s including Reflow. No model weights are saved.
- SW1 measures mean absolute sorted projection differences to an independent uniform
  cube sample (32 directions, 2048 draws, 8 Euler steps, no clipping). At zero it
  measures the original palette. This diagnostic is not the paper's color style score.
- [Authors' script](https://github.com/maria-larchenko/modflows/blob/main/generate_flows_v2.py)
  uses 51,200 pixels per step, width 64 in the active code, two 50k stages.
  Width 1024 follows the larger paper model. Our smaller batches, fresh targets
  and sampling with replacement change optimization. Compare validation quality
  before treating different batch sizes as interchangeable.

## RTX 4070 Ti pilot

Raw [JSON measurements](reports/4070ti) contain versions, settings and individual timings.
Windows sweep used synthetic RGB mixtures. The large batch and complete pilot used
local Windows wallpaper files (C:/Windows/Web/Wallpaper), not DIV2K. Linux smoke
measurements used WSL on the same GPU with a different PyTorch build.

| System | Width | Pixels per flow | Flows | Individual updates/s |
|---|---:|---:|---:|---:|
| Windows | 1024 | 512 | 1 | 1349 |
| Windows | 1024 | 512 | 8 | 11883 |
| Windows | 1024 | 2048 | 4 | 2881 |
| Windows | 1024 | 51200 | 1 | 102 |
| Windows | 1024 | 51200 | 4 | 92 |
| Linux WSL | 1024 | 512 | 1 | 1536 |
| Linux WSL | 1024 | 512 | 8 | 9557 |

Eight flows at width 1024 and 512 pixels took 79.11 s (33.33 s first stage,
12.31 s targets, 33.47 s second stage). Mean SW1 was 0.2689 before training,
0.0851 after 50k and 0.0751 after Reflow. One pilot group gives a planning
estimate of 2 h 45 min for 800 images with 20% of wall time reserved.
