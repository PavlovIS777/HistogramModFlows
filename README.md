# HistogramModFlows

How much does the ModFlows velocity field change when the reference palette
is identical but pixel positions change? This repository contains the B6
permutation study and an independent teacher training benchmark. Neither
experiment starts a full training run.

## Reproduce the permutation study

Use one environment per OS. Install [uv](https://docs.astral.sh/uv/), then run
these commands from the repository root in PowerShell or bash.

    uv venv --python 3.12
    uv pip install --torch-backend=auto -r requirements.txt
    uv run --no-project python -m unittest -v
    uv run --no-project python prepare.py
    uv run --no-project python permutation.py --pairs 20 --examples 6 --repeats 5 --device cuda
    uv run --no-project python summarize.py

For a smoke test use --pairs 1 --examples 1 --repeats 1 with a separate
--out results/smoke, then pass results/smoke to summarize.py. CPU is supported
via --device cpu. The full run used Windows CUDA. Also tested one pair on Linux
WSL CUDA. Exact environment metadata is in [run.json](reports/permutation/run.json).
GPU kernels and package versions can cause small numerical differences.

prepare.py downloads about 689 MB once and checks SHA-256 for the
[B6 checkpoint, iteration 751001](https://huggingface.co/MariaLarchenko/modflows_color_encoder)
and [DIV2K validation HR](https://data.vision.ee.ethz.ch/cvl/DIV2K/).
Resized examples and generated transfers are in results/permutation/examples.jpg
after summarizing. No original photographs or model weights are distributed.

## Results

![Sensitivity curves](reports/permutation/curves.png)

Across 20 pairs, full shuffling increased mean sliced Wasserstein distance
from 0.0524 to 0.0843. The paired change was +0.03185 (95% bootstrap interval
0.02271 to 0.04046), positive in 18 pairs. Mean per-channel output RMSE was
26.32 on a 0–255 scale relative to the original transfer. At 10% shuffling
the mean distance dropped slightly to 0.0509. These results establish sensitivity
under this perturbation. They do not establish that histogram encoders are better.

[Raw trials](reports/permutation/raw.csv) · [Means and intervals](reports/permutation/summary.csv)

- Pair style 0801–0820 with fixed content 0851–0870. Resize style to 528²
  once. For each of five seeds per pair, take nested subsets of 0–100% of
  positions in 10% increments and randomly permute whole RGB triples within
  each subset. Selected positions can retain their colors. The zero row
  repeats a deterministic control. Preserve the upstream reshape convention
  after shuffling. No shuffled JPEG is re-encoded.
- Compare generated MLP outputs on 1024 identical RGB probes along eight
  Euler times of the unshuffled style flow. Velocity change is root mean
  squared Euclidean norm over those 8192 queries.
- Transport 4096 fixed random original content colors through the unchanged
  content flow and each inverse style flow (8 + 8 Euler steps). Clip to
  [0,1] and compute per-channel RMSE relative to the zero condition.
  Raw RMSE uses [0,1], summary RMSE uses [0,255]. Previews use thumbnails.
- Style error is sliced W1 over 64 fixed unit directions against 4096 colors
  of the resized style. This differs from the paper's full Wasserstein metric.
  Average trials within pairs and bootstrap 5000 resamples of pairs. Bands are
  pointwise. Regenerate curves without downloads via python summarize.py reports/permutation.
- The [upstream MIT code](https://github.com/maria-larchenko/modflows/tree/ca5da1a2742fb6a63e03b7a1245662f47d278b24/src)
  is included under vendor/modflows with its license. We use Encoder,
  enc_preprocess and NeuralODE directly. Paper: Larchenko et al.,
  [Color Transfer with Modulated Flows](https://doi.org/10.1609/aaai.v39i4.32470), AAAI 2025.


## Parallel rectified flows for color transfer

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


## Inspect shuffled style images

The permutation run saves all eleven lossless shuffled RGB inputs and their
corresponding preview transfers for the first repeat of each selected example.
To view the whole 20-pair gallery without recomputing all five repeats:

    uv run --no-project python permutation.py --pairs 20 --examples 20 --repeats 1 --out results/gallery
    uv run --no-project python gallery.py results/gallery

Open results/gallery/index.html locally. Select a reference and move the slider.
The four panels show content, original style at encoder resolution, shuffled style and the resulting transfer. Each input is the actual 528 x 528
RGB array before the upstream reshape. Click a thumbnail to view the PNG.
The comparison sheets show 0, 10, 30, 50 and 100 percent selected positions.

