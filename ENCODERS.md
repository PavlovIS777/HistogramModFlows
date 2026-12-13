# Stage 2.2 · Image and histogram encoders

This stage compares encoders by distilling the same individual flows.
It is separate from direct conditional flow matching. The 8195 outputs
parameterize a 4 → 1024 → 3 tanh network. The loss is velocity MSE, with
gradients through the predicted parameters. It never regresses a teacher's
raw weights. The reference is Algorithm 1 and the [published training code](https://github.com/maria-larchenko/modflows/blob/ca5da1a2742fb6a63e03b7a1245662f47d278b24/train_encoder_v2.py).

## Prerequisites and live progress

Run commands in PowerShell or bash in the repository root with the Python
environment from README activated. Prepare the validation archive with
python prepare.py and training archive with python prepare.py --train.
The selected teacher recipe is documented in [TEACHERS.md](TEACHERS.md).
Do not start a second writer in a directory with an active job.

    python train_teachers.py --count 800 --device cuda --group 8 --batch 512 --steps 25000 --reflow 25000 --every 1000 --seed 42 --out results/reflow

Once results/reflow/config.json exists, a second terminal can prepare the bank:

    python teacher_bank.py --device cpu --follow
    python progress.py

The second command is a one-shot status check, usable in a separate terminal.
The bank builder waits for atomically exported models and times out after
900 seconds per missing teacher. Rerun the same commands after interruption.
The teacher trainer resumes at the last checkpoint. The bank reuses completed
files and checks their teacher fingerprints. To build after training, omit
--follow. The CPU builder limits itself to four PyTorch threads.

### Shared data

Every image contributes 8192 source pixels sampled without replacement
from the 528×528 resized input. For each x the builder stores z = T(x)
using 100 forward Euler steps of the individual Reflow teacher. Files
also include the RGB raster, histograms and weights. The full bank uses
about 1 GB and is ready only when results/bank/manifest.json exists.
Keep this directory together when transferring it between machines.
Use a fresh output directory for a different configuration.

At each update pick eight images and 1024 cached pairs per image with
replacement within each image, draw fresh t uniformly on [0,1] and query
the teacher at q = (1−t)x + tz. Minimize the mean squared difference
between predicted and teacher velocities at (q,t). In particular the target
is v_teacher(q,t), not z−x. The cache and reduced query count are deviations
from the original 10240 fresh pixels per image. All branches use the same
deterministic draws, independent of dropout and parameter initialization.

## Three-way pilot

    python encoder_pilot.py --bf16
    python progress.py

Run python prepare.py to fetch the published B6. To evaluate only that
checkpoint without any training or teacher bank, run

    python evaluate_encoders.py data/b6.pt --split dev --out results/encoder_pilot/official_b6/dev

The pilot evaluates the published checkpoint and trains hist16 and conv16
on the 800-item bank. Add --train-b6 to reproduce the original matched-budget
pilot with a fresh B6 instead. Each locally trained model gets 1000 Adam updates, seed 42,
and a checkpoint every 250 steps. BF16 applies only to encoder training.
Omit --bf16 on GPUs without support. Use a new --out when changing precision.
Each run evaluates the same 50 dev pairs in FP32. The driver checks pair IDs
and input SW1 values before combining results. The output directory
results/encoder_pilot contains comparison_official.csv and comparison_official.png
(comparison.csv and comparison.png with --train-b6), showing the first
four pairs in order. Regenerate them with --report-only. The local training folders
include history.jsonl with interval training loss and peak allocated MiB,
and dev/pairs.csv with individual scores. Input SW1 measures the palette
distance to the style before transfer. Improved pairs have lower style SW1
than input SW1. High grayscale SSIM alone can also mean almost no transfer.

## Controlled comparison

Train from scratch on the same machine and the same bank. Start sequentially
with the first three commands, then run the resolution ablation. The 10000-step
budget and learning rate are provisional settings. A short timing run can use
--steps 100 and later resume to --steps 10000. Use the same flags for all
models. --bf16 optionally autocasts the encoder on supported CUDA hardware.
The generated RF is always evaluated in FP32.

    python train_encoder.py b6 --device cuda --steps 10000
    python train_encoder.py hist16 --device cuda --steps 10000
    python train_encoder.py conv16 --device cuda --steps 10000
    python train_encoder.py hist8 --device cuda --steps 10000
    python train_encoder.py hist32 --device cuda --steps 10000

- B6 follows the original RGB memory reshape and normalization. Random
  flips and quarter turns preserve the histograms. An ImageNet initialization
  or a pretrained B6 teacher is not used.
- Both histogram architectures use a normalized joint RGB histogram with
  square-root features scaled by the square root of its dimension.
  The MLP uses two 512-unit SiLU layers. Bin counts are per channel.
- Conv16 applies three 3×3×3 convolutions over RGB bins with 16, 32, 64
  channels and strides 1, 2, 2, each followed by SiLU. Flattening the
  64×4×4×4 output preserves coarse absolute color location for the
  512-unit SiLU head. Both models predict 8195 parameters.
- Effective batch size is 8 with microbatches of 2. BatchNorm in B6 sees
  microbatches. Adam uses a constant 0.0001 learning rate. The budget,
  batch statistics and data differ from the full paper experiment.
- Checkpoint files in results/encoders/KIND include last.ckpt (every 1000
  updates and at completion), status.json and encoder.pt for inference.
  Rerunning the same command with a higher --steps resumes training.
  Use a different --out for a new experiment. Do not mix bank versions.

## Evaluation

    python evaluate_encoders.py results/encoders/b6/encoder.pt --split dev
    python evaluate_encoders.py results/encoders/hist16/encoder.pt --split dev
    python evaluate_encoders.py results/encoders/conv16/encoder.pt --split dev

Use --split test only after fixing the configuration on dev. Each split
pairs each image with its successor and wraps around. Dev uses DIV2K
0801–0850. Test uses 0871–0900, excluding the previous permutation study's
styles 0801–0820 and contents 0851–0870. Keep the same seed and solver
for all models. Outputs include pairs.csv, summary.json and preview strips.

Report style SW1, latent-to-uniform SW1, unclipped cycle RMSE and grayscale
SSIM after independent histogram equalization (11×11 Gaussian window).
SW1 uses 4096 draws and 64 directions. Timings cover one encoder call
including histogram construction, 8+8 Euler steps on the 256² preview
and their estimated combined time, excluding disk I/O. Screen results
on a dedicated device before interpreting speed. Do not compare directly
to the paper's DISTS and full Wasserstein scores.
