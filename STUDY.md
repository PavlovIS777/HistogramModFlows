# DIV2K preprocessing study on a single H100

Use Python 3.11 or 3.12 with a CUDA PyTorch environment on a persistent GPU node.
Allow 15 GB free plus your Python environment. Run in the unzipped Palette-H100
directory. The bundle contains both train packs, validation images and the published
B6. Do not unpack the nested archives. With a fresh Git checkout only, build
these inputs first using python prepare.py --train, python prepare.py,
python pack_rf.py and python pack_rf.py --sample.

    bash study.sh setup
    bash study.sh smoke
    bash study.sh all

Skip setup if the environment already has requirements.txt and CUDA enabled.
Smoke uses two training and two dev images in results/palette_smoke.
The full run writes to results/palette. For separate jobs on one device use
the following stages in order, or run all once. Resume by running the same
command in the same directory. Run only one writer at a time.

    bash study.sh teachers
    bash study.sh tune
    bash study.sh train
    bash study.sh test

## Controlled experiment

- Both branches use the same 800 original DIV2K training files. Resize uses
  PIL bilinear 528×528. Sample uses 278784 distinct positions from the native
  RGB raster with NumPy seed 42 + image ID. The sample is fixed for that image.
  Both RF and histogram use the same input within a branch.
- Teachers uses FP32, 64 independent RFs at a time, 2048 pixels per RF per
  update, Adam 5e-4, 50000 RF and 50000 Reflow updates. Targets use 100
  Euler steps. See A100.md for implementation details. Each branch has its
  own teachers/rf/state_dict, teacher bank and CNN checkpoints. Each bank
  caches 8192 source and latent pairs per image.
- Tune trains four conv16 models per branch, crossing Adam LR 3e-5 and 1e-4
  with batches 8 and 32. Each uses 1024 velocity queries/image, seed 42 and
  2000 updates. Keep the lowest average dev style SW1 across the two
  branches. Train continues that configuration in both branches to 30000
  updates. Choose one common checkpoint step from 2000, 10000, 20000 and
  30000 by the same criterion. Inspect selection.json and final.json.
- Dev uses 50 cyclic pairs (0801–0850). Test uses 30 separate cyclic pairs
  (0871–0900). The released B6 retains its original preprocessing. Both
  source and target colors for SW1 come from native-resolution originals,
  4096 draws and 64 common directions. Do not compare directly with past
  resized-image scores. Gray SSIM and previews use a common 256² raster.
  Encoder timings exclude preprocessing, I/O and sampling.
- Permute only the prepared RGB tuples on the encoder side, independently
  for content, style and both, with 11 fractions and 3 repetitions. The
  rendered probes stay fixed. Endpoints compare output RGB after clipping
  on a 0–255 scale. Field changes use 4096 content probes and times.
  A joint histogram is invariant to permutations of the supplied multiset.
  Repeating sampling or resizing a shuffled original can change that multiset.
- comparison/summary.csv reports quality and maximum observed sensitivity.
  See comparison/transfers.png, comparison/sensitivity.png, sensitivity.csv
  and per-model pairs.csv and permutations.csv. A zero change alone does
  not establish good transfer. Compare style SW1, cube SW1, cycle RMSE and
  gray SSIM together. Published B6 was trained under different conditions.
  This experiment does not establish statistical equivalence.
