# Three-way pilot on DIV2K

[Protocol](../../ENCODERS.md) · [Main comparison](comparison.csv)

## Published checkpoint reference

Run python encoder_pilot.py --bf16 for the [published B6 comparison](comparison_official.csv).
On the same 50 dev pairs the published checkpoint reached mean style SW1
0.04224 versus 0.06864 for conv16 and 0.12201 for hist16. It beat conv16
on 47 pairs. This measures transfer quality under a shared evaluation protocol.
Training data and budgets differ. The official training cost is left blank.

## Matched training budget

RTX 4070 Ti, PyTorch 2.13.0+cu130, seed 42. Run python encoder_pilot.py --bf16 --train-b6.
All encoders started from scratch with Adam at 1e-4. Training seconds cover
the update loop, excluding bank construction, loading and validation.
Mean input SW1 was 0.16301 on the same 50 dev pairs. Lower style SW1 is better.

| Encoder | Style SW1 | Improved pairs | Gray SSIM | Train seconds |
|---|---:|---:|---:|---:|
| Histogram MLP | 0.12201 | 35 | 0.9731 | 7.83 |
| Histogram 3D CNN | 0.06864 | 49 | 0.9717 | 9.05 |
| EfficientNet-B6 | 0.29423 | 13 | 0.4387 | 295.47 |

The CNN achieved lower style SW1 on 48 pairs against the MLP and all 50
against B6. B6 produced extreme latent values on some inputs (cube SW1
above 1 for 20 images). This is a short, single-seed training comparison.
It does not evaluate the authors' pretrained checkpoint. Test remains unused.

![Paired gains and training losses](pilot.png)

## Follow-up diagnostics

    python train_encoder.py hist16 --device cuda --bf16 --steps 1000 --every 250 --lr 3e-5 --out results/encoder_pilot/hist16_low
    python evaluate_encoders.py results/encoder_pilot/hist16_low/encoder.pt --device cuda --split dev --out results/encoder_pilot/hist16_low/dev
    python recalibrate_b6.py
    python evaluate_encoders.py results/encoder_pilot/b6_bn/encoder.pt --device cuda --split dev --out results/encoder_pilot/b6_bn/dev
    python plot_pilot.py

The MLP had large loss spikes after update 700. At 3e-5 its mean style SW1
reached 0.09775 (37 improved pairs). The CNN still won 46 of 50 comparisons.
Recomputing B6 BatchNorm statistics on the 800 training images in batches of
16 with dropout disabled reduced mean style SW1 to 0.17369 (25 improved pairs).
The training microbatch was 2. Calibration helped, but the mean transfer
still failed to improve on the input. These diagnostics are separate from
the main comparison. Each CSV named after a model contains individual pairs.
JSONL files contain training loss averaged over successive 50-update intervals.
