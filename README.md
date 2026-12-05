# CIFAR-100 All-CNN-C Study

This project explores whether increasing the depth of All-CNN-C or extending its training schedule improves top-1 accuracy on CIFAR-100. It also compares the training cost of both changes against the baseline.

[Research report](reports/main.pdf) · [Training curves](reports/figures/training-comparison.png) · [Saved results and models](results/)

## Results and models

| Experiment | Convolutions | Epochs | Test top-1 | Change vs. E0 | Training time |
| --- | ---: | ---: | ---: | ---: | ---: |
| [E0 · Baseline](configs/e0.yaml) | 9 | 350 | 65.36% | — | 5.78 h |
| [E1 · Longer schedule](configs/e1.yaml) | 9 | 700 | **65.99%** | +0.63 pp | 12.81 h |
| [E2 · Greater depth](configs/e2.yaml) | 18 | 350 | 1.00% | −64.36 pp | 15.50 h |

Extending the training schedule improved test accuracy from 65.36% to 65.99% while more than doubling training time. The deeper model failed to learn under the tested settings and scored 1.00% on the test set. Each configuration was run once with the same seed, and the final checkpoint was evaluated on the official 10,000-image test set.

## Run an experiment

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/). Prepare the shared CIFAR-100 cache once, then choose one of the three locked configurations above.

```bash
uv sync --locked
uv run python scripts/prepare.py --config configs/e0.yaml
uv run python scripts/train.py --config configs/e0.yaml --device auto
```

Training starts from scratch and prints the new run path when it finishes. To score the final model on the held-out test set, replace the placeholder with that path.

```bash
uv run python scripts/evaluate.py --run 'runs/<run-id>' --confirm-final-test
```

Use `scripts/report.py` with the original completed runs under `runs/`. The published `results/` directories contain the saved models and metrics for inspection. Pass all three run paths to `--runs` to generate CSV and Markdown comparisons and training curves. Use `--help` on any script for options.

Build the paper with `latexmk -cd -pdf reports/main.tex` (TeX Live). Run the unit tests with `uv run pytest`.
