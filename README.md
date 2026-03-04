# AI600 Assignment 2 — Quick, Draw! Architecture Search in MLPs

This repository contains my solution for **AI600 (Deep Learning), Spring 2026** assignment:
**“The Quick, Draw! Challenge: Architecture Search in MLPs.”**

The project studies how **width**, **depth**, and **training strategy** affect performance on a 15-class QuickDraw image classification task (28×28 grayscale sketches, flattened to 784 features).

## Author

- **Name:** Muhammad Sami Ul Basit  
- **Roll No:** 25280025

## Project Goal

Design and compare MLP architectures under a parameter budget, then build a final **Champion** model with better generalization.

The assignment is organized into:

- **Part A — Pancake (Width Focus):** shallow, very wide networks
- **Part B — Tower (Depth Focus):** deeper, stacked hidden layers
- **Part C — Champion:** best architecture + optimization improvements
- **Part D/E — Analysis & Rationale:** theoretical discussion, confusion analysis, and conclusions

## Final Outcome

- Best final validation performance reported: **~80.4%**
- Final model: **deep MLP (784 → 512 → 256 → 128 → 128 → 64 → 15)**
- Key improvements over baseline: **Dropout + GELU + LR Scheduler**
- Saved model weights: `champion_best.pt`
- Generated predictions: `predictions.csv` and `submission.txt`

## Repo Structure

```text
AI-600-Assignment-2/
├── 25280025_PA2.ipynb                 # Main notebook (all experiments)
├── 25280025_Assignment2_Report.pdf    # Full written report
├── champion_best.pt                   # Best trained model checkpoint
├── predictions.csv                    # Test predictions
├── submission.txt                     # Submission-formatted predictions
└── Output/
    ├── output-parta.png
    ├── output-partb.png
    ├── output-partc.png
    ├── confusion-matrix.png
    └── most-missed-classes.png
```

## Key Results Summary

### Part A — Pancake (Width)

| Hidden Size | Parameters | Train Acc | Val Acc |
|---|---:|---:|---:|
| 512  | 409,615   | 98.20% | 75.88% |
| 1024 | 818,191   | 99.98% | 76.31% |
| 2048 | 1,635,343 | 99.98% | 77.36% |

**Takeaway:** Width boosts memorization strongly, but gives limited validation gains.

### Part B — Tower (Depth)

| Architecture | Parameters | Train Acc | Val Acc |
|---|---:|---:|---:|
| [128, 128, 128, 128, 128] | 118,671 | 95.73% | 75.58% |
| [256, 256, 256, 256, 256] | 465,935 | 97.90% | 76.59% |
| [512, 256, 128, 128, 64]  | 570,703 | 98.19% | 77.15% |

**Takeaway:** Depth is more parameter-efficient than simply widening a shallow network.

### Part C — Champion (Architecture + Optimization)

| Variant | Parameters | Val Acc |
|---|---:|---:|
| Baseline deep MLP | ~570k | ~77.4% |
| + Dropout | ~570k | ~79.1% |
| + Dropout + GELU | ~570k | ~79.4% |
| + LR Scheduler | ~571k | **~79.6%** |
| Final report conclusion | ~570k | **~80.4%** |

## Visual Outputs

- Part A curves: `Output/output-parta.png`
- Part B curves: `Output/output-partb.png`
- Part C curves: `Output/output-partc.png`
- Confusion matrix: `Output/confusion-matrix.png`
- Hardest classes: `Output/most-missed-classes.png`

## Environment & Dependencies

Main packages used in the notebook:

- `python` (3.10+ recommended)
- `torch`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`
- `pandas`

Install example:

```bash
pip install torch numpy matplotlib seaborn scikit-learn pandas
```

## Data Expectations

The notebook expects processed NPZ files under:

```text
./processed_data/
├── quickdraw_train.npz
└── quickdraw_test.npz
```

From notebook config:

- `DATA_DIR = './processed_data'`
- `TRAIN_FILE = './processed_data/quickdraw_train.npz'`
- `TEST_FILE = './processed_data/quickdraw_test.npz'`

## How to Run

1. Open `25280025_PA2.ipynb`.
2. Ensure the QuickDraw processed data files are placed in `./processed_data`.
3. Run cells in order:
   - dataset + loaders
   - Part A experiments
   - Part B experiments
   - Part C champion training/ablation
   - evaluation + confusion analysis
   - test inference/export
4. Check generated outputs:
   - model checkpoint: `champion_best.pt`
   - predictions: `predictions.csv` / `submission.txt`

## Main Conclusions

- **Width alone** primarily improves memorization, not generalization.
- **Depth** offers better representation learning per parameter.
- **Regularization + scheduling** (especially dropout and LR decay) are crucial for closing the train/validation gap.
- The final Champion provides the best trade-off under the assignment constraints.

## Reference

- Full report: `25280025_Assignment2_Report.pdf`
- Notebook implementation: `25280025_PA2.ipynb`
