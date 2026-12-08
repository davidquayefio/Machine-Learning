# Cross-Validation Leakage in Time Series

This experiment compares shuffled 5-fold cross-validation with expanding-window walk-forward validation on simulated financial-style time series. Returns are generated as independent Gaussian noise, so they contain no predictable signal. The example demonstrates how overlapping future-return labels can make random cross-validation appear more accurate than a time-aware evaluation.

## Requirements

Python 3, NumPy, and Matplotlib are required. Install the dependencies from this directory with:

```bash
python -m pip install -r requirement.txt
```

## Run

From this directory, run:

```bash
python cv_leakage.py
```

The script simulates 300 datasets by default, prints mean accuracy for each label horizon, and saves `cv_leakage.png` in the current directory. Each dataset contains 1,000 observations. The model is an 11-nearest-neighbours classifier using four rolling-return features. Random validation uses shuffled 5-fold splits; walk-forward validation uses expanding training windows and purges a gap equal to the label horizon.

Set the random seed, dataset count, and output path with:

```bash
python cv_leakage.py --seed 3 --datasets 100 --out fig.png
```

The resulting accuracies are illustrative Monte Carlo results, not evidence of predictive performance on real financial data.
