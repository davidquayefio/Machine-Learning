# LSTM vs. GARCH Volatility Forecasting

This experiment compares one-step-ahead volatility forecasts from a manually implemented, NumPy-based LSTM and a conventional GARCH(1,1) model. Returns are simulated from a GJR-GARCH process, which includes an asymmetric response to negative returns (a leverage effect).

## Experiment

Each dataset contains 4,500 simulated daily returns. The script uses the first 3,000 observations for LSTM training, the next 500 for validation and early stopping, and the final 1,000 for testing. The GARCH(1,1) parameters are estimated by Gaussian maximum likelihood using the training and validation observations.

The LSTM has one layer with 16 hidden units and uses a 30-day window of returns and absolute returns as input features. It is trained with a Gaussian likelihood loss and early stopping. Its forward and backward passes are implemented directly in NumPy.

The simulation uses:

```text
r_t = sigma_t z_t,                  z_t ~ N(0, 1)
sigma_t^2 = omega
            + (alpha + gamma * 1[r_(t-1) < 0]) * r_(t-1)^2
            + beta * sigma_(t-1)^2
```

with `omega = 0.05`, `alpha = 0.04`, `gamma = 0.12`, and `beta = 0.85`. The script repeats the experiment for 20 random seeds and compares forecast RMSE against the simulated latent volatility. It also computes Gaussian negative log-likelihood and an oracle forecast, but the printed summary and figure focus on RMSE.

## Requirements

- Python 3
- NumPy
- SciPy
- Matplotlib

Install the required packages with:

```bash
python -m pip install numpy scipy matplotlib
```

## Run

From this directory, run:

```bash
python lstm_vs_garch.py
```

The script prints the mean and median RMSE for each model and how often GARCH has lower RMSE across the 20 datasets. It saves `lstm_vs_garch_volatility.png` in the current working directory. The figure shows forecasts for the first 250 test days of the first dataset and the RMSE distribution across all 20 datasets.

## Interpretation and limitations

This is a controlled, simulated comparison, not evidence that either model will perform similarly on real financial data. The simulated volatility process is known, and its parameters are fixed; results depend on that data-generating process, the chosen model settings, and the random seeds. The oracle forecast uses the known simulated volatility and is a reference rather than a fitted model.
