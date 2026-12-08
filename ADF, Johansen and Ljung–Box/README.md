# ADF, Johansen, and Ljung–Box Tests

This project illustrates three time-series tests on a simulated cointegrated pair. The data are generated rather than taken from financial or other real-world sources; the figure is an example of test behavior, not an empirical finding.

## What the tests ask

- **Augmented Dickey–Fuller (ADF):** Does an individual series contain a unit root? The implementation includes a constant, an optional trend, and selects the lag length by AIC.
- **Johansen trace test:** Do multiple integrated series share a common stochastic trend (are they cointegrated)? The implementation uses an unrestricted constant and reports trace statistics for the candidate cointegration ranks.
- **Ljung–Box:** Do residuals retain autocorrelation through a chosen lag? The test is applied to residuals from vector error-correction models (VECMs) with different lag specifications.

The tests are implemented with NumPy and SciPy rather than Statsmodels. The simulated series follow:

```text
Delta x_t = 1 + 0.7 * Delta x_(t-1) + e_(1t)
u_t       = 0.6 * u_(t-1) + e_(2t)
y_t       = 1.5 * x_t + u_t
```

where the innovations are independent standard normal variables. Both `x` and `y` are integrated, while `y - 1.5*x` is stationary, so the pair is cointegrated by construction.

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

Run the default example from this directory:

```bash
python adf_johansen_ljungbox.py
```

This simulates 500 observations with seed `0`, prints the test statistics and critical values, and saves `adf_johansen_ljungbox.png` in the current working directory. The figure contains the simulated series, ADF results for the levels and differences, Johansen trace statistics, and Ljung–Box statistics for VECM residuals.

Choose another simulation seed or output path with:

```bash
python adf_johansen_ljungbox.py --seed 3 --out fig.png
```

Run the Monte Carlo size and power checks instead of creating the figure with:

```bash
python adf_johansen_ljungbox.py --validate --reps 1000
```

The validation command reports rejection rates for selected null and alternative cases, checks Ljung–Box results across two VECM lag specifications, and prints an estimated cointegrating vector. Use `--reps` to change the number of replications.

## Critical values and limitations

The script uses asymptotic 5% critical values: MacKinnon values for ADF and MacKinnon–Haug–Michelis values for the two-variable Johansen trace test with an unrestricted constant. The Johansen critical values are calibrated for data with drift; the simulation includes drift for that reason. The Ljung–Box p-value uses a chi-square distribution with `h` degrees of freedom and does not adjust for estimated model parameters.

These are compact educational implementations with fixed critical values and a specific simulated design. They are useful for illustrating the tests, but should not replace a validated time-series library or a careful model-specification and inference workflow for empirical analysis.
