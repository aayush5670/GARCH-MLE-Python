# GARCH(1,1) Volatility Modeling & Value at Risk (VaR)

A quantitative finance Jupyter notebook implementing a **GARCH(1,1)** volatility model from scratch using Maximum Likelihood Estimation (MLE), cross-validating it against Python's `arch` library, forecasting 30-day business-day volatility, and estimating parametric **Value at Risk (VaR)** for the **NIFTY 50 (`^NSEI`)** index.

---

## Features

* **Automated Market Data Pipeline**: Downloads the trailing 365 calendar days of daily closing prices for `^NSEI` using `yfinance` and computes daily log returns.
* **Custom GARCH(1,1) MLE from Scratch**: Defines the Gaussian log-likelihood objective function, enforces positivity and stationarity constraints, and optimizes parameters (`mu`, `omega`, `alpha`, `beta`) via `scipy.optimize.minimize` (Nelder-Mead).
* **Multi-Step Volatility Forecasting**: Generates an iterative 30-business-day conditional volatility forecast aligned to future business dates with `pandas.bdate_range`.
* **Visualization**: Plots realised residuals, in-sample conditional volatility, and the 30-day volatility forecast curve using `matplotlib`.
* **Industry-Standard Benchmarking**: Fits an equivalent `Constant Mean - GARCH(1,1)` model using the `arch` package to compare parameter estimates, log-likelihood, AIC, and BIC.
* **Parametric VaR Estimation**: Computes a 30-day horizon of 1-day 95% confidence parametric VaR figures for a ₹1,000,000 INR portfolio.

---

## Methodology

### Log Returns

Daily continuously compounded returns are calculated from closing prices $P_t$:

$$
r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)
$$

### GARCH(1,1) Specification

The residual at time $t$ is $\varepsilon_t = r_t - \mu$, and the conditional variance $\sigma_t^2$ evolves as:

$$
\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2
$$

Subject to positivity and covariance stationarity constraints:

$$
\omega > 0, \quad \alpha \ge 0, \quad \beta \ge 0, \quad \alpha + \beta < 1
$$

The unconditional long-run daily volatility is:

$$
\sigma_{\text{LR}} = \sqrt{\frac{\omega}{1 - \alpha - \beta}}
$$

### Parametric Value at Risk (VaR)

For a portfolio value $V$, confidence level quantile $z_\alpha = \Phi^{-1}(\alpha)$, expected daily return $\mu$, and forecasted daily volatility $\sigma_{t+h}$:

$$
\text{VaR}_{t+h} = V \cdot \left(z_\alpha \sigma_{t+h} - \mu\right)
$$

---

## Project Structure

```text
.
├── GARCH_Model.ipynb   # Main notebook: data, custom MLE, forecasting, arch benchmark, VaR
└── README.md           # Project documentation
```

---

## Installation & Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Create and activate a virtual environment** (recommended; notebook built with Python 3.13.2)

   ```bash
   python -m venv .venv
   source .venv/bin/activate      # macOS / Linux
   # .venv\Scripts\activate       # Windows
   ```

3. **Install dependencies**

   ```bash
   pip install numpy pandas yfinance matplotlib scipy arch jupyter
   ```

4. **Launch the notebook**

   ```bash
   jupyter notebook GARCH_Model.ipynb
   ```

---

## Sample Results (`^NSEI`)

Recorded from the notebook run on **December 18, 2026** (trailing 365 calendar days, **245** daily log-return observations). Because `yfinance` fetches a rolling window ending on `datetime.today()`, your numbers will update when you re-run the notebook.

### Custom MLE vs. `arch` Package Benchmark

| Metric | Custom MLE (Nelder-Mead) | `arch` Package |
| --- | ---: | ---: |
| Mean ($\mu$) | `0.000071` (`7.1e-05`) | `-0.000322` (`-3.2165e-04`) |
| Omega ($\omega$) | `5e-06` | `1.7544e-06` |
| Alpha ($\alpha$) | `0.1051` | `0.1000` |
| Beta ($\beta$) | `0.8356` | `0.8800` |
| Persistence ($\alpha + \beta$) | `0.9407` | `0.9800` |
| Long-Run Daily Volatility | `0.0088` | — |
| Log-Likelihood | `811.7999` | `812.255` |
| AIC | — | `-1616.51` |
| BIC | — | `-1602.50` |

### 30-Day Volatility & Parametric VaR Forecast (95% Confidence, ₹1,000,000 Portfolio)

| Forecast Day | Forecasted Daily Volatility | Projected 1-Day VaR (INR) |
| --- | ---: | ---: |
| Day 1 | `0.007519` | ₹12,296.17 |
| Day 10 | `0.008075` | ₹13,210.09 |
| Day 15 | `0.008265` | ₹13,523.30 |
| Day 20 | `0.008403` | ₹13,749.53 |
| Day 30 | `0.008575` | ₹14,033.71 |

---

## Configuration

You can customize the analysis by modifying the following variables in `GARCH_Model.ipynb`:

| Variable | Default Value | Description |
| --- | --- | --- |
| `ticker` | `'^NSEI'` | Yahoo Finance ticker symbol |
| `start_date` | `end_date - timedelta(365)` | Lookback window length in calendar days |
| `n_forecast` | `30` | Number of business days to forecast |
| `confidence_level` | `0.95` | Confidence level for parametric VaR |
| `portfolio_value` | `1000000` | Portfolio exposure in INR |

---

## Potential Enhancements

* **Distribution assumptions**: Both models assume normally distributed returns; extending to Student-$t$ innovations can better capture fat tails in equity indices.
* **Optimization robustness**: `Nelder-Mead` is derivative-free and sensitive to initialization; comparing against constrained gradient-based methods (such as `L-BFGS-B` or `SLSQP`) can bring the custom MLE even closer to `arch`.

---

## Disclaimer

This repository is for educational and research purposes only and does not constitute financial or investment advice.

## License

This project is licensed under the MIT License — see the `[LICENSE]` file..