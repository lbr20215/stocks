# Stock Price Forecasting (ARIMA + GARCH) and Realized Volatility Prediction (Machine Learning)

A Jupyter notebook that analyses ten years of daily stock quotes in three steps:

1. **Forecasts the price** with ARIMA.
2. **Models the uncertainty** around that forecast with GARCH, giving honest prediction bands.
3. **Predicts realized volatility** (how bumpy the next 5 trading days will be) with several machine-learning models.

Everything is evaluated on a held-out test period the models never saw.

---


## What's inside the notebook

| Part | Content |
|---|---|
| 1 | Data cleaning, log returns, train/test split, ADF stationarity tests |
| 2 | ARIMA grid search (p, q from 0 to 3, chosen by BIC), one-day-ahead forecasts versus a naive benchmark, Ljung-Box residual checks |
| 3 | GARCH(1,1) normal, GARCH(1,1) Student-t and GJR-GARCH(1,1) Student-t, compared by AIC/BIC and checked on standardized residuals |
| 4 | ARIMA + GARCH price bands with a coverage test, and a 30-day fan chart |
| 5 | Realized volatility: feature construction, feature selection, model training with time-series cross-validation, scoring, plots and feature importance |
| 6 | Summary of results, limitations and next steps |

Each result in the notebook is followed by a plain-language explanation.

### Realized volatility setup

* **Target:** realized volatility over the next 5 trading days, `sqrt(252 × mean(squared daily returns))`, in annualized %. The data is daily only, so this is a daily-data estimate and not an intraday measure.
* **Features (6 kept from 12 candidates):** `rv_1`, `rv_5`, `rv_22`, `rv_66` (past realized volatility), `gk_5` (Garman–Klass range estimator) and `neg_ret_5` (average of recent losses). The set was chosen using **training data only**.
* **Models:** Persistence, HAR (OLS), Ridge, Lasso, Random Forest, Gradient Boosting, plus the Part 3 GARCH forecast as a reference.
* **Metrics:** RMSE, MAE, R² and QLIKE (a loss designed for volatility forecasts).
* **No look-ahead:** features use only information up to day *t*. Cross-validation uses expanding windows with a 5-day gap, and rows whose target window crosses the train/test border are dropped.

---

## Data

The notebook expects a CSV named `HistoricalQuotes.csv` with the columns:

```
Date, Close/Last, Volume, Open, High, Low
```

* Dates are `MM/DD/YYYY`, newest first. Prices carry a `$` sign, and the notebook cleans both.
* The included run uses 2,518 trading days from 2010-03-01 to 2020-02-28: 2,014 for training and 504 for testing.
* Any daily OHLCV file in this format works. The results above are specific to the supplied file.

---

## Getting started

```bash
git clone <your-repo-url>
cd <your-repo-name>

python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate

pip install pandas numpy matplotlib scipy statsmodels arch scikit-learn jupyter
jupyter notebook stock_arima_garch_rv_explained.ipynb
```

1. Place `HistoricalQuotes.csv` in the project folder (or in `data/`).
2. In the notebook, set `DATA_PATH` (first cell of Part 1) to a relative path such as `"HistoricalQuotes.csv"` or `"data/HistoricalQuotes.csv"`.
3. Run all cells from top to bottom. The full run takes about one minute.

### Tested with

Python 3.12, `statsmodels` 0.15, `arch` 9.0, `scikit-learn` 1.9. Older versions may need small changes (for example, `LassoCV` arguments differ between scikit-learn releases).

### Settings you can change

At the top of the notebook:

| Setting | Default | Meaning |
|---|---|---|
| `TRAIN_FRAC` | 0.80 | Share of days used for training |
| `RV_HORIZON` | 5 | Days ahead over which realized volatility is measured |
| `TRADING_DAYS` | 252 | Used to annualize volatility |
| `RANDOM_STATE` | 42 | Seed for the tree models |

---

## Suggested repository layout

```
.
├── README.md
├── stock_arima_garch_rv_explained.ipynb
└── data/
    └── HistoricalQuotes.csv      # check the data source's terms before publishing
```

---


## Ideas for next steps

* Average the best ML forecast with GARCH and compare scores.
* Predict **log** volatility, or add an external volatility index.
* Re-fit models on a rolling window (walk-forward validation).
* Try other volatility models (EGARCH, HAR-J) and intraday data.

---

## References (open access)

* Hyndman & Athanasopoulos, *Forecasting: Principles and Practice*: https://otexts.com/fpp3/
* `arch` documentation: https://arch.readthedocs.io/
* `statsmodels` ARIMA documentation: https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html
* scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html
