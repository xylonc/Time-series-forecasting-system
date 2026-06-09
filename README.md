# Financial Time-Series Forecasting Pipeline

A modular pipeline for forecasting equity price series. It loads historical prices, transforms them into a stationary series, fits an ARIMA model, evaluates the forecast, and reconstructs predictions back into price space for plotting.

The emphasis here is on doing the time-series methodology correctly — making the series stationary before modelling, verifying that it actually is, and validating in a way that doesn't leak future information — rather than on chasing the lowest error number. This README explains those choices, because they are the point.

---

## Pipeline stages

```
load prices  →  log returns  →  stationarity check (ADF)  →  train/test split
            →  fit ARIMA  →  forecast  →  evaluate (RMSE)  →  reconstruct prices  →  plot
```

Each stage lives in its own module (`data/`, `evaluation/`, `models/`, `Plots/`) and is wired together in `pipeline.py`, so a stage can be swapped or tested in isolation.

---

## Running it

```bash
git clone https://github.com/xylonc/Time-series-forecasting-system.git
cd Time-series-forecasting-system
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

python main.py AAPL
```

Pass any ticker as the argument. Configuration (date range, train ratio) lives in `config.py`.

---

## Methodology & design decisions

### Model log returns, not raw prices

The pipeline never fits a model to raw prices. It first converts them to log returns:

```python
log_prices = np.log(price_series)
returns = log_prices.diff().dropna()
```

**Why:** ARIMA assumes the series is stationary — roughly, that its statistical properties (mean, variance) don't drift over time. Raw equity prices are the opposite: they trend, and their variance grows with price level. Fitting ARIMA directly to prices would violate the model's core assumption and produce forecasts that lean on a trend the model can't legitimately extrapolate. Log returns remove the trend and stabilise the variance, giving ARIMA a series it can actually model. Logs (rather than simple returns) also make the returns additive over time, which is what lets the pipeline reconstruct prices cleanly at the end.

### Verify stationarity — don't assume the transform worked

After computing returns, the pipeline runs an Augmented Dickey-Fuller test rather than trusting that "log returns are stationary" as folklore:

```python
result = adfuller(series)
is_stationary = result[1] < 0.05   # reject the unit-root null
```

**Why:** the log-return transform usually produces a stationary series, but "usually" is not "always," and silently assuming it is how you ship a model built on a false premise. The ADF test makes the assumption explicit and checkable — if the p-value doesn't clear the threshold, that's a signal to difference further or reconsider, not to proceed blindly. The cost is one function call; the benefit is that a foundational assumption is verified instead of hoped for.

### Walk-forward validation, not a single static split

The pipeline supports walk-forward validation: starting from an initial window, it refits the model at each step and forecasts one point ahead, rolling forward through the series.

```python
for t in range(initial_window, len(series)):
    train = series[:t]
    model = model_class(**model_kwargs)
    model.fit(train)
    forecast = model.forecast(steps=1)[0]
```

**Why:** a single train/test split is misleading for time series. Real forecasting only ever has *past* data available, but a static split lets you tune against one fixed future window, which quietly flatters the model. Walk-forward mirrors how a forecast is actually made in production — train on everything up to now, predict the next step, then move forward — so its error estimate is a far more honest picture of out-of-sample performance. It costs more compute (a refit per step), which is the deliberate trade for a trustworthy number.

### Reconstruct prices from return forecasts

Because the model predicts returns, the forecasts are converted back to price space before plotting:

```python
cumulative_returns = log_return_preds.cumsum()
price_preds = last_price * np.exp(cumulative_returns)
```

**Why:** returns are what the model can legitimately forecast, but prices are what a human actually wants to see. Cumulatively summing log returns and exponentiating from the last known price is the mathematically correct inverse of the log-return transform — it's the reason logs were chosen over simple returns in the first place.

---

## Evaluation

Forecasts are scored with RMSE (root mean squared error) on the return series. A directional-accuracy metric (did the model get the sign of the move right?) is also implemented in `evaluation/metric.py` — sign accuracy often matters more than magnitude for trading-style use cases, though the current pipeline reports RMSE as the primary number.

---

## Stack

Python · yfinance (price data) · Pandas · NumPy · Statsmodels (ARIMA, ADF) · Matplotlib.

---

## Limitations & next steps

- **ARIMA order is fixed at (1, 0, 1).** A principled next step is to choose the order from ACF/PACF inspection or an information-criterion search (e.g. AIC) rather than fixing it by hand.
- **Single model.** A naive baseline (forecast = last value, or the mean) belongs alongside ARIMA so improvements can be measured against a floor — a model is only "good" relative to the simplest thing that could work.
- **Returns-only evaluation.** Reconstructed-price error is reported visually via the plot but not yet as a numeric metric.
