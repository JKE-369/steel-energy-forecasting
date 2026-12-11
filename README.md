# Energy Load Forecasting for Steel Production: SARIMA vs LightGBM

Electricity is one of the largest operating costs in steel production, and load swings with heavy machinery cycles. This project compares a statistical model (SARIMA) with a machine learning model (LightGBM) for short-term energy load forecasting, to support demand planning, shift sizing and peak shaving.

Built as a group project in Production and Logistics Management (M.Eng. Applied Artificial Intelligence for Digital Production Management, Deggendorf Institute of Technology, Campus Cham, winter semester 2025/26).

## Dataset

[Steel Industry Energy Consumption](https://doi.org/10.24432/C52G8C) from the UCI Machine Learning Repository (ID 851), about one year of measurements at 15-minute intervals. The target is `Usage_kWh`. The notebook downloads the data automatically with `ucimlrepo`.

Preprocessing: timestamps converted to a `DatetimeIndex`, resampling to the selected frequency, and linear interpolation of missing values. Reactive power, CO2 and NSM columns are carried along as additional series.

## Models

| | SARIMA (statistical) | LightGBM (machine learning) |
|---|---|---|
| Inputs | Target history only | Hour, day of week, month, `lag_1`, seasonal lag, rolling mean |
| Seasonality | Seasonal period matching the frequency (96 for 15-minute data, 24 for hourly) | Seasonal lag with the same period |
| Configuration | `order=(1,1,1)`, `seasonal_order=(0,1,0,s)`, trained on the last 2,000 points | 600 boosting rounds, RMSE objective |

## Evaluation

- **Split:** the last N steps are held out as the test set, for example the last 7 days (672 steps) at 15-minute frequency or 168 steps at hourly frequency.
- **Metrics:** RMSE, which penalizes sharp spikes, and MAE, the average error in kWh per interval.
- **Plots:** actual vs SARIMA vs LightGBM, residual analysis, and trend/seasonal decomposition.

## Results

- LightGBM followed sharp peaks and drops more closely, and its residuals were centred closer to zero.
- SARIMA captured the daily wave but smoothed out sudden operational drops.
- The data shows strong daily and weekly cycles driven by production shifts.

## Interactive notebook

The notebook contains an `ipywidgets` interface: pick a timeframe (15 minutes, 1 hour, 1 day, 1 week or 1 month), click **Initialize & Train**, and switch between forecast comparison, error analysis and trend decomposition plots. The widgets only work when the notebook runs, so they do not appear in GitHub's static preview.

## Run it

Open the notebook in Google Colab or Jupyter and run all cells. Locally:

```bash
pip install -r requirements.txt
jupyter notebook energy_forecasting_sarima_vs_lightgbm.ipynb
```

## Limitations and next steps

- LightGBM uses `lag_1` (the actual value one step earlier), so on the test set it makes one-step-ahead predictions, while SARIMA forecasts the whole test window from the training data alone. This favours LightGBM. A fair comparison would forecast LightGBM recursively or compare both models one step ahead.
- SARIMA orders were set by hand; a search over (p, d, q)(P, D, Q) with `pmdarima` could improve it.
- A single train/test split is used; rolling-origin cross-validation would give more reliable error estimates.

## Team

Bilal Shahid, Sathwik Pannati, Joel Kuriyen Elias and Enock Zaake.
