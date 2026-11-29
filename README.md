# Future ROA Predictor

A Streamlit app that forecasts a company's next-year return on assets (ROA) using regression models built with **forward selection**, one per GICS industry group (2010, 2550, 3520, 4510, 4530). Type a stock ticker and the app pulls the latest annual financial statements from Yahoo Finance (via `yfinance`), computes the model inputs, and forecasts ROA for the next fiscal year with a company-specific 95% range.

![App screenshot](app_screenshot.png)

## Repository layout

```
app.py                          Streamlit app (entry point)
requirements.txt                Packages for Streamlit Community Cloud
data/complete_companies_2014-2025.xlsx   Training data (Compustat annual, 2014-2025)
training/
  roa_model.py                  Variable construction, forward selection, volatility range, reporting
  train_2010.py ... train_4530.py   One training script per industry group
  requirements-training.txt     Extra packages needed to run training (statsmodels, scipy, ...)
  results/
    results_<group>.md          Step-by-step report (renders on GitHub)
    model_<group>.json          Final coefficients and range parameters (used by app.py)
```

## Method

**Target (y):** FY2025 ROA, where ROA = net income / average total assets.

**Predictors (x):**
* **5-year averages (FY2020–2024):** revenue growth, gross profit growth, SG&A growth
* **Most recent fiscal year (FY2024):** previous year ROA, gross margin, operating margin, SG&A / revenue, asset turnover (revenue / average assets), GM change, OM change, OCF / average assets

**Sample:** one observation per company, limited to companies with FY2024 revenue of at least $500 million (very small companies have erratic ROA).

**Steps for each industry group**

1. Compute each ratio from the raw columns (`revt, gp, xsga, oiadp, ni, at, oancf`).
2. Winsorize every variable at the 1st / 99th percentile to limit the effect of outliers.
3. Start with **previous year ROA always in the model**. Try adding each remaining variable, add the one with the lowest p-value if p < 0.05, and repeat until nothing qualifies.
4. Fit a second regression, |miss| = a + b × ROA volatility, to size each company's 95% range (below).
5. Store the coefficients and range parameters in `app.py`.

## Results

| Group | Industry | Variables (order entered) | Adj. R² | Companies |
|---|---|---|---|---|
| [2010](training/results/results_2010.md) | Capital Goods | Prev. year ROA, OCF/avg assets, OM change, OM, Asset turnover | 0.508 | 205 |
| [2550](training/results/results_2550.md) | Consumer Discretionary Distribution & Retail | Prev. year ROA, GM change | 0.774 | 81 |
| [3520](training/results/results_3520.md) | Pharmaceuticals, Biotechnology & Life Sciences | Prev. year ROA, OM, OCF/avg assets, GM | 0.685 | 59 |
| [4510](training/results/results_4510.md) | Software & Services | Prev. year ROA, OM, OCF/avg assets, 5-yr SG&A growth | 0.767 | 75 |
| [4530](training/results/results_4530.md) | Semiconductors & Semiconductor Equipment | Prev. year ROA, OCF/avg assets, 5-yr GP growth | 0.816 | 57 |

## Company-specific 95% range

Companies whose ROA has been volatile are harder to predict, so the range is sized for each company:

* **ROA volatility** = standard deviation of the company's yearly ROA over the last 5 fiscal years
* **Company-specific s = 1.2533 × (a + b × ROA volatility)**, where a and b come from regressing each training company's absolute miss on its ROA volatility. 1.2533 = √(π/2) converts an average miss into a standard deviation.
* **95% range = forecast ± 2 × s**
* If more volatile companies did not have bigger misses in an industry (b ≤ 0), that industry uses one range for every company (± 2 × residual standard error).

| Group | Single industry-wide range | Median company's range | Training companies inside their range |
|---|---|---|---|
| 2010 | ± 9.4% | ± 6.7% | 92.2% |
| 2550 | ± 9.3% | ± 7.1% | 90.1% |
| 3520 | ± 10.2% | ± 8.2% | 89.8% |
| 4510 | ± 9.1% | ± 6.7% | 92.0% |
| 4530 | ± 10.1% | ± 10.1% (industry-wide; volatility not used) | 98.2% |

In the app: the same inputs are computed from the company's latest reported fiscal year on Yahoo Finance (growth rates averaged over the available years, usually 4). Companies below $500M revenue get a warning. A manual-entry mode is available as a fallback.

## Run the app

Locally: `pip install -r requirements.txt` then `streamlit run app.py`.

Streamlit Community Cloud: push this repo to GitHub, go to share.streamlit.io, choose **Create app**, pick the repo and branch, and set the main file to `app.py`.

## Re-run training

```
pip install -r training/requirements-training.txt
python training/train_2010.py      # likewise 2550, 3520, 4510, 4530
```

Then copy the new numbers from `training/results/model_<group>.json` into the `MODELS` dictionary in `app.py`.
