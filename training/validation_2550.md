# Historical out-of-sample validation: GICS 2550

This **separate diagnostic** does not overwrite `model_2550.json` or change the Streamlit forecasts.
Training target years: FY2020–FY2023. Test target years: FY2024–FY2025.
Each row uses historical information only through the fiscal year before its target.
Forward selection (p < 0.05, previous-year ROA forced), coefficients, and winsor limits are learned from training rows only.
The training dataset pools company-years, so observations for the same company can be correlated. This is a historical holdout, not a fully independent-company test.
The existing deployed model instead trains on a single FY2025 cross-section; these scores are **not** performance metrics for that exact deployed fit.

Complete training company-years: 328; complete test company-years: 165.
Selected variables: roa, ocf_assets, rev_growth, sga_rev.

## Out-of-sample performance

| Period   | Model                    |   N |    MAE |   RMSE |   R_squared |
|:---------|:-------------------------|----:|-------:|-------:|------------:|
| FY2024   | Forward-selection OLS    |  84 | 0.0415 | 0.0715 |      0.5028 |
| FY2024   | Prior-year ROA benchmark |  84 | 0.0371 | 0.0609 |      0.6392 |
| FY2025   | Forward-selection OLS    |  81 | 0.0390 | 0.0685 |      0.5147 |
| FY2025   | Prior-year ROA benchmark |  81 | 0.0334 | 0.0592 |      0.6376 |
| Combined | Forward-selection OLS    | 165 | 0.0403 | 0.0700 |      0.5090 |
| Combined | Prior-year ROA benchmark | 165 | 0.0353 | 0.0601 |      0.6389 |

MAE and RMSE are in ROA units (e.g. 0.05 = 5 percentage points). Lower is better.
Test R-squared can be negative and is not directly comparable with in-sample training R-squared.

## Fitted coefficients (training only)

| Variable   |   Coefficient |
|:-----------|--------------:|
| const      |       0.03331 |
| roa        |       0.24949 |
| ocf_assets |       0.39491 |
| rev_growth |      -0.10279 |
| sga_rev    |      -0.07653 |

## Limitations

The complete-case filter requires all 11 candidate predictors even when the final model uses fewer.
The same company may appear in different training and test fiscal years; tests are separated by time, not by firm.
No interval-calibration claim is made by this analysis.