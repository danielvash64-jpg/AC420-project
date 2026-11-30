# Historical out-of-sample validation: GICS 3520

This **separate diagnostic** does not overwrite `model_3520.json` or change the Streamlit forecasts.
Training target years: FY2020–FY2023. Test target years: FY2024–FY2025.
Each row uses historical information only through the fiscal year before its target.
Forward selection (p < 0.05, previous-year ROA forced), coefficients, and winsor limits are learned from training rows only.
The training dataset pools company-years, so observations for the same company can be correlated. This is a historical holdout, not a fully independent-company test.
The existing deployed model instead trains on a single FY2025 cross-section; these scores are **not** performance metrics for that exact deployed fit.

Complete training company-years: 218; complete test company-years: 116.
Selected variables: roa, ocf_assets, rev_growth.

## Out-of-sample performance

| Period   | Model                    |   N |    MAE |   RMSE |   R_squared |
|:---------|:-------------------------|----:|-------:|-------:|------------:|
| FY2024   | Forward-selection OLS    |  57 | 0.0422 | 0.0583 |      0.6409 |
| FY2024   | Prior-year ROA benchmark |  57 | 0.0449 | 0.0657 |      0.5444 |
| FY2025   | Forward-selection OLS    |  59 | 0.0418 | 0.0701 |      0.5243 |
| FY2025   | Prior-year ROA benchmark |  59 | 0.0529 | 0.0847 |      0.3062 |
| Combined | Forward-selection OLS    | 116 | 0.0420 | 0.0646 |      0.5812 |
| Combined | Prior-year ROA benchmark | 116 | 0.0490 | 0.0759 |      0.4211 |

MAE and RMSE are in ROA units (e.g. 0.05 = 5 percentage points). Lower is better.
Test R-squared can be negative and is not directly comparable with in-sample training R-squared.

## Fitted coefficients (training only)

| Variable   |   Coefficient |
|:-----------|--------------:|
| const      |      -0.01373 |
| roa        |       0.30334 |
| ocf_assets |       0.58639 |
| rev_growth |      -0.03419 |

## Limitations

The complete-case filter requires all 11 candidate predictors even when the final model uses fewer.
The same company may appear in different training and test fiscal years; tests are separated by time, not by firm.
No interval-calibration claim is made by this analysis.