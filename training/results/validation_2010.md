# Historical out-of-sample validation: GICS 2010

This **separate diagnostic** does not overwrite `model_2010.json` or change the Streamlit forecasts.
Training target years: FY2020–FY2023. Test target years: FY2024–FY2025.
Each row uses historical information only through the fiscal year before its target.
Forward selection (p < 0.05, previous-year ROA forced), coefficients, and winsor limits are learned from training rows only.
The training dataset pools company-years, so observations for the same company can be correlated. This is a historical holdout, not a fully independent-company test.
The existing deployed model instead trains on a single FY2025 cross-section; these scores are **not** performance metrics for that exact deployed fit.

Complete training company-years: 787; complete test company-years: 411.
Selected variables: roa, ocf_assets, asset_turn, om, sga_rev, sga_growth.

## Out-of-sample performance

| Period   | Model                    |   N |    MAE |   RMSE |   R_squared |
|:---------|:-------------------------|----:|-------:|-------:|------------:|
| FY2024   | Forward-selection OLS    | 206 | 0.0314 | 0.0539 |      0.4672 |
| FY2024   | Prior-year ROA benchmark | 206 | 0.0351 | 0.0640 |      0.2477 |
| FY2025   | Forward-selection OLS    | 205 | 0.0333 | 0.0514 |      0.4540 |
| FY2025   | Prior-year ROA benchmark | 205 | 0.0350 | 0.0658 |      0.1029 |
| Combined | Forward-selection OLS    | 411 | 0.0323 | 0.0526 |      0.4624 |
| Combined | Prior-year ROA benchmark | 411 | 0.0351 | 0.0649 |      0.1818 |

MAE and RMSE are in ROA units (e.g. 0.05 = 5 percentage points). Lower is better.
Test R-squared can be negative and is not directly comparable with in-sample training R-squared.

## Fitted coefficients (training only)

| Variable   |   Coefficient |
|:-----------|--------------:|
| const      |      -0.03518 |
| roa        |       0.30826 |
| ocf_assets |       0.21956 |
| asset_turn |       0.02952 |
| om         |       0.19170 |
| sga_rev    |       0.07744 |
| sga_growth |      -0.05064 |

## Limitations

The complete-case filter requires all 11 candidate predictors even when the final model uses fewer.
The same company may appear in different training and test fiscal years; tests are separated by time, not by firm.
No interval-calibration claim is made by this analysis.