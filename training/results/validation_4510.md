# Historical out-of-sample validation: GICS 4510

This **separate diagnostic** does not overwrite `model_4510.json` or change the Streamlit forecasts.
Training target years: FY2020–FY2023. Test target years: FY2024–FY2025.
Each row uses historical information only through the fiscal year before its target.
Forward selection (p < 0.05, previous-year ROA forced), coefficients, and winsor limits are learned from training rows only.
The training dataset pools company-years, so observations for the same company can be correlated. This is a historical holdout, not a fully independent-company test.
The existing deployed model instead trains on a single FY2025 cross-section; these scores are **not** performance metrics for that exact deployed fit.

Complete training company-years: 269; complete test company-years: 150.
Selected variables: roa, ocf_assets, om, asset_turn.

## Out-of-sample performance

| Period   | Model                    |   N |    MAE |   RMSE |   R_squared |
|:---------|:-------------------------|----:|-------:|-------:|------------:|
| FY2024   | Forward-selection OLS    |  75 | 0.0463 | 0.0704 |      0.5403 |
| FY2024   | Prior-year ROA benchmark |  75 | 0.0500 | 0.0825 |      0.3689 |
| FY2025   | Forward-selection OLS    |  75 | 0.0351 | 0.0544 |      0.7261 |
| FY2025   | Prior-year ROA benchmark |  75 | 0.0439 | 0.0712 |      0.5308 |
| Combined | Forward-selection OLS    | 150 | 0.0407 | 0.0629 |      0.6332 |
| Combined | Prior-year ROA benchmark | 150 | 0.0470 | 0.0771 |      0.4499 |

MAE and RMSE are in ROA units (e.g. 0.05 = 5 percentage points). Lower is better.
Test R-squared can be negative and is not directly comparable with in-sample training R-squared.

## Fitted coefficients (training only)

| Variable   |   Coefficient |
|:-----------|--------------:|
| const      |      -0.07878 |
| roa        |       0.12983 |
| ocf_assets |       0.26050 |
| om         |       0.32824 |
| asset_turn |       0.07828 |

## Limitations

The complete-case filter requires all 11 candidate predictors even when the final model uses fewer.
The same company may appear in different training and test fiscal years; tests are separated by time, not by firm.
No interval-calibration claim is made by this analysis.