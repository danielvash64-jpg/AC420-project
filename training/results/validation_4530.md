# Historical out-of-sample validation: GICS 4530

This **separate diagnostic** does not overwrite `model_4530.json` or change the Streamlit forecasts.
Training target years: FY2020–FY2023. Test target years: FY2024–FY2025.
Each row uses historical information only through the fiscal year before its target.
Forward selection (p < 0.05, previous-year ROA forced), coefficients, and winsor limits are learned from training rows only.
The training dataset pools company-years, so observations for the same company can be correlated. This is a historical holdout, not a fully independent-company test.
The existing deployed model instead trains on a single FY2025 cross-section; these scores are **not** performance metrics for that exact deployed fit.

Complete training company-years: 222; complete test company-years: 116.
Selected variables: roa, ocf_assets, asset_turn, om, gp_growth, sga_rev.

## Out-of-sample performance

| Period   | Model                    |   N |    MAE |   RMSE |   R_squared |
|:---------|:-------------------------|----:|-------:|-------:|------------:|
| FY2024   | Forward-selection OLS    |  59 | 0.0827 | 0.1379 |      0.3306 |
| FY2024   | Prior-year ROA benchmark |  59 | 0.0825 | 0.1321 |      0.3848 |
| FY2025   | Forward-selection OLS    |  57 | 0.0612 | 0.0955 |      0.5043 |
| FY2025   | Prior-year ROA benchmark |  57 | 0.0566 | 0.0929 |      0.5303 |
| Combined | Forward-selection OLS    | 116 | 0.0721 | 0.1189 |      0.3978 |
| Combined | Prior-year ROA benchmark | 116 | 0.0698 | 0.1146 |      0.4411 |

MAE and RMSE are in ROA units (e.g. 0.05 = 5 percentage points). Lower is better.
Test R-squared can be negative and is not directly comparable with in-sample training R-squared.

## Fitted coefficients (training only)

| Variable   |   Coefficient |
|:-----------|--------------:|
| const      |      -0.08934 |
| roa        |      -0.05320 |
| ocf_assets |       0.22681 |
| asset_turn |       0.14951 |
| om         |       0.32965 |
| gp_growth  |      -0.10279 |
| sga_rev    |       0.13222 |

## Limitations

The complete-case filter requires all 11 candidate predictors even when the final model uses fewer.
The same company may appear in different training and test fiscal years; tests are separated by time, not by firm.
No interval-calibration claim is made by this analysis.