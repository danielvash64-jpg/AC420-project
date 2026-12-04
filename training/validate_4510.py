"""Historical holdout test for GICS 4510 without changing deployed model files.

Run from repository root:
    pip install -r training/requirements-training.txt
    python training/validate_4510.py

Training targets: FY2020–FY2023; testing targets: FY2024–FY2025.
Each company's 5-year growth/volatility input window ends in the year before
its target. Forward selection and 1st/99th percentile limits use training only.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from roa_model import (
    DATA_FILE, OUTPUT_DIR, VARIABLES, TARGET, VOL, MIN_REVENUE,
    FORCED, build_variables, winsor_bounds, apply_bounds, forward_selection,
)

INDUSTRY = 4510
TRAIN_TARGET_YEARS = (2020, 2021, 2022, 2023)
TEST_TARGET_YEARS = (2024, 2025)


def make_panel(raw: pd.DataFrame, years) -> pd.DataFrame:
    """Use the repo's existing feature logic for each historical forecast year."""
    parts = []
    for year in years:
        frame = build_variables(raw, target_year=year)
        frame["target_year"] = year
        parts.append(frame)
    panel = pd.concat(parts, ignore_index=True)
    needed = list(VARIABLES) + [TARGET, VOL]
    return panel.dropna(subset=needed).loc[lambda x: x["revenue"] >= MIN_REVENUE].copy()


def score(y, prediction) -> dict:
    actual, forecast = np.asarray(y, dtype=float), np.asarray(prediction, dtype=float)
    residual = actual - forecast
    return {
        "N": len(actual),
        "MAE": np.mean(np.abs(residual)),
        "RMSE": np.sqrt(np.mean(residual ** 2)),
        "R_squared": 1 - np.sum(residual ** 2) / np.sum((actual - actual.mean()) ** 2)
        if len(actual) > 1 and np.sum((actual - actual.mean()) ** 2) > 0 else np.nan,
    }


def main():
    raw = pd.read_excel(DATA_FILE)
    raw = raw.loc[raw["ggroup"] == INDUSTRY].copy()
    train = make_panel(raw, TRAIN_TARGET_YEARS)
    test = make_panel(raw, TEST_TARGET_YEARS)
    if len(train) < 20 or len(test) < 5:
        raise ValueError(f"Insufficient complete observations: train={len(train)}, test={len(test)}")

    # Critically, calculate limits from training data only. Never use test ROA
    # in selection, coefficient estimation, or winsorization.
    bounds = winsor_bounds(train, list(VARIABLES) + [VOL, TARGET])
    training = apply_bounds(train, bounds)
    testing = apply_bounds(test, {key: val for key, val in bounds.items() if key != TARGET})

    selected, _ = forward_selection(training, list(VARIABLES), forced=FORCED)
    fit = sm.OLS(training[TARGET], sm.add_constant(training[selected], has_constant="add")).fit()
    prediction = fit.predict(sm.add_constant(testing[selected], has_constant="add"))
    baseline = testing["roa"]  # naive benchmark: predict the same ROA as last year

    results = test[["gvkey", "tic", "target_year", TARGET, "roa"]].copy()
    results = results.rename(columns={TARGET: "actual_roa", "roa": "prior_year_roa"})
    results["predicted_roa"] = prediction.to_numpy()
    results["error"] = results["actual_roa"] - results["predicted_roa"]

    metrics = []
    for period, subset in [("FY2024", results[results.target_year == 2024]),
                           ("FY2025", results[results.target_year == 2025]),
                           ("Combined", results)]:
        if subset.empty:
            continue
        for label, column in [("Forward-selection OLS", "predicted_roa"),
                              ("Prior-year ROA benchmark", "prior_year_roa")]:
            metrics.append({"Period": period, "Model": label,
                            **score(subset["actual_roa"], subset[column])})
    summary = pd.DataFrame(metrics)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUTPUT_DIR / "validation_4510_predictions.csv"
    report_path = OUTPUT_DIR / "validation_4510.md"
    results.to_csv(result_path, index=False)
    lines = [
        "# Historical out-of-sample validation: GICS 4510",
        "",
        "This **separate diagnostic** does not overwrite `model_4510.json` or change the Streamlit forecasts.",
        "Training target years: FY2020–FY2023. Test target years: FY2024–FY2025.",
        "Each row uses historical information only through the fiscal year before its target.",
        "Forward selection (p < 0.05, previous-year ROA forced), coefficients, and winsor limits are learned from training rows only.",
        "The training dataset pools company-years, so observations for the same company can be correlated. This is a historical holdout, not a fully independent-company test.",
        "The existing deployed model instead trains on a single FY2025 cross-section; these scores are **not** performance metrics for that exact deployed fit.",
        "",
        f"Complete training company-years: {len(train)}; complete test company-years: {len(test)}.",
        f"Selected variables: {', '.join(selected)}.",
        "",
        "## Out-of-sample performance",
        "",
        summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "MAE and RMSE are in ROA units (e.g. 0.05 = 5 percentage points). Lower is better.",
        "Test R-squared can be negative and is not directly comparable with in-sample training R-squared.",
        "",
        "## Fitted coefficients (training only)",
        "",
        fit.params.rename("Coefficient").to_frame().reset_index().rename(columns={"index": "Variable"}).to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Limitations",
        "",
        "The complete-case filter requires all 11 candidate predictors even when the final model uses fewer.",
        "The same company may appear in different training and test fiscal years; tests are separated by time, not by firm.",
        "No interval-calibration claim is made by this analysis.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote: {report_path}\nWrote: {result_path}")


if __name__ == "__main__":
    main()
