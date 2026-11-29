"""
roa_model.py
============
Shared code used by the five industry training scripts (train_2010.py, ...).

It does five things:
  1. Builds the 11 candidate predictor variables and the ROA target from the
     raw Compustat columns in complete_companies_2014-2025.xlsx.
  2. Keeps only companies with FY2024 revenue of at least $500 million and
     winsorizes every variable at the 1st / 99th percentile.
  3. Runs p-value-based forward selection with OLS, always keeping
     previous year ROA in the model.
  4. Fits a second regression that links the size of each company's miss to
     its ROA volatility, so the app's 95% range is company-specific.
  5. Writes a Markdown report plus a JSON file with the final numbers that
     the Streamlit app uses.

Design: one observation per company.
  y  = ROA in FY2025
  x  = revenue growth, gross profit growth and SG&A growth: averaged over the
       five fiscal years FY2020-2024
       all other predictors: the most recent fiscal year's value (FY2024)

Yearly definitions (year t):
  ROA                   = NI_t / average(AT_t, AT_t-1)
  Revenue growth        = REVT_t / REVT_t-1 - 1        (same for GP and SG&A)
  GM                    = GP / REVT
  OM                    = OIADP / REVT
  SG&A / revenue        = XSGA / REVT
  Asset turnover        = REVT / average(AT_t, AT_t-1)
  GM change             = GM_t - GM_t-1
  OM change             = OM_t - OM_t-1
  OCF / average assets  = OANCF / average(AT_t, AT_t-1)
  ROA volatility        = standard deviation of yearly ROA over FY2020-2024
                          (used only for the 95% range, not as a predictor)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "complete_companies_2014-2025.xlsx"
OUTPUT_DIR = Path(__file__).resolve().parent / "results"

INDUSTRY_NAMES = {
    2010: "Capital Goods",
    2550: "Consumer Discretionary Distribution & Retail",
    3520: "Pharmaceuticals, Biotechnology & Life Sciences",
    4510: "Software & Services",
    4530: "Semiconductors & Semiconductor Equipment",
}

# Candidate pool, in the order given in the assignment
VARIABLES = {
    "roa": "Previous year ROA",
    "rev_growth": "5-yr avg revenue growth",
    "gm": "Gross margin (GM)",
    "om": "Operating margin (OM)",
    "sga_rev": "SG&A / revenue",
    "gp_growth": "5-yr avg gross profit growth",
    "asset_turn": "Asset turnover",
    "sga_growth": "5-yr avg SG&A growth",
    "gm_change": "GM change",
    "om_change": "OM change",
    "ocf_assets": "OCF / avg assets",
}
AVERAGED = ["rev_growth", "gp_growth", "sga_growth"]   # 5-year averages; the rest use the latest year
TARGET = "roa_target"
VOL = "roa_vol"

TARGET_YEAR = 2025        # y = ROA in this fiscal year
WINDOW = 5                # growth averages and volatility use FY2020-2024
MIN_YEARS = 3             # at least 3 valid years for an average or a volatility
MIN_REVENUE = 500.0       # $ millions, FY2024 revenue
ENTRY_P_VALUE = 0.05      # a variable enters only if its p-value is below this
WINSOR_PCT = (0.01, 0.99)  # winsorize each variable at these percentiles
FORCED = ["roa"]          # always kept in the model; forward selection picks from the rest
SD_PER_ABS_MISS = float(np.sqrt(np.pi / 2))   # 1.2533: turns an average |miss| into a std. deviation


# --------------------------------------------------------------------------
# 1. Variable construction
# --------------------------------------------------------------------------
def _safe_div(a, b):
    b = b.where(b != 0)
    return a / b


def _growth(s: pd.Series) -> pd.Series:
    """Year-over-year growth; undefined when last year's value is <= 0."""
    prev = s.shift(1)
    return (s - prev) / prev.where(prev > 0)


def yearly_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """One company's statements (one row per fiscal year, oldest first) -> yearly ratios."""
    df = df.sort_values("fyear").reset_index(drop=True)
    out = pd.DataFrame({"fyear": df["fyear"], "revt": df["revt"]})
    avg_at = (df["at"] + df["at"].shift(1)) / 2
    out["roa"] = _safe_div(df["ni"], avg_at)
    out["gm"] = _safe_div(df["gp"], df["revt"])
    out["om"] = _safe_div(df["oiadp"], df["revt"])
    out["sga_rev"] = _safe_div(df["xsga"], df["revt"])
    out["asset_turn"] = _safe_div(df["revt"], avg_at)
    out["ocf_assets"] = _safe_div(df["oancf"], avg_at)
    out["gm_change"] = out["gm"] - out["gm"].shift(1)
    out["om_change"] = out["om"] - out["om"].shift(1)
    out["rev_growth"] = _growth(df["revt"])
    out["gp_growth"] = _growth(df["gp"])
    out["sga_growth"] = _growth(df["xsga"])
    return out.replace([np.inf, -np.inf], np.nan)


def _avg(s: pd.Series) -> float:
    return float(s.mean()) if s.notna().sum() >= MIN_YEARS else np.nan


def _vol(s: pd.Series) -> float:
    return float(s.std()) if s.notna().sum() >= MIN_YEARS else np.nan


def build_variables(raw: pd.DataFrame, target_year: int = TARGET_YEAR) -> pd.DataFrame:
    """One row per company: predictors as of FY t-1, ROA volatility, revenue, and ROA in FY t."""
    rows = []
    last_year, first = target_year - 1, target_year - WINDOW
    for gvkey, firm in raw.groupby("gvkey"):
        yr = yearly_ratios(firm)
        window = yr[(yr["fyear"] >= first) & (yr["fyear"] <= last_year)]
        latest = yr[yr["fyear"] == last_year]
        row = {"gvkey": gvkey, "tic": firm["tic"].iloc[0]}
        for v in VARIABLES:
            if v in AVERAGED:
                row[v] = _avg(window[v])
            else:
                row[v] = float(latest[v].iloc[0]) if len(latest) else np.nan
        row[VOL] = _vol(window["roa"])
        row["revenue"] = float(latest["revt"].iloc[0]) if len(latest) else np.nan
        target = yr.loc[yr["fyear"] == target_year, "roa"]
        row[TARGET] = float(target.iloc[0]) if len(target) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. Winsorization
# --------------------------------------------------------------------------
def winsor_bounds(df: pd.DataFrame, cols) -> dict:
    return {c: (float(df[c].quantile(WINSOR_PCT[0])), float(df[c].quantile(WINSOR_PCT[1]))) for c in cols}


def apply_bounds(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    out = df.copy()
    for c, (lo, hi) in bounds.items():
        out[c] = out[c].clip(lo, hi)
    return out


# --------------------------------------------------------------------------
# 3. Forward selection
# --------------------------------------------------------------------------
def forward_selection(df: pd.DataFrame, candidates, forced=(), target=TARGET, threshold=ENTRY_P_VALUE):
    """Start from the forced variables. At each step try adding every remaining
    variable; add the one with the lowest p-value if that p-value is below the
    threshold. Stop otherwise."""
    selected, steps = list(forced), []
    remaining = [c for c in candidates if c not in forced]
    while remaining:
        rows = []
        for var in remaining:
            X = sm.add_constant(df[selected + [var]])
            fit = sm.OLS(df[target], X).fit()
            rows.append({
                "variable": var,
                "coef": fit.params[var],
                "t_stat": fit.tvalues[var],
                "p_value": fit.pvalues[var],
                "adj_r2": fit.rsquared_adj,
                "aic": fit.aic,
            })
        table = pd.DataFrame(rows).sort_values("p_value").reset_index(drop=True)
        best = table.iloc[0]
        added = best["p_value"] < threshold
        steps.append({"step": len(steps) + 1, "already_in": list(selected), "table": table,
                      "added": best["variable"] if added else None})
        if not added:
            break
        selected.append(best["variable"])
        remaining.remove(best["variable"])
    return selected, steps


# --------------------------------------------------------------------------
# 4. Volatility-based range, export and reporting
# --------------------------------------------------------------------------
def volatility_range(fit, vol: pd.Series):
    """Second regression: |miss| = a + b x ROA volatility.
    Company-specific s = 1.2533 x (a + b x volatility); 95% range = forecast ± 2 x s."""
    abs_miss = fit.resid.abs()
    vfit = sm.OLS(abs_miss, sm.add_constant(vol.rename(VOL))).fit()
    use_vol = vfit.params[VOL] > 0
    if use_vol:
        s_i = SD_PER_ABS_MISS * vfit.fittedvalues.clip(lower=0.002)
    else:
        # More volatile companies did not have bigger misses here, so fall back to one industry-wide s
        s_i = pd.Series(np.sqrt(fit.scale), index=abs_miss.index)
    margin = 2 * s_i
    coverage = float((abs_miss <= margin).mean())
    return vfit, margin, coverage, use_vol


def export_model(fit, vfit, selected, bounds, n_obs, industry, use_vol=True) -> dict:
    cols = ["const"] + selected
    return {
        "ggroup": industry,
        "name": INDUSTRY_NAMES[industry],
        "variables": selected,
        "coef": {c: float(fit.params[c]) for c in cols},
        "s": float(np.sqrt(fit.scale)),
        # with use_vol False, vol_a/vol_b reproduce the industry-wide s for every company
        "vol_a": float(vfit.params["const"]) if use_vol else float(np.sqrt(fit.scale) / SD_PER_ABS_MISS),
        "vol_b": float(vfit.params[VOL]) if use_vol else 0.0,
        "r2": float(fit.rsquared),
        "adj_r2": float(fit.rsquared_adj),
        "n_obs": int(n_obs),
        "bounds": {c: list(bounds[c]) for c in selected + [VOL]},
    }


def _md_table(df: pd.DataFrame, floatfmt=".4f") -> str:
    return df.to_markdown(index=False, floatfmt=floatfmt)


def run_industry(industry: int, data_file: Path = DATA_FILE, out_dir: Path = OUTPUT_DIR) -> dict:
    raw = pd.read_excel(data_file)
    raw = raw[raw["ggroup"] == industry]
    cols = list(VARIABLES) + [TARGET]
    allvars = build_variables(raw)
    complete = allvars.dropna(subset=cols + [VOL])
    train = complete[complete["revenue"] >= MIN_REVENUE]

    # Winsorize at the 1st / 99th percentile (predictors, target and ROA volatility)
    bounds = winsor_bounds(train, cols + [VOL])
    train_w = apply_bounds(train, bounds)

    # Forward selection, with previous year ROA always in the model
    selected, steps = forward_selection(train_w, list(VARIABLES), forced=FORCED)
    fit = sm.OLS(train_w[TARGET], sm.add_constant(train_w[selected])).fit()

    # Company-specific 95% range from ROA volatility
    vfit, margin, coverage, use_vol = volatility_range(fit, train_w[VOL])
    model = export_model(fit, vfit, selected, bounds, len(train_w), industry, use_vol)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"model_{industry}.json").write_text(json.dumps(model, indent=2))

    # ---- Markdown report
    first, last = TARGET_YEAR - WINDOW, TARGET_YEAR - 1
    name = INDUSTRY_NAMES[industry]
    L = []
    L.append(f"# Forward selection results: GICS {industry} ({name})\n")
    L.append(f"Generated by `training/train_{industry}.py`. Goal: predict a company's FY{TARGET_YEAR} ROA "
             f"(NI / average total assets) from its FY{last} financial ratios and 5-year growth rates.\n")

    L.append("## 1. Sample and design\n")
    L.append(_md_table(pd.DataFrame({
        "": ["Companies in industry group",
             "With all variables, ROA volatility and FY2025 ROA",
             f"... and FY{last} revenue ≥ ${MIN_REVENUE:.0f}M (used in regression)"],
        "Count": [raw["gvkey"].nunique(), len(complete), len(train)],
    })))
    L.append(f"\n* **y:** ROA in FY{TARGET_YEAR}\n"
             f"* **x:** revenue growth, gross profit growth and SG&A growth are averaged over FY{first}–FY{last}. "
             f"All other predictors use the FY{last} value.\n"
             f"* **Scope:** only companies with FY{last} revenue of at least ${MIN_REVENUE:.0f} million. "
             f"Smaller companies are dropped because their ROA is highly erratic.\n"
             f"* One observation per company. All variables are winsorized at the 1st and 99th percentiles.\n")

    L.append("## 2. Candidate variables (after winsorizing)\n")
    desc = train_w[cols].describe().T[["mean", "std", "min", "50%", "max"]]
    desc.insert(0, f"Correlation with FY{TARGET_YEAR} ROA", train_w[cols].corr()[TARGET])
    desc.index = [VARIABLES.get(c, f"**FY{TARGET_YEAR} ROA (target)**") for c in desc.index]
    L.append(desc.reset_index().rename(columns={"index": "Variable", "50%": "median"}).to_markdown(index=False, floatfmt=".4f"))

    L.append(f"\n## 3. Forward selection steps (entry rule: p-value < {ENTRY_P_VALUE})\n")
    L.append("**Previous year ROA is always included.** Starting from that model, every remaining variable is "
             "added one at a time. The variable with the lowest p-value enters if p < 0.05; otherwise "
             "selection stops.\n")
    for s in steps:
        base = ", ".join(VARIABLES[v] for v in s["already_in"]) or "intercept only"
        L.append(f"### Step {s['step']} (current model: {base})\n")
        t = s["table"].copy()
        t["variable"] = t["variable"].map(VARIABLES)
        t.columns = ["Variable tried", "Coefficient", "t-stat", "p-value", "Adj. R²", "AIC"]
        L.append(_md_table(t))
        if s["added"]:
            L.append(f"\n**Added: {VARIABLES[s['added']]}**\n")
        else:
            L.append(f"\n**Stop: no remaining variable has p < {ENTRY_P_VALUE}.**\n")

    L.append("## 4. Final model (coefficients used in the app)\n")
    coef = pd.DataFrame({
        "Variable": ["Intercept"] + [VARIABLES[v] for v in selected],
        "Coefficient": fit.params.values,
        "Std. error": fit.bse.values,
        "t-stat": fit.tvalues.values,
        "p-value": fit.pvalues.values,
    })
    L.append(_md_table(coef))
    eq = " ".join([f"{fit.params['const']:.4f}"] +
                  [f"{'+' if fit.params[v] >= 0 else '−'} {abs(fit.params[v]):.4f} × {VARIABLES[v]}"
                   for v in selected])
    L.append(f"\n**Next-year ROA = {eq}**\n")
    L.append(f"R² = {fit.rsquared:.4f}, adjusted R² = {fit.rsquared_adj:.4f}, n = {int(fit.nobs)}, "
             f"residual std. error = {np.sqrt(fit.scale):.4f}, F-test p-value = {fit.f_pvalue:.2e}\n")

    L.append("## 5. Company-specific 95% range (volatility method)\n")
    L.append(f"Companies whose ROA has been volatile are harder to predict, so the range is sized for each "
             f"company. A second regression links the size of each company's miss (|actual − forecast|) to its "
             f"ROA volatility (standard deviation of yearly ROA, FY{first}–FY{last}):\n")
    L.append(_md_table(pd.DataFrame({
        "Term": ["a (intercept)", "b (ROA volatility)"],
        "Coefficient": vfit.params.values,
        "Std. error": vfit.bse.values,
        "t-stat": vfit.tvalues.values,
        "p-value": vfit.pvalues.values,
    })))
    a, b = vfit.params["const"], vfit.params[VOL]
    if use_vol:
        L.append(f"\n**Company-specific s = 1.2533 × ({a:.4f} + {b:.4f} × ROA volatility)**  \n"
                 f"**95% range = forecast ± 2 × s**\n")
        L.append("1.2533 = √(π/2) converts an average miss into a standard deviation, assuming bell-shaped misses.\n")
    else:
        L.append(f"\n**In this industry, more volatile companies did not have bigger misses (b ≤ 0), so the app uses "
                 f"one industry-wide range for every company: forecast ± 2 × {np.sqrt(fit.scale):.4f} = "
                 f"± {2 * np.sqrt(fit.scale):.1%}.**\n")
    q = np.percentile(margin, [10, 25, 50, 75, 90])
    L.append(_md_table(pd.DataFrame({
        "": ["10th percentile", "25th percentile", "Median company", "75th percentile", "90th percentile"],
        "95% range (±)": [f"± {x:.1%}" for x in q],
    }), floatfmt=".4f"))
    L.append(f"\nFor comparison, a single industry-wide range would be ± {2 * np.sqrt(fit.scale):.1%} for every company.\n")
    L.append(f"**Check:** {coverage:.1%} of training companies' actual FY{TARGET_YEAR} ROA fell inside their own "
             f"95% range.\n")

    (out_dir / f"results_{industry}.md").write_text("\n".join(L))
    print("\n".join(L))
    model["coverage"] = coverage
    model["margin_median"] = float(np.median(margin))
    model["n_complete"] = len(complete)
    return model
