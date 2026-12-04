from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

GITHUB_REPO_URL = "https://github.com/danielvash64-jpg/AC420-project"
GITHUB_RAW_URL = "https://raw.githubusercontent.com/danielvash64-jpg/AC420-project/main/app_final.py"

# ---------------------------------------------------------------------------
# Final regression models (copied from training/results/model_<group>.json)
# coef     : intercept + slope for each selected variable
# s        : residual standard error of the regression (typical miss, industry-wide)
# vol_a/b  : company-specific s = 1.2533 x (vol_a + vol_b x ROA volatility)
# bounds   : 1st / 99th percentile winsorization bounds from the training data
# ---------------------------------------------------------------------------
MODELS = {
    2010: {
        "ggroup": 2010,
        "name": "Capital Goods",
        "variables": ["roa", "ocf_assets", "om_change", "om", "asset_turn"],
        "coef": {
            "const": -0.02952236,
            "roa": 0.25714436,
            "ocf_assets": 0.2412836,
            "om_change": 0.32998434,
            "om": 0.21201716,
            "asset_turn": 0.02178483,
        },
        "s": 0.046806,
        "vol_a": 0.016766,
        "vol_b": 0.356416,
        "r2": 0.520308,
        "adj_r2": 0.508256,
        "n_obs": 205,
        "bounds": {
            "roa": [-0.139885, 0.250274],
            "ocf_assets": [-0.072899, 0.255856],
            "om_change": [-0.076083, 0.081507],
            "om": [-0.145815, 0.318135],
            "asset_turn": [0.138519, 2.590075],
            "roa_vol": [0.003165, 0.193837],
        },
    },
    2550: {
        "ggroup": 2550,
        "name": "Consumer Discretionary Distribution & Retail",
        "variables": ["roa", "gm_change"],
        "coef": {"const": -0.00755187, "roa": 0.96826812, "gm_change": -0.64474077},
        "s": 0.046357,
        "vol_a": 0.020525,
        "vol_b": 0.158108,
        "r2": 0.779928,
        "adj_r2": 0.774285,
        "n_obs": 81,
        "bounds": {
            "roa": [-0.23843, 0.213614],
            "gm_change": [-0.02437, 0.065646],
            "roa_vol": [0.008785, 0.270263],
        },
    },
    3520: {
        "ggroup": 3520,
        "name": "Pharmaceuticals, Biotechnology & Life Sciences",
        "variables": ["roa", "om", "ocf_assets", "gm"],
        "coef": {
            "const": -0.03713956,
            "roa": -0.11706001,
            "om": 0.4113117,
            "ocf_assets": 0.68477412,
            "gm": -0.09257593,
        },
        "s": 0.051084,
        "vol_a": 0.026959,
        "vol_b": 0.163919,
        "r2": 0.706508,
        "adj_r2": 0.684768,
        "n_obs": 59,
        "bounds": {
            "roa": [-0.167762, 0.256039],
            "om": [-0.108892, 0.483722],
            "ocf_assets": [0.001534, 0.311113],
            "gm": [0.279465, 0.954105],
            "roa_vol": [0.009461, 0.299645],
        },
    },
    4510: {
        "ggroup": 4510,
        "name": "Software & Services",
        "variables": ["roa", "om", "ocf_assets", "sga_growth"],
        "coef": {
            "const": -0.02001789,
            "roa": 0.35862723,
            "om": 0.19230606,
            "ocf_assets": 0.33093425,
            "sga_growth": -0.07568819,
        },
        "s": 0.045356,
        "vol_a": 0.021996,
        "vol_b": 0.148599,
        "r2": 0.779529,
        "adj_r2": 0.766931,
        "n_obs": 75,
        "bounds": {
            "roa": [-0.101812, 0.421124],
            "om": [-0.334307, 0.508016],
            "ocf_assets": [-0.060731, 0.453866],
            "sga_growth": [-0.140438, 1.783154],
            "roa_vol": [0.004514, 0.274463],
        },
    },
    4530: {
        "ggroup": 4530,
        "name": "Semiconductors & Semiconductor Equipment",
        "variables": ["roa", "ocf_assets", "gp_growth"],
        "coef": {
            "const": -0.05775026,
            "roa": 0.06118734,
            "ocf_assets": 0.85591169,
            "gp_growth": 0.09660658,
        },
        "s": 0.05073,
        "vol_a": 0.040477,
        "vol_b": 0.0,
        "r2": 0.825561,
        "adj_r2": 0.815687,
        "n_obs": 57,
        "bounds": {
            "roa": [-0.300481, 0.692351],
            "ocf_assets": [-0.092438, 0.52893],
            "gp_growth": [-0.18038, 0.849606],
            "roa_vol": [0.010783, 0.343114],
        },
    },
}

# Example inputs for manual entry (FY2020-2025, USD millions)
EXAMPLES = {
    2010: {
        "ticker": "CAT",
        "rows": [
            [2020, 41748.0, 14384.0, 6057.0, 5894.0, 2998.0, 78324.0, 6327.0],
            [2021, 50971.0, 17114.0, 7051.0, 7711.0, 6489.0, 82793.0, 7198.0],
            [2022, 59427.0, 19795.0, 7465.0, 10109.0, 6705.0, 81943.0, 7766.0],
            [2023, 67060.0, 25837.0, 8479.0, 15211.0, 10335.0, 87476.0, 12885.0],
            [2024, 64809.0, 26165.0, 8774.0, 15232.0, 10792.0, 87764.0, 12035.0],
            [2025, 67589.0, 24691.0, 9133.0, 13296.0, 8884.0, 98585.0, 11739.0],
        ],
    },
    2550: {
        "ticker": "HD",
        "rows": [
            [2020, 132110.0, 45150.0, 22099.0, 20626.0, 12866.0, 70581.0, 18839.0],
            [2021, 151157.0, 51096.0, 25144.0, 23302.0, 16433.0, 71876.0, 16571.0],
            [2022, 157403.0, 53079.0, 26284.0, 24039.0, 17105.0, 76445.0, 14615.0],
            [2023, 152669.0, 51307.0, 26598.0, 21689.0, 15143.0, 76530.0, 21172.0],
            [2024, 159514.0, 53982.0, 28748.0, 21526.0, 14806.0, 96119.0, 19810.0],
            [2025, 164683.0, 55651.0, 30702.0, 20890.0, 14156.0, 105095.0, 16325.0],
        ],
    },
    3520: {
        "ticker": "PFE",
        "rows": [
            [2020, 41908.0, 34669.0, 20605.0, 9287.0, 9616.0, 154229.0, 14403.0],
            [2021, 81288.0, 52065.0, 23841.0, 23033.0, 21979.0, 181476.0, 32580.0],
            [2022, 100330.0, 67647.0, 24534.0, 38049.0, 31372.0, 197205.0, 29267.0],
            [2023, 61996.0, 38984.0, 25160.0, 7534.0, 2119.0, 226501.0, 8700.0],
            [2024, 62856.0, 46866.0, 25373.0, 14480.0, 8031.0, 213396.0, 12744.0],
            [2025, 62579.0, 48416.0, 23925.0, 17899.0, 7771.0, 208160.0, 11704.0],
        ],
    },
    4510: {
        "ticker": "MSFT",
        "rows": [
            [2020, 143015.0, 109237.0, 43978.0, 52959.0, 44281.0, 301311.0, 60675.0],
            [2021, 168088.0, 126756.0, 45940.0, 69916.0, 61271.0, 333779.0, 76740.0],
            [2022, 198270.0, 150220.0, 52111.0, 83509.0, 72738.0, 364840.0, 89035.0],
            [2023, 211915.0, 159704.0, 56510.0, 89694.0, 72361.0, 411976.0, 87582.0],
            [2024, 245122.0, 191008.0, 61575.0, 109433.0, 88136.0, 512163.0, 118548.0],
            [2025, 281724.0, 221893.0, 65365.0, 128528.0, 101832.0, 619003.0, 136162.0],
        ],
    },
    4530: {
        "ticker": "TXN",
        "rows": [
            [2020, 14461.0, 10063.0, 3153.0, 5918.0, 5595.0, 19351.0, 6139.0],
            [2021, 18344.0, 13188.0, 3324.0, 8910.0, 7769.0, 24676.0, 8756.0],
            [2022, 20028.0, 14750.0, 3631.0, 10140.0, 8749.0, 27207.0, 8720.0],
            [2023, 17519.0, 12257.0, 3688.0, 7331.0, 6510.0, 32348.0, 6420.0],
            [2024, 15641.0, 10674.0, 3753.0, 5341.0, 4799.0, 35509.0, 6318.0],
            [2025, 17682.0, 12082.0, 3943.0, 6140.0, 5001.0, 34585.0, 7153.0],
        ],
    },
}

VARIABLE_LABELS = {
    "roa": "Previous year ROA",
    "rev_growth": "5-yr avg revenue growth",
    "gm": "Gross margin",
    "om": "Operating margin",
    "sga_rev": "SG&A / revenue",
    "gp_growth": "5-yr avg gross profit growth",
    "asset_turn": "Asset turnover",
    "sga_growth": "5-yr avg SG&A growth",
    "gm_change": "GM change",
    "om_change": "OM change",
    "ocf_assets": "OCF / avg assets",
}
AVERAGED = ["rev_growth", "gp_growth", "sga_growth"]  # 5-yr averages; the rest use the latest year
MIN_REVENUE = 500.0  # millions; the models were trained on companies at or above this
SD_PER_ABS_MISS = 1.2533  # sqrt(pi/2): converts an average miss into a standard deviation

INPUT_COLUMNS = {
    "fyear": "Fiscal year",
    "revt": "Revenue",
    "gp": "Gross profit",
    "xsga": "SG&A",
    "oiadp": "Operating income",
    "ni": "Net income",
    "at": "Total assets",
    "oancf": "Operating cash flow",
}

# Yahoo Finance "industry" -> GICS industry group (best match; the user can override)
YAHOO_TO_GICS = {
    # 2010 Capital Goods
    "Aerospace & Defense": 2010,
    "Farm & Heavy Construction Machinery": 2010,
    "Specialty Industrial Machinery": 2010,
    "Electrical Equipment & Parts": 2010,
    "Building Products & Equipment": 2010,
    "Engineering & Construction": 2010,
    "Industrial Distribution": 2010,
    "Conglomerates": 2010,
    "Tools & Accessories": 2010,
    "Metal Fabrication": 2010,
    "Pollution & Treatment Controls": 2010,
    "Infrastructure Operations": 2010,
    # 2550 Consumer Discretionary Distribution & Retail
    "Internet Retail": 2550,
    "Specialty Retail": 2550,
    "Home Improvement Retail": 2550,
    "Department Stores": 2550,
    "Apparel Retail": 2550,
    "Auto & Truck Dealerships": 2550,
    # 3520 Pharmaceuticals, Biotechnology & Life Sciences
    "Drug Manufacturers - General": 3520,
    "Drug Manufacturers - Specialty & Generic": 3520,
    "Biotechnology": 3520,
    "Diagnostics & Research": 3520,
    # 4510 Software & Services
    "Software - Application": 4510,
    "Software - Infrastructure": 4510,
    "Information Technology Services": 4510,
    # 4530 Semiconductors & Semiconductor Equipment
    "Semiconductors": 4530,
    "Semiconductor Equipment & Materials": 4530,
}

# Fallback for the five built-in example companies when Yahoo metadata is missing.
TICKER_TO_GICS = {example["ticker"]: group for group, example in EXAMPLES.items()}


def detect_industry(ticker, yahoo_industry):
    """Return a supported group and the source of the classification."""
    industry = str(yahoo_industry or "").strip()
    if industry.lower() in {"none", "nan", "n/a", "null"}:
        industry = ""
    lookup = {name.casefold(): group for name, group in YAHOO_TO_GICS.items()}
    group = lookup.get(industry.casefold())
    if group in MODELS:
        return group, "Yahoo Finance", industry
    group = TICKER_TO_GICS.get(ticker.strip().upper())
    if group in MODELS:
        return group, "built-in example mapping", industry
    return None, None, industry


# Yahoo statement line items (first one found is used)
YF_FIELDS = {
    "revt": ("income", ["Total Revenue", "Operating Revenue"]),
    "gp": ("income", ["Gross Profit"]),
    "xsga": ("income", ["Selling General And Administration"]),
    "oiadp": ("income", ["Operating Income", "Total Operating Income As Reported", "EBIT"]),
    "ni": (
        "income",
        [
            "Net Income",
            "Net Income Common Stockholders",
            "Net Income From Continuing Operation Net Minority Interest",
        ],
    ),
    "at": ("balance", ["Total Assets"]),
    "oancf": ("cash", ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]),
}

BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#8a8a8a"


# ---------------------------------------------------------------------------
# Data retrieval from Yahoo Finance
# ---------------------------------------------------------------------------
def _pick(df: pd.DataFrame, names):
    for n in names:
        if df is not None and n in df.index:
            return df.loc[n]
    return None


def _fiscal_year(ts) -> int:
    """Compustat convention: fiscal years ending Jan-May belong to the prior year."""
    ts = pd.Timestamp(ts)
    return ts.year - 1 if ts.month <= 5 else ts.year


@st.cache_data(ttl=60 * 60 * 6, show_spinner=False)
def fetch_yahoo(ticker: str):
    t = yf.Ticker(ticker)
    stmts = {"income": t.income_stmt, "balance": t.balance_sheet, "cash": t.cashflow}
    if stmts["income"] is None or stmts["income"].empty:
        return None, {}, []
    data, notes = {}, []
    for col, (which, names) in YF_FIELDS.items():
        s = _pick(stmts[which], names)
        if s is None and col == "gp":
            rev, cost = _pick(stmts["income"], ["Total Revenue"]), _pick(stmts["income"], ["Cost Of Revenue"])
            if rev is not None and cost is not None:
                s = rev - cost
                notes.append("Gross profit = revenue − cost of revenue.")
        if s is None and col == "xsga":
            parts = [
                _pick(stmts["income"], [n])
                for n in ["Selling And Marketing Expense", "General And Administrative Expense"]
            ]
            parts = [p for p in parts if p is not None]
            if parts:
                s = sum(parts)
                notes.append("SG&A = selling & marketing + general & administrative.")
        data[col] = s
    dates = sorted(set().union(*[set(s.index) for s in data.values() if s is not None]))
    rows = []
    for d in dates:
        row = {"fyear": _fiscal_year(d)}
        for col, s in data.items():
            v = s.get(d, np.nan) if s is not None else np.nan
            row[col] = float(v) / 1e6 if pd.notna(v) else np.nan  # millions
        rows.append(row)
    fin = (
        pd.DataFrame(rows)
        .groupby("fyear", as_index=False)
        .last()
        .sort_values("fyear")
        .reset_index(drop=True)
    )
    # drop years that are mostly empty (Yahoo sometimes pads an old column)
    fin = fin[fin[list(YF_FIELDS)].notna().sum(axis=1) >= 4].reset_index(drop=True)
    try:
        info = t.info or {}
    except Exception:
        info = {}
    meta = {k: info.get(k) for k in ["longName", "sector", "industry", "financialCurrency"]}
    return fin, meta, notes


# ---------------------------------------------------------------------------
# Variable construction (same definitions as training/roa_model.py)
# ---------------------------------------------------------------------------
def yearly_ratios(fin: pd.DataFrame) -> pd.DataFrame:
    f = fin.sort_values("fyear").reset_index(drop=True).astype(float)

    def div(a, b):
        return a / b.where(b != 0)

    def growth(s):
        prev = s.shift(1)
        return (s - prev) / prev.where(prev > 0)

    out = pd.DataFrame({"fyear": f["fyear"].astype(int)})
    avg_at = (f["at"] + f["at"].shift(1)) / 2
    out["roa"] = div(f["ni"], avg_at)
    out["gm"] = div(f["gp"], f["revt"])
    out["om"] = div(f["oiadp"], f["revt"])
    out["sga_rev"] = div(f["xsga"], f["revt"])
    out["asset_turn"] = div(f["revt"], avg_at)
    out["ocf_assets"] = div(f["oancf"], avg_at)
    out["gm_change"] = out["gm"] - out["gm"].shift(1)
    out["om_change"] = out["om"] - out["om"].shift(1)
    out["rev_growth"] = growth(f["revt"])
    out["gp_growth"] = growth(f["gp"])
    out["sga_growth"] = growth(f["xsga"])
    return out.replace([np.inf, -np.inf], np.nan)


def model_inputs(yr: pd.DataFrame, min_years: int = 2):
    """Latest fiscal year's ratios; 5-year averages (fewer if that's all there is) for growth rates.
    Also returns ROA volatility (std. dev. of yearly ROA over the latest 5 years)."""
    window = yr.tail(5)
    latest = yr.iloc[-1]
    vals, basis = {}, {}
    for v in VARIABLE_LABELS:
        if v in AVERAGED:
            s = window[v].dropna()
            vals[v] = float(s.mean()) if len(s) >= min_years else np.nan
            basis[v] = f"{len(s)}-yr avg"
        else:
            vals[v] = float(latest[v]) if pd.notna(latest[v]) else np.nan
            basis[v] = f"FY{int(latest['fyear'])}"
    r = window["roa"].dropna()
    vol = float(r.std()) if len(r) >= min_years else np.nan
    return vals, basis, vol, len(r)


def predict(model: dict, values: dict, vol: float):
    """Forecast = intercept + sum(coefficient x input).
    Company-specific s = 1.2533 x (a + b x ROA volatility); 95% range = forecast ± 2 x s."""
    names = model["variables"]
    yhat = model["coef"]["const"] + sum(model["coef"][n] * values[n] for n in names)
    if pd.notna(vol):
        s_i = SD_PER_ABS_MISS * max(model["vol_a"] + model["vol_b"] * vol, 0.002)
    else:
        s_i = model["s"]  # fall back to the industry-wide s
    margin = 2 * s_i
    return {
        "yhat": yhat,
        "s": s_i,
        "margin": margin,
        "low": yhat - margin,
        "high": yhat + margin,
        "contrib": {n: model["coef"][n] * values[n] for n in names},
    }


@st.cache_data(ttl=60 * 15, show_spinner=False)
def load_source_from_github(raw_url: str, fallback_file: str) -> tuple[str, str]:
    """Fetch source code dynamically from GitHub raw URL, with local file fallback."""
    try:
        with urlopen(raw_url, timeout=10) as resp:
            code = resp.read().decode("utf-8")
        return code, f"Retrieved from GitHub: {raw_url}"
    except (URLError, TimeoutError, OSError) as exc:
        local = Path(fallback_file)
        if local.exists():
            return local.read_text(encoding="utf-8"), (
                f"GitHub fetch unavailable ({exc}); showing local file {local.name}."
            )
        raise RuntimeError(f"Could not fetch source from GitHub ({exc}) or read local file.") from exc


# ---------------------------------------------------------------------------
# Page & Tabs
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Future ROA Predictor", layout="wide")
st.title("Future ROA Predictor")
st.caption(
    "Enter a ticker to pull its latest annual financial statements from Yahoo Finance. The app "
    "uses its latest ratios (and 5-year average growth rates) to forecast next year's ROA "
    "(net income / average total assets) with the regression model for its GICS industry group."
)

group_options = list(MODELS.keys())


def fmt_group(g):
    return f"{g} · {MODELS[g]['name']}"


with st.sidebar:
    st.header("Settings")
    source = st.radio("Data source", ["Yahoo Finance (ticker)", "Enter financials manually"])

tab1, tab2, tab3, tab4 = st.tabs(["1. ROA Predictor", "2. App Source Code", "3. Financial Concepts & User Guide", "4. Sources & AI Disclosure"])

# ---------------- Tab 4: Sources & AI Disclosure ----------------
# Render before the predictor, which may call st.stop().
with tab4:
    st.header("Sources & AI Disclosure")
    st.write("This page documents the data, academic concepts, software and AI assistance used to develop the Future ROA Predictor.")
    st.subheader("A. Financial data sources")
    st.markdown("""
- **[Compustat (S&P Global)](https://www.spglobal.com/):** Historical financial statement data in `complete_companies_2014-2025.xlsx`, used for model training and historical validation.
- **[Yahoo Finance](https://finance.yahoo.com/):** Company financial statements and industry information retrieved through yfinance for ticker-based forecasts.
- **[Global Industry Classification Standard (GICS)](https://www.msci.com/indexes/index-resources/gics):** Industry classification framework used to organize the five industry-specific models.
- **User-provided financial data:** The manual entry option uses financial information entered by the user.
""")
    st.subheader("B. Academic and methodological sources")
    st.markdown("""
**Boston University, Questrom School of Business — AC420 course materials, Fall 2026.**

The application draws on financial statement analysis, return on assets (ROA), financial ratio analysis, forecasting, ordinary least squares (OLS) regression, forward selection, winsorization, historical validation and prediction uncertainty. The project's training and validation scripts document the specific implementation of these methods.
""")
    st.subheader("C. Software and development tools")
    st.markdown("""
| Source | Purpose |
| --- | --- |
| [Python](https://www.python.org/) | Primary programming language |
| [Streamlit](https://streamlit.io/) | Interactive web application |
| [pandas](https://pandas.pydata.org/) | Financial data processing |
| [NumPy](https://numpy.org/) | Numerical calculations |
| [statsmodels](https://www.statsmodels.org/) | OLS regression and statistical analysis |
| [SciPy](https://scipy.org/) | Statistical calculations |
| [Plotly](https://plotly.com/python/) | Interactive charts |
| [yfinance](https://github.com/ranaroussi/yfinance) | Financial data retrieval |
| [GitHub](https://github.com/) | Source code storage and version control |
| [Streamlit Community Cloud](https://streamlit.io/cloud) | Application deployment |
""")
    st.subheader("D. Artificial intelligence disclosure")
    st.markdown("""
**[OpenAI ChatGPT](https://chatgpt.com/)** was used extensively to generate, revise, debug and document the application's source code. AI assistance included:

- Python code generation and revision.
- Financial ratio calculations and regression forecasting implementation.
- Historical validation scripts for the five industry groups.
- Charts and interactive visualizations.
- Troubleshooting financial data retrieval and industry classification.
- Streamlit interface development, user guide and documentation.

The project uses an AI-assisted development workflow, with team members providing requirements, financial datasets, feedback and testing. AI-generated code and explanations may contain errors; forecasts should be interpreted in light of the underlying data, model assumptions and historical validation results.
""")
    st.subheader("E. Project repository")
    st.markdown(f"[AC420 — Future ROA Predictor]({GITHUB_REPO_URL})")
    st.write("The repository contains application source code, model training scripts and historical validation results.")



# ---------------- Tab 3: Financial Concepts & User Guide ----------------
# Render before the predictor so its existing st.stop() calls do not hide help.
with tab3:
    st.header("Financial Concepts & User Guide")
    st.write("Learn how the Future ROA Predictor works, what its financial inputs mean, and how to interpret its forecasts.")
    st.subheader("A. Key financial and accounting concepts")
    st.markdown("""
**Return on assets (ROA)** measures how efficiently a company uses its assets to generate net income. A ROA of 8% means the company earned $8 for every $100 of average assets. Negative ROA indicates a net loss.
""")
    st.latex(r"ROA_t=\frac{Net\ Income_t}{(Total\ Assets_t+Total\ Assets_{t-1})/2}")
    st.caption("Average assets combine beginning and ending balances; earnings are measured over the entire fiscal year.")
    st.markdown("**Financial ratios and model inputs**")
    st.table(pd.DataFrame([
        ("ROA", "Net income / average total assets", "Current profitability and its persistence."),
        ("Gross margin", "Gross profit / revenue", "Production costs and pricing power."),
        ("Operating margin", "Operating income / revenue", "Profitability after operating expenses, before interest and taxes."),
        ("Operating cash flow / assets", "Cash flow from operations / average total assets", "Cash generation relative to the asset base; complements accrual-based earnings."),
        ("Asset turnover", "Revenue / average total assets", "Efficiency in generating sales from assets."),
        ("Gross margin change", "Current gross margin − prior gross margin", "Improvement or deterioration in gross profitability."),
        ("Operating margin change", "Current operating margin − prior operating margin", "Change in operating profitability."),
        ("Gross profit growth", "(Current − prior gross profit) / prior gross profit", "Growth in gross earnings."),
        ("SG&A growth", "(Current − prior SG&A) / prior SG&A", "Growth in selling, general and administrative expenses."),
    ], columns=["Concept", "Calculation", "Interpretation"]))
    st.caption("Margins and ROA are ratios; margin changes are percentage-point differences when expressed as percentages. Growth rates require a positive prior-year denominator. The app averages available growth rates over the latest five fiscal-year rows (at least two valid rates); other model inputs use the latest fiscal year.")
    st.markdown("**DuPont intuition:** ROA = net profit margin × asset turnover, when the same average asset denominator is used. A company can earn a high ROA through stronger margins, more efficient asset use, or both.")
    st.subheader("B. How the forecasting model works")
    st.markdown("""
- **Industry-specific regression:** Each of the five GICS industry groups has its own model because profitability drivers differ across industries.
- **Ordinary least squares (OLS):** Estimates coefficients by minimizing squared prediction errors. Prior-year ROA is always included; forward selection adds other variables using a p-value entry threshold of 0.05.
- **Coefficient interpretation:** Holding other inputs constant, a one-unit increase in an input changes predicted ROA by its coefficient. A coefficient of 0.30 on a ratio means a one-percentage-point increase in that ratio raises predicted ROA by 0.30 percentage points, before clipping. This is an association, not proof of causation.
- **Winsorization:** Inputs outside the training 1st–99th percentile bounds are capped to reduce extreme-value influence.
""")
    st.latex(r"\widehat{ROA}_{t+1}=\alpha+\sum_j\beta_j X_{j,t}")
    st.markdown("**Selected predictors by industry**")
    st.table(pd.DataFrame([{"Industry": fmt_group(g), "Model inputs": ", ".join(VARIABLE_LABELS[v] for v in m["variables"])} for g, m in MODELS.items()]))
    st.markdown("**Forecast uncertainty:** The approximate 95% prediction range is forecast ± 2 × estimated residual standard deviation. For GICS 2010, 2550, 3520 and 4510, the app uses historical ROA volatility to estimate company-specific uncertainty, or the industry-wide residual error when volatility is unavailable. For GICS 4530 (Semiconductors), the volatility slope is zero, so the range has a fixed half-width of approximately 10.1 percentage points. This is not a confidence interval for the mean or a guaranteed outcome; actual coverage may differ.")
    st.subheader("C. How to use the app")
    st.markdown("""
1. Open **ROA Predictor** and choose a data source in the sidebar: Yahoo Finance or manual entry.
2. Enter a stock ticker, or select an industry and replace the example financial statements with your own data. All monetary inputs must use consistent units in millions and a consistent reporting currency.
3. Confirm the GICS industry group. If automatic detection is unavailable or incorrect, select the appropriate supported group manually.
4. Review the annual financial statements. Use consecutive fiscal years, oldest first for manual entry, with at least three years and preferably six. Fill missing required items using reported statements; do not substitute zero for missing data.
5. Read the next-fiscal-year forecast, approximate prediction range, and contribution chart. Expand **Yearly ratios** and **How this works** to inspect the calculations.
6. Review **Historical model validation** and select a fiscal-year filter to compare predictions with actual ROA and the benchmark.
""")
    st.table(pd.DataFrame([{"Example ticker": EXAMPLES[g]["ticker"], "Supported industry": fmt_group(g)} for g in MODELS]))
    st.subheader("D. How to interpret the results")
    st.markdown("""
- **Forecast:** A predicted ROA of 8% versus current ROA of 6% suggests an improvement of 2 percentage points, not a guaranteed improvement.
- **Range chart:** The forecast marker is the point estimate; the shaded range represents uncertainty and the diamond marks the latest available actual ROA.
- **Contribution chart:** Each bar is coefficient × input. Add all contributions and the intercept to obtain the forecast. Positive bars raise the estimate; negative bars lower it.
- **R²:** Measures explained variation relative to a mean benchmark. Training R² of 0.70 means 70% of training target variation is explained, not 70% prediction accuracy. Test R² can be negative. Adjusted R² penalizes additional predictors.
- **MAE and RMSE:** Average absolute error and root mean squared error. Both are displayed in ROA percentage points in the error chart; lower is better. RMSE penalizes large misses more strongly.
- **Actual vs. predicted plot:** Points near the diagonal indicate smaller errors; points above it are overpredictions and points below it are underpredictions.
- **Benchmark:** Predict next-year ROA using previous-year ROA. Lower test errors than this benchmark suggest incremental predictive value.

The historical holdout uses a separately fitted model, not the exact deployed regression. Its results are evidence about the forecasting approach, not a direct test of the live forecast or its prediction range.
""")
    st.subheader("E. Troubleshooting and limitations")
    with st.expander("Yahoo Finance returns no data or missing financial items"):
        st.write("Check the ticker, retry later, or use manual entry. Review annual statements and fill the missing inputs identified by the app. Yahoo Finance may provide fewer years than the preferred history.")
    with st.expander("The company is outside the supported industries or training range"):
        st.write("Use a model only when the industry is appropriate. Inputs outside training bounds are capped. The models were trained on companies meeting a $500 million revenue cutoff; forecasts for smaller companies or substantially different businesses may be less reliable.")
    with st.expander("Why is the forecast different from actual future ROA?"):
        st.write("Historical relationships may change because of economic conditions, acquisitions, accounting changes or unexpected events. The model is an educational forecasting tool, not a stock valuation or investment recommendation.")



# ---------------- Tab 1: Predictor ----------------
with tab1:
    fin, company, group = None, "", None

    if source == "Yahoo Finance (ticker)":
        st.subheader("1. Company")
        c1, c2 = st.columns([1, 2])
        ticker = c1.text_input("Stock ticker", value="CAT").strip().upper()
        if not ticker:
            st.stop()
        with st.spinner(f"Retrieving {ticker} from Yahoo Finance..."):
            try:
                fin, meta, notes = fetch_yahoo(ticker)
            except Exception as e:
                fin, meta, notes = None, {}, []
                st.error(f"Yahoo Finance request failed: {e}")
        if fin is None or fin.empty:
            st.error(
                f"No annual financial statements found for {ticker}. Check the ticker, try again in a "
                f"minute (Yahoo sometimes rate-limits), or switch to manual entry in the sidebar."
            )
            st.stop()
        company = meta.get("longName") or ticker
        guess, classification_source, yahoo_ind = detect_industry(ticker, meta.get("industry"))
        with c2:
            st.markdown(
                f"**{company}** · Yahoo industry: {yahoo_ind or 'n/a'} · "
                f"reporting currency: {meta.get('financialCurrency') or 'n/a'}"
            )
            group = st.selectbox(
                "GICS industry group (model to use)",
                group_options,
                index=group_options.index(guess) if guess in group_options else 0,
                format_func=fmt_group,
                key=f"grp_{ticker}",
            )
        if guess not in group_options:
            if yahoo_ind:
                st.warning(
                    f'Yahoo Finance lists {company} as "{yahoo_ind}", which could not be matched '
                    "to a supported industry group. Select the appropriate group above; "
                    "the forecast may be less reliable."
                )
            else:
                st.warning(
                    f"Yahoo Finance did not provide industry information for {company}. "
                    "Select the appropriate GICS group above; the forecast may be less reliable."
                )
        elif group != guess:
            st.warning(
                f"Selected model differs from the detected industry ({fmt_group(guess)}). "
                "Use the selected model only if it is appropriate for this company."
            )
        elif classification_source == "built-in example mapping":
            st.success(f"{ticker} matched to {fmt_group(guess)} using the built-in industry mapping.")
        st.markdown(
            "**Most recently reported annual financials (millions, from Yahoo Finance).** "
            "You can correct any cell; blank cells are skipped in the averages."
        )
        fin = st.data_editor(
            fin.rename(columns=INPUT_COLUMNS),
            hide_index=True,
            width="stretch",
            disabled=["Fiscal year"],
            key=f"yf_{ticker}",
        )
        fin = fin.rename(columns={v: k for k, v in INPUT_COLUMNS.items()})
        for n in notes:
            st.caption(n)
    else:
        with st.sidebar:
            group = st.selectbox("GICS industry group", group_options, format_func=fmt_group)
        ex = EXAMPLES[group]
        st.subheader("1. Company financials (millions)")
        st.write(
            f"Enter up to the last 6 fiscal years, oldest first (6 years gives full 5-year averages). "
            f"The table starts with **{ex['ticker']}** as an example."
        )
        company = st.text_input("Company name or ticker", value=ex["ticker"], key=f"name_{group}")
        default = pd.DataFrame(ex["rows"], columns=list(INPUT_COLUMNS)).rename(columns=INPUT_COLUMNS)
        fin = st.data_editor(
            default, num_rows="dynamic", width="stretch", hide_index=True, key=f"ed_{group}"
        )
        fin = fin.rename(columns={v: k for k, v in INPUT_COLUMNS.items()}).dropna(subset=["fyear"])

    fin = fin.apply(pd.to_numeric, errors="coerce").dropna(subset=["fyear"]).sort_values("fyear")
    if len(fin) < 3:
        st.warning("At least 3 fiscal years of statements are needed.")
        st.stop()

    model = MODELS[group]
    base_year = int(fin["fyear"].iloc[-1])
    yr = yearly_ratios(fin)
    raw_vals, basis, raw_vol, n_roa = model_inputs(yr)
    years_used = yr.tail(5)["fyear"]
    latest_rev = fin["revt"].iloc[-1]

    missing_vars = [VARIABLE_LABELS[v] for v in model["variables"] if pd.isna(raw_vals[v])]
    if missing_vars:
        st.error("Can't compute: " + ", ".join(missing_vars) + ". Fill in the missing statement items above.")
        st.stop()
    if pd.notna(latest_rev) and latest_rev < MIN_REVENUE:
        st.warning(
            f"This company's FY{base_year} revenue ({latest_rev:,.0f}M) is below the models' "
            f"${MIN_REVENUE:.0f}M cutoff. Very small companies were left out of training because their ROA "
            f"is erratic, so treat this forecast and its range with caution."
        )
    short = [
        f"{VARIABLE_LABELS[v]} ({basis[v]})"
        for v in AVERAGED
        if v in model["variables"] and basis[v] != "5-yr avg"
    ]
    if short or n_roa < 5:
        st.info(
            "Yahoo Finance usually provides about 4 years of annual statements, so some averages cover fewer "
            "than 5 years: " + ", ".join(short + [f"ROA volatility ({n_roa} yrs)"]) + "."
        )

    # Clip inputs to the range seen in training (same winsorization as the model)
    vals, clipped = dict(raw_vals), []
    for v in model["variables"]:
        lo, hi = model["bounds"][v]
        if raw_vals[v] < lo or raw_vals[v] > hi:
            clipped.append(VARIABLE_LABELS[v])
        vals[v] = min(max(raw_vals[v], lo), hi)
    vol = raw_vol
    if pd.notna(raw_vol):
        vlo, vhi = model["bounds"]["roa_vol"]
        vol = min(max(raw_vol, vlo), vhi)

    res = predict(model, vals, vol)
    latest_roa = yr["roa"].dropna().iloc[-1] if yr["roa"].notna().any() else np.nan
    nx = base_year + 1
    name = company or "This company"

    # ---------------- Result ----------------
    st.subheader(f"2. Forecast ROA for FY{nx}")
    st.markdown(
        f"<div style='font-size:1.5rem; line-height:1.5; margin:0.25rem 0 0.75rem'>"
        f"We forecast <b>{name}</b>'s FY{nx} ROA at <b>{res['yhat']:.1%}</b>, with an approximate 95% prediction range "
        f"from <b>{res['low']:.1%}</b> and <b>{res['high']:.1%}</b> "
        f"(<b>± {res['margin']:.1%}</b>).</div>",
        unsafe_allow_html=True,
    )
    if model["vol_b"] == 0:
        st.caption(f"Approximate 95% range = forecast ± 2 × s. The volatility slope is zero, so the half-width is fixed at approximately {res['margin'] * 100:.1f} percentage points, regardless of ROA volatility.")
    elif pd.notna(vol):
        st.caption(
            f"95% range = forecast ± 2 × s. For this company s = {res['s']:.1%}, based on its ROA volatility of "
            f"{raw_vol:.1%} over FY{int(years_used.min())}–FY{base_year} (steadier companies get narrower ranges). "
            f"The industry-wide s is {model['s']:.1%}."
        )
    else:
        st.caption(
            f"95% range = forecast ± 2 × s, using the industry-wide s = {model['s']:.1%} (not enough years "
            f"to measure this company's ROA volatility)."
        )
    if clipped:
        st.warning("Outside the training range, so capped at the 1st/99th percentile: " + ", ".join(clipped))

    # Range bar: low end to high end, dot at the forecast, marker at last year's actual ROA
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[res["low"], res["high"]],
            y=[0, 0],
            mode="lines",
            line=dict(color="rgba(37,125,224,0.35)", width=26),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    for xv, lab in [(res["low"], "Low"), (res["high"], "High")]:
        fig.add_annotation(
            x=xv, y=-0.45, text=f"{lab}: <b>{xv:.1%}</b>", showarrow=False, font=dict(size=13)
        )
    fig.add_trace(
        go.Scatter(
            x=[res["yhat"]],
            y=[0],
            mode="markers+text",
            name=f"FY{nx} forecast",
            marker=dict(size=18, color=BLUE, line=dict(color="white", width=2)),
            text=[f"Forecast {res['yhat']:.1%}"],
            textposition="top center",
            textfont=dict(size=14),
            hovertemplate=f"FY{nx} forecast: %{{x:.1%}}<extra></extra>",
        )
    )
    if pd.notna(latest_roa):
        fig.add_trace(
            go.Scatter(
                x=[latest_roa],
                y=[0],
                mode="markers",
                name=f"FY{base_year} actual ROA",
                marker=dict(
                    symbol="diamond", size=14, color="#333333", line=dict(color="white", width=1.5)
                ),
                hovertemplate=f"FY{base_year} actual: %{{x:.1%}}<extra></extra>",
            )
        )
    fig.add_vline(x=0, line=dict(color=GRAY, width=1.5, dash="dot"))
    span = max(res["high"], latest_roa if pd.notna(latest_roa) else res["high"], 0) - min(
        res["low"], latest_roa if pd.notna(latest_roa) else res["low"], 0
    )
    pad = 0.10 * span
    fig.update_layout(
        title=f"95% range for FY{nx} ROA",
        xaxis=dict(
            tickformat=".0%",
            showgrid=True,
            gridcolor="#eeeeee",
            zeroline=False,
            range=[
                min(res["low"], latest_roa if pd.notna(latest_roa) else 0, 0) - pad,
                max(res["high"], latest_roa if pd.notna(latest_roa) else 0, 0) + pad,
            ],
        ),
        yaxis=dict(visible=False, range=[-0.8, 0.8]),
        height=280,
        margin=dict(t=50, b=40, l=30, r=30),
        legend=dict(orientation="h", y=-0.25),
        plot_bgcolor="white",
    )
    st.plotly_chart(fig, width="stretch")

    contrib = pd.DataFrame(
        {"Variable": [VARIABLE_LABELS[v] for v in res["contrib"]], "Contribution": list(res["contrib"].values())}
    )
    fig3 = go.Figure(
        go.Bar(
            x=contrib["Contribution"],
            y=contrib["Variable"],
            orientation="h",
            marker_color=[BLUE if c >= 0 else ORANGE for c in contrib["Contribution"]],
            hovertemplate="%{y}: %{x:+.2%}<extra></extra>",
        )
    )
    fig3.update_layout(
        title=f"What drives the forecast (intercept {model['coef']['const']:+.2%} not shown)",
        xaxis_tickformat="+.1%",
        height=140 + 40 * len(contrib),
        margin=dict(t=50, b=10),
        plot_bgcolor="white",
        bargap=0.45,
    )
    fig3.update_xaxes(gridcolor="#eeeeee", zerolinecolor=GRAY)
    st.plotly_chart(fig3, width="stretch")

    # ---------------- Details ----------------
    st.subheader("3. Inputs and model details")
    detail = pd.DataFrame(
        {
            "Variable": [VARIABLE_LABELS[v] for v in model["variables"]],
            "Basis": [basis[v] for v in model["variables"]],
            "Company value": [raw_vals[v] for v in model["variables"]],
            "Value used": [vals[v] for v in model["variables"]],
            "Coefficient": [model["coef"][v] for v in model["variables"]],
            "Contribution": [res["contrib"][v] for v in model["variables"]],
        }
    )
    st.dataframe(
        detail.style.format(
            {"Company value": "{:.4f}", "Value used": "{:.4f}", "Coefficient": "{:.4f}", "Contribution": "{:+.4f}"}
        ),
        hide_index=True,
        width="stretch",
    )

    with st.expander("Yearly ratios"):
        show = (
            yr.tail(5)
            .set_index("fyear")[list(VARIABLE_LABELS)]
            .rename(columns={k: v.replace("5-yr avg ", "") for k, v in VARIABLE_LABELS.items()})
        )
        st.dataframe(show.T.style.format("{:.4f}", na_rep="–"), width="stretch")

    with st.expander("How this works"):
        eq = f"{model['coef']['const']:.4f} " + " ".join(
            f"{'+' if model['coef'][v] >= 0 else '−'} {abs(model['coef'][v]):.4f} × {VARIABLE_LABELS[v]}"
            for v in model["variables"]
        )
        st.markdown(
            f"""
**Model for GICS {group} ({model['name']})**

Next-year ROA = {eq}

- Trained on one observation per company with FY2024 revenue of at least $500M: y = FY2025 ROA;
  x = FY2024 ratios, with revenue, gross profit and SG&A growth averaged over FY2020–2024.
- Previous year ROA is always in the model; the other variables were added by forward selection
  (entry rule p < 0.05) from the remaining 10 candidates.
- R² = {model['r2']:.3f}, adjusted R² = {model['adj_r2']:.3f}, n = {model['n_obs']} companies.
- For a forecast, the app uses the company's FY{base_year} ratios (growth rates averaged over its latest
  reported years) and predicts FY{nx}.
- **Approximate 95% range** = forecast ± 2 × s. Actual coverage is not guaranteed.

"""
        )

        if model["vol_b"] == 0:
            st.markdown("For this industry, the fitted volatility slope is zero. The prediction range has a fixed half-width of approximately 10.1 percentage points, independent of company ROA volatility.")
        else:
            st.markdown(f"When ROA volatility is available, s = 1.2533 × ({model['vol_a']:.4f} + {model['vol_b']:.4f} × ROA volatility), subject to a minimum estimated absolute miss of 0.002. The positive fitted slope gives more volatile companies wider ranges. When volatility is unavailable, the industry-wide residual standard error is used.")

    # ---------------- Historical out-of-sample validation (all supported GICS groups) ----------------
    # Separate historical holdout model: does not alter the live FY2025-fit forecast above.
    if group in MODELS:
        st.subheader(f"4. Historical model validation · {fmt_group(group)}")
        st.caption(
            "Historical holdout results for the selected industry. "
            "This validation uses a separately trained model, "
            "not the FY2025 cross-sectional coefficients used for the forecast above."
        )

        validation_file = (
            Path(__file__).resolve().parent / "training" / "results" / f"validation_{group}_predictions.csv"
        )
        if validation_file.exists():
            try:
                validation = pd.read_csv(validation_file)
            except (OSError, ValueError, pd.errors.ParserError) as exc:
                st.warning(f"Unable to read historical validation data: {exc}")
                validation = pd.DataFrame()
            required = {"target_year", "actual_roa", "predicted_roa", "prior_year_roa"}
            if not required.issubset(validation.columns):
                st.warning("The validation file is missing required prediction columns.")
            else:
                validation = validation.copy()
                for col in required:
                    validation[col] = pd.to_numeric(validation[col], errors="coerce")
                validation = validation.replace([np.inf, -np.inf], np.nan).dropna(subset=list(required))
                if validation.empty:
                    st.warning("No complete historical validation observations are available.")
                else:
                    available_years = sorted(validation["target_year"].astype(int).unique().tolist())
                    chosen_years = st.multiselect(
                        "Test target fiscal years",
                        options=available_years,
                        default=available_years,
                        key=f"gics{group}_validation_years",
                    )
                    subset = validation[validation["target_year"].isin(chosen_years)].copy()
                    if subset.empty:
                        st.info("Choose at least one year to view validation results.")
                    else:
                        def _validation_scores(actual, pred):
                            errors = actual.to_numpy() - pred.to_numpy()
                            mae = float(np.mean(np.abs(errors)))
                            rmse = float(np.sqrt(np.mean(errors ** 2)))
                            total = float(np.sum((actual - actual.mean()) ** 2))
                            r2 = 1 - float(np.sum(errors ** 2)) / total if total > 0 else float("nan")
                            return mae, rmse, r2

                        model_mae, model_rmse, model_r2 = _validation_scores(
                            subset["actual_roa"], subset["predicted_roa"]
                        )
                        baseline_mae, baseline_rmse, baseline_r2 = _validation_scores(
                            subset["actual_roa"], subset["prior_year_roa"]
                        )
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Test observations", f"{len(subset):,}")
                        m2.metric("Test R²", f"{model_r2:.3f}")
                        m3.metric("Model MAE", f"{model_mae:.2%}")
                        m4.metric("Model RMSE", f"{model_rmse:.2%}")

                        scatter = go.Figure()
                        scatter.add_trace(
                            go.Scatter(
                                x=subset["actual_roa"],
                                y=subset["predicted_roa"],
                                mode="markers",
                                name="Historical test predictions",
                                marker=dict(color=BLUE, opacity=0.75, size=8),
                                customdata=subset[["target_year"]].to_numpy(),
                                hovertemplate="Actual: %{x:.1%}<br>Predicted: %{y:.1%}"
                                "<br>FY%{customdata[0]:.0f}<extra></extra>",
                            )
                        )
                        all_values = pd.concat([subset["actual_roa"], subset["predicted_roa"]])
                        xy_min, xy_max = float(all_values.min()), float(all_values.max())
                        scatter.add_trace(
                            go.Scatter(
                                x=[xy_min, xy_max],
                                y=[xy_min, xy_max],
                                mode="lines",
                                name="Perfect prediction",
                                line=dict(color=GRAY, dash="dash"),
                                hoverinfo="skip",
                            )
                        )
                        scatter.update_layout(
                            title=f"Actual vs. predicted ROA (historical holdout · {group})",
                            xaxis_title="Actual ROA",
                            yaxis_title="Predicted ROA",
                            xaxis_tickformat=".0%",
                            yaxis_tickformat=".0%",
                            height=380,
                            margin=dict(t=50, b=40, l=40, r=20),
                            plot_bgcolor="white",
                        )
                        st.plotly_chart(scatter, width="stretch")
                        
                        # Benchmark comparison chart
                        error_chart = go.Figure()
                        error_chart.add_trace(go.Bar(
                            name="Forward-selection regression",
                            x=["MAE", "RMSE"],
                            y=[100 * model_mae, 100 * model_rmse],
                            marker_color=BLUE,
                        ))
                        error_chart.add_trace(go.Bar(
                            name="Previous-year ROA benchmark",
                            x=["MAE", "RMSE"],
                            y=[100 * baseline_mae, 100 * baseline_rmse],
                            marker_color=ORANGE,
                        ))
                        error_chart.update_layout(
                            title="Test prediction errors: regression vs. benchmark",
                            yaxis_title="ROA percentage points (lower is better)",
                            barmode="group",
                            height=340,
                            plot_bgcolor="white",
                        )
                        st.plotly_chart(error_chart, width="stretch")

                        st.caption(
                            f"Benchmark: next-year ROA = previous-year ROA "
                            f"(benchmark test R² = {baseline_r2:.3f}). "
                            "These results evaluate a separate historical model, "
                            "not the live forecast's prediction interval."
                        )

                        # Historical predictions table
                        with st.expander("Show historical test predictions"):
                            cols = [
                                c for c in [
                                    "tic", "target_year", "actual_roa",
                                    "predicted_roa", "prior_year_roa", "error"
                                ] if c in subset.columns
                            ]
                            st.dataframe(
                                subset[cols],
                                hide_index=True,
                                width="stretch",
                            )

        else:
            st.info(
                "Historical validation file not found. "
                f"Check training/results/validation_{group}_predictions.csv."
            )


# ---------------- Tab 2: App Source Code ----------------
with tab2:
    st.subheader("Full Application Source Code")
    st.markdown(f"🔗 **GitHub Repository:** [{GITHUB_REPO_URL}]({GITHUB_REPO_URL})")

    st.write(
        "Below is the Python source code for this app, dynamically retrieved from the app's GitHub repository"
    )
    try:
        dynamic_code, status_msg = load_source_from_github(GITHUB_RAW_URL, __file__)
        st.caption(status_msg)
        st.code(dynamic_code, language="python", line_numbers=True)
    except Exception as err:
        st.error(f"Unable to dynamically retrieve source code: {err}")
