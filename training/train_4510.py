"""
Training script for GICS industry group 4510.

Run from the repository root:
    python training/train_4510.py

It builds the 11 candidate variables (5-yr averages for the three growth rates,
FY2024 values for the rest), keeps companies with FY2024 revenue >= $500M,
runs forward selection to predict FY2025 ROA (previous year ROA always
included), fits the volatility-based 95% range, and writes:
    training/results/results_4510.md   (step-by-step report, renders on GitHub)
    training/results/model_4510.json   (final coefficients used by app.py)
"""
from roa_model import run_industry

INDUSTRY = 4510

if __name__ == "__main__":
    run_industry(INDUSTRY)
