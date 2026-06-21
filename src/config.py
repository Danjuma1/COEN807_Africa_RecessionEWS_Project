"""Configuration for the African recession early-warning classifier."""
from pathlib import Path

RANDOM_STATE = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
CSV = DATA_DIR / "african_economy_1980_2022.csv"

# Temporal hold-out: train on the past, test on the most recent years.
TRAIN_END_YEAR = 2014          # train: feature-years <= 2014
TEST_START_YEAR = 2015         # test:  feature-years >= 2015

GROWTH_COL = "Real GDP growth (annual %)"

# Predictor features (all scale-free rates / ratios, comparable across countries).
FEATURES = [
    "Real GDP growth (annual %)",                                  # current momentum
    "Final consumption expenditure  (% of GDP)",
    "General government final consumption expenditure (% of GDP)",
    "Household final consumption expenditure  (% of GDP)",
    "Gross capital formation (% of GDP)",
    "Gross capital formation, Private sector (% GDP)",
    "Gross capital formation, Public sector (% GDP)",
    "Exports of goods and services (% of GDP)",
    "Imports of goods and services (% of GDP)",
    "Central government, Fiscal Balance (% of GDP)",
    "Central government, total revenue and grants  (% of GDP)",
    "Central government, total expenditure and net lending  (% of GDP)",
    "Current account balance (As % of GDP)",
    "Inflation, consumer prices (annual %)",
    # engineered:
    "trade_balance_pct_gdp",
    "twin_deficit_pct_gdp",
]

# Short labels for plots.
SHORT = {
    "Real GDP growth (annual %)": "GDP growth (curr.)",
    "Final consumption expenditure  (% of GDP)": "Final consumption",
    "General government final consumption expenditure (% of GDP)": "Govt consumption",
    "Household final consumption expenditure  (% of GDP)": "Household consumption",
    "Gross capital formation (% of GDP)": "Capital formation",
    "Gross capital formation, Private sector (% GDP)": "Capital form. (priv.)",
    "Gross capital formation, Public sector (% GDP)": "Capital form. (pub.)",
    "Exports of goods and services (% of GDP)": "Exports",
    "Imports of goods and services (% of GDP)": "Imports",
    "Central government, Fiscal Balance (% of GDP)": "Fiscal balance",
    "Central government, total revenue and grants  (% of GDP)": "Govt revenue",
    "Central government, total expenditure and net lending  (% of GDP)": "Govt expenditure",
    "Current account balance (As % of GDP)": "Current account",
    "Inflation, consumer prices (annual %)": "Inflation",
    "trade_balance_pct_gdp": "Trade balance",
    "twin_deficit_pct_gdp": "Twin deficit",
}

POS_LABEL = 1   # 1 = next-year recession
CLASS_NAMES = ["Growth", "Recession"]
