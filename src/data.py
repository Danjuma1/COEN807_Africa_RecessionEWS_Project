"""Load the African economy panel, build the next-year-recession label,
engineer features, and make a temporal train/test split."""
import numpy as np
import pandas as pd

from . import config as C


def load_panel() -> pd.DataFrame:
    df = pd.read_csv(C.CSV)
    df.columns = [c.strip() for c in df.columns]
    return df.sort_values(["Country", "Year"]).reset_index(drop=True)


def build_dataset():
    """Return (X_train, y_train, X_test, y_test, meta_train, meta_test).

    Label: will the country be in recession (real GDP growth < 0) NEXT year?
    Features: current-year scale-free macro indicators (+ engineered ratios).
    """
    df = load_panel()

    # --- engineered features ---
    df["trade_balance_pct_gdp"] = (
        df["Exports of goods and services (% of GDP)"]
        - df["Imports of goods and services (% of GDP)"]
    )
    df["twin_deficit_pct_gdp"] = (
        df["Central government, Fiscal Balance (% of GDP)"]
        + df["Current account balance (As % of GDP)"]
    )

    # --- next-year recession label (per country) ---
    df["next_growth"] = df.groupby("Country")[C.GROWTH_COL].shift(-1)
    df = df.dropna(subset=["next_growth"]).copy()
    df["target"] = (df["next_growth"] < 0).astype(int)

    # keep rows with a usable feature set (drop rows missing too much)
    feat = df[C.FEATURES]
    keep = feat.notna().mean(axis=1) >= 0.6           # >=60% of features present
    df = df[keep].copy()

    meta_cols = ["Country", "Year", C.GROWTH_COL, "next_growth"]
    train = df[df["Year"] <= C.TRAIN_END_YEAR]
    test = df[df["Year"] >= C.TEST_START_YEAR]

    X_train, y_train = train[C.FEATURES], train["target"].values
    X_test, y_test = test[C.FEATURES], test["target"].values
    return (X_train, y_train, X_test, y_test,
            train[meta_cols].reset_index(drop=True),
            test[meta_cols].reset_index(drop=True))


if __name__ == "__main__":
    Xtr, ytr, Xte, yte, mtr, mte = build_dataset()
    print("train:", Xtr.shape, "pos rate %.3f" % ytr.mean())
    print("test :", Xte.shape, "pos rate %.3f" % yte.mean())
    print("features:", len(C.FEATURES))
    print("missing in train (%):", round(100*Xtr.isna().mean().mean(), 2))
