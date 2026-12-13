import numpy as np
import pandas as pd
import joblib
import streamlit as st
from pathlib import Path


def normalize_data(df: pd.DataFrame) -> pd.DataFrame:
    if "Date" not in df.columns and df.index.name == "Date":
        df = df.reset_index()

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
        df = df.sort_values("Date")

    numeric_cols = [
        "Store",
        "Weekly_Sales",
        "Holiday_Flag",
        "Temperature",
        "Fuel_Price",
        "CPI",
        "Unemployment",
    ]
    numeric_cols = [col for col in numeric_cols if col in df.columns]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df[numeric_cols] = df[numeric_cols].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    for col in ["Store", "Holiday_Flag"]:
        if col in df.columns:
            df[col] = df[col].astype("Int64")

    return df


@st.cache_data
def load_data() -> pd.DataFrame:
    project_root = Path(__file__).resolve().parents[1]
    pkl_path = project_root / "Walmart_Sales.pkl"
    csv_path = project_root / "Walmart_Sales.csv"

    if pkl_path.exists():
        df = joblib.load(pkl_path)
    else:
        df = pd.read_csv(csv_path)

    return normalize_data(df)