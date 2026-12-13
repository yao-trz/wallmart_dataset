import numpy as np
import pandas as pd
import statsmodels.api as sm
import streamlit as st


BASE_FEATURES = [
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
    "Month",
    "Year",
]

REQUIRED_COLUMNS = [
    "Store",
    "Date",
    "Weekly_Sales",
    "Holiday_Flag",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
]


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(f"Colonnes manquantes: {', '.join(missing_columns)}")

    work_df = df.copy()
    work_df["Date"] = pd.to_datetime(work_df["Date"], dayfirst=True, errors="coerce")

    numeric_columns = [
        "Store",
        "Weekly_Sales",
        "Holiday_Flag",
        "Temperature",
        "Fuel_Price",
        "CPI",
        "Unemployment",
    ]
    for column in numeric_columns:
        work_df[column] = pd.to_numeric(work_df[column], errors="coerce")

    work_df[numeric_columns] = work_df[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )
    work_df = work_df.dropna(subset=["Date", *numeric_columns])
    work_df["Month"] = work_df["Date"].dt.month.astype(int)
    work_df["Year"] = work_df["Date"].dt.year.astype(int)
    work_df["Store"] = work_df["Store"].astype(int)
    work_df["Holiday_Flag"] = work_df["Holiday_Flag"].astype(int)

    return work_df.sort_values("Date")


def build_design_matrix(
    df: pd.DataFrame,
    base_features: list[str] = BASE_FEATURES,
    store_levels: list[str] | None = None,
) -> pd.DataFrame:
    features = df[base_features].astype(float)
    store_values = df["Store"].astype(int).astype(str)

    if store_levels is not None:
        store_values = pd.Categorical(store_values, categories=store_levels)

    store_dummies = pd.get_dummies(
        store_values,
        prefix="Store",
        drop_first=True,
        dtype=float,
    )
    store_dummies.index = df.index

    return pd.concat([features, store_dummies], axis=1)


def keep_finite_model_rows(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    finite_rows = np.isfinite(features.to_numpy(dtype=float)).all(axis=1)
    finite_rows &= np.isfinite(target.to_numpy(dtype=float))
    return features.iloc[finite_rows], target.iloc[finite_rows]


def fit_models(
    df: pd.DataFrame,
) -> tuple[
    sm.regression.linear_model.RegressionResultsWrapper,
    sm.regression.linear_model.RegressionResultsWrapper,
]:
    target = df["Weekly_Sales"].astype(float)
    features = build_design_matrix(df)
    features = sm.add_constant(features, has_constant="add")
    model = sm.OLS(target, features).fit(cov_type="HC3")

    standardized_target = (target - target.mean()) / target.std(ddof=0)
    base_features = df[BASE_FEATURES].astype(float)
    store_dummies = pd.get_dummies(
        df["Store"].astype(str),
        prefix="Store",
        drop_first=True,
        dtype=float,
    )
    standardized_features = (base_features - base_features.mean()) / base_features.std(ddof=0)
    standardized_features = pd.concat(
        [standardized_features, store_dummies],
        axis=1,
    )
    standardized_features = sm.add_constant(standardized_features, has_constant="add")
    standardized_model = sm.OLS(
        standardized_target,
        standardized_features,
    ).fit(cov_type="HC3")

    return model, standardized_model


def build_determinants_table(
    model: sm.regression.linear_model.RegressionResultsWrapper,
    standardized_model: sm.regression.linear_model.RegressionResultsWrapper,
) -> pd.DataFrame:
    determinants = pd.DataFrame(
        {
            "Variable": BASE_FEATURES,
            "Coefficient": [model.params[feature] for feature in BASE_FEATURES],
            "P_Value": [model.pvalues[feature] for feature in BASE_FEATURES],
            "Coef_Standardise": [
                standardized_model.params[feature] for feature in BASE_FEATURES
            ],
        }
    )
    determinants["Effet"] = np.where(
        determinants["Coefficient"] >= 0,
        "Positif",
        "Negatif",
    )
    determinants["Significatif_5pct"] = determinants["P_Value"] < 0.05
    determinants["Abs_Coef_Standardise"] = determinants["Coef_Standardise"].abs()
    return determinants.sort_values("Abs_Coef_Standardise", ascending=False)


def compute_temporal_holdout_metrics(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
) -> tuple[dict[str, float] | None, pd.DataFrame | None]:
    split_index = int(len(df) * (1 - test_ratio))
    if split_index <= 0 or split_index >= len(df):
        return None, None

    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()
    if train_df.empty or test_df.empty:
        return None, None

    store_levels = sorted(train_df["Store"].astype(int).astype(str).unique().tolist())
    train_target = train_df["Weekly_Sales"].astype(float)
    train_features = build_design_matrix(train_df, store_levels=store_levels)
    train_features = sm.add_constant(train_features, has_constant="add")
    train_features, train_target = keep_finite_model_rows(train_features, train_target)
    if train_features.empty:
        raise ValueError("Aucune ligne finie disponible pour entraîner le modèle.")

    test_target = test_df["Weekly_Sales"].astype(float)
    test_features = build_design_matrix(test_df, store_levels=store_levels)
    test_features = sm.add_constant(test_features, has_constant="add")
    test_features = test_features.reindex(columns=train_features.columns, fill_value=0.0)
    test_features, test_target = keep_finite_model_rows(test_features, test_target)
    if test_features.empty:
        return None, None

    full_model = sm.OLS(train_target, train_features).fit()
    full_predictions = full_model.predict(test_features)
    full_rmse = float(np.sqrt(np.mean((test_target - full_predictions) ** 2)))
    full_mape = float(np.mean(np.abs((test_target - full_predictions) / test_target)) * 100)

    impact_rows = []
    for feature in BASE_FEATURES:
        reduced_features = [name for name in BASE_FEATURES if name != feature]
        reduced_train = build_design_matrix(
            train_df,
            base_features=reduced_features,
            store_levels=store_levels,
        )
        reduced_train = sm.add_constant(reduced_train, has_constant="add")
        reduced_train, reduced_train_target = keep_finite_model_rows(
            reduced_train,
            train_df["Weekly_Sales"].astype(float),
        )
        if reduced_train.empty:
            raise ValueError("Aucune ligne finie disponible pour entraîner le modèle.")

        reduced_test = build_design_matrix(
            test_df,
            base_features=reduced_features,
            store_levels=store_levels,
        )
        reduced_test = sm.add_constant(reduced_test, has_constant="add")
        reduced_test = reduced_test.reindex(
            columns=reduced_train.columns,
            fill_value=0.0,
        )
        reduced_test, reduced_test_target = keep_finite_model_rows(
            reduced_test,
            test_df["Weekly_Sales"].astype(float),
        )
        if reduced_test.empty:
            raise ValueError("Aucune ligne finie disponible pour évaluer le modèle.")

        reduced_model = sm.OLS(reduced_train_target, reduced_train).fit()
        predictions = reduced_model.predict(reduced_test)
        reduced_rmse = float(
            np.sqrt(np.mean((reduced_test_target - predictions) ** 2))
        )
        impact_rows.append(
            {
                "Variable": feature,
                "RMSE_sans_variable": reduced_rmse,
                "Delta_RMSE": reduced_rmse - full_rmse,
            }
        )

    impact = pd.DataFrame(impact_rows).sort_values("Delta_RMSE", ascending=False)
    metrics = {
        "RMSE_test": full_rmse,
        "MAPE_test": full_mape,
        "Train_size": float(len(train_df)),
        "Test_size": float(len(test_df)),
    }
    return metrics, impact


@st.cache_data
def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")
