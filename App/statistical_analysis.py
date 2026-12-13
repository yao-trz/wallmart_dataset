import plotly.express as px
import pandas as pd
import statsmodels.api as sm
import streamlit as st

from analysis_utils import (
    build_determinants_table,
    build_feature_frame,
    compute_temporal_holdout_metrics,
    dataframe_to_csv_bytes,
    fit_models,
)
from load_data import load_data


def plot_robustness_importance(impact_df: pd.DataFrame):
    fig = px.bar(
        impact_df.sort_values("Delta_RMSE", ascending=True),
        x="Delta_RMSE",
        y="Variable",
        orientation="h",
        color="Delta_RMSE",
        color_continuous_scale="OrRd",
        title="Robustesse hors-echantillon: impact sur RMSE quand on retire une variable",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=60, b=20), yaxis_title="")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame):
    corr_columns = [
        "Weekly_Sales",
        "Holiday_Flag",
        "Temperature",
        "Fuel_Price",
        "CPI",
        "Unemployment",
        "Month",
        "Year",
    ]
    correlation = df[corr_columns].corr(numeric_only=True)
    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu",
        zmin=-1,
        zmax=1,
    )
    fig.update_layout(margin=dict(l=20, r=20, t=40, b=20))
    return fig


def plot_determinants_importance(determinants_df: pd.DataFrame):
    fig = px.bar(
        determinants_df.sort_values("Abs_Coef_Standardise", ascending=True),
        x="Abs_Coef_Standardise",
        y="Variable",
        color="Effet",
        orientation="h",
        title="Importance relative des determinants (|coef standardise|)",
        color_discrete_map={"Positif": "#2E8B57", "Negatif": "#D9534F"},
    )
    fig.update_layout(margin=dict(l=20, r=20, t=60, b=20), yaxis_title="")
    return fig


def plot_store_effects(model: sm.regression.linear_model.RegressionResultsWrapper):
    store_effects = (
        model.params[model.params.index.str.startswith("Store_")]
        .sort_values(ascending=False)
        .rename_axis("Store")
        .reset_index(name="Effet_vs_store_reference")
    )
    if store_effects.empty:
        return None

    top_effects = pd.concat(
        [store_effects.head(7), store_effects.tail(7)],
        axis=0,
    ).drop_duplicates(subset=["Store"])
    fig = px.bar(
        top_effects.sort_values("Effet_vs_store_reference"),
        x="Effet_vs_store_reference",
        y="Store",
        orientation="h",
        title="Effets magasin les plus forts (vs magasin de reference)",
        color="Effet_vs_store_reference",
        color_continuous_scale="BrBG",
    )
    fig.update_layout(margin=dict(l=20, r=20, t=60, b=20), yaxis_title="")
    return fig


st.markdown("### :material/scatter_plot: Modélisation")
st.caption(
    "Objectif: identifier les determinants des ventes hebdomadaires Walmart via un modele lineaire robuste."
)

raw_df = load_data()
try:
    df = build_feature_frame(raw_df)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

model, standardized_model = fit_models(df)
determinants_df = build_determinants_table(model, standardized_model)
holdout_metrics, robustness_df = compute_temporal_holdout_metrics(df)

st.markdown("##### :red-badge[Correlations entre variables]")
st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)

st.markdown("##### :red-badge[Qualite du modele]")
col1, col2, col3 = st.columns(3)
col1.metric("R2", f"{model.rsquared:.3f}")
col2.metric("R2 ajuste", f"{model.rsquared_adj:.3f}")
col3.metric("Observations", f"{int(model.nobs)}")

st.markdown("##### :red-badge[Determinants des ventes (variables globales)]")
st.dataframe(
    determinants_df[
        [
            "Variable",
            "Coefficient",
            "Coef_Standardise",
            "P_Value",
            "Effet",
            "Significatif_5pct",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)
st.plotly_chart(plot_determinants_importance(determinants_df), use_container_width=True)

st.markdown("##### :red-badge[Validation hors-echantillon]")
if holdout_metrics is not None and robustness_df is not None:
    metric_columns = st.columns(4)
    metric_columns[0].metric("RMSE test", f"{holdout_metrics['RMSE_test']:,.0f}")
    metric_columns[1].metric("MAPE test", f"{holdout_metrics['MAPE_test']:.2f}%")
    metric_columns[2].metric("Train", f"{int(holdout_metrics['Train_size'])}")
    metric_columns[3].metric("Test", f"{int(holdout_metrics['Test_size'])}")
    st.plotly_chart(plot_robustness_importance(robustness_df), use_container_width=True)
    st.dataframe(robustness_df, hide_index=True, use_container_width=True)
else:
    st.warning("Validation hors-echantillon indisponible (taille de donnees insuffisante).")

store_effects_fig = plot_store_effects(model)
if store_effects_fig is not None:
    st.plotly_chart(store_effects_fig, use_container_width=True)

top_significant = determinants_df[determinants_df["Significatif_5pct"]].head(3)
if not top_significant.empty:
    insight_lines = [
        f"- {row.Variable}: effet {row.Effet.lower()}, "
        f"coef standardise={row.Coef_Standardise:.3f}, p-value={row.P_Value:.3g}"
        for row in top_significant.itertuples(index=False)
    ]
    st.info("Determinants prioritaires identifies:\n" + "\n".join(insight_lines))

st.markdown("##### :red-badge[Exports CSV]")
export_columns = st.columns(2)
with export_columns[0]:
    st.download_button(
        label="Exporter determinants",
        data=dataframe_to_csv_bytes(determinants_df),
        file_name="determinants_ventes_walmart.csv",
        mime="text/csv",
    )
with export_columns[1]:
    if robustness_df is not None:
        st.download_button(
            label="Exporter robustesse",
            data=dataframe_to_csv_bytes(robustness_df),
            file_name="robustesse_determinants_walmart.csv",
            mime="text/csv",
        )

st.markdown("##### :red-badge[Resume detaille du modele OLS robuste]")
with st.expander("Afficher le resume complet", expanded=False):
    st.text(model.summary().as_text())
