import streamlit as st

from analysis_utils import (
    build_determinants_table,
    build_feature_frame,
    dataframe_to_csv_bytes,
    fit_models,
)
from load_data import load_data
from recommendation_utils import build_business_recommendations, build_store_action_plan


st.markdown("### :material/recommend: Recommandations")
st.caption(
    "Partie decisionnelle basee sur les determinants modelises et les comportements des magasins."
)

raw_df = load_data()
try:
    df = build_feature_frame(raw_df)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

model, standardized_model = fit_models(df)
determinants = build_determinants_table(model, standardized_model)
store_plan = build_store_action_plan(df)

st.markdown("##### :red-badge[Determinants prioritaires]")
top_significant = determinants[determinants["Significatif_5pct"]].head(4)
if top_significant.empty:
    st.info("Aucun determinant n'est significatif a 5% avec la specification actuelle.")
else:
    for row in top_significant.itertuples(index=False):
        st.write(
            f"- **{row.Variable}**: effet {row.Effet.lower()}, "
            f"coefficient standardise {row.Coef_Standardise:.3f}, "
            f"p-value {row.P_Value:.3g}"
        )

st.markdown("##### :red-badge[Recommandations business actionnables]")
for recommendation in build_business_recommendations(determinants):
    st.write(f"- {recommendation}")

st.markdown("##### :red-badge[Plan d'action par magasin]")
st.dataframe(
    store_plan[
        [
            "Store",
            "Vente_Moyenne",
            "Volatilite_Ventes",
            "Tendance_%",
            "Lift_Fete_%",
            "Potentiel",
            "Risque",
            "Action_Prioritaire",
        ]
    ],
    hide_index=True,
    use_container_width=True,
)

st.markdown("##### :red-badge[Exports CSV]")
export_columns = st.columns(2)
with export_columns[0]:
    st.download_button(
        "Exporter les determinants",
        data=dataframe_to_csv_bytes(determinants),
        file_name="determinants_recommandations_walmart.csv",
        mime="text/csv",
    )
with export_columns[1]:
    st.download_button(
        "Exporter le plan magasin",
        data=dataframe_to_csv_bytes(store_plan),
        file_name="plan_action_magasins_walmart.csv",
        mime="text/csv",
    )
