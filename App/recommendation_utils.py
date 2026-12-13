import numpy as np
import pandas as pd


def build_business_recommendations(determinants: pd.DataFrame) -> list[str]:
    significant = determinants[determinants["Significatif_5pct"]].copy()
    if significant.empty:
        return [
            "Aucun determinant global n'est significatif a 5% avec la specification actuelle.",
            "Verifier la qualite des donnees et tester des interactions entre variables.",
        ]

    recommendations = []
    for row in significant.head(4).itertuples(index=False):
        if row.Variable == "Holiday_Flag" and row.Effet == "Positif":
            recommendations.append(
                "Renforcer les stocks et les campagnes pendant les semaines de fete: effet positif sur les ventes."
            )
        elif row.Variable == "Temperature" and row.Effet == "Negatif":
            recommendations.append(
                "Declencher des promotions adaptees aux fortes temperatures pour compenser la baisse attendue."
            )
        elif row.Variable == "Unemployment" and row.Effet == "Negatif":
            recommendations.append(
                "Adapter le mix prix/produits dans les zones ou le chomage augmente (sensibilite prix plus forte)."
            )
        elif row.Variable == "Month":
            recommendations.append(
                "Planifier le calendrier commercial par saisonnalite mensuelle (budgets media et logistique ajustes)."
            )
        elif row.Variable == "CPI":
            recommendations.append(
                "Surveiller l'inflation (CPI) pour ajuster les prix de vente et proteger les volumes."
            )
        elif row.Variable == "Fuel_Price":
            recommendations.append(
                "Suivre le prix du carburant pour anticiper l'impact sur la frequentation et l'elasticite au prix."
            )
        elif row.Variable == "Year":
            recommendations.append(
                "Integrer une trajectoire annuelle dans le forecasting pour capter les tendances de fond."
            )

    if not recommendations:
        recommendations.append(
            "Les variables les plus influentes meritent un suivi hebdomadaire dans un tableau de bord pilotage."
        )
    return recommendations


def build_store_action_plan(df: pd.DataFrame) -> pd.DataFrame:
    store_stats = (
        df.groupby("Store", as_index=False)
        .agg(
            Vente_Moyenne=("Weekly_Sales", "mean"),
            Volatilite_Ventes=("Weekly_Sales", "std"),
        )
        .fillna(0.0)
    )

    def trend_from_edges(group: pd.DataFrame) -> float:
        ordered_group = group.sort_values("Date")
        edge_size = min(8, len(ordered_group) // 2 if len(ordered_group) > 1 else 1)
        if edge_size <= 0:
            return 0.0
        start = ordered_group.head(edge_size)["Weekly_Sales"].mean()
        end = ordered_group.tail(edge_size)["Weekly_Sales"].mean()
        if start == 0:
            return 0.0
        return float(((end - start) / start) * 100)

    trends = (
        df.groupby("Store", as_index=False)
        .apply(
            lambda group: pd.Series({"Tendance_%": trend_from_edges(group)}),
            include_groups=False,
        )
        .reset_index(drop=True)
    )

    holiday_sales = (
        df.groupby(["Store", "Holiday_Flag"])["Weekly_Sales"]
        .mean()
        .unstack(fill_value=np.nan)
        .rename(columns={0: "Vente_Hors_Fete", 1: "Vente_Fete"})
        .reset_index()
    )
    holiday_sales["Lift_Fete_%"] = (
        (holiday_sales["Vente_Fete"] - holiday_sales["Vente_Hors_Fete"])
        / holiday_sales["Vente_Hors_Fete"]
        * 100
    ).replace([np.inf, -np.inf], np.nan)

    plan = store_stats.merge(trends, on="Store", how="left").merge(
        holiday_sales[["Store", "Lift_Fete_%"]],
        on="Store",
        how="left",
    )
    plan = plan.fillna({"Lift_Fete_%": 0.0, "Tendance_%": 0.0})

    average_sales = plan["Vente_Moyenne"].mean()
    average_volatility = plan["Volatilite_Ventes"].mean()
    plan["Potentiel"] = np.select(
        [
            (plan["Vente_Moyenne"] >= average_sales) & (plan["Tendance_%"] >= 0),
            plan["Tendance_%"] >= 0,
        ],
        ["Eleve", "Moyen"],
        default="A renforcer",
    )
    plan["Risque"] = np.where(
        plan["Volatilite_Ventes"] >= average_volatility,
        "Eleve",
        "Modere",
    )

    def action_for_store(row: pd.Series) -> str:
        if row["Potentiel"] == "Eleve" and row["Risque"] == "Modere":
            return "Prioriser budgets media et disponibilite produit pour accelerer la croissance."
        if row["Potentiel"] == "A renforcer" and row["Risque"] == "Eleve":
            return "Plan de stabilisation: promotions ciblees, optimisation assortiment, suivi hebdomadaire."
        if row["Lift_Fete_%"] > 0:
            return "Capitaliser sur les semaines de fete avec offres et renfort de stock."
        return "Optimiser prix et assortiment local, puis mesurer l'impact sur 4 a 8 semaines."

    plan["Action_Prioritaire"] = plan.apply(action_for_store, axis=1)
    return plan.sort_values(
        ["Potentiel", "Vente_Moyenne"],
        ascending=[True, False],
    )
