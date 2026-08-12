"""
Etape 3 - Modelisation en schema etoile (couche OR / data marts)

Construction de :
- dim_client      : attributs descriptifs du client
- dim_date        : dimension calendaire (niveau mois)
- dim_plan        : referentiel des offres
- fact_activite   : table de faits mensuelle (1 ligne = 1 client x 1 mois)
- fact_churn      : table de faits agregee au niveau client (verite terrain
                     et variables explicatives pour la modelisation)
"""

import numpy as np
import pandas as pd

df_crm = pd.read_csv("data/02_argent/crm_clients_clean.csv", parse_dates=["date_inscription"])
df_usage = pd.read_csv("data/02_argent/usage_mensuel_clean.csv", parse_dates=["mois"])
df_tickets = pd.read_csv("data/02_argent/tickets_support_clean.csv", parse_dates=["date_ticket"])

DATE_OBSERVATION = pd.Timestamp("2025-12-31")

# ---------------------------------------------------------------------------
# dim_plan
# ---------------------------------------------------------------------------
PLAN_PRIX = {"Essentiel": 9.90, "Confort": 19.90, "Premium": 34.90}
dim_plan = pd.DataFrame([
    {"plan_id": i + 1, "plan": p, "prix_mensuel": PLAN_PRIX[p]}
    for i, p in enumerate(PLAN_PRIX)
])
dim_plan.to_csv("data/03_or/dim_plan.csv", index=False)

# ---------------------------------------------------------------------------
# dim_date (niveau mois, sur toute la periode couverte)
# ---------------------------------------------------------------------------
mois_range = pd.date_range("2023-01-01", "2025-12-01", freq="MS")
dim_date = pd.DataFrame({
    "date_id": mois_range.strftime("%Y-%m"),
    "mois": mois_range,
    "annee": mois_range.year,
    "numero_mois": mois_range.month,
    "trimestre": mois_range.quarter,
})
dim_date.to_csv("data/03_or/dim_date.csv", index=False)

# ---------------------------------------------------------------------------
# dim_client
# ---------------------------------------------------------------------------
dim_client = df_crm.merge(dim_plan, on="plan", how="left")[[
    "client_id", "region", "age", "canal_acquisition", "date_inscription", "plan_id"
]].rename(columns={"date_inscription": "date_inscription_client"})
dim_client.to_csv("data/03_or/dim_client.csv", index=False)

# ---------------------------------------------------------------------------
# fact_activite (grain : client x mois)
# ---------------------------------------------------------------------------
fact_activite = df_usage.copy()
fact_activite["date_id"] = fact_activite["mois"].dt.strftime("%Y-%m")
fact_activite = fact_activite[["client_id", "date_id", "nb_connexions", "minutes_usage", "nb_fonctionnalites_utilisees"]]
fact_activite.to_csv("data/03_or/fact_activite.csv", index=False)

# ---------------------------------------------------------------------------
# fact_churn (grain : client, verite terrain + variables explicatives)
# la resiliation est deduite de l'absence d'activite sur les 2 derniers
# mois de la periode d'observation
# ---------------------------------------------------------------------------
dernier_mois_actif = df_usage.groupby("client_id")["mois"].max().reset_index()
dernier_mois_actif.columns = ["client_id", "dernier_mois_actif"]

seuil_inactivite = DATE_OBSERVATION - pd.DateOffset(months=2)
dernier_mois_actif["churn"] = (dernier_mois_actif["dernier_mois_actif"] < seuil_inactivite).astype(int)

agg_usage = df_usage.groupby("client_id").agg(
    nb_mois_actif=("mois", "nunique"),
    moyenne_connexions=("nb_connexions", "mean"),
    moyenne_minutes=("minutes_usage", "mean"),
    moyenne_fonctionnalites=("nb_fonctionnalites_utilisees", "mean"),
).reset_index()

agg_tickets = df_tickets.groupby("client_id").agg(
    nb_tickets=("ticket_id", "count"),
    satisfaction_moyenne=("satisfaction", "mean"),
).reset_index()

fact_churn = dim_client.merge(dernier_mois_actif, on="client_id", how="left")
fact_churn = fact_churn.merge(agg_usage, on="client_id", how="left")
fact_churn = fact_churn.merge(agg_tickets, on="client_id", how="left")

fact_churn["nb_tickets"] = fact_churn["nb_tickets"].fillna(0)
fact_churn["satisfaction_moyenne"] = fact_churn["satisfaction_moyenne"].fillna(fact_churn["satisfaction_moyenne"].mean())
fact_churn["anciennete_jours"] = (DATE_OBSERVATION - fact_churn["date_inscription_client"]).dt.days
fact_churn["churn"] = fact_churn["churn"].fillna(1).astype(int)

fact_churn.to_csv("data/03_or/fact_churn.csv", index=False)

taux_churn = fact_churn["churn"].mean()
print(f"dim_plan          : {len(dim_plan)} lignes")
print(f"dim_date          : {len(dim_date)} lignes")
print(f"dim_client        : {len(dim_client)} lignes")
print(f"fact_activite     : {len(fact_activite)} lignes")
print(f"fact_churn        : {len(fact_churn)} lignes")
print(f"Taux de churn observe : {taux_churn:.1%}")
