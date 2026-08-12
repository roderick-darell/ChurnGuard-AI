"""
Etape 1 - Generation des donnees brutes (couche BRONZE)

Objectif : simuler l'extraction de trois sources heterogenes telles qu'on
les trouverait dans un contexte reel (export CRM, logs d'usage applicatif,
tickets support). Les donnees sont volontairement imparfaites (valeurs
manquantes, doublons, formats incoherents) afin de justifier une reelle
etape de nettoyage dans la couche ARGENT.
"""

import random
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

random.seed(42)
np.random.seed(42)
fake = Faker("fr_FR")
Faker.seed(42)

N_CLIENTS = 5000
DATE_DEBUT = date(2023, 1, 1)
DATE_FIN = date(2025, 12, 31)

PLANS = ["Essentiel", "Confort", "Premium"]
PLAN_PRIX = {"Essentiel": 9.90, "Confort": 19.90, "Premium": 34.90}
CANAUX_ACQUISITION = ["Web organique", "Reseaux sociaux", "Parrainage", "Partenariat", "Publicite payante"]
REGIONS = ["Hauts-de-France", "Ile-de-France", "Auvergne-Rhone-Alpes", "Nouvelle-Aquitaine", "Occitanie", "Grand Est", "Bretagne", "Normandie"]

# ---------------------------------------------------------------------------
# Source 1 : export CRM (informations client)
# ---------------------------------------------------------------------------
rows_crm = []
for i in range(1, N_CLIENTS + 1):
    client_id = f"CU{i:05d}"
    date_inscription = fake.date_between(start_date=DATE_DEBUT, end_date=DATE_FIN)
    plan = random.choices(PLANS, weights=[0.5, 0.35, 0.15])[0]
    age = random.randint(18, 75)

    # Incoherences volontaires pour la demo de nettoyage
    telephone = fake.phone_number() if random.random() > 0.08 else None
    region = random.choice(REGIONS) if random.random() > 0.03 else None
    plan_libelle = plan if random.random() > 0.05 else plan.upper()  # casse incoherente

    rows_crm.append({
        "client_id": client_id,
        "nom_complet": fake.name(),
        "email": fake.email() if random.random() > 0.02 else None,
        "telephone": telephone,
        "date_inscription": date_inscription.isoformat(),
        "plan": plan_libelle,
        "age": age if random.random() > 0.04 else None,
        "region": region,
        "canal_acquisition": random.choice(CANAUX_ACQUISITION),
    })

df_crm = pd.DataFrame(rows_crm)

# Injection de doublons partiels (cas frequent lors d'exports CRM successifs)
doublons = df_crm.sample(frac=0.02, random_state=1).copy()
df_crm = pd.concat([df_crm, doublons], ignore_index=True)
df_crm.to_csv("data/01_bronze/crm_clients.csv", index=False)

# ---------------------------------------------------------------------------
# Source 2 : logs d'usage mensuel (activite dans le service)
# ---------------------------------------------------------------------------
rows_usage = []
for _, client in df_crm.drop_duplicates("client_id").iterrows():
    debut = datetime.fromisoformat(client["date_inscription"])
    mois_courant = debut.replace(day=1)
    fin_periode = datetime(2025, 12, 31)

    # probabilite de resiliation simulee (sert de verite terrain plus tard)
    proba_churn_mensuelle = np.random.uniform(0.02, 0.09)
    actif = True
    mois_iter = mois_courant

    while mois_iter <= fin_periode and actif:
        connexions = max(0, int(np.random.normal(12, 6)))
        minutes_usage = max(0, connexions * np.random.uniform(3, 15))
        rows_usage.append({
            "client_id": client["client_id"],
            "mois": mois_iter.strftime("%Y-%m"),
            "nb_connexions": connexions,
            "minutes_usage": round(minutes_usage, 1),
            "nb_fonctionnalites_utilisees": random.randint(0, 8),
        })
        if random.random() < proba_churn_mensuelle and (mois_iter - debut).days > 60:
            actif = False
        mois_iter = (mois_iter.replace(day=28) + timedelta(days=4)).replace(day=1)

df_usage = pd.DataFrame(rows_usage)
# quelques valeurs manquantes realistes (probleme de tracking)
mask = df_usage.sample(frac=0.015, random_state=2).index
df_usage.loc[mask, "minutes_usage"] = np.nan
df_usage.to_csv("data/01_bronze/usage_mensuel.csv", index=False)

# ---------------------------------------------------------------------------
# Source 3 : tickets support (insatisfaction / friction client)
# ---------------------------------------------------------------------------
MOTIFS = ["Bug technique", "Facturation", "Question fonctionnalite", "Resiliation", "Autre"]
rows_tickets = []
ticket_id = 1
for _, client in df_crm.drop_duplicates("client_id").iterrows():
    nb_tickets = np.random.poisson(0.7)
    for _ in range(nb_tickets):
        rows_tickets.append({
            "ticket_id": f"TK{ticket_id:06d}",
            "client_id": client["client_id"],
            "date_ticket": fake.date_between(start_date=datetime.fromisoformat(client["date_inscription"]).date(), end_date=DATE_FIN).isoformat(),
            "motif": random.choice(MOTIFS),
            "satisfaction": random.choice([1, 2, 3, 4, 5, None]),
        })
        ticket_id += 1

df_tickets = pd.DataFrame(rows_tickets)
df_tickets.to_csv("data/01_bronze/tickets_support.csv", index=False)

print(f"CRM        : {len(df_crm)} lignes -> data/01_bronze/crm_clients.csv")
print(f"Usage      : {len(df_usage)} lignes -> data/01_bronze/usage_mensuel.csv")
print(f"Tickets    : {len(df_tickets)} lignes -> data/01_bronze/tickets_support.csv")
