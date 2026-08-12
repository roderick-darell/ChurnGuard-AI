"""
Etape 2 - Nettoyage et standardisation (couche ARGENT)

Regles appliquees :
- suppression des doublons clients
- normalisation de la casse et des types
- imputation raisonnee des valeurs manquantes
- controle de coherence des dates
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CRM
# ---------------------------------------------------------------------------
df_crm = pd.read_csv("data/01_bronze/crm_clients.csv")

n_avant = len(df_crm)
df_crm = df_crm.drop_duplicates(subset="client_id", keep="first")
n_doublons = n_avant - len(df_crm)

df_crm["plan"] = df_crm["plan"].str.strip().str.capitalize()
df_crm["region"] = df_crm["region"].fillna("Non renseignee")
df_crm["age"] = df_crm["age"].fillna(df_crm["age"].median()).astype(int)
df_crm["date_inscription"] = pd.to_datetime(df_crm["date_inscription"])
df_crm["email_valide"] = df_crm["email"].notna()
df_crm["telephone_valide"] = df_crm["telephone"].notna()

df_crm.to_csv("data/02_argent/crm_clients_clean.csv", index=False)

# ---------------------------------------------------------------------------
# Usage
# ---------------------------------------------------------------------------
df_usage = pd.read_csv("data/01_bronze/usage_mensuel.csv")
df_usage["minutes_usage"] = df_usage["minutes_usage"].fillna(
    df_usage.groupby("client_id")["minutes_usage"].transform("mean")
)
df_usage["minutes_usage"] = df_usage["minutes_usage"].fillna(0).round(1)
df_usage["mois"] = pd.to_datetime(df_usage["mois"], format="%Y-%m")

df_usage.to_csv("data/02_argent/usage_mensuel_clean.csv", index=False)

# ---------------------------------------------------------------------------
# Tickets support
# ---------------------------------------------------------------------------
df_tickets = pd.read_csv("data/01_bronze/tickets_support.csv")
df_tickets["date_ticket"] = pd.to_datetime(df_tickets["date_ticket"])
df_tickets["satisfaction"] = df_tickets["satisfaction"].fillna(df_tickets["satisfaction"].median())

df_tickets.to_csv("data/02_argent/tickets_support_clean.csv", index=False)

print("Rapport de nettoyage")
print(f"  Doublons clients supprimes    : {n_doublons}")
print(f"  Emails manquants              : {(~df_crm['email_valide']).sum()}")
print(f"  Telephones manquants          : {(~df_crm['telephone_valide']).sum()}")
print(f"  Valeurs usage imputees        : {df_usage['minutes_usage'].isna().sum()} restantes apres imputation")
print("Fichiers ecrits dans data/02_argent/")
