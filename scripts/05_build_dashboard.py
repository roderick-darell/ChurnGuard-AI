"""
Etape 5 - Dashboard de pilotage

Construit un tableau de bord multi-panneaux (KPI + graphiques) a partir
des data marts de la couche OR. Sert de support visuel pour le suivi
mensuel du churn (equivalent du dashboard Power BI mis en production
chez Presti Life).
"""

import json

import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["figure.dpi"] = 150
plt.rcParams["font.family"] = "DejaVu Sans"

COULEUR_PRINCIPALE = "#2c3e50"
COULEUR_ACCENT = "#3f7d5c"
COULEUR_ALERTE = "#c0392b"

fact_churn = pd.read_csv("data/03_or/fact_churn.csv")
fact_activite = pd.read_csv("data/03_or/fact_activite.csv")
dim_plan = pd.read_csv("data/03_or/dim_plan.csv")
dim_date = pd.read_csv("data/03_or/dim_date.csv")

with open("models/metrics.json") as f:
    metrics = json.load(f)

fact_churn = fact_churn.merge(dim_plan, on="plan_id")

# KPI
taux_churn = fact_churn["churn"].mean()
nb_clients = len(fact_churn)
nb_churn = fact_churn["churn"].sum()
satisfaction_moy = fact_churn["satisfaction_moyenne"].mean()

fig = plt.figure(figsize=(13, 8))
gs = fig.add_gridspec(3, 3, height_ratios=[0.6, 1, 1], hspace=0.55, wspace=0.35)

fig.suptitle("ChurnGuard AI - Tableau de bord de suivi du churn", fontsize=16, fontweight="bold", color=COULEUR_PRINCIPALE, y=0.98)
fig.text(0.5, 0.945, "Periode observee : janvier 2023 - decembre 2025", ha="center", fontsize=9, color="grey")

# --- Ligne 1 : cartes KPI ---
kpis = [
    ("Clients suivis", f"{nb_clients:,}".replace(",", " "), COULEUR_PRINCIPALE),
    ("Taux de churn", f"{taux_churn:.1%}", COULEUR_ALERTE),
    ("Clients en churn", f"{nb_churn:,}".replace(",", " "), COULEUR_ALERTE),
    ("Precision du modele (AUC)", f"{metrics['roc_auc']:.2f}", COULEUR_ACCENT),
]
for i, (label, value, color) in enumerate(kpis):
    ax = fig.add_axes([0.06 + i * 0.235, 0.78, 0.20, 0.13])
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="#f4f6f7", edgecolor="#d5dbdb", transform=ax.transAxes))
    ax.text(0.5, 0.62, value, ha="center", va="center", fontsize=18, fontweight="bold", color=color, transform=ax.transAxes)
    ax.text(0.5, 0.22, label, ha="center", va="center", fontsize=9, color="#555", transform=ax.transAxes)

# --- Taux de churn par plan ---
ax1 = fig.add_subplot(gs[1, 0])
churn_par_plan = fact_churn.groupby("plan")["churn"].mean().sort_values(ascending=False)
ax1.bar(churn_par_plan.index, churn_par_plan.values, color=COULEUR_PRINCIPALE)
ax1.set_title("Taux de churn par offre", fontsize=11, fontweight="bold")
ax1.set_ylabel("Taux de churn")
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

# --- Churn par region ---
ax2 = fig.add_subplot(gs[1, 1])
churn_region = fact_churn.groupby("region")["churn"].mean().sort_values(ascending=False).head(6)
ax2.barh(churn_region.index[::-1], churn_region.values[::-1], color=COULEUR_ACCENT)
ax2.set_title("Taux de churn par region (top 6)", fontsize=11, fontweight="bold")
ax2.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

# --- Repartition clients par canal d'acquisition ---
ax3 = fig.add_subplot(gs[1, 2])
canal = fact_churn["canal_acquisition"].value_counts()
ax3.pie(canal.values, labels=canal.index, autopct="%1.0f%%", textprops={"fontsize": 7},
        colors=["#2c3e50", "#3f7d5c", "#7f8c8d", "#c0392b", "#8e6bac"])
ax3.set_title("Repartition par canal d'acquisition", fontsize=11, fontweight="bold")

# --- Evolution mensuelle du nombre de connexions moyen ---
ax4 = fig.add_subplot(gs[2, 0:2])
activite_mois = fact_activite.merge(dim_date, left_on="date_id", right_on="date_id")
evolution = activite_mois.groupby("mois")["nb_connexions"].mean()
ax4.plot(pd.to_datetime(evolution.index), evolution.values, color=COULEUR_PRINCIPALE, linewidth=2)
ax4.fill_between(pd.to_datetime(evolution.index), evolution.values, color=COULEUR_PRINCIPALE, alpha=0.08)
ax4.set_title("Evolution du nombre moyen de connexions mensuelles", fontsize=11, fontweight="bold")
ax4.set_ylabel("Connexions / mois")
ax4.tick_params(axis="x", rotation=30)

# --- Importance des variables (extrait du modele) ---
ax5 = fig.add_subplot(gs[2, 2])
img = plt.imread("assets/feature_importance.png")
ax5.imshow(img)
ax5.axis("off")
ax5.set_title("Facteurs explicatifs du churn", fontsize=11, fontweight="bold")

plt.savefig("assets/dashboard_overview.png", bbox_inches="tight", facecolor="white")
plt.close()

print("Dashboard genere : assets/dashboard_overview.png")
print(f"KPI -> clients: {nb_clients}, churn: {taux_churn:.1%}, satisfaction moyenne: {satisfaction_moy:.1f}/5")
