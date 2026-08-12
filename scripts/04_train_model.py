"""
Etape 4 - Modelisation predictive du churn

Modele : Random Forest (choisi pour sa robustesse sur des variables
mixtes et sa lecture directe de l'importance des variables, utile pour
restituer des explications metier).
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

plt.rcParams["figure.dpi"] = 150

df = pd.read_csv("data/03_or/fact_churn.csv")

features_num = [
    "age", "nb_mois_actif", "moyenne_connexions", "moyenne_minutes",
    "moyenne_fonctionnalites", "nb_tickets", "satisfaction_moyenne", "anciennete_jours",
]
features_cat = ["region", "canal_acquisition", "plan_id"]

df_model = df.copy()
encoders = {}
for col in ["region", "canal_acquisition"]:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col].astype(str))
    encoders[col] = le

X = df_model[features_num + features_cat]
y = df_model["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)
report = classification_report(y_test, y_pred, output_dict=True)

metrics = {
    "accuracy": round(acc, 4),
    "f1_score": round(f1, 4),
    "roc_auc": round(auc, 4),
    "precision_churn": round(report["1"]["precision"], 4),
    "recall_churn": round(report["1"]["recall"], 4),
    "n_train": len(X_train),
    "n_test": len(X_test),
}

with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

import pickle
with open("models/churn_model.pkl", "wb") as f:
    pickle.dump({"model": model, "encoders": encoders, "features": features_num + features_cat}, f)

# ---------------------------------------------------------------------------
# Visualisations
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Fidele", "Churn"], cmap="Blues", ax=ax, colorbar=False
)
ax.set_title("Matrice de confusion")
plt.tight_layout()
plt.savefig("assets/confusion_matrix.png")
plt.close()

fig, ax = plt.subplots(figsize=(5, 4.5))
RocCurveDisplay.from_predictions(y_test, y_proba, ax=ax, color="#2c3e50")
ax.set_title(f"Courbe ROC (AUC = {auc:.2f})")
plt.tight_layout()
plt.savefig("assets/roc_curve.png")
plt.close()

importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(6, 5))
importances.plot(kind="barh", ax=ax, color="#3f7d5c")
ax.set_title("Importance des variables")
ax.set_xlabel("Importance relative")
plt.tight_layout()
plt.savefig("assets/feature_importance.png")
plt.close()

print("Metriques du modele")
for k, v in metrics.items():
    print(f"  {k}: {v}")
print("Graphiques enregistres dans assets/")
