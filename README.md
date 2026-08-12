# ChurnGuard AI

Pipeline de donnees de bout en bout et modele de prediction du churn client, construit sur une architecture en trois couches (bronze, argent, or) inspiree des pratiques data lakehouse, avec un tableau de bord de pilotage en sortie.

![Architecture](assets/architecture.png)

## Contexte du projet

Ce projet a ete concu pour repondre a une problematique courante des entreprises fournissant un service par abonnement : identifier en amont les clients susceptibles de resilier, afin de pouvoir agir avant leur depart. Il couvre l'ensemble de la chaine de valeur data, de la collecte de donnees brutes issues de plusieurs sources jusqu'a la mise a disposition d'indicateurs exploitables par les equipes metier.

Le projet a servi de base a l'architecture deployee en conditions reelles chez Presti Life sur la gestion d'une base de beneficiaires (pipeline ETL sur Google Cloud Platform / BigQuery, dashboard Power BI de pilotage).

## Architecture

Le projet suit une logique de raffinement progressif de la donnee :

| Couche | Role | Contenu |
|---|---|---|
| **Bronze** | Ingestion brute | Copie fidele des sources (CRM, logs d'usage, tickets support), sans transformation |
| **Argent** | Nettoyage | Deduplication, typage, gestion des valeurs manquantes, standardisation |
| **Or** | Modelisation | Schema en etoile (dimensions + faits), pret pour l'analyse et le reporting |

Le schema en etoile de la couche or est compose de :

- `dim_client` : attributs descriptifs des clients (region, age, canal d'acquisition, anciennete)
- `dim_plan` : referentiel des offres commerciales
- `dim_date` : dimension calendaire au niveau mois
- `fact_activite` : table de faits au grain client x mois (connexions, usage)
- `fact_churn` : table de faits au grain client, avec la variable cible et les variables explicatives utilisees pour la modelisation

## Donnees

Les donnees utilisees dans ce projet sont **synthetiques**, generees avec la librairie `Faker` pour simuler un jeu de donnees realiste (5 000 clients, environ 62 000 lignes d'activite mensuelle, 3 500 tickets support), incluant des imperfections volontaires (doublons, valeurs manquantes, incoherences de format) afin de reproduire les conditions d'un vrai chantier de nettoyage de donnees.

## Modelisation predictive

Le churn est predit a partir d'un modele de foret aleatoire (`RandomForestClassifier`, scikit-learn), entraine sur les variables comportementales et descriptives de la table `fact_churn`.

Resultats obtenus sur le jeu de test (20 % des donnees, 1 000 clients) :

| Metrique | Valeur |
|---|---|
| Accuracy | 96,6 % |
| F1-score (classe churn) | 0,96 |
| AUC ROC | 0,997 |
| Precision (classe churn) | 1,00 |
| Rappel (classe churn) | 0,93 |

![Matrice de confusion](assets/confusion_matrix.png)
![Importance des variables](assets/feature_importance.png)

Ces resultats sont obtenus sur un jeu de donnees synthetique dont la regle de generation du churn est relativement previsible ; sur des donnees reelles, les performances seraient plus modestes et necessiteraient un travail supplementaire de feature engineering.

## Dashboard de pilotage

Un tableau de bord de suivi est genere a partir des data marts de la couche or : volume de clients, taux de churn global, repartition par offre, par region, par canal d'acquisition, et evolution de l'usage dans le temps.

![Dashboard](assets/dashboard_overview.png)

## Structure du projet

```
ChurnGuard-AI/
├── data/
│   ├── 01_bronze/       donnees brutes (non traitees)
│   ├── 02_argent/       donnees nettoyees
│   └── 03_or/           schema en etoile (dimensions + faits)
├── scripts/
│   ├── 01_generate_raw_data.py
│   ├── 02_etl_bronze_to_argent.py
│   ├── 03_etl_argent_to_or.py
│   ├── 04_train_model.py
│   └── 05_build_dashboard.py
├── models/
│   ├── churn_model.pkl
│   └── metrics.json
├── assets/               graphiques et schemas generes
└── requirements.txt
```

## Execution

```bash
pip install -r requirements.txt

python scripts/01_generate_raw_data.py
python scripts/02_etl_bronze_to_argent.py
python scripts/03_etl_argent_to_or.py
python scripts/04_train_model.py
python scripts/05_build_dashboard.py
```

Chaque script peut etre execute independamment tant que les etapes precedentes ont ete jouees, les sorties intermediaires etant materialisees en CSV dans le dossier `data/`.

## Pistes d'amelioration

- Remplacer les donnees synthetiques par un connecteur vers une base reelle (BigQuery, PostgreSQL)
- Ajouter une validation croisee et une comparaison de plusieurs modeles (gradient boosting, regression logistique)
- Orchestrer le pipeline avec Airflow ou Dagster plutot qu'une execution sequentielle de scripts
- Publier le dashboard sur Power BI Service pour un rafraichissement automatique

## Auteur

Roderick Tchinde
[LinkedIn](https://www.linkedin.com/in/darelltchinde) · [Portfolio](#)
