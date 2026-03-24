# 🍕 Restaurant Rating Analysis

> **Analyse des facteurs qui influencent la note des restaurants**  
> Projet Data Science — Python · Pandas · Scikit-learn · Streamlit

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-orange?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🎯 Objectif

Ce projet analyse un dataset de **9 000+ restaurants** (Zomato) pour répondre à la question :

> *Quels facteurs influencent réellement la note d'un restaurant ?*

Il s'agit d'un projet complet de bout en bout : nettoyage des données, analyse exploratoire, visualisations, modèle de machine learning et dashboard interactif.

---

## 📊 Insights clés

| Observation | Détail |
|---|---|
| 📈 **Les votes = popularité** | Corrélation positive entre nombre de votes et note |
| 💰 **Prix ≠ qualité** | Les restaurants de gamme moyenne (prix 2/4) ont parfois de meilleures notes que le luxe |
| 🚴 **Livraison en ligne** | Les restaurants proposant la livraison ont en moyenne **+0.3 point** de note |
| 🍽️ **Cuisine nord-indienne** | Type de cuisine le plus représenté, avec une note moyenne correcte |
| 🏙️ **New Delhi** | Ville avec le plus grand nombre de restaurants dans le dataset |

---

## 🗂️ Structure du projet

```
restaurant-analysis/
│
├── data/
│   ├── raw/                  # Données brutes (CSV Kaggle)
│   └── processed/            # Données nettoyées
│
├── src/
│   ├── load_data.py          # Chargement et aperçu
│   ├── clean_data.py         # Nettoyage (NaN, outliers, types)
│   ├── eda.py                # Analyse exploratoire (stats, corrélations)
│   ├── visualizations.py     # 7 graphiques (matplotlib + seaborn)
│   └── model.py              # Random Forest (régression + classification)
│
├── dashboard/
│   └── app.py                # Dashboard Streamlit interactif
│
├── notebooks/
│   └── exploration.ipynb     # Notebook Jupyter de prototypage
│
├── outputs/
│   └── figures/              # Graphiques générés (PNG)
│
├── requirements.txt
└── README.md
```

---

## 🚀 Lancer le projet

### 1. Cloner le repo
```bash
git clone https://github.com/TON-USERNAME/restaurant-analysis.git
cd restaurant-analysis
```

### 2. Créer un environnement virtuel
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 4. Télécharger les données
- Télécharger le dataset sur [Kaggle — Zomato Restaurants](https://www.kaggle.com/datasets/shrutimehta/zomato-restaurants-data)
- Placer `zomato.csv` dans `data/raw/`

### 5. Lancer le pipeline complet
```python
from src.load_data import load_data
from src.clean_data import clean_data
from src.eda import *
from src.visualizations import generate_all_plots
from src.model import run_regression, run_classification

df_raw   = load_data("data/raw/zomato.csv")
df_clean = clean_data(df_raw)
df_clean.to_csv("data/processed/zomato_clean.csv", index=False)

generate_all_plots(df_clean)
run_regression(df_clean)
run_classification(df_clean)
```

### 6. Lancer le dashboard
```bash
streamlit run dashboard/app.py
```

---

## 📈 Résultats du modèle

| Modèle | Tâche | MAE | R² / Accuracy |
|---|---|---|---|
| Régression Linéaire | Régression | ~0.65 | ~0.38 |
| **Random Forest** | **Régression** | **~0.42** | **~0.61** |
| **Random Forest** | **Classification** | — | **~78%** |

*Le Random Forest prédit la note avec une erreur moyenne d'environ **0.4 point** sur 5.*

---

## 🛠️ Stack technique

| Outil | Usage |
|---|---|
| `pandas` | Manipulation et nettoyage des données |
| `numpy` | Calculs numériques |
| `matplotlib` + `seaborn` | Visualisations |
| `scikit-learn` | Modèles ML (RandomForest, LinearRegression) |
| `streamlit` | Dashboard interactif |
| `jupyter` | Prototypage et exploration |

---

## 📸 Aperçu du Dashboard

> *Interface Streamlit avec filtres interactifs, graphiques et module de prédiction*

---

## 🤝 Contribuer

Les contributions sont les bienvenues ! N'hésite pas à ouvrir une issue ou une pull request.

---

## 📄 Licence

MIT License — Libre d'utilisation pour tout projet personnel ou académique.

---

*Projet réalisé dans le cadre d'un portfolio Data Science — 3ème année Informatique*