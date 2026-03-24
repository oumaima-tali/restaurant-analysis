# ============================================================
# model.py — Modèle de Machine Learning
# ============================================================
# On fait UNE RÉGRESSION pour prédire la note d'un restaurant
# + UNE CLASSIFICATION pour prédire si un restaurant est
#   "bien noté" (>= 4.0) ou "mal noté" (< 4.0).
#
# Modèles utilisés :
#   - Random Forest (robuste, peu besoin de tuning)
#   - On compare aussi avec une régression linéaire (baseline)
# ============================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_absolute_error, r2_score,
                             accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import os

OUTPUT_DIR = "outputs/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ── Préparation des features ──────────────────────────────
def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Sélectionne et encode les variables pour le modèle.

    Features choisies :
      - votes              : popularité du restaurant
      - avg_cost_for_two   : prix moyen pour 2 personnes
      - price_range        : catégorie de prix (1-4)
      - has_table_booking  : réservation possible ? (0/1)
      - has_online_delivery: livraison dispo ? (0/1)
      - city_encoded       : ville encodée (LabelEncoder)

    Variable cible (y) : rating
    """
    df = df.copy()

    # Encodage de la ville (texte → entier)
    if 'city' in df.columns:
        le = LabelEncoder()
        df['city_encoded'] = le.fit_transform(df['city'].astype(str))

    feature_cols = [
        'votes', 'avg_cost_for_two', 'price_range',
        'has_table_booking', 'has_online_delivery', 'city_encoded'
    ]
    # Garde uniquement les colonnes disponibles
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].fillna(0)   # sécurité : remplace les NaN résiduels
    y = df['rating']

    print(f"✅ Features utilisées : {feature_cols}")
    print(f"   Dataset : {X.shape[0]} lignes × {X.shape[1]} features")
    return X, y


# ── RÉGRESSION ────────────────────────────────────────────
def run_regression(df: pd.DataFrame) -> dict:
    """
    Prédit la note exacte (valeur continue entre 0 et 5).

    Métriques :
      - MAE  (Mean Absolute Error) : erreur moyenne en points de note
      - R²   (coefficient de détermination) : % de variance expliquée
    """
    print("\n" + "=" * 50)
    print("📈 RÉGRESSION — Prédire la note exacte")
    print("=" * 50)

    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    # test_size=0.2 → 80% pour entraînement, 20% pour test

    results = {}

    # --- Modèle 1 : Régression Linéaire (baseline simple) ---
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    mae_lr = mean_absolute_error(y_test, y_pred_lr)
    r2_lr  = r2_score(y_test, y_pred_lr)
    print(f"\n🔵 Régression Linéaire (baseline) :")
    print(f"   MAE : {mae_lr:.3f}  (erreur moyenne de {mae_lr:.2f} points de note)")
    print(f"   R²  : {r2_lr:.3f}  ({r2_lr*100:.1f}% de la variance expliquée)")
    results['linear'] = {'mae': mae_lr, 'r2': r2_lr}

    # --- Modèle 2 : Random Forest (modèle principal) ---
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    mae_rf = mean_absolute_error(y_test, y_pred_rf)
    r2_rf  = r2_score(y_test, y_pred_rf)
    print(f"\n🌳 Random Forest (100 arbres) :")
    print(f"   MAE : {mae_rf:.3f}  (erreur moyenne de {mae_rf:.2f} points de note)")
    print(f"   R²  : {r2_rf:.3f}  ({r2_rf*100:.1f}% de la variance expliquée)")
    results['random_forest'] = {'mae': mae_rf, 'r2': r2_rf, 'model': rf}

    # --- Importance des features ---
    _plot_feature_importance(rf, X.columns, "Régression")

    # --- Graphique : prédictions vs valeurs réelles ---
    _plot_predictions_vs_actual(y_test, y_pred_rf, "random_forest_regression")

    return results


# ── CLASSIFICATION ────────────────────────────────────────
def run_classification(df: pd.DataFrame, threshold: float = 4.0) -> dict:
    """
    Classifie chaque restaurant en :
      - 1 = "Bien noté"  (rating >= threshold)
      - 0 = "Mal noté"   (rating <  threshold)

    Métriques :
      - Accuracy    : % de bonnes prédictions
      - Precision   : parmi les prédit "biens", combien le sont vraiment ?
      - Recall      : parmi les vrais "biens", combien sont détectés ?
      - F1-score    : moyenne harmonique de precision et recall
    """
    print("\n" + "=" * 50)
    print(f"🏷️  CLASSIFICATION — Bon restaurant (≥ {threshold}) ou non ?")
    print("=" * 50)

    df = df.copy()
    df['is_good'] = (df['rating'] >= threshold).astype(int)
    pct_good = df['is_good'].mean() * 100
    print(f"   {pct_good:.1f}% des restaurants sont 'bien notés' (>= {threshold})")

    X, _ = prepare_features(df)
    y = df['is_good']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
        # stratify=y garantit la même proportion de bons/mauvais dans train et test
    )

    # --- Random Forest Classifier ---
    rfc = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rfc.fit(X_train, y_train)
    y_pred = rfc.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n🎯 Accuracy : {acc*100:.1f}%")
    print("\n📋 Rapport de classification :")
    print(classification_report(y_test, y_pred,
                                 target_names=['Mal noté', 'Bien noté']))

    # --- Matrice de confusion ---
    _plot_confusion_matrix(y_test, y_pred)

    return {'model': rfc, 'accuracy': acc}


# ── Graphiques du modèle ──────────────────────────────────
def _plot_feature_importance(model, feature_names, title_prefix: str) -> None:
    """Affiche l'importance de chaque feature dans le modèle."""
    importance = pd.Series(model.feature_importances_, index=feature_names)
    importance = importance.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    importance.plot(kind='barh', color='steelblue', ax=ax)
    ax.set_title(f"Importance des variables — {title_prefix}", fontweight='bold')
    ax.set_xlabel("Importance (Gini)")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/08_feature_importance.png", bbox_inches='tight')
    plt.show()
    print(f"   📸 Sauvegardé : {OUTPUT_DIR}/08_feature_importance.png")


def _plot_predictions_vs_actual(y_true, y_pred, filename: str) -> None:
    """Scatter plot : valeurs prédites vs valeurs réelles."""
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.3, color='steelblue', s=15)
    # Ligne parfaite (prédiction = réalité)
    lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lim, lim, 'r--', linewidth=1.5, label='Prédiction parfaite')
    ax.set_xlabel("Valeurs réelles")
    ax.set_ylabel("Valeurs prédites")
    ax.set_title("Prédictions vs Réalité", fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/09_{filename}.png", bbox_inches='tight')
    plt.show()


def _plot_confusion_matrix(y_true, y_pred) -> None:
    """Heatmap de la matrice de confusion."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Mal noté', 'Bien noté'],
                yticklabels=['Mal noté', 'Bien noté'], ax=ax)
    ax.set_ylabel("Réalité")
    ax.set_xlabel("Prédiction")
    ax.set_title("Matrice de Confusion", fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/10_confusion_matrix.png", bbox_inches='tight')
    plt.show()
    print(f"   📸 Sauvegardé : {OUTPUT_DIR}/10_confusion_matrix.png")


# --- Point d'entrée ---
if __name__ == "__main__":
    df = pd.read_csv("data/processed/zomato_clean.csv")
    run_regression(df)
    run_classification(df)