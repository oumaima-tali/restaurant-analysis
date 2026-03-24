# ============================================================
# clean_data.py — Nettoyage et préparation des données
# ============================================================
# Étapes :
#   1. Renommer les colonnes (noms clairs en snake_case)
#   2. Supprimer les doublons
#   3. Gérer les valeurs manquantes
#   4. Corriger les types de données
#   5. Supprimer les outliers
# ============================================================

import pandas as pd
import numpy as np


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Renomme les colonnes pour qu'elles soient plus lisibles."""
    rename_map = {
        'Restaurant ID'         : 'restaurant_id',
        'Restaurant Name'       : 'name',
        'Country Code'          : 'country_code',
        'City'                  : 'city',
        'Address'               : 'address',
        'Locality'              : 'locality',
        'Locality Verbose'      : 'locality_verbose',
        'Longitude'             : 'longitude',
        'Latitude'              : 'latitude',
        'Cuisines'              : 'cuisines',
        'Average Cost for two'  : 'avg_cost_for_two',
        'Currency'              : 'currency',
        'Has Table booking'     : 'has_table_booking',
        'Has Online delivery'   : 'has_online_delivery',
        'Is delivering now'     : 'is_delivering_now',
        'Switch to order menu'  : 'switch_to_order_menu',
        'Price range'           : 'price_range',
        'Aggregate rating'      : 'rating',
        'Rating color'          : 'rating_color',
        'Rating text'           : 'rating_text',
        'Votes'                 : 'votes',
    }
    # on ne renomme que les colonnes qui existent dans le DataFrame
    existing = {k: v for k, v in rename_map.items() if k in df.columns}
    return df.rename(columns=existing)


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les lignes identiques sur toutes les colonnes."""
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"🗑️  Doublons supprimés : {before - after} lignes")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Stratégie par colonne :
      - cuisines     → remplacer par 'Unknown'
      - rating       → supprimer (c'est notre variable cible, on ne peut pas l'inventer)
      - votes        → remplacer par la médiane (robuste aux outliers)
      - avg_cost_for_two → remplacer par la médiane par ville
    """
    # Cuisines manquantes → catégorie "Unknown"
    if 'cuisines' in df.columns:
        df['cuisines'] = df['cuisines'].fillna('Unknown')

    # Supprimer les lignes sans note (variable cible)
    if 'rating' in df.columns:
        before = len(df)
        df = df[df['rating'] > 0]   # Zomato encode 0.0 comme "pas de note"
        print(f"🗑️  Restaurants sans note supprimés : {before - len(df)} lignes")

    # Votes manquants → médiane
    if 'votes' in df.columns:
        median_votes = df['votes'].median()
        df['votes'] = df['votes'].fillna(median_votes)

    # Coût moyen manquant → médiane par ville
    if 'avg_cost_for_two' in df.columns and 'city' in df.columns:
        df['avg_cost_for_two'] = df.groupby('city')['avg_cost_for_two'].transform(
            lambda x: x.fillna(x.median())
        )
        # Si toute la ville est NaN → médiane globale
        df['avg_cost_for_two'] = df['avg_cost_for_two'].fillna(df['avg_cost_for_two'].median())

    return df


def fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convertit les colonnes Yes/No en booléens (0/1)
    pour pouvoir les utiliser dans le modèle ML.
    """
    yes_no_cols = ['has_table_booking', 'has_online_delivery', 'is_delivering_now']
    for col in yes_no_cols:
        if col in df.columns:
            df[col] = df[col].map({'Yes': 1, 'No': 0})
    return df


def remove_outliers(df: pd.DataFrame, col: str, lower_q=0.01, upper_q=0.99) -> pd.DataFrame:
    """
    Supprime les outliers extrêmes en utilisant les percentiles.
    Par défaut, on garde 98 % des données (retire le 1 % bas et 1 % haut).

    Paramètres :
        col     : colonne numérique à filtrer
        lower_q : quantile bas  (ex. 0.01 = 1er  percentile)
        upper_q : quantile haut (ex. 0.99 = 99ème percentile)
    """
    if col not in df.columns:
        return df
    low  = df[col].quantile(lower_q)
    high = df[col].quantile(upper_q)
    before = len(df)
    df = df[(df[col] >= low) & (df[col] <= high)]
    print(f"📉 Outliers supprimés dans '{col}' : {before - len(df)} lignes "
          f"(garde [{low:.1f} – {high:.1f}])")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fonction principale qui enchaîne toutes les étapes de nettoyage.
    Retourne un DataFrame propre, prêt pour l'analyse.
    """
    print("\n🧹 Démarrage du nettoyage...\n")

    df = rename_columns(df)
    df = remove_duplicates(df)
    df = handle_missing_values(df)
    df = fix_types(df)

    # On retire les outliers sur le coût (certains prix sont aberrants)
    df = remove_outliers(df, 'avg_cost_for_two')

    # Réinitialise l'index après tous les filtrages
    df = df.reset_index(drop=True)

    print(f"\n✅ Nettoyage terminé ! Dataset final : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    return df


# --- Test rapide ---
if __name__ == "__main__":
    from load_data import load_data
    df_raw   = load_data("data/raw/zomato.csv")
    df_clean = clean_data(df_raw)
    # Sauvegarde des données nettoyées
    df_clean.to_csv("data/processed/zomato_clean.csv", index=False)
    print("💾 Données nettoyées sauvegardées dans data/processed/zomato_clean.csv")