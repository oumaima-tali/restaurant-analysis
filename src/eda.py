# ============================================================
# eda.py — Analyse Exploratoire des Données (EDA)
# ============================================================
# L'EDA sert à "comprendre" le dataset avant de modéliser.
# On répond ici à des questions comme :
#   - Quelle est la distribution des notes ?
#   - Le prix est-il corrélé à la note ?
#   - Les restaurants avec livraison ont-ils de meilleures notes ?
# ============================================================

import pandas as pd
import numpy as np


def basic_stats(df: pd.DataFrame) -> None:
    """Affiche les statistiques descriptives des colonnes numériques."""
    print("\n📊 Statistiques descriptives :")
    print(df.describe().round(2))


def rating_distribution(df: pd.DataFrame) -> dict:
    """
    Analyse la distribution des notes.
    Retourne un dictionnaire avec les métriques clés.
    """
    stats = {
        'moyenne'  : df['rating'].mean(),
        'médiane'  : df['rating'].median(),
        'std'      : df['rating'].std(),
        'min'      : df['rating'].min(),
        'max'      : df['rating'].max(),
    }
    print("\n⭐ Distribution des notes :")
    for key, val in stats.items():
        print(f"   {key:<10} : {val:.2f}")
    return stats


def top_cities(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Retourne les N villes avec le plus de restaurants
    et leur note moyenne.
    """
    city_stats = (
        df.groupby('city')
          .agg(
              nb_restaurants=('restaurant_id', 'count'),
              note_moyenne=('rating', 'mean'),
              votes_moyens=('votes', 'mean')
          )
          .sort_values('nb_restaurants', ascending=False)
          .head(n)
          .round(2)
    )
    print(f"\n🏙️  Top {n} villes par nombre de restaurants :")
    print(city_stats)
    return city_stats


def top_cuisines(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """
    Analyse les types de cuisine les plus populaires.
    Note : chaque restaurant peut avoir plusieurs cuisines séparées par des virgules,
    on les explose donc en lignes séparées.
    """
    # Sépare "Italian, Pizza, Pasta" en 3 entrées distinctes
    cuisines_exploded = (
        df['cuisines']
          .str.split(', ')
          .explode()
          .str.strip()
    )

    top = (
        pd.DataFrame({'cuisine': cuisines_exploded, 'rating': df.loc[cuisines_exploded.index, 'rating']})
          .groupby('cuisine')
          .agg(count=('rating', 'count'), note_moyenne=('rating', 'mean'))
          .sort_values('count', ascending=False)
          .head(n)
          .round(2)
    )
    print(f"\n🍽️  Top {n} cuisines :")
    print(top)
    return top


def online_delivery_impact(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare les notes entre les restaurants
    avec et sans livraison en ligne.
    """
    if 'has_online_delivery' not in df.columns:
        print("Colonne 'has_online_delivery' introuvable.")
        return pd.DataFrame()

    impact = (
        df.groupby('has_online_delivery')['rating']
          .agg(['mean', 'count', 'std'])
          .rename(index={0: 'Sans livraison', 1: 'Avec livraison'})
          .round(3)
    )
    print("\n🚴 Impact de la livraison en ligne sur la note :")
    print(impact)
    return impact


def price_range_impact(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compare les notes selon la tranche de prix (1 = pas cher, 4 = luxe).
    """
    if 'price_range' not in df.columns:
        return pd.DataFrame()

    labels = {1: '💰 Économique', 2: '💰💰 Moyen', 3: '💰💰💰 Élevé', 4: '💰💰💰💰 Luxe'}
    df_temp = df.copy()
    df_temp['price_label'] = df_temp['price_range'].map(labels)

    impact = (
        df_temp.groupby('price_label')['rating']
               .agg(['mean', 'count'])
               .rename(columns={'mean': 'note_moyenne', 'count': 'nb_restaurants'})
               .round(2)
    )
    print("\n💸 Note moyenne par tranche de prix :")
    print(impact)
    return impact


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule la corrélation entre les variables numériques
    et la note (notre variable cible).
    Une corrélation proche de 1 ou -1 indique une forte relation.
    """
    numeric_cols = ['rating', 'votes', 'avg_cost_for_two', 'price_range',
                    'has_table_booking', 'has_online_delivery']
    # Garde uniquement les colonnes présentes
    existing = [c for c in numeric_cols if c in df.columns]
    corr = df[existing].corr()[['rating']].sort_values('rating', ascending=False).round(3)
    print("\n🔗 Corrélations avec la note :")
    print(corr)
    return corr


# --- Test rapide ---
if __name__ == "__main__":
    df = pd.read_csv("data/processed/zomato_clean.csv")
    basic_stats(df)
    rating_distribution(df)
    top_cities(df)
    top_cuisines(df)
    online_delivery_impact(df)
    price_range_impact(df)
    correlation_matrix(df)