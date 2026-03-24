# ============================================================
# visualizations.py — Toutes les visualisations du projet
# ============================================================
# On utilise matplotlib + seaborn.
# Chaque fonction génère UN graphique et le sauvegarde en PNG.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

# --- Style global ---
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'DejaVu Sans'

OUTPUT_DIR = "outputs/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save(filename: str) -> None:
    """Sauvegarde et affiche le graphique courant."""
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight')
    plt.show()
    print(f"   📸 Sauvegardé : {path}")


# ── 1. Distribution des notes ──────────────────────────────
def plot_rating_distribution(df: pd.DataFrame) -> None:
    """
    Histogramme + courbe KDE de la distribution des notes.
    Permet de voir si les notes sont concentrées autour d'une valeur.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(df['rating'], bins=20, kde=True, color='steelblue',
                 edgecolor='white', ax=ax)

    # Lignes verticales pour moyenne et médiane
    ax.axvline(df['rating'].mean(), color='crimson', linestyle='--',
               linewidth=1.8, label=f"Moyenne : {df['rating'].mean():.2f}")
    ax.axvline(df['rating'].median(), color='darkorange', linestyle=':',
               linewidth=1.8, label=f"Médiane : {df['rating'].median():.2f}")

    ax.set_title("Distribution des notes des restaurants", fontsize=14, fontweight='bold')
    ax.set_xlabel("Note (sur 5)")
    ax.set_ylabel("Nombre de restaurants")
    ax.legend()
    _save("01_rating_distribution.png")


# ── 2. Note moyenne par ville (Top 10) ────────────────────
def plot_rating_by_city(df: pd.DataFrame, n: int = 10) -> None:
    """
    Bar chart horizontal des villes avec le plus de restaurants,
    colorées par note moyenne.
    """
    city_stats = (
        df.groupby('city')
          .agg(count=('rating', 'count'), mean_rating=('rating', 'mean'))
          .sort_values('count', ascending=False)
          .head(n)
          .sort_values('mean_rating')          # tri pour lecture facile
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(city_stats.index, city_stats['mean_rating'],
                   color=sns.color_palette("RdYlGn", n))

    # Affiche la valeur à droite de chaque barre
    for bar, val in zip(bars, city_stats['mean_rating']):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}", va='center', fontsize=9)

    ax.set_xlim(0, 5.5)
    ax.set_title(f"Note moyenne dans le Top {n} villes (par volume)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Note moyenne (/ 5)")
    _save("02_rating_by_city.png")


# ── 3. Heatmap de corrélations ─────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    """
    Heatmap des corrélations entre variables numériques.
    Plus la couleur est foncée, plus la corrélation est forte.
    """
    numeric_cols = ['rating', 'votes', 'avg_cost_for_two', 'price_range',
                    'has_table_booking', 'has_online_delivery']
    existing = [c for c in numeric_cols if c in df.columns]
    corr = df[existing].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool))   # masque le triangle supérieur (redondant)

    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, vmin=-1, vmax=1, ax=ax,
                annot_kws={"size": 10}, linewidths=0.5)

    ax.set_title("Matrice de corrélation", fontsize=13, fontweight='bold')
    _save("03_correlation_heatmap.png")


# ── 4. Note par tranche de prix ───────────────────────────
def plot_rating_by_price_range(df: pd.DataFrame) -> None:
    """
    Box plot : distribution des notes pour chaque tranche de prix.
    Permet de voir si les restaurants chers sont mieux notés.
    """
    if 'price_range' not in df.columns:
        return

    labels = {1: 'Économique\n(1)', 2: 'Moyen\n(2)', 3: 'Élevé\n(3)', 4: 'Luxe\n(4)'}
    df_temp = df.copy()
    df_temp['price_label'] = df_temp['price_range'].map(labels)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=df_temp, x='price_label', y='rating',
                palette='YlOrRd', order=labels.values(), ax=ax)

    ax.set_title("Distribution des notes par tranche de prix", fontsize=13, fontweight='bold')
    ax.set_xlabel("Tranche de prix")
    ax.set_ylabel("Note (/ 5)")
    _save("04_rating_by_price_range.png")


# ── 5. Livraison en ligne vs note ─────────────────────────
def plot_delivery_vs_rating(df: pd.DataFrame) -> None:
    """
    Violin plot comparant les notes avec/sans livraison en ligne.
    Le violin plot montre la forme de la distribution (pas juste la moyenne).
    """
    if 'has_online_delivery' not in df.columns:
        return

    df_temp = df.copy()
    df_temp['Livraison'] = df_temp['has_online_delivery'].map({1: 'Oui ✅', 0: 'Non ❌'})

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.violinplot(data=df_temp, x='Livraison', y='rating',
                   palette=['#e74c3c', '#2ecc71'], inner='quartile', ax=ax)

    ax.set_title("Notes selon la disponibilité de la livraison en ligne", fontsize=13, fontweight='bold')
    ax.set_xlabel("Livraison en ligne disponible ?")
    ax.set_ylabel("Note (/ 5)")
    _save("05_delivery_vs_rating.png")


# ── 6. Top 10 cuisines ─────────────────────────────────────
def plot_top_cuisines(df: pd.DataFrame, n: int = 10) -> None:
    """
    Bar chart des cuisines les plus fréquentes,
    avec leur note moyenne en annotation.
    """
    cuisines_exploded = df['cuisines'].str.split(', ').explode().str.strip()
    cuisine_df = pd.DataFrame({
        'cuisine': cuisines_exploded,
        'rating' : df.loc[cuisines_exploded.index, 'rating']
    })
    top = (
        cuisine_df.groupby('cuisine')
                  .agg(count=('rating', 'count'), note=('rating', 'mean'))
                  .sort_values('count', ascending=False)
                  .head(n)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(top.index, top['count'],
                  color=sns.color_palette("tab10", n))
    ax.set_xticklabels(top.index, rotation=35, ha='right')

    # Affiche la note moyenne au-dessus de chaque barre
    for bar, (_, row) in zip(bars, top.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"★ {row['note']:.2f}", ha='center', fontsize=8, color='dimgray')

    ax.set_title(f"Top {n} cuisines (fréquence + note moyenne ★)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Type de cuisine")
    ax.set_ylabel("Nombre de restaurants")
    _save("06_top_cuisines.png")


# ── 7. Votes vs Note (scatter) ─────────────────────────────
def plot_votes_vs_rating(df: pd.DataFrame) -> None:
    """
    Scatter plot : votes (popularité) vs note.
    On s'attend à voir les restaurants populaires mieux notés.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    # Couleur selon la tranche de prix si disponible
    hue_col = 'price_range' if 'price_range' in df.columns else None

    sns.scatterplot(data=df, x='votes', y='rating', hue=hue_col,
                    alpha=0.4, palette='viridis', ax=ax, size='votes',
                    sizes=(10, 200), legend='brief')

    ax.set_title("Popularité (votes) vs Note", fontsize=13, fontweight='bold')
    ax.set_xlabel("Nombre de votes")
    ax.set_ylabel("Note (/ 5)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    _save("07_votes_vs_rating.png")


# ── Génère tous les graphiques d'un coup ──────────────────
def generate_all_plots(df: pd.DataFrame) -> None:
    print("\n🎨 Génération des visualisations...\n")
    plot_rating_distribution(df)
    plot_rating_by_city(df)
    plot_correlation_heatmap(df)
    plot_rating_by_price_range(df)
    plot_delivery_vs_rating(df)
    plot_top_cuisines(df)
    plot_votes_vs_rating(df)
    print("\n✅ Tous les graphiques ont été générés dans outputs/figures/")


if __name__ == "__main__":
    df = pd.read_csv("data/processed/zomato_clean.csv")
    generate_all_plots(df)