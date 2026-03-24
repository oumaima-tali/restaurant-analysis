# ============================================================
# load_data.py — Chargement et premier aperçu des données
# ============================================================
# Ce fichier s'occupe uniquement de lire le CSV et d'afficher
# un résumé rapide pour savoir ce qu'on a entre les mains.
# ============================================================

import pandas as pd

def load_data(filepath: str) -> pd.DataFrame:
    """
    Charge le CSV Zomato et retourne un DataFrame pandas.

    Paramètre :
        filepath (str) : chemin vers le fichier CSV brut

    Retourne :
        df (DataFrame) : les données brutes
    """
    # Lecture du CSV — encoding='latin-1' car le fichier contient
    # des caractères spéciaux (noms de restaurants, adresses)
    df = pd.read_csv(filepath, encoding='latin-1')

    # --- Aperçu rapide ---
    print("=" * 50)
    print("✅ Données chargées avec succès !")
    print(f"   Lignes    : {df.shape[0]:,}")
    print(f"   Colonnes  : {df.shape[1]}")
    print("=" * 50)

    print("\n📋 Colonnes disponibles :")
    for col in df.columns:
        print(f"   - {col} ({df[col].dtype})")

    print("\n🔍 Aperçu des 5 premières lignes :")
    print(df.head())

    print("\n❓ Valeurs manquantes par colonne :")
    missing = df.isnull().sum()
    missing = missing[missing > 0]  # n'affiche que les colonnes avec des NaN
    if missing.empty:
        print("   Aucune valeur manquante détectée !")
    else:
        print(missing)

    return df


# --- Point d'entrée pour tester ce fichier directement ---
if __name__ == "__main__":
    df = load_data("data/raw/zomato.csv")