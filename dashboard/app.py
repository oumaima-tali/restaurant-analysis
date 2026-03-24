# ============================================================
# app.py — Dashboard interactif avec Streamlit
# ============================================================
# Pour lancer : streamlit run dashboard/app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# ── Configuration de la page ──────────────────────────────
st.set_page_config(
    page_title="🍕 Analyse Restaurants",
    page_icon="🍕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Chargement des données (mis en cache pour la performance) ──
@st.cache_data
def load_data():
    """Cache les données pour éviter de les recharger à chaque interaction."""
    try:
        df = pd.read_csv("data/processed/zomato_clean.csv")
    except FileNotFoundError:
        st.error("❌ Fichier introuvable. Lance d'abord le script de nettoyage.")
        st.stop()
    return df

@st.cache_resource
def train_model(df):
    """Entraîne le modèle une seule fois et le garde en mémoire."""
    le = LabelEncoder()
    df = df.copy()
    df['city_encoded'] = le.fit_transform(df['city'].astype(str))
    features = ['votes', 'avg_cost_for_two', 'price_range',
                'has_table_booking', 'has_online_delivery', 'city_encoded']
    features = [f for f in features if f in df.columns]
    X = df[features].fillna(0)
    y = df['rating']
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    return model, le, features

df = load_data()
model, le, features = train_model(df)

# ── SIDEBAR — Filtres ─────────────────────────────────────
st.sidebar.header("🔧 Filtres")

cities = sorted(df['city'].dropna().unique())
selected_cities = st.sidebar.multiselect(
    "Villes", cities, default=cities[:5]
)

price_range = st.sidebar.slider(
    "Tranche de prix", 1, 4, (1, 4)
)

min_votes = st.sidebar.number_input(
    "Votes minimum", min_value=0, value=0, step=10
)

# Applique les filtres
filtered_df = df[
    df['city'].isin(selected_cities) &
    df['price_range'].between(*price_range) &
    (df['votes'] >= min_votes)
]

# ── TITRE ─────────────────────────────────────────────────
st.title("🍕 Analyse des Restaurants — Zomato Dataset")
st.markdown(f"*{len(filtered_df):,} restaurants affichés sur {len(df):,} au total*")

# ── KPI — Métriques rapides ───────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("🏙️ Villes analysées",   f"{filtered_df['city'].nunique()}")
col2.metric("⭐ Note moyenne",        f"{filtered_df['rating'].mean():.2f} / 5")
col3.metric("🗳️ Votes médians",      f"{int(filtered_df['votes'].median()):,}")
col4.metric("💰 Prix moyen (2 pers.)", f"{filtered_df['avg_cost_for_two'].mean():.0f}")

st.divider()

# ── ONGLETS ───────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Exploration", "🗺️ Villes & Cuisines", "🤖 Prédiction", "📋 Données brutes"]
)

# ── Tab 1 : Exploration ───────────────────────────────────
with tab1:
    st.subheader("Distribution des notes")

    col_a, col_b = st.columns(2)

    with col_a:
        fig, ax = plt.subplots()
        sns.histplot(filtered_df['rating'], bins=15, kde=True,
                     color='steelblue', ax=ax)
        ax.axvline(filtered_df['rating'].mean(), color='crimson',
                   linestyle='--', label=f"Moy. {filtered_df['rating'].mean():.2f}")
        ax.legend()
        ax.set_xlabel("Note")
        ax.set_title("Histogramme des notes")
        st.pyplot(fig)
        plt.close()

    with col_b:
        if 'price_range' in filtered_df.columns:
            fig, ax = plt.subplots()
            labels = {1: 'Éco.', 2: 'Moyen', 3: 'Élevé', 4: 'Luxe'}
            filtered_df['price_label'] = filtered_df['price_range'].map(labels)
            sns.boxplot(data=filtered_df, x='price_label',
                        y='rating', palette='YlOrRd', ax=ax)
            ax.set_xlabel("Tranche de prix")
            ax.set_ylabel("Note")
            ax.set_title("Note par tranche de prix")
            st.pyplot(fig)
            plt.close()

    # Corrélation
    st.subheader("Corrélations")
    numeric_cols = ['rating', 'votes', 'avg_cost_for_two', 'price_range',
                    'has_online_delivery', 'has_table_booking']
    existing = [c for c in numeric_cols if c in filtered_df.columns]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(filtered_df[existing].corr(), annot=True, fmt=".2f",
                cmap='coolwarm', center=0, ax=ax)
    st.pyplot(fig)
    plt.close()


# ── Tab 2 : Villes & Cuisines ─────────────────────────────
with tab2:
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Top 10 villes")
        city_stats = (
            filtered_df.groupby('city')['rating']
                       .agg(['mean', 'count'])
                       .sort_values('count', ascending=False)
                       .head(10)
        )
        fig, ax = plt.subplots()
        city_stats['mean'].sort_values().plot(kind='barh', color='steelblue', ax=ax)
        ax.set_xlabel("Note moyenne")
        ax.set_title("Note moyenne — Top 10 villes")
        st.pyplot(fig)
        plt.close()

    with col_b:
        st.subheader("Top 10 cuisines")
        if 'cuisines' in filtered_df.columns:
            c_exp = filtered_df['cuisines'].str.split(', ').explode().str.strip()
            top_c = c_exp.value_counts().head(10)
            fig, ax = plt.subplots()
            top_c.sort_values().plot(kind='barh', color='coral', ax=ax)
            ax.set_xlabel("Nombre de restaurants")
            ax.set_title("Cuisines les plus répandues")
            st.pyplot(fig)
            plt.close()


# ── Tab 3 : Prédiction ────────────────────────────────────
with tab3:
    st.subheader("🤖 Prédire la note d'un restaurant")
    st.info("Remplis les informations ci-dessous pour estimer la note d'un restaurant.")

    c1, c2 = st.columns(2)
    with c1:
        nb_votes  = st.slider("Nombre de votes", 0, 10000, 500)
        avg_cost  = st.slider("Prix moyen pour 2 (monnaie locale)", 0, 5000, 500)
        price_r   = st.selectbox("Tranche de prix", [1, 2, 3, 4],
                                  format_func=lambda x: {1:'💰 Éco', 2:'💰💰 Moyen',
                                                          3:'💰💰💰 Élevé', 4:'💰💰💰💰 Luxe'}[x])
    with c2:
        has_book  = st.radio("Réservation possible ?", ['Oui', 'Non']) == 'Oui'
        has_deliv = st.radio("Livraison en ligne ?",   ['Oui', 'Non']) == 'Oui'
        selected_city = st.selectbox("Ville", cities)

    # Encodage de la ville
    try:
        city_enc = le.transform([selected_city])[0]
    except Exception:
        city_enc = 0

    input_data = pd.DataFrame([{
        'votes'                : nb_votes,
        'avg_cost_for_two'     : avg_cost,
        'price_range'          : price_r,
        'has_table_booking'    : int(has_book),
        'has_online_delivery'  : int(has_deliv),
        'city_encoded'         : city_enc,
    }])
    # Garde uniquement les features du modèle
    input_data = input_data[[f for f in features if f in input_data.columns]]

    if st.button("🔮 Prédire la note", type="primary"):
        prediction = model.predict(input_data)[0]
        prediction = np.clip(prediction, 0, 5)  # borne entre 0 et 5

        stars = "⭐" * round(prediction)
        if prediction >= 4.0:
            color, label = "green",  "🟢 Excellent restaurant !"
        elif prediction >= 3.0:
            color, label = "orange", "🟡 Restaurant correct"
        else:
            color, label = "red",    "🔴 Restaurant à éviter"

        st.markdown(f"### Note estimée : **{prediction:.2f} / 5** {stars}")
        st.markdown(f"**{label}**")
        st.progress(prediction / 5)


# ── Tab 4 : Données brutes ────────────────────────────────
with tab4:
    st.subheader("📋 Données filtrées")
    display_cols = ['name', 'city', 'cuisines', 'rating',
                    'votes', 'avg_cost_for_two', 'price_range']
    display_cols = [c for c in display_cols if c in filtered_df.columns]
    st.dataframe(
        filtered_df[display_cols].sort_values('rating', ascending=False),
        use_container_width=True,
        height=400
    )
    # Bouton de téléchargement
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Télécharger les données filtrées (CSV)",
                       data=csv, file_name="restaurants_filtered.csv",
                       mime="text/csv")

# ── Footer ─────────────────────────────────────────────────
st.divider()
st.caption("📊 Projet Data Science — Zomato Dataset | Fait avec ❤️ et Python")