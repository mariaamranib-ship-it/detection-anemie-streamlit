import joblib
import pandas as pd
import streamlit as st
import datetime

if "historique" not in st.session_state:
    st.session_state["historique"] = []
st.set_page_config(page_title="Détection de l'anémie", layout="centered")
st.title("Détection de l'anémie — Arbre de décision")
st.write(
    "Saisissez les paramètres biologiques (sans HB ni MCHC) pour obtenir une"
    " prédiction."
)

model = joblib.load("modele_anemie.pkl")
colonnes = joblib.load("colonnes.pkl")

input_data = {}
for col in colonnes:
  input_data[col] = st.number_input(f"{col}", value=0.0, format="%.4f")

if st.button("Prédire"):
  df_input = pd.DataFrame([input_data])[colonnes]
  prediction = model.predict(df_input)[0]
  st.session_state["historique"].append({
        "Heure": datetime.datetime.now().strftime("%H:%M:%S"),
        "Résultat": "Anémique (1)" if prediction == 1 else "Non anémique (0)",
        **input_data,
    })
  if prediction == 1:
    st.error("Résultat : **Anémique (1)**")
  else:
    st.success("Résultat : **Non anémique (0)**")
st.markdown("---")
st.subheader("📊 Monitoring des prédictions")

if len(st.session_state["historique"]) > 0:
    df_hist = pd.DataFrame(st.session_state["historique"])

    col1, col2, col3 = st.columns(3)
    total = len(df_hist)
    nb_anemie = (df_hist["Résultat"] == "Anémique (1)").sum()
    nb_normal = (df_hist["Résultat"] == "Non anémique (0)").sum()

    col1.metric("Total prédictions", total)
    col2.metric("Cas Anémique (1)", nb_anemie)
    col3.metric("Cas Non anémique (0)", nb_normal)

    st.bar_chart(df_hist["Résultat"].value_counts())
    st.dataframe(df_hist, use_container_width=True)
else:
    st.info("Aucune prédiction effectuée pour le moment.")      
