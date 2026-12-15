import joblib
import pandas as pd
import streamlit as st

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

  if prediction == 1:
    st.error("Résultat : **Anémique (1)**")
  else:
    st.success("Résultat : **Non anémique (0)**")