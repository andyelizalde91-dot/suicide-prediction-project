import streamlit as st
import pandas as pd
import plotly.express as px
import sys
import os


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")

sys.path.append(SRC_DIR)


from model_suicide import df_yearly, predict_suicide_rate

# --------------------------
# CONFIGURACIÓN
# --------------------------
st.set_page_config(
    page_title="Análisis Mundial de Suicidio",
    page_icon="🧠",
    layout="wide"
)

st.title("🌍 Análisis Predictivo de Suicidio a Nivel Mundial")
st.markdown("Dashboard interactivo con datos de la OMS y modelo de predicción.")

# --------------------------
# SIDEBAR
# --------------------------
st.sidebar.header("Opciones")

country = st.sidebar.selectbox(
    "Selecciona un país:",
    sorted(df_yearly["country"].unique())
)

years_forward = st.sidebar.slider(
    "Años a predecir:",
    min_value=1, max_value=5, value=3
)

start_year = int(df_yearly["year"].max() + 1)

# --------------------------
# GRÁFICO HISTÓRICO
# --------------------------
country_data = df_yearly[df_yearly["country"] == country]

fig_hist = px.line(
    country_data,
    x="year",
    y="suicides_per_100k",
    title=f"Tasa histórica de suicidios en {country}",
    markers=True
)

st.plotly_chart(fig_hist, use_container_width=True)

# --------------------------
# PREDICCIÓN
# --------------------------
st.subheader("🔮 Predicción de suicidios")

pred_df = predict_suicide_rate(country, start_year, years_forward)
st.dataframe(pred_df)

fig_pred = px.line(
    pred_df,
    x="year",
    y="predicted_suicides_per_100k",
    markers=True,
    title=f"Predicción de suicidios en {country} ({start_year}–{start_year + years_forward - 1})"
)

st.plotly_chart(fig_pred, use_container_width=True)

# --------------------------
# KPI RÁPIDOS
# --------------------------
latest_value = country_data["suicides_per_100k"].iloc[-1]
future_value = pred_df["predicted_suicides_per_100k"].iloc[-1]

delta = future_value - latest_value

st.metric(
    label="Cambio esperado (último año vs predicción)",
    value=f"{delta:.2f} por 100k habitantes",
    delta=f"{delta:.2f}"
)
