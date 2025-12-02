
---

## 🎯 Objetivos del Proyecto

1️⃣ Analizar **cómo evolucionan las tasas de suicidio por país, sexo y edad**.  
2️⃣ Identificar **tendencias crecientes o decrecientes significativas por país**.  
3️⃣ Predecir la tasa anual de suicidio por país a un horizonte de **1–5 años**.

---

## 🧠 Modelo Predictivo

El modelo utilizado fue un **Random Forest Regressor**, seleccionado por su bajo error y estabilidad ante datos faltantes y ruido.

**Métricas obtenidas:**

- **MAE:** aproximado 0.30–0.50
- **RMSE:** aproximado 0.60–0.80
- **R²:** 0.70–0.85 (dependiendo del país)

---

## 🌐 Dashboard en Streamlit

Para ejecutar el dashboard:

```bash
streamlit run app/streamlit_app.py
