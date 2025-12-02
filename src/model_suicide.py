# ---------------------------------------------------------
# Modelo Predictivo de Tasas de Suicidio por País
# Dataset: WHO Suicide Statistics (Kaggle)
# Autor: Andrea Elizalde Valencia 
# ---------------------------------------------------------

import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------------------------------------
# 1. Cargar dataset con ruta absoluta
# ---------------------------------------------------------

import os
import pandas as pd

# Obtener la ruta del directorio raíz del proyecto
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "who_suicide_statistics.csv")

print("Cargando archivo en:", DATA_PATH)  # DEBUG opcional

df = pd.read_csv(DATA_PATH)

# ---------------------------------------------------------
# 2. Preparación de datos
# ---------------------------------------------------------

# Crear tasa de suicidio por 100k habitantes
df["suicides_per_100k"] = (df["suicides_no"] / df["population"]) * 100000
df = df.dropna(subset=["suicides_per_100k"])

# Agrupar por país y año
df_yearly = df.groupby(["country", "year"], as_index=False)["suicides_per_100k"].mean()

# Codificación numérica del país
df_yearly["country_code"] = df_yearly["country"].astype("category").cat.codes

# ---------------------------------------------------------
# 3. Entrenamiento del modelo (solo una vez)
# ---------------------------------------------------------

def train_model():
    X = df_yearly[["year", "country_code"]]
    y = df_yearly["suicides_per_100k"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        min_samples_split=5
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, preds),
        "RMSE": np.sqrt(mean_squared_error(y_test, preds)),
        "R2": r2_score(y_test, preds)
    }

    return model, metrics

# Entrenar modelo al importar
model, model_metrics = train_model()

# ---------------------------------------------------------
# 4. Función de predicción para Streamlit
# ---------------------------------------------------------

def predict_suicide_rate(country_name, start_year, years_forward=5):
    """
    Genera predicciones de suicidio para un país dado para los próximos X años.
    """
    if country_name not in df_yearly["country"].unique():
        return None

    country_code = df_yearly[df_yearly["country"] == country_name]["country_code"].iloc[0]

    future_years = list(range(start_year, start_year + years_forward))
    future_df = pd.DataFrame({
        "year": future_years,
        "country_code": [country_code] * len(future_years)
    })

    predictions = model.predict(future_df)

    return pd.DataFrame({
        "year": future_years,
        "predicted_suicides_per_100k": predictions
    })
