from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

modelo = joblib.load("modelo_arbol_regresion_precio_casas.pkl")
columnas = ['superficie', 'habitaciones', 'antiguedad', 'ubicacion_rural']

app = FastAPI(title="API de Predicción de Precio de Casas")

class Casa(BaseModel):
    superficie: float
    habitaciones: int
    antiguedad: int
    ubicacion: str  # 'urbano' o 'rural'

@app.post("/predict/")
def predict(data: Casa):
    x_new = pd.DataFrame([[data.superficie, data.habitaciones, data.antiguedad, data.ubicacion]], columns=['superficie', 'habitaciones', 'antiguedad', 'ubicacion'])
    x_new = pd.get_dummies(x_new, columns=['ubicacion'], drop_first=True)
    for col in columnas:
        if col not in x_new.columns:
            x_new[col] = 0
    x_new = x_new[columnas]
    prediccion = modelo.predict(x_new)[0]
    return {"precio_estimado": round(prediccion, 2)}

@app.get("/")
def home():
    return {"message": "Bienvenido a la API de predicción de Precio de Casas"}