import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib

# 1. Cargar datos y limpieza (igual que en exploracion_limpieza.py)
df = pd.read_csv("casa_sucia\casas_limpias.csv")

# 2. Variables predictoras y objetivo
X = df[['superficie', 'habitaciones', 'antiguedad', 'ubicacion']]
y = df['precio']

# Convertir ubicacion a variable dummy
X = pd.get_dummies(X, columns=['ubicacion'], drop_first=True)

# 3. Separar en train y test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Entrenar modelo de árbol de regresión
modelo = DecisionTreeRegressor(random_state=42)
modelo.fit(X_train, y_train)

# 5. Evaluar modelo
y_pred = modelo.predict(X_test)
print('MAE:', mean_absolute_error(y_test, y_pred))
print('R2:', r2_score(y_test, y_pred))

# 6. Guardar modelo entrenado
joblib.dump(modelo, 'modelo_arbol_regresion_precio_casas.pkl')
joblib.dump(X.columns.tolist(), "columnas_modelo_precio_casas.pkl")

# Visualizar el árbol
plt.figure(figsize=(16,8))
plot_tree(modelo, feature_names=X.columns, filled=True, max_depth=3)
plt.show()