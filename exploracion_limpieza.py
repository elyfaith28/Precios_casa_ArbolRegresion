import pandas as pd
import numpy as np

df = pd.read_csv("casa_sucia\casas_sucias.csv")
print(df.head(20)) #muestra las primeras 5 filas del dataframe
print(df.info()) #muestra la informacion del dataframe
print(df.describe()) #muestra las estadisticas de las columnas numericas

#limpieza de datos

# 1. Corregir columna superficie
# Eliminar 'm2', reemplazar '?' por la mediana
superficie = df['superficie'].astype(str).str.replace('m2', '', regex=False)
superficie = superficie.replace('?', np.nan).astype(float)
mediana_superficie = superficie.median()
superficie = superficie.fillna(mediana_superficie)
df['superficie'] = superficie

# 2. Convertir habitaciones a números, corrigiendo 'tres' y rellenando nulos
habitaciones = df['habitaciones'].replace('tres', 3)
habitaciones = pd.to_numeric(habitaciones, errors='coerce')
habitaciones = habitaciones.fillna(habitaciones.median())
df['habitaciones'] = habitaciones.astype(int)

# 3. Transformar antiguedad: 'nueva' → 0, negativos a positivos
antiguedad = df['antiguedad'].replace('nueva', 0)
antiguedad = pd.to_numeric(antiguedad, errors='coerce')
antiguedad = antiguedad.abs().fillna(antiguedad.median())
df['antiguedad'] = antiguedad.astype(int)

# 4. Normalizar ubicacion a 'urbano' y 'rural'
df['ubicacion'] = df['ubicacion'].str.lower().replace({
    'urbano': 'urbano',
    'urbnaa': 'urbano',
    'rural': 'rural',
    'rurall': 'rural',
    None: np.nan
})
df['ubicacion'] = df['ubicacion'].where(df['ubicacion'].isin(['urbano', 'rural']), np.nan)
df['ubicacion'] = df['ubicacion'].fillna('urbano')

# 5. Tratar precios anómalos (0 o 9999999)
q1 = df['precio'].quantile(0.25)
q3 = df['precio'].quantile(0.75)
precio_median = df.loc[(df['precio'] > 0) & (df['precio'] < 9999999), 'precio'].median()
df.loc[df['precio'].isin([0, 9999999]), 'precio'] = precio_median

print('\n--- Datos limpios ---')
print(df.head(20))
print(df.info())
print(df.describe())

# Guardar el dataframe limpio
df.to_csv("casas_limpias.csv", index=False)