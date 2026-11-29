import pandas as pd
import numpy as np
import joblib
import boto3
import io

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


# 1. Preparación de los datos

# Generamos 1000 transacciones, donde aproximadamente el 10% son fraudes.
X_bank, y_bank = make_classification(
    n_samples=1000,
    n_features=8,
    weights=[0.90, 0.10],
    random_state=42
)

# Usamos el 80% de los datos para entrenar y el 20% para probar.
X_train, X_test, y_train, y_test = train_test_split(
    X_bank,
    y_bank,
    test_size=0.20,
    random_state=42,
    stratify=y_bank
)

# Ajustamos los datos para que estén en una escala similar.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 2. Búsqueda de los mejores hiperparámetros

# Definimos los valores que queremos probar en nuestro modelo.
param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [3, 5, 8],
    'criterion': ['gini', 'entropy']
}

# Balanceamos las clases porque tenemos menos fraudes que datos normales.
rf_base = RandomForestClassifier(
    random_state=42,
    class_weight='balanced'
)

# Probamos diferentes combinaciones usando 5 particiones.
grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1
)

# Entrenamos el modelo con las combinaciones anteriores.
grid_search.fit(X_train_scaled, y_train)

# Obtenemos el modelo que tuvo mejores resultados.
best_rf = grid_search.best_estimator_


# 3. Evaluación del modelo

# Realizamos predicciones con los datos de prueba.
y_pred_final = best_rf.predict(X_test_scaled)

# Obtenemos la probabilidad de que una transacción sea fraude.
y_proba_final = best_rf.predict_proba(X_test_scaled)[:, 1]

print("=== PIPELINE COMPLETO DE CLASIFICACIÓN EN UBUNTU EC2 ===")

# Mostramos la mejor combinación encontrada.
print("Mejores Hiperparámetros Encontrados:", grid_search.best_params_)

# Revisamos cuántas predicciones fueron correctas e incorrectas.
print("\nMatriz de Confusión:")
print(confusion_matrix(y_test, y_pred_final))

# Consultamos las métricas para saber qué tan bien funciona el modelo.
print("\nReporte de Clasificación Completo:")
print(classification_report(
    y_test,
    y_pred_final,
    target_names=['Normal (0)', 'Fraude (1)']
))

# Evaluamos qué tan bien distingue el modelo entre fraudes y datos normales.
print(f"\nMétrica ROC-AUC Score: {roc_auc_score(y_test, y_proba_final):.4f}")


# 4. Guardamos los archivos del modelo

# Guardamos el modelo para utilizarlo sin volver a entrenarlo.
joblib.dump(best_rf, 'modelo_fraude_opt.pkl')

# Guardamos el escalador para preparar nuevos datos de la misma manera.
joblib.dump(scaler, 'scaler_fraude.pkl')

print("\n-> Modelo y escalador guardados exitosamente como archivos '.pkl'.")