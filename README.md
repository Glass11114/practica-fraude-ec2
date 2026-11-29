# Detección de fraudes bancarios en AWS EC2

## Descripción

Esta práctica consiste en entrenar un modelo de Machine Learning para detectar transacciones bancarias fraudulentas utilizando Random Forest, validación cruzada de 5 particiones y GridSearchCV desde una instancia Ubuntu en AWS EC2.

## Tecnologías utilizadas

- Python
- AWS EC2
- Ubuntu
- Scikit-learn
- Pandas
- NumPy
- Joblib
- Boto3

## Resultados obtenidos

### Mejores hiperparámetros

| Parámetro | Valor |
|---|---|
| criterion | entropy |
| max_depth | 8 |
| n_estimators | 100 |

### Métricas

| Métrica | Resultado |
|---|---|
| Accuracy | 0.94 |
| Precision (Fraude) | 0.71 |
| Recall (Fraude) | 0.71 |
| F1-score (Fraude) | 0.71 |
| ROC-AUC | 0.8319 |

### Matriz de confusión

- 173 transacciones normales clasificadas correctamente.
- 6 transacciones normales clasificadas como fraude.
- 6 fraudes que no fueron detectados.
- 15 fraudes detectados correctamente.

## Archivos generados

- **modelo_fraude_opt.pkl:** contiene el modelo entrenado.
- **scaler_fraude.pkl:** contiene el escalador utilizado para preparar los datos.

## Conclusión personal

Durante esta práctica obtuve un Recall de 0.71 para la clase Fraude, lo que significa que el modelo logró detectar 15 de las 21 transacciones fraudulentas. Considero que es un buen resultado inicial, aunque todavía se puede mejorar porque hubo 6 fraudes que no fueron detectados.

El ROC-AUC de 0.8319 nos muestra que el modelo tiene una buena capacidad para distinguir entre transacciones normales y fraudulentas. Sin embargo, sería necesario probarlo con datos reales para comprobar su funcionamiento en un sistema bancario.

Guardar ambos archivos .pkl es útil porque nos permite reutilizar el modelo sin tener que entrenarlo nuevamente y preparar los nuevos datos de la misma manera. También facilita su almacenamiento en AWS S3 o su implementación en una API para realizar futuras predicciones.