# Decisiones de método

Registro de las decisiones que más afectan los resultados, con su motivo y su efecto.

## 1. Excluir `Complain` por fuga de datos

- **Hallazgo:** el 99,5 % de los clientes con queja abandonan y solo el 0,1 % de los que
  no se quejan lo hacen. La columna casi replica la respuesta.
- **Riesgo:** con ella, el AUC sale casi perfecto; en producción la queja suele
  registrarse cuando el cliente ya está saliendo, así que no sirve para anticipar.
- **Decisión:** se excluye en `config.yaml`, junto con los identificadores
  (`RowNumber`, `CustomerId`, `Surname`). Una prueba verifica que no entre al modelo.

## 2. Elegir el modelo con validación cruzada, no con test

- **Problema:** elegir el mejor de 6 candidatos por su AUC en test y reportar ese mismo
  AUC da una cifra optimista (sesgo de selección).
- **Decisión:** cada candidato se evalúa con validación cruzada estratificada de 5 folds
  solo sobre train (`cv_auc`). El ganador y la promoción a `champion` se deciden con esa
  métrica; el test se usa únicamente para reportar.
- **Efecto:** el orden de los modelos no cambió (Gradient Boosting > Random Forest >
  Logística), pero ahora el AUC de test es una estimación honesta.

## 3. Balancear clases

- **Problema:** solo el 20 % abandona. Con el umbral de 0,5, el mejor modelo detectaba
  apenas al 51 % de los clientes que se van.
- **Decisión:** pesos de muestra balanceados (`balancear_clases: true`). Se usan pesos
  de muestra y no `class_weight` porque Gradient Boosting no admite `class_weight`.
- **Efecto (Gradient Boosting, ALL):**

  | | AUC test | Recall | Precision |
  |---|---|---|---|
  | Sin balancear | 0,877 | 0,51 | 0,78 |
  | Balanceado | 0,874 | 0,76 | 0,50 |

  El AUC casi no cambia (el ranking de clientes es el mismo); lo que cambia es el punto
  de corte. Para retención suele convenir más recall: perder a un cliente cuesta más que
  contactar a uno que no se iba a ir. El umbral exacto debería fijarse con los costos
  reales de la campaña de retención.

## 4. Inferencia con lote simulado

- **Limitación:** no hay una fuente de clientes nuevos. El flow de inferencia toma una
  muestra del dataset de entrenamiento.
- **Decisión:** mantenerlo para demostrar el flujo completo, documentarlo y marcar cada
  run con el tag `origen_lote = simulado_desde_dataset_entrenamiento`. Esas
  predicciones no deben usarse como medida de desempeño.

## 5. Validar entradas de la API

- **Problema:** el `OneHotEncoder` usa `handle_unknown="ignore"`, así que un valor mal
  escrito (por ejemplo `"france"`) no da error: se ignora y la predicción sale sesgada.
- **Decisión:** `Geography`, `Gender` y `Card Type` solo aceptan los valores del
  dataset; cualquier otro devuelve 422. Los rangos numéricos también se validan.
