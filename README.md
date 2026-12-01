# Churn MLOps: predicción de abandono de clientes bancarios

**Autor:** Adrian Felipe Grateron Ramirez

Pipeline MLOps de extremo a extremo que predice si un cliente abandonará el banco
(`Exited`). Entrena y compara varios modelos, los registra en **MLflow**, promueve
automáticamente al mejor como `champion`, ejecuta inferencias programadas con
**Prefect** y sirve el modelo mediante una API **FastAPI**.

## Resultados

Mejor modelo: **Gradient Boosting con todas las variables**, con un AUC de
**0,862 ± 0,006** en validación cruzada (5 folds sobre train) y de **0,874 en test**.
Con el umbral de 0,5 y clases balanceadas, detecta al **76 %** de los clientes que se
van (recall); la mitad de los clientes que marca como riesgo alto (precision 0,50)
efectivamente abandona.

| Candidato | Features | CV-AUC (train) | AUC test | Recall | Precision |
|---|---|---|---|---|---|
| **gradient-boosting** | **ALL** | **0,862 ± 0,006** | **0,874** | **0,76** | **0,50** |
| random-forest | ALL | 0,856 ± 0,006 | 0,870 | 0,72 | 0,55 |
| gradient-boosting | NUMERIC | 0,840 ± 0,006 | 0,861 | 0,75 | 0,49 |
| random-forest | NUMERIC | 0,838 ± 0,005 | 0,859 | 0,71 | 0,53 |
| logistic-regression | ALL | 0,766 ± 0,008 | 0,780 | 0,72 | 0,39 |
| logistic-regression | NUMERIC | 0,745 ± 0,006 | 0,771 | 0,72 | 0,37 |

Sin balancear las clases, el mismo Gradient Boosting tenía casi el mismo AUC (0,877),
pero solo detectaba al 51 % de los que se van. Las cifras salen de una ejecución con
semilla 42 y pueden variar en el tercer decimal según la plataforma. Las decisiones de
método están explicadas en [docs/DECISIONES.md](docs/DECISIONES.md).

## Arquitectura

```
                 configs/config.yaml
                         │
data/*.csv ─► scripts/load_data.py ─► domain/modelo.py (features, pipeline, métricas)
                                              │
              ┌───────────────────────────────┴──────────────────────────┐
              ▼                                                          ▼
 infrastructure/flows/entrenamiento_flow.py            infrastructure/flows/inferencia_flow.py
   · entrena candidatos × features                       · carga models:/…@champion
   · registra runs en MLflow                             · predice un lote y guarda CSV
   · promueve al mejor como "champion"                   · registra el run en MLflow
              │                                                          ▲
              └──────────► MLflow Model Registry ◄───────────────────────┤
                                     ▲                                    │
              infrastructure/api/main.py (FastAPI)     infrastructure/flows/desplegar.py
                                                       (Prefect: inferencia diaria 06:00 UTC)
```

## Estructura

```
configs/          config.yaml y utilidades para leerlo
data/             dataset (Customer-Churn-Records.csv) y salidas de inferencia
domain/           lógica de ML pura (sin MLflow/Prefect), fácil de probar
scripts/          carga y validación de datos
infrastructure/
  flows/          flows de Prefect: prueba, entrenamiento, inferencia, despliegue
  api/            API REST con FastAPI
services/         docker-compose de MLflow y Prefect
tests/            pruebas con pytest (dominio y API)
docs/             decisiones de método (DECISIONES.md)
```

## Dataset

[Bank Customer Churn](https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn),
de Radheshyam Kollipara en Kaggle (`Customer-Churn-Records.csv`). Se incluye en `data/`
para que el proyecto corra sin pasos extra. Los términos de uso son los de la página
original del dataset; la licencia MIT de este repositorio cubre solo el código.

10.000 clientes de un banco europeo (Francia, España y Alemania); el 20,4 % abandona.
Variables usadas: `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`,
`NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`,
`Satisfaction Score`, `Card Type` y `Point Earned`.

**Decisión importante:** se excluye `Complain` porque genera *fuga de datos*: el
99,5 % de los clientes con queja abandonan, así que con esa columna el modelo
obtiene un AUC casi perfecto que no se sostendría en producción. También se excluyen
los identificadores (`RowNumber`, `CustomerId`, `Surname`).

## Modelos y experimentos

Definidos en [configs/config.yaml](configs/config.yaml):

| Candidato | Tipo | Conjuntos de features |
|---|---|---|
| logistic-regression | `logistic_regression` | ALL, NUMERIC |
| random-forest | `random_forest` | ALL, NUMERIC |
| gradient-boosting | `gradient_boosting` | ALL, NUMERIC |

Cada combinación es un run en el experimento `churn-entrenamiento`, con parámetros,
métricas y el modelo con su firma. La partición train/test es estratificada
(80/20, semilla 42).

- **Selección sin tocar test:** cada candidato se evalúa con validación cruzada
  estratificada de 5 folds sobre train (`cv_auc`, `cv_auc_std`). El conjunto de test
  solo se usa para reportar las métricas finales (`auc`, `f1`, `precision`, `recall`,
  `accuracy`); así el número reportado no queda inflado por haber elegido con él.
- **Clases balanceadas:** con `balancear_clases: true`, cada clase pesa lo mismo al
  entrenar (pesos de muestra, válidos para los tres algoritmos). Sube el recall a cambio
  de precisión. Se desactiva en `config.yaml`.
- **Promoción:** el mejor run por `cv_auc` se registra como nueva versión de
  `modelo_churn_clientes` y recibe el alias `champion` solo si su `cv_auc` es ≥ 0,70 y
  supera al del champion vigente.

## Requisitos

- Python 3.12 a 3.14
- Poetry 2.x
- Docker Desktop (opcional, para MLflow y Prefect)

## Instalación

```bash
poetry install
poetry run python -c "import prefect, mlflow, sklearn, fastapi; print('ok')"
```

`poetry.lock` está sincronizado con `pyproject.toml`, así que no hace falta
`poetry lock`. FastAPI queda fijado en 0.154.0 porque Prefect 3.8.8 falla con
versiones posteriores.

**Sin Docker ni servidor de MLflow** (prueba rápida en local): basta con apuntar MLflow
a un archivo SQLite. Prefect levanta un servidor temporal por sí solo si no hay
`PREFECT_API_URL`.

```powershell
$env:MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
poetry run python -m infrastructure.flows.entrenamiento_flow
```

## Uso

Todos los comandos se ejecutan **desde la raíz del proyecto**.

### 1. Levantar servicios

```bash
cd services
docker compose up -d
cd ..
```

MLflow queda en http://localhost:5000 y Prefect en http://localhost:4200
(ver [services/README.md](services/README.md) para la opción sin Docker).

### 2. Variables de entorno

PowerShell:

```powershell
$env:PREFECT_API_URL = "http://localhost:4200/api"
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
```

Bash:

```bash
export PREFECT_API_URL="http://localhost:4200/api"
export MLFLOW_TRACKING_URI="http://localhost:5000"
```

### 3. Ejecutar los flows

```bash
poetry run python -m infrastructure.flows.prueba_flow          # comprueba la conexión
poetry run python -m infrastructure.flows.entrenamiento_flow   # entrena y promueve
poetry run python -m infrastructure.flows.inferencia_flow      # predice un lote
```

Las predicciones se guardan en `data/predicciones/prediccion_<fecha>.csv` y como
artefacto en el experimento `churn-inferencia`.

> **Lote simulado.** No hay una fuente de clientes nuevos, así que el flow de inferencia
> toma una muestra del mismo dataset de entrenamiento. Sirve para demostrar el flujo,
> pero esas predicciones **no miden el desempeño real**: el modelo ya vio a varios de
> esos clientes. El run queda marcado con el tag `origen_lote`. En producción hay que
> reemplazar `tarea_obtener_lote` por la lectura de clientes reales.

### 4. Programar con Prefect

```bash
poetry run python -m infrastructure.flows.desplegar
```

Deja el proceso abierto: sirve `entrenamiento-churn` (bajo demanda) e
`inferencia-diaria` (todos los días a las 06:00 UTC).

### 5. API

```bash
poetry run uvicorn infrastructure.api.main:app --reload --port 8000
```

- Documentación interactiva: http://localhost:8000/docs
- `GET /health`: estado y versión del modelo cargado
- `POST /reload`: recarga el champion tras un nuevo entrenamiento
- `POST /predict`: probabilidad de churn y clasificación de riesgo (alto/bajo según
  el umbral de `config.yaml`). `Geography`, `Gender` y `Card Type` solo aceptan los
  valores del dataset; cualquier otro devuelve 422.

Ejemplo:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"CreditScore": 619, "Geography": "France", "Gender": "Female", "Age": 42, "Tenure": 2, "Balance": 0.0, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1, "EstimatedSalary": 101348.88, "Satisfaction Score": 2, "Card Type": "DIAMOND", "Point Earned": 464}'
```

## Pruebas

```bash
poetry run pytest -q
```

Las pruebas (22) cubren la configuración, la selección de features (incluida la
exclusión de `Complain`), la partición estratificada, el entrenamiento y evaluación
del pipeline, el balanceo de clases, la validación cruzada y la validación de entradas
de la API. No necesitan MLflow ni Prefect levantados.

## Reutilizar en otro proyecto

1. Cambia el dataset en `data/` y la sección `datos` de `config.yaml` (ruta, objetivo,
   columnas excluidas) y `COLUMNAS_REQUERIDAS` en `scripts/load_data.py`.
2. Ajusta candidatos y features en `config.yaml`; para añadir otro algoritmo, agrégalo
   al diccionario `MODELOS` de `domain/modelo.py`.
3. Actualiza el esquema `ClienteInput` de la API.

## Licencia

Código bajo licencia [MIT](LICENSE). El dataset conserva los términos de su fuente
original (ver [Dataset](#dataset)).
