# Churn MLOps: predicción de abandono de clientes bancarios

**Autor:** Adrian Felipe Grateron Ramirez

Pipeline MLOps de extremo a extremo que predice si un cliente abandonará el banco
(`Exited`). Entrena y compara varios modelos, los registra en **MLflow**, promueve
automáticamente al mejor como `champion`, ejecuta inferencias programadas con
**Prefect** y sirve el modelo mediante una API **FastAPI**.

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
tests/            pruebas con pytest
notebooks/        exploración
docs/             documentación
```

## Dataset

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
métricas (AUC, F1, precision, recall, accuracy) y el modelo con su firma. La partición
train/test es estratificada (80/20, semilla 42).

**Promoción:** el mejor run por AUC se registra como nueva versión de
`modelo_churn_clientes` y recibe el alias `champion` solo si su AUC es ≥ 0,70 y
supera al champion vigente.

## Requisitos

- Python 3.12 a 3.14
- Poetry 2.x
- Docker Desktop (opcional, para MLflow y Prefect)

## Instalación

```bash
poetry lock      # solo la primera vez: actualiza poetry.lock (fastapi 0.154.0 y uvicorn)
poetry install
poetry run python -c "import prefect, mlflow, sklearn, fastapi; print('ok')"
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
- `POST /predict`: probabilidad y predicción de churn

Ejemplo:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"CreditScore": 619, "Geography": "France", "Gender": "Female", "Age": 42, "Tenure": 2, "Balance": 0.0, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1, "EstimatedSalary": 101348.88, "Satisfaction Score": 2, "Card Type": "DIAMOND", "Point Earned": 464}'
```

## Pruebas

```bash
poetry run pytest -q
```

Las pruebas cubren la configuración, la selección de features (incluida la exclusión
de `Complain`), la partición estratificada y el entrenamiento y evaluación del pipeline.
No necesitan MLflow ni Prefect levantados.

## Reutilizar en otro proyecto

1. Cambia el dataset en `data/` y la sección `datos` de `config.yaml` (ruta, objetivo,
   columnas excluidas) y `COLUMNAS_REQUERIDAS` en `scripts/load_data.py`.
2. Ajusta candidatos y features en `config.yaml`; para añadir otro algoritmo, agrégalo
   al diccionario `MODELOS` de `domain/modelo.py`.
3. Actualiza el esquema `ClienteInput` de la API.
