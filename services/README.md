# Servicios: MLflow y Prefect

Esta carpeta levanta los dos servicios que usa el proyecto:

- **MLflow**: seguimiento de experimentos y registro de modelos.
- **Prefect**: orquestación de los flows y su interfaz.

Hay dos formas de levantarlos. Usa solo una a la vez, porque comparten puertos.

| Opción | Cuándo usarla |
|---|---|
| **A. Docker Compose** | Lo más sencillo si Docker Desktop funciona. |
| **B. Sin Docker** | Si no hay Docker: se instalan MLflow y Prefect en un entorno de Python. |

```
services/
├── docker-compose.yml             # opción A
├── docker-compose.codespaces.yml  # ajustes para GitHub Codespaces
├── requirements.txt               # opción B
└── mlflow_store/                  # base SQLite y artefactos de MLflow (ignorado por git, se crea al arrancar)
```

| Puerto | Servicio | Interfaz | Salud |
|---|---|---|---|
| 5000 | MLflow 3.17.0 | http://localhost:5000 | http://localhost:5000/health |
| 4200 | Prefect 3.8.8 | http://localhost:4200 | http://localhost:4200/api/health |

## Opción A: Docker Compose

Con Docker Desktop abierto, desde `services/`:

```powershell
docker compose up -d     # arranca MLflow y Prefect
docker compose down      # los detiene; los datos se conservan
```

En GitHub Codespaces:

```bash
docker compose -f docker-compose.yml -f docker-compose.codespaces.yml up -d
```

`docker compose down -v` borra el volumen de Prefect (y con él su historial de runs).

## Opción B: sin Docker

Con Python 3.12 o superior, desde `services/`:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow_store/mlflow.db --artifacts-destination mlflow_store/artifacts --serve-artifacts
```

En otra terminal, con el mismo entorno activado:

```powershell
prefect server start --host 127.0.0.1 --port 4200
```

## Solución de problemas

- **`Cannot connect to the Docker daemon`**: Docker Desktop no está abierto.
- **Puerto 5000 o 4200 ocupado**: otro programa lo usa, o tienes las dos opciones levantadas.
- **Prefect no muestra runs**: falta la variable `PREFECT_API_URL` en la terminal del flow.
- **MLflow no muestra experimentos**: falta la variable `MLFLOW_TRACKING_URI`.
