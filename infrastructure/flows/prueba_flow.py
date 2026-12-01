"""Prueba rápida de conexión con Prefect y MLflow (no entrena modelos).

Ejecución desde la raíz del proyecto, con los servicios levantados:
    poetry run python -m infrastructure.flows.prueba_flow
El run aparece en http://localhost:4200/runs y el experimento
"prueba-validacion" en http://localhost:5000.
"""
import os

import mlflow
from prefect import flow, task

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))


@task
def sumar(n: int) -> int:
    return sum(range(1, n + 1))


@flow(name="prueba", log_prints=True)
def prueba(n: int = 5) -> int:
    total = sumar(n)
    print(f"Suma de 1 a {n} = {total}")

    mlflow.set_experiment("prueba-validacion")
    with mlflow.start_run(run_name="prueba-mlflow"):
        mlflow.log_param("n", n)
        mlflow.log_metric("suma", total)
    print("Experimento registrado en MLflow")
    return total


if __name__ == "__main__":
    prueba()
