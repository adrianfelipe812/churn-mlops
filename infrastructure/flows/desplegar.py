"""Registra y sirve los deployments de Prefect 3.

- entrenamiento-churn: bajo demanda (desde la UI o `prefect deployment run`).
- inferencia-diaria: programada todos los días a las 06:00 UTC.

`serve` no necesita work pools ni workers: este proceso ejecuta los runs y
debe quedar abierto. Ejecución desde la raíz del proyecto:
    poetry run python -m infrastructure.flows.desplegar
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from prefect import serve

from infrastructure.flows.entrenamiento_flow import entrenamiento_flow
from infrastructure.flows.inferencia_flow import inferencia_flow


def desplegar():
    entrenamiento = entrenamiento_flow.to_deployment(name="entrenamiento-churn")
    inferencia = inferencia_flow.to_deployment(name="inferencia-diaria", cron="0 6 * * *")
    print("Sirviendo deployments (Ctrl+C para detener)...")
    serve(entrenamiento, inferencia)


if __name__ == "__main__":
    desplegar()
