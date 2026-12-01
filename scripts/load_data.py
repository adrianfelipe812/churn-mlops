"""Carga y validación del dataset de churn bancario."""
from pathlib import Path

import pandas as pd

from configs import cargar_config, ruta_proyecto

COLUMNAS_REQUERIDAS = [
    "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
    "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary",
    "Satisfaction Score", "Card Type", "Point Earned",
]


def cargar_datos_churn(ruta: Path | str | None = None, config: dict | None = None) -> pd.DataFrame:
    """Carga el CSV de churn y comprueba que tenga las columnas esperadas."""
    if ruta is None:
        config = config or cargar_config()
        ruta = config["datos"]["ruta"]
    ruta_csv = ruta_proyecto(ruta)

    if not ruta_csv.exists():
        raise FileNotFoundError(f"No se encontró el dataset en: {ruta_csv}")

    df = pd.read_csv(ruta_csv)

    faltantes = [c for c in COLUMNAS_REQUERIDAS if c not in df.columns]
    if faltantes:
        raise ValueError(f"Al dataset le faltan columnas requeridas: {faltantes}")

    return df
