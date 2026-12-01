"""API REST que sirve el modelo `champion` registrado en MLflow.

Ejecución desde la raíz del proyecto:
    poetry run uvicorn infrastructure.api.main:app --reload --port 8000
Documentación interactiva: http://localhost:8000/docs
"""
import os
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field

from configs import cargar_config
from domain.modelo import preparar_entrada

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))

CONFIG = cargar_config()
NOMBRE_MODELO = CONFIG["registro"]["nombre_modelo"]
UMBRAL = CONFIG["metricas"]["umbral"]

estado = {"modelo": None, "version": None, "error": None}


def cargar_champion() -> None:
    """Carga (o recarga) el modelo con alias `champion`."""
    try:
        estado["modelo"] = mlflow.sklearn.load_model(f"models:/{NOMBRE_MODELO}@champion")
        estado["version"] = MlflowClient().get_model_version_by_alias(NOMBRE_MODELO, "champion").version
        estado["error"] = None
        print(f"Champion '{NOMBRE_MODELO}' versión {estado['version']} cargado.")
    except Exception as e:
        estado.update(modelo=None, version=None, error=str(e))
        print(f"Advertencia: no se pudo cargar el champion: {e}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    cargar_champion()
    yield


app = FastAPI(
    title="API de Predicción de Churn",
    description="Predice si un cliente abandonará el banco usando el modelo champion de MLflow.",
    version="1.0.0",
    lifespan=lifespan,
)


class ClienteInput(BaseModel):
    """Datos de un cliente. Los nombres con espacio aceptan también guion bajo."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "CreditScore": 619, "Geography": "France", "Gender": "Female", "Age": 42,
                "Tenure": 2, "Balance": 0.0, "NumOfProducts": 1, "HasCrCard": 1,
                "IsActiveMember": 1, "EstimatedSalary": 101348.88,
                "Satisfaction Score": 2, "Card Type": "DIAMOND", "Point Earned": 464,
            }
        },
    )

    CreditScore: int = Field(..., ge=300, le=900, description="Puntaje de crédito")
    Geography: Literal["France", "Germany", "Spain"] = Field(..., description="País")
    Gender: Literal["Female", "Male"]
    Age: int = Field(..., ge=18, le=100)
    Tenure: int = Field(..., ge=0, description="Años como cliente")
    Balance: float = Field(..., ge=0)
    NumOfProducts: int = Field(..., ge=1, le=4)
    HasCrCard: int = Field(..., ge=0, le=1)
    IsActiveMember: int = Field(..., ge=0, le=1)
    EstimatedSalary: float = Field(..., ge=0)
    Satisfaction_Score: int = Field(..., alias="Satisfaction Score", ge=1, le=5)
    # Valores fijos: un texto mal escrito devuelve 422 en lugar de ignorarse en
    # silencio (el OneHotEncoder usa handle_unknown="ignore").
    Card_Type: Literal["SILVER", "GOLD", "PLATINUM", "DIAMOND"] = Field(..., alias="Card Type")
    Point_Earned: int = Field(..., alias="Point Earned", ge=0)


class PrediccionOutput(BaseModel):
    probabilidad_churn: float
    prediccion: int
    descripcion: str
    version_modelo: str


@app.get("/health")
def health():
    return {
        "status": "activo",
        "modelo": NOMBRE_MODELO,
        "modelo_cargado": estado["modelo"] is not None,
        "version_modelo": estado["version"],
        "error": estado["error"],
    }


@app.post("/reload")
def reload():
    """Vuelve a cargar el champion (útil tras un nuevo entrenamiento)."""
    cargar_champion()
    return health()


@app.post("/predict", response_model=PrediccionOutput)
def predict(cliente: ClienteInput):
    modelo = estado["modelo"]
    if modelo is None:
        raise HTTPException(
            status_code=503,
            detail="El modelo champion no está cargado. Entrena y registra un modelo, luego llama a /reload.",
        )

    df = pd.DataFrame([cliente.model_dump(by_alias=True)])
    try:
        probabilidad = float(modelo.predict_proba(preparar_entrada(modelo, df))[:, 1][0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error al procesar la predicción: {e}") from e

    prediccion = int(probabilidad >= UMBRAL)
    return PrediccionOutput(
        probabilidad_churn=round(probabilidad, 4),
        prediccion=prediccion,
        descripcion=(
            "Riesgo alto de abandono" if prediccion else "Riesgo bajo de abandono"
        ) + f" (umbral {UMBRAL})",
        version_modelo=str(estado["version"]),
    )
