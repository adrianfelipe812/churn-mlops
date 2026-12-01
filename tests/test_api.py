"""Pruebas de validación de la API (no necesitan MLflow levantado)."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from infrastructure.api.main import ClienteInput, app

EJEMPLO = ClienteInput.model_config["json_schema_extra"]["example"]

# Sin `with TestClient(...)` no corre el lifespan, así que no se intenta cargar
# el champion: la API responde como si MLflow no tuviera modelo registrado.
cliente = TestClient(app)


def test_health_responde_sin_modelo():
    respuesta = cliente.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json()["modelo_cargado"] is False


def test_predict_sin_modelo_devuelve_503():
    assert cliente.post("/predict", json=EJEMPLO).status_code == 503


@pytest.mark.parametrize("campo, valor", [
    ("Geography", "Colombia"),
    ("Gender", "female"),
    ("Card Type", "BRONZE"),
    ("Age", 10),
])
def test_predict_rechaza_valores_invalidos(campo, valor):
    datos = {**EJEMPLO, campo: valor}
    assert cliente.post("/predict", json=datos).status_code == 422
