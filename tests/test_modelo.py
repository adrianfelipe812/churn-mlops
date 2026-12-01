"""Pruebas de la lógica de dominio y la configuración (sin MLflow ni Prefect)."""
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from configs import cargar_config
from domain.modelo import (
    MODELOS,
    construir_pipeline,
    crear_clasificador,
    dividir_datos,
    evaluar_modelo,
    preparar_entrada,
    seleccionar_features,
)
from scripts.load_data import cargar_datos_churn


@pytest.fixture(scope="module")
def config():
    return cargar_config()


@pytest.fixture(scope="module")
def df(config):
    return cargar_datos_churn(config=config)


def test_config_tipos_de_modelo_validos(config):
    for candidato in config["modelo"]["candidatos"]:
        assert candidato["tipo"] in MODELOS, f"Tipo no soportado: {candidato['tipo']}"


@pytest.mark.parametrize("tipo, clase", [
    ("logistic_regression", LogisticRegression),
    ("random_forest", RandomForestClassifier),
    ("gradient_boosting", GradientBoostingClassifier),
])
def test_crear_clasificador_respeta_tipo_y_parametros(tipo, clase):
    clf = crear_clasificador(tipo, {"max_iter": 500} if tipo == "logistic_regression" else {}, semilla=7)
    assert isinstance(clf, clase)
    assert clf.random_state == 7
    if tipo == "logistic_regression":
        assert clf.max_iter == 500


def test_crear_clasificador_tipo_desconocido():
    with pytest.raises(ValueError):
        crear_clasificador("kmeans")


def test_features_excluyen_ids_objetivo_y_fuga(df, config):
    X = seleccionar_features(df, "ALL", config["datos"]["columnas_excluidas"])
    for columna in ["RowNumber", "CustomerId", "Surname", "Exited", "Complain"]:
        assert columna not in X.columns


def test_features_numericas(df, config):
    X = seleccionar_features(df, "NUMERIC", config["datos"]["columnas_excluidas"])
    assert all(pd.api.types.is_numeric_dtype(t) for t in X.dtypes)
    assert "Geography" not in X.columns


def test_features_lista_personalizada(df):
    X = seleccionar_features(df, ["Age", "Balance"])
    assert list(X.columns) == ["Age", "Balance"]
    with pytest.raises(ValueError):
        seleccionar_features(df, ["Complain"])


def test_division_estratificada(df, config):
    X = seleccionar_features(df, "ALL", config["datos"]["columnas_excluidas"])
    _, _, y_train, y_test = dividir_datos(X, df["Exited"], test_size=0.2, semilla=42)
    assert abs(y_train.mean() - y_test.mean()) < 0.01


@pytest.mark.parametrize("columnas", ["ALL", "NUMERIC"])
def test_pipeline_entrena_y_evalua(df, config, columnas):
    X = seleccionar_features(df, columnas, config["datos"]["columnas_excluidas"])
    X_train, X_test, y_train, y_test = dividir_datos(X, df["Exited"], semilla=42)
    pipeline = construir_pipeline("logistic_regression", {"max_iter": 1000}, X_train, semilla=42)
    pipeline.fit(X_train, y_train)

    metricas = evaluar_modelo(pipeline, X_test, y_test)
    assert set(metricas) == {"auc", "f1", "precision", "recall", "accuracy"}
    # Sin la columna con fuga el AUC debe ser razonable pero no casi perfecto.
    assert 0.6 < metricas["auc"] < 0.95


def test_preparar_entrada_ignora_columnas_extra(df, config):
    X = seleccionar_features(df, "NUMERIC", config["datos"]["columnas_excluidas"])
    pipeline = construir_pipeline("logistic_regression", {"max_iter": 1000}, X, semilla=42)
    pipeline.fit(X, df["Exited"])

    entrada = preparar_entrada(pipeline, df.head(5))
    assert list(entrada.columns) == list(X.columns)
    assert pipeline.predict_proba(entrada).shape == (5, 2)
