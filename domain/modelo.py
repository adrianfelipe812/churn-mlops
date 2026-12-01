"""Lógica de dominio: selección de features, pipeline, partición y métricas.

No depende de MLflow ni de Prefect, así que se puede probar con pytest sin
levantar servicios.
"""
import inspect

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Nombres de tipo usados en configs/config.yaml -> clase de scikit-learn
MODELOS = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}

COLUMNAS_EXCLUIDAS_POR_DEFECTO = ["RowNumber", "CustomerId", "Surname", "Complain"]


def seleccionar_features(
    df: pd.DataFrame,
    columnas: str | list = "ALL",
    columnas_excluidas: list | None = None,
    objetivo: str = "Exited",
) -> pd.DataFrame:
    """Devuelve las columnas de entrada del modelo.

    `columnas` puede ser "ALL", "NUMERIC" o una lista explícita de columnas.
    """
    excluidas = list(columnas_excluidas or COLUMNAS_EXCLUIDAS_POR_DEFECTO) + [objetivo]
    df_feat = df.drop(columns=[c for c in excluidas if c in df.columns])

    if columnas == "ALL":
        return df_feat
    if columnas == "NUMERIC":
        return df_feat.select_dtypes(include=[np.number])
    if isinstance(columnas, list):
        faltantes = [c for c in columnas if c not in df_feat.columns]
        if faltantes:
            raise ValueError(f"Columnas no disponibles como features: {faltantes}")
        return df_feat[columnas]

    raise ValueError(f"Valor de 'columnas' no válido: {columnas!r}")


def dividir_datos(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, semilla: int = 42):
    """Partición train/test estratificada (la clase positiva es ~20 %)."""
    return train_test_split(X, y, test_size=test_size, random_state=semilla, stratify=y)


def crear_clasificador(tipo_modelo: str, parametros: dict | None = None, semilla: int | None = None):
    """Instancia el clasificador indicado; falla si el tipo no existe."""
    if tipo_modelo not in MODELOS:
        raise ValueError(f"Tipo de modelo desconocido: {tipo_modelo!r}. Opciones: {sorted(MODELOS)}")

    clase = MODELOS[tipo_modelo]
    parametros = dict(parametros or {})
    if semilla is not None and "random_state" in inspect.signature(clase).parameters:
        parametros.setdefault("random_state", semilla)
    return clase(**parametros)


def construir_pipeline(
    tipo_modelo: str, parametros: dict | None, X_train: pd.DataFrame, semilla: int | None = None
) -> Pipeline:
    """Pipeline de preprocesamiento (imputación, escalado, one-hot) + clasificador."""
    numericas = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categoricas = X_train.select_dtypes(exclude=[np.number]).columns.tolist()

    transformador_num = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    transformador_cat = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformadores = [("num", transformador_num, numericas)]
    if categoricas:
        transformadores.append(("cat", transformador_cat, categoricas))

    return Pipeline(steps=[
        ("preprocessor", ColumnTransformer(transformers=transformadores)),
        ("classifier", crear_clasificador(tipo_modelo, parametros, semilla)),
    ])


def evaluar_modelo(pipeline, X_test, y_test, umbral: float = 0.5) -> dict:
    """Métricas principales sobre el conjunto de prueba."""
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= umbral).astype(int)

    return {
        "auc": float(roc_auc_score(y_test, y_prob)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
    }


def preparar_entrada(modelo, df: pd.DataFrame) -> pd.DataFrame:
    """Deja solo las columnas con las que se entrenó el modelo, en su orden."""
    columnas = list(getattr(modelo, "feature_names_in_", df.columns))
    faltantes = [c for c in columnas if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan columnas para predecir: {faltantes}")
    return df[columnas]
