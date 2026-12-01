"""Flow de entrenamiento: entrena cada candidato × conjunto de features,
registra los runs en MLflow y promueve al mejor como `champion` si mejora.

Ejecución desde la raíz del proyecto:
    poetry run python -m infrastructure.flows.entrenamiento_flow
"""
import os
import sys
from pathlib import Path

# Permite ejecutar el archivo directamente (python infrastructure/flows/...)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from configs import cargar_config
from domain.modelo import construir_pipeline, dividir_datos, evaluar_modelo, seleccionar_features
from scripts.load_data import cargar_datos_churn

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))


@task(name="cargar_datos", cache_policy=NO_CACHE)
def tarea_cargar_datos(config: dict):
    return cargar_datos_churn(config=config)


@task(name="entrenar_y_registrar", cache_policy=NO_CACHE)
def tarea_entrenar_y_registrar(df, candidato: dict, feature_config: dict, config: dict) -> dict:
    """Entrena un candidato con un conjunto de features y lo registra en MLflow."""
    mlflow.set_experiment(config["proyecto"]["experimento_entrenamiento"])

    datos = config["datos"]
    semilla = config["modelo"]["semilla"]
    tipo_modelo = candidato["tipo"]
    parametros = candidato.get("parametros", {}) or {}
    nombre_features = feature_config["nombre"]

    X = seleccionar_features(
        df,
        columnas=feature_config["columnas"],
        columnas_excluidas=datos["columnas_excluidas"],
        objetivo=datos["objetivo"],
    )
    y = df[datos["objetivo"]]
    X_train, X_test, y_train, y_test = dividir_datos(
        X, y, test_size=config["modelo"]["test_size"], semilla=semilla
    )

    run_name = f"{candidato['nombre_run']}-{nombre_features.lower()}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"fase": "entrenamiento", "modelo": tipo_modelo, "features": nombre_features})
        mlflow.log_params({
            "modelo": tipo_modelo,
            "features": nombre_features,
            "n_features": X.shape[1],
            "semilla": semilla,
            "test_size": config["modelo"]["test_size"],
            **parametros,
        })

        pipeline = construir_pipeline(tipo_modelo, parametros, X_train, semilla=semilla)
        pipeline.fit(X_train, y_train)

        metricas = evaluar_modelo(pipeline, X_test, y_test, umbral=config["metricas"]["umbral"])
        mlflow.log_metrics(metricas)

        firma = infer_signature(X_train, pipeline.predict(X_train))
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="modelo",
            signature=firma,
            input_example=X_train.head(3),
            serialization_format="cloudpickle",
        )

    print(f"{run_name}: AUC={metricas['auc']:.4f}  F1={metricas['f1']:.4f}")
    return {
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
        "auc": metricas["auc"],
        "modelo": tipo_modelo,
        "features": nombre_features,
    }


@task(name="promover_si_mejora", cache_policy=NO_CACHE)
def tarea_promover_si_mejora(resultados: list[dict], config: dict) -> str | None:
    """Registra al mejor candidato y le asigna el alias `champion` si supera
    el umbral mínimo y al champion vigente."""
    client = MlflowClient()
    nombre_modelo = config["registro"]["nombre_modelo"]
    umbral_auc = config["registro"]["umbral_auc"]

    mejor = max(resultados, key=lambda r: r["auc"])
    print(f"Mejor candidato: {mejor['modelo']} ({mejor['features']}) AUC={mejor['auc']:.4f}")

    if mejor["auc"] < umbral_auc:
        print(f"AUC por debajo del umbral mínimo ({umbral_auc}). No se promueve.")
        return None

    auc_champion = None
    try:
        version_champion = client.get_model_version_by_alias(nombre_modelo, "champion")
        auc_champion = client.get_run(version_champion.run_id).data.metrics.get("auc")
        print(f"Champion vigente: versión {version_champion.version}, AUC={auc_champion:.4f}")
    except Exception:
        print("No hay champion registrado; este será el primero.")

    if auc_champion is not None and mejor["auc"] <= auc_champion:
        print("No supera al champion vigente. El alias no cambia.")
        return None

    version = mlflow.register_model(mejor["model_uri"], nombre_modelo)
    client.set_registered_model_alias(nombre_modelo, "champion", version.version)
    for clave, valor in {
        "estado": "aprobado",
        "modelo": mejor["modelo"],
        "features": mejor["features"],
        "auc": f"{mejor['auc']:.4f}",
    }.items():
        client.set_model_version_tag(nombre_modelo, version.version, clave, valor)

    print(f"Versión {version.version} promovida como CHAMPION.")
    return version.version


@flow(name="entrenamiento-churn", log_prints=True)
def entrenamiento_flow():
    config = cargar_config()
    df = tarea_cargar_datos(config)

    resultados = [
        tarea_entrenar_y_registrar(df, candidato, feature_config, config)
        for candidato in config["modelo"]["candidatos"]
        for feature_config in config["features"]
    ]
    return tarea_promover_si_mejora(resultados, config)


if __name__ == "__main__":
    entrenamiento_flow()
