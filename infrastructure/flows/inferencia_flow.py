"""Flow de inferencia por lotes con el modelo `champion`.

Toma un lote de clientes, predice la probabilidad de abandono y guarda el
resultado en CSV y en MLflow.

Importante: no hay una fuente de clientes nuevos, así que el lote se simula con
una muestra del mismo dataset de entrenamiento. Sirve para demostrar el flujo
(carga del champion, predicción, registro), pero esas predicciones NO miden el
desempeño real del modelo: varios de esos clientes ya los vio al entrenar. En
producción, `tarea_obtener_lote` debe leer clientes nuevos (base de datos, API,
archivo diario). El run queda marcado con el tag `origen_lote`.

Ejecución desde la raíz del proyecto:
    poetry run python -m infrastructure.flows.inferencia_flow
"""
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from configs import cargar_config, ruta_proyecto
from domain.modelo import preparar_entrada
from scripts.load_data import cargar_datos_churn

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))


@task(name="cargar_champion", cache_policy=NO_CACHE)
def tarea_cargar_champion(config: dict):
    nombre_modelo = config["registro"]["nombre_modelo"]
    try:
        modelo = mlflow.sklearn.load_model(f"models:/{nombre_modelo}@champion")
        version = MlflowClient().get_model_version_by_alias(nombre_modelo, "champion")
    except Exception as e:
        raise RuntimeError(
            f"No se pudo cargar '{nombre_modelo}@champion'. "
            f"Ejecuta primero el flow de entrenamiento. Detalle: {e}"
        ) from e
    return modelo, version.version, version.run_id


@task(name="obtener_lote", cache_policy=NO_CACHE)
def tarea_obtener_lote(config: dict):
    """Simula la llegada de clientes nuevos con una muestra aleatoria del dataset.

    Reemplazar por la lectura de clientes reales en producción (ver docstring del módulo).
    """
    df = cargar_datos_churn(config=config)
    lote = df.sample(n=min(config["inferencia"]["tamano_lote"], len(df)))
    # En producción no se conoce la etiqueta real: se elimina del lote.
    return lote.drop(columns=[config["datos"]["objetivo"]], errors="ignore")


@task(name="predecir_y_guardar", cache_policy=NO_CACHE)
def tarea_predecir_y_guardar(modelo, lote, version, run_id_modelo, config: dict) -> str:
    umbral = config["metricas"]["umbral"]
    probabilidades = modelo.predict_proba(preparar_entrada(modelo, lote))[:, 1]

    resultados = lote.copy()
    resultados["probabilidad_churn"] = probabilidades.round(4)
    resultados["prediccion"] = (probabilidades >= umbral).astype(int)

    carpeta = ruta_proyecto(config["inferencia"]["carpeta_salida"])
    carpeta.mkdir(parents=True, exist_ok=True)
    marca = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    archivo = carpeta / f"prediccion_{marca}.csv"
    resultados.to_csv(archivo, index=False)
    print(f"Predicciones guardadas en: {archivo}")

    mlflow.set_experiment(config["proyecto"]["experimento_inferencia"])
    with mlflow.start_run(run_name=f"inferencia-{marca}"):
        mlflow.set_tags({
            "fase": "inferencia",
            "modelo_nombre": config["registro"]["nombre_modelo"],
            "modelo_version": str(version),
            "modelo_run_id": str(run_id_modelo),
            "origen_lote": "simulado_desde_dataset_entrenamiento",
        })
        mlflow.log_metrics({
            "filas_predichas": len(resultados),
            "probabilidad_media": float(probabilidades.mean()),
            "tasa_churn_predicha": float(resultados["prediccion"].mean()),
        })
        mlflow.log_artifact(str(archivo))

    return str(archivo)


@flow(name="inferencia-churn", log_prints=True)
def inferencia_flow():
    config = cargar_config()
    modelo, version, run_id = tarea_cargar_champion(config)
    lote = tarea_obtener_lote(config)
    return tarea_predecir_y_guardar(modelo, lote, version, run_id, config)


if __name__ == "__main__":
    inferencia_flow()
