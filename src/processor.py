import io
import numpy as np
import pandas as pd

class PredictorRendimiento:
    """Encapsula el modelo MLP, el escalador, las métricas y la lógica de predicción OHE."""

    def __init__(self, recursos: dict):
        """Inicializa el predictor a partir del diccionario serializado del modelo."""
        self.modelo = recursos["model"]
        self.escalador = recursos["scaler"]
        self.columnas_entrenamiento = recursos["features_final"]
        self.metricas = {
            "RMSE": float(recursos.get("rmse", 0.0)),
            "MAE": float(recursos.get("mae", 0.0)),
            "R2": float(recursos.get("r2", 0.0)),
        }

    def predecir(self, df_input: pd.DataFrame) -> pd.DataFrame:
        """Aplica codificación OHE, alinea características y genera las predicciones."""
        df_proc = pd.get_dummies(df_input, columns=["genotipo"])

        for col in self.columnas_entrenamiento:
            if col not in df_proc.columns:
                df_proc[col] = 0

        matriz_caracteristicas = df_proc[self.columnas_entrenamiento]
        df_resultado = df_input.copy()
        df_resultado["Rendimiento_Predicho"] = self.modelo.predict(
            self.escalador.transform(matriz_caracteristicas)
        )
        return df_resultado

def obtener_analisis_entrada(df: pd.DataFrame) -> pd.DataFrame:
    """Genera estadísticas descriptivas en español para las variables numéricas de entrada."""
    df_num = df.select_dtypes(include=[np.number])
    stats = df_num.describe().T
    nombres_espanol = {
        "count": "Conteo",
        "mean": "Promedio",
        "std": "Desv. Estándar",
        "min": "Mínimo",
        "25%": "25%",
        "50%": "Mediana (50%)",
        "75%": "75%",
        "max": "Máximo",
    }
    return stats.rename(columns=nombres_espanol)

def obtener_estadisticas_prediccion(df_filtrado: pd.DataFrame) -> dict:
    """Calcula métricas resumen sobre el conjunto de predicciones filtrado."""
    if df_filtrado.empty:
        return {"promedio": 0.0, "max": 0.0, "min": 0.0, "std": 0.0, "conteo": 0}

    col_pred = "Rendimiento_Predicho"
    return {
        "promedio": float(df_filtrado[col_pred].mean()),
        "max": float(df_filtrado[col_pred].max()),
        "min": float(df_filtrado[col_pred].min()),
        "std": float(df_filtrado[col_pred].std()),
        "conteo": int(len(df_filtrado)),
    }

def obtener_ranking_genotipos(df: pd.DataFrame) -> pd.DataFrame:
    """Genera el ranking de genotipos ordenado por rendimiento promedio predicho."""
    ranking = df.groupby("genotipo")["Rendimiento_Predicho"].mean().reset_index()
    ranking = ranking.sort_values(by="Rendimiento_Predicho", ascending=False)
    ranking.columns = ["Genotipo", "Rendimiento Promedio"]
    return ranking

def obtener_mejores_plantas(df: pd.DataFrame, limite: int = 10) -> pd.DataFrame:
    """Obtiene los registros con mayor rendimiento predicho."""
    return df.nlargest(limite, "Rendimiento_Predicho")[["genotipo", "Rendimiento_Predicho"]]

def exportar_resultados_excel(df: pd.DataFrame) -> bytes:
    """Convierte el DataFrame de resultados en un archivo Excel en memoria."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Predicciones")
    return buffer.getvalue()