from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

from src.processor import (
    PredictorRendimiento,
    exportar_resultados_excel,
    obtener_analisis_entrada,
    obtener_estadisticas_prediccion,
    obtener_mejores_plantas,
    obtener_ranking_genotipos,
)
from src.visualizer import crear_boxplot, crear_grafica_ranking, crear_histograma

RUTA_BASE = Path(__file__).resolve().parent
RUTA_MODELO = RUTA_BASE / "modelo_papa_yield.pkl"
RUTA_DATASET_PRUEBA = RUTA_BASE / "data" / "Datos_Prueba.xlsx"

st.set_page_config(page_title="SolanumPredict", layout="wide")

@st.cache_resource
def cargar_predictor() -> PredictorRendimiento:
    """Carga el archivo serializado del modelo e instancia el predictor."""
    recursos = joblib.load(RUTA_MODELO)
    return PredictorRendimiento(recursos)

@st.cache_data
def cargar_dataset_inicial() -> pd.DataFrame:
    """Carga automáticamente el conjunto de datos de prueba incluido en el proyecto."""
    return pd.read_excel(RUTA_DATASET_PRUEBA)

def renderizar_tab_entrada(df_base: pd.DataFrame) -> None:
    """Renderiza la pestaña de exploración estadística de variables de entrada."""
    st.subheader("Análisis Estadístico (Variables de Entrada)")
    stats_es = obtener_analisis_entrada(df_base)
    st.dataframe(stats_es, use_container_width=True)

def renderizar_tab_modelo(predictor: PredictorRendimiento) -> None:
    """Renderiza la pestaña con las métricas de evaluación del modelo MLP."""
    st.subheader("Rendimiento Técnico del Modelo MLP")
    metricas = predictor.metricas

    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE", f"{metricas['RMSE']:.4f}")
    c2.metric("MAE", f"{metricas['MAE']:.4f}")
    c3.metric("Puntuación R²", f"{metricas['R2']:.4f}")

    st.info("Nota: Estas métricas corresponden al rendimiento obtenido durante la fase de pruebas del entrenamiento.")

def renderizar_tab_prediccion(df_base: pd.DataFrame, predictor: PredictorRendimiento, clave_dataset: str) -> None:
    """Renderiza la pestaña de ejecución, filtrado y visualización de predicciones."""
    if st.session_state.get("dataset_activo") != clave_dataset:
        st.session_state["dataset_activo"] = clave_dataset
        st.session_state.pop("df_resultado", None)

    if st.button("Ejecutar Modelo Predictivo"):
        st.session_state["df_resultado"] = predictor.predecir(df_base)
        st.success("¡Predicciones generadas con éxito!")

    if "df_resultado" not in st.session_state:
        return

    df_res = st.session_state["df_resultado"]

    st.sidebar.header("Filtros")
    opciones = ["VER TODOS"] + sorted(df_res["genotipo"].unique().tolist())
    seleccion = st.sidebar.selectbox("Seleccionar Genotipo:", opciones)

    df_final = df_res if seleccion == "VER TODOS" else df_res[df_res["genotipo"] == seleccion].copy()

    resumen = obtener_estadisticas_prediccion(df_final)
    st.markdown(f"### Resultados para: **{seleccion}**")

    cols = st.columns(5)
    cols[0].metric("Promedio", f"{resumen['promedio']:.2f}")
    cols[1].metric("Máximo", f"{resumen['max']:.2f}")
    cols[2].metric("Mínimo", f"{resumen['min']:.2f}")
    cols[3].metric("Desviación", f"{resumen['std']:.2f}")
    cols[4].metric("Muestras", resumen["conteo"])

    g_izq, g_der = st.columns([2, 1])
    with g_izq:
        st.plotly_chart(
            crear_histograma(df_final, f"Distribución - {seleccion}"),
            use_container_width=True,
            key="histograma_rendimiento",
        )
    with g_der:
        st.subheader("Mejores 10 Plantas")
        st.dataframe(obtener_mejores_plantas(df_final), hide_index=True, use_container_width=True)

    st.divider()
    st.subheader("Ranking de Genotipos (Mejor Rendimiento)")

    df_ranking = obtener_ranking_genotipos(df_res)
    col_tabla, col_grafica = st.columns([1, 1.5])

    with col_tabla:
        st.dataframe(df_ranking, hide_index=True, use_container_width=True, height=400)

    with col_grafica:
        st.plotly_chart(crear_grafica_ranking(df_ranking), use_container_width=True)

    with st.container():
        mejor_geno = df_ranking.iloc[0]["Genotipo"]
        mejor_val = df_ranking.iloc[0]["Rendimiento Promedio"]
        st.success(f"**Análisis de Éxito:** El genotipo con mayor rendimiento promedio es **{mejor_geno}** ({mejor_val:.2f}).")
        st.info("Este ranking permite identificar los genotipos con mayor potencial productivo bajo las condiciones climáticas analizadas.")

    st.divider()
    st.subheader("Análisis Global de Estabilidad")
    st.info("Este gráfico permite comparar el rendimiento del genotipo seleccionado frente al resto de la población.")

    st.plotly_chart(
        crear_boxplot(df_res, seleccion),
        use_container_width=True,
        key="boxplot_global",
    )

    excel_bytes = exportar_resultados_excel(df_final)
    st.download_button(
        label="Exportar Resultados a Excel",
        data=excel_bytes,
        file_name=f"predicciones_{seleccion.lower().replace(' ', '_')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

def main() -> None:
    """Punto de entrada principal de la aplicación SolanumPredict."""
    st.title("SolanumPredict")
    st.caption("Predicción de rendimiento total por planta en 20 genotipos de papa mediante Perceptrón Multicapa (MLP) y One-Hot Encoding.")

    predictor = cargar_predictor()

    st.sidebar.header("Fuente de Datos")
    archivo_subido = st.sidebar.file_uploader("Cargar otro Excel (.xlsx) opcional:", type=["xlsx"])

    if archivo_subido is not None:
        df_base = pd.read_excel(archivo_subido)
        clave_dataset = f"custom_{archivo_subido.name}_{archivo_subido.size}"
        st.sidebar.success(f"Usando archivo cargado: {archivo_subido.name}")
    else:
        df_base = cargar_dataset_inicial()
        clave_dataset = "dataset_prueba_default"
        st.sidebar.info("Usando dataset de prueba integrado (Datos_Prueba.xlsx).")

    if "seccion_activa" not in st.session_state:
        st.session_state["seccion_activa"] = "Datos de Entrada"

    seccion = st.radio(
        "Sección",
        options=["Datos de Entrada", "Métricas del Modelo", "Predicciones"],
        horizontal=True,
        key="seccion_activa",
    )

    if seccion == "Datos de Entrada":
        renderizar_tab_entrada(df_base)
    elif seccion == "Métricas del Modelo":
        renderizar_tab_modelo(predictor)
    else:
        renderizar_tab_prediccion(df_base, predictor, clave_dataset)

if __name__ == "__main__":
    main()