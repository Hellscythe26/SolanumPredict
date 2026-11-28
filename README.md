# SolanumPredict
**Link de acceso:** https://solanumpredict.streamlit.app/

Aplicación web interactiva desarrollada en **Python** y **Streamlit** para la estimación y análisis del rendimiento total por planta en **20 genotipos de papa** (*Solanum tuberosum*), utilizando un modelo de **Perceptrón Multicapa (`MLP`)** con codificación **One-Hot Encoding (`OHE`)**.

> **Nota sobre los datos:** Para facilitar la demostración técnica y la evaluación de la plataforma, el repositorio incluye un conjunto de datos de prueba (`data/Datos_Prueba.xlsx`) que no corresponde a registros reales confidenciales.

---

## Descripción General

**SolanumPredict** permite explorar variables de entrada, consultar el desempeño técnico del modelo entrenado y generar predicciones de rendimiento por planta. La interfaz ofrece filtros por genotipo, métricas estadísticas descriptivas, ranking comparativo, análisis de dispersión/estabilidad y exportación de resultados a Excel (`.xlsx`).

---

## Metodología de Trabajo

El desarrollo del proyecto se fundamentó en un marco híbrido que integra dos enfoques complementarios:

1. **KDD (*Knowledge Discovery in Databases*):** Proporcionó la estructura macro del proceso de ciencia de datos a través de sus **5 actividades fundamentales**:
   * **Selección:** Definición de variables relevantes y consolidación de los 20 genotipos evaluados.
   * **Preprocesamiento:** Limpieza de registros, tratamiento de valores atípicos y validación de integridad.
   * **Transformación:** Codificación categórica mediante *One-Hot Encoding* (`OHE`) sobre la variable `genotipo` y escalado numérico de características.
   * **Minería de Datos:** Entrenamiento, ajuste de hiperparámetros y validación del modelo regresor basado en redes neuronales (`MLP`).
   * **Interpretación y Evaluación:** Análisis de métricas de error (`RMSE`, `MAE`, `R²`) y despliegue visual de resultados para la toma de decisiones.

2. **DDS (*Data-Driven Scrum*):** Permitió ejecutar las actividades definidas por KDD de forma **iterativa, incremental y experimental**, organizando el trabajo en ciclos cortos orientados por hipótesis y evidencia empírica para refinar tanto el preprocesamiento como la arquitectura del modelo y la interfaz final.

---

## Arquitectura del Modelo Predictivo

El artefacto serializado (`modelo_papa_yield.pkl`) encapsula el flujo de inferencia necesario para garantizar consistencia entre entrenamiento y producción:

* **Algoritmo:** Perceptrón Multicapa (`MLP` Regressor).
* **Codificación de genotipos:** Transformación *One-Hot Encoding* (`pd.get_dummies`) sobre los 20 genotipos de papa, con alineación automática frente al vector de características esperado (`features_final`).
* **Escalado de variables:** Normalización/estandarización mediante el escalador entrenado (`scaler`) antes de la inferencia.
* **Métricas de evaluación:** El modelo reporta en interfaz los indicadores obtenidos durante la fase de prueba (`RMSE`, `MAE` y coeficiente de determinación `R²`).

* **Topología de la red:** Perceptrón Multicapa (`MLP`) configurado con `[2]` capas ocultas (`[16, 8]` neuronas) y función de activación `[ReLU]` sobre el vector de características escalado (variables numéricas + codificación *One-Hot* de los 20 genotipos).

![Arquitectura de SolanumPredict](assets/arquitectura_mlp.png)

---

## Estructura del Proyecto

```text
SolanumPredict/
├── data/
│   └── Datos_Prueba.xlsx       # Dataset de demostración precargado al iniciar la app
├── src/
│   ├── __init__.py             # Inicialización del paquete src
│   ├── processor.py            # Clase PredictorRendimiento, estadísticas, ranking y exportación
│   └── visualizer.py           # Generación de gráficos interactivos con Plotly
├── app.py                      # Interfaz principal y flujo de navegación en Streamlit
├── modelo_papa_yield.pkl       # Modelo MLP entrenado, escalador y metadatos de evaluación
├── requirements.txt            # Dependencias del proyecto
└── README.md                   # Documentación del proyecto
```

## Instalación y Ejecución Local

1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com/Hellscythe26/SolanumPredict.git](https://github.com/Hellscythe26/SolanumPredict.git)
   cd SolanumPredict
   ```

2. **Crear y activar un entorno virtual:**
   ```bash
   python -m venv .venv
   # En Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # En Linux/macOS:
   source .venv/bin/activate
   ```

3. **Instalar las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ejecutar la aplicación:**
   ```bash
   python -m streamlit run app.py
   ```
   *(Alternativa si el comando `streamlit` está directamente en el `PATH`: `streamlit run app.py`)*
