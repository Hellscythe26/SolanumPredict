import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def crear_histograma(df: pd.DataFrame, titulo: str) -> go.Figure:
    """Crea un histograma de distribución para el rendimiento predicho."""
    fig = px.histogram(
        df,
        x="Rendimiento_Predicho",
        title=titulo,
        labels={"Rendimiento_Predicho": "Rendimiento Total", "count": "Frecuencia"},
        color_discrete_sequence=["#2E7D32"],
        nbins=20,
    )
    fig.update_layout(
        title={"x": 0.5, "xanchor": "center"},
        yaxis_title="Número de Plantas",
        bargap=0.05,
    )
    return fig

def crear_grafica_ranking(df_ranking: pd.DataFrame) -> go.Figure:
    """Crea una gráfica de líneas para visualizar el ranking de genotipos."""
    fig = px.line(
        df_ranking,
        x="Genotipo",
        y="Rendimiento Promedio",
        markers=True,
        template="plotly_dark",
        title="Tendencia de Rendimiento por Genotipo",
    )
    fig.update_traces(line_color="#2ECC71", marker=dict(size=10, color="#27AE60"))
    fig.update_layout(
        margin=dict(t=50, b=20, l=40, r=20),
        height=400,
        xaxis_tickangle=-45,
    )
    return fig

def crear_boxplot(df_completo: pd.DataFrame, seleccion: str = "VER TODOS") -> go.Figure:
    """Crea una cuadrícula de diagramas de caja para comparar la estabilidad entre genotipos."""
    genotipos = sorted(df_completo["genotipo"].unique().tolist())
    num_genos = len(genotipos)
    cols = 2
    filas = (num_genos // cols) + (num_genos % cols)

    fig = make_subplots(
        rows=filas,
        cols=cols,
        subplot_titles=[f"<b>{g}</b>" for g in genotipos],
        vertical_spacing=0.04,
        horizontal_spacing=0.1,
    )

    for i, geno in enumerate(genotipos):
        row = (i // cols) + 1
        col = (i % cols) + 1
        df_geno = df_completo[df_completo["genotipo"] == geno]

        v_max = df_geno["Rendimiento_Predicho"].max()
        v_med = df_geno["Rendimiento_Predicho"].median()
        v_min = df_geno["Rendimiento_Predicho"].min()

        color = "#E74C3C" if geno == seleccion else "#3498DB"

        fig.add_trace(
            go.Box(
                y=df_geno["Rendimiento_Predicho"],
                name="",
                marker_color=color,
                boxpoints="outliers",
                line_width=2,
                fillcolor=color,
                opacity=0.7,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )

        fig.add_annotation(
            dict(
                x=0.5,
                y=-0.15,
                showarrow=False,
                text=f"Máx: {v_max:.2f} | Mediana: {v_med:.2f} | Mín: {v_min:.2f}",
                xref=f"x{i + 1 if i > 0 else ''} domain",
                yref=f"y{i + 1 if i > 0 else ''} domain",
                font=dict(size=14, color="white"),
                align="center",
            )
        )

    fig.update_layout(
        height=filas * 380,
        template="plotly_dark",
        showlegend=False,
        margin=dict(t=80, b=100, l=80, r=40),
    )

    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(title_text="Rendimiento", gridcolor="#444")

    return fig