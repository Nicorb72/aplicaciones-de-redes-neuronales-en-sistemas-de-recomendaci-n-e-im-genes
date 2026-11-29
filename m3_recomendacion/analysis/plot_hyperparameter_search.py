"""Visualiza la busqueda de hiperparametros ya realizada en el Modulo 3.

Ejecutar desde la raiz del repositorio:
    python -m m3_recomendacion.analysis.plot_hyperparameter_search

No entrena modelos ni modifica los CSV de origen.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "m3_recomendacion" / "processed"
FIGURES = ROOT / "reports" / "figures" / "m3"
OUTPUT = FIGURES / "fig_m3_16_busqueda_hiperparametros.png"


def cargar_resultados(filename, columnas):
    ruta = PROCESSED / filename
    if not ruta.is_file():
        raise FileNotFoundError(f"No existe el archivo requerido: {ruta}")
    datos = pd.read_csv(ruta)
    faltantes = set(columnas) - set(datos.columns)
    if faltantes:
        raise ValueError(f"Columnas ausentes en {filename}: {sorted(faltantes)}")
    if datos.empty or datos["NDCG"].isna().any():
        raise ValueError(f"Sin resultados validos en {filename}")
    return datos.sort_values(["NDCG", "Configuracion"], ascending=[True, False]).reset_index(drop=True)


def graficar():
    neural = cargar_resultados(
        "search_neural.csv",
        ["Configuracion", "EmbeddingDim", "HiddenDim", "Dropout", "LearningRate", "NDCG", "Seed", "TiempoSegundos"],
    )
    colaborativo = cargar_resultados(
        "search_collaborative.csv",
        ["Configuracion", "Factors", "LearningRate", "WeightDecay", "Epochs", "NDCG", "Seed", "TiempoSegundos"],
    )

    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5), constrained_layout=True)
    config = [
        (axes[0], neural, "Red neuronal C5 y alternativas", lambda r: f"C{int(r.Configuracion)} · emb={int(r.EmbeddingDim)}, h={int(r.HiddenDim)}, drop={r.Dropout:g}"),
        (axes[1], colaborativo, "Filtrado colaborativo", lambda r: f"C{int(r.Configuracion)} · f={int(r.Factors)}, lr={r.LearningRate:g}, wd={r.WeightDecay:g}"),
    ]
    for ax, data, titulo, etiqueta in config:
        labels = [etiqueta(row) for row in data.itertuples(index=False)]
        y = range(len(data))
        ax.barh(y, data["NDCG"], color="#6489ac")
        ax.set_yticks(list(y), labels=labels)
        ax.set_xlim(0, 0.90)
        ax.set_xlabel("NDCG@3 en validacion")
        ax.set_title(f"{titulo} (n={len(data)} configuraciones)")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        for pos, val in enumerate(data["NDCG"]):
            ax.text(val + 0.009, pos, f"{val:.4f}", va="center", fontsize=9)
        ax.barh([len(data) - 1], [float(data["NDCG"].iloc[-1])], color="#2e7d6e")

    fig.suptitle("Busqueda de hiperparametros del Modulo 3", fontsize=17, fontweight="bold")
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=220, bbox_inches="tight")
    plt.close(fig)

    for nombre, data in [("Neuronal", neural), ("Colaborativo", colaborativo)]:
        mejor = data.iloc[-1]
        print(f"{nombre}: {len(data)} configuraciones, mejor C{int(mejor['Configuracion'])}, "
              f"NDCG@3={mejor['NDCG']:.4f}, tiempo acumulado={data['TiempoSegundos'].sum():.2f} s")
    print(f"Figura guardada: {OUTPUT}")


if __name__ == "__main__":
    graficar()
