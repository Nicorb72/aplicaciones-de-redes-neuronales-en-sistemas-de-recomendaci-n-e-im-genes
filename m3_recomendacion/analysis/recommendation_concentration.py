"""Módulo 3: cobertura, popularidad y concentración de recomendaciones.

Analiza las recomendaciones top-3 del modelo neuronal C5 para usuarios
presentes en entrenamiento. La popularidad se calcula exclusivamente con
interacciones positivas de train.csv; test.csv y cold_test.csv no se usan.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from m3_recomendacion.experiments.train import NeuralRecommendationSystem


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "m3_recomendacion" / "processed"
RAW = ROOT / "data" / "m3_recomendacion" / "raw"
FIGURES = ROOT / "reports" / "figures" / "m3"


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(PROCESSED / "train.csv")
    val = pd.read_csv(PROCESSED / "val.csv")
    catalogo = pd.read_csv(PROCESSED / "catalogo_destinos.csv")
    usuarios = pd.read_csv(RAW / "Final_Updated_Expanded_Users.csv")

    # Configuración C5 seleccionada con validación; no se utiliza test.
    modelo = NeuralRecommendationSystem(
        embedding_dim=8,
        hidden_dim=16,
        dropout=0.1,
        lr=0.001,
        epochs=100,
        seed=42,
        patience=15,
        negative_ratio=None,
    )
    modelo.fit(train, catalogo, usuarios, val=val, k=3)

    nombres = dict(zip(catalogo["ItemID"].astype(int), catalogo["Name"]))
    ids = sorted(nombres)
    conteos = {item: 0 for item in ids}
    primeras_posiciones = {item: 0 for item in ids}

    total_recomendaciones = 0
    usuarios_con_recomendaciones = 0

    for user_id in sorted(train["UserID"].astype(int).unique()):
        ranking = modelo.recommend(int(user_id), k=3)
        if ranking:
            usuarios_con_recomendaciones += 1
        for posicion, (item, _score) in enumerate(ranking, start=1):
            item = int(item)
            conteos[item] += 1
            total_recomendaciones += 1
            if posicion == 1:
                primeras_posiciones[item] += 1

    if total_recomendaciones == 0:
        raise ValueError("El modelo no generó recomendaciones para analizar.")

    # Medida de popularidad: frecuencia de interacciones POSITIVAS de entrenamiento.
    # No se utiliza la columna 'Popularity' del catálogo (otra medida distinta).
    positivos = train.loc[train["Positiva"].astype(int) == 1]
    positivos_por_destino = (
        positivos.assign(ItemID=positivos["ItemID"].astype(int))
        .groupby("ItemID")
        .size()
        .reindex(ids, fill_value=0)
    )
    total_positivos = int(positivos_por_destino.sum())
    if total_positivos == 0:
        raise ValueError("No hay interacciones positivas en train.csv.")

    filas = []
    for item in ids:
        apariciones = conteos[item]
        positivos_item = int(positivos_por_destino[item])
        filas.append(
            {
                "ItemID": item,
                "Destino": nombres[item],
                "Apariciones": apariciones,
                "Porcentaje": 100 * apariciones / total_recomendaciones,
                "PrimerasPosiciones": primeras_posiciones[item],
                "PositivosTrain": positivos_item,
                "PopularidadPositivaPct": 100 * positivos_item / total_positivos,
            }
        )

    tabla = (
        pd.DataFrame(filas)
        .sort_values("Apariciones", ascending=False)
        .reset_index(drop=True)
    )
    total_destinos = len(tabla)
    destinos_recomendados = int((tabla["Apariciones"] > 0).sum())
    cobertura = destinos_recomendados / total_destinos

    participaciones = tabla["Apariciones"] / total_recomendaciones
    concentracion_top2 = float(participaciones.head(2).sum())
    hhi = float((participaciones ** 2).sum())
    hhi_uniforme = 1 / total_destinos

    if usuarios_con_recomendaciones:
        primera_posicion = (
            tabla["PrimerasPosiciones"] / usuarios_con_recomendaciones
        )
        hhi_primera_posicion = float((primera_posicion**2).sum())
    else:
        hhi_primera_posicion = float("nan")

    ruta_csv = PROCESSED / "recommendation_concentration.csv"
    tabla.to_csv(ruta_csv, index=False)

    # Figura exigida: exposición del recomendador frente a popularidad
    # observada en entrenamiento, indicando cobertura del catálogo.
    posiciones = np.arange(total_destinos)
    ancho = 0.38
    fig, ax = plt.subplots(figsize=(11, 6))

    barras_rec = ax.bar(
        posiciones - ancho / 2,
        tabla["Porcentaje"],
        width=ancho,
        color="#A8C9DD",
        edgecolor="#456B83",
        label="Participación en recomendaciones top-3",
    )
    barras_pop = ax.bar(
        posiciones + ancho / 2,
        tabla["PopularidadPositivaPct"],
        width=ancho,
        color="#E9B77E",
        edgecolor="#996739",
        label="Participación en positivos de train",
    )

    for barras in (barras_rec, barras_pop):
        for barra in barras:
            altura = barra.get_height()
            ax.annotate(
                f"{altura:.1f}%",
                (barra.get_x() + barra.get_width() / 2, altura),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.axhline(
        100 / total_destinos,
        color="#B4533D",
        linestyle="--",
        linewidth=1.4,
        label="Distribución uniforme de referencia",
    )
    ax.set_xticks(posiciones, tabla["Destino"], rotation=17, ha="right")
    ax.set_ylabel("Participación (%)")
    ax.set_xlabel("Destino turístico")
    ax.set_title("Cobertura y concentración de recomendaciones frente a popularidad")
    ax.text(
        0.01,
        0.98,
        (
            f"Cobertura: {destinos_recomendados}/{total_destinos} destinos "
            f"({cobertura:.0%}) | HHI recomendaciones: {hhi:.4f}"
        ),
        transform=ax.transAxes,
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
    )
    ax.set_ylim(0, max(tabla["Porcentaje"].max(), tabla["PopularidadPositivaPct"].max()) * 1.24)
    ax.legend(loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()

    ruta_figura = FIGURES / "fig_m3_08_concentracion_recomendaciones.png"
    fig.savefig(ruta_figura, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\n" + "=" * 60)
    print("CONCENTRACIÓN DE RECOMENDACIONES Y POPULARIDAD")
    print("=" * 60)
    print("Usuarios de entrenamiento:", train["UserID"].nunique())
    print("Usuarios con al menos una recomendación:", usuarios_con_recomendaciones)
    print("Total de recomendaciones emitidas:", total_recomendaciones)
    print("Interacciones positivas de entrenamiento:", total_positivos)
    print("\nResultados por destino:")
    print(tabla.round(4).to_string(index=False))
    print("\nINDICADORES")
    print(f"Cobertura del catálogo: {cobertura:.4f}")
    print(f"Participación de los dos destinos principales: {concentracion_top2:.4f}")
    print(f"HHI de recomendaciones: {hhi:.4f}")
    print(f"HHI de primeras posiciones: {hhi_primera_posicion:.4f}")
    print(f"HHI uniforme de referencia: {hhi_uniforme:.4f}")
    print("\nCSV guardado en:", ruta_csv)
    print("Figura guardada en:", ruta_figura)
    print("Nota: popularidad = proporción de interacciones positivas de train; no es")
    print("la puntuación 'Popularity' del catálogo. No se utilizan datos de test.")


if __name__ == "__main__":
    main()
