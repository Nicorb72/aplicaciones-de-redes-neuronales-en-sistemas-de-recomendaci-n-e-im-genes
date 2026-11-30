"""Pronóstico y escenarios operativos por ruta."""

import altair as alt
import streamlit as st


def grafico_demanda(tabla):
    base = alt.Chart(tabla).encode(x=alt.X("fecha:T", title="Día"))
    banda = base.mark_area(color="#14a89d", opacity=0.20).encode(
        y=alt.Y("pronostico:Q", title="Pasajeros"),
        y2=alt.Y2("p90"),
        tooltip=[
            alt.Tooltip("fecha:T", title="Día", format="%d/%m/%Y"),
            alt.Tooltip("pronostico:Q", title="Media", format=".0f"),
            alt.Tooltip("p90:Q", title="P90", format=".0f"),
        ],
    )
    etiquetas = {"pronostico": "Media pronosticada", "p90": "P90"}
    colores = ["#176653", "#1b9c90"]
    if tabla["real"].notna().any():
        etiquetas["real"] = "Demanda observada"
        colores.append("#243047")
    series = list(etiquetas.values())
    lineas = alt.Chart(tabla.rename(columns=etiquetas)).transform_fold(
        series, as_=["serie", "pasajeros"]
    ).mark_line().encode(
        x=alt.X("fecha:T", title="Día"),
        y=alt.Y("pasajeros:Q", title="Pasajeros"),
        color=alt.Color(
            "serie:N",
            title=None,
            scale=alt.Scale(domain=series, range=colores),
            legend=alt.Legend(orient="top"),
        ),
    )
    return (banda + lineas).properties(height=320)


def mostrar():
    st.title("Demanda y flota")
    st.write("Consulta los pasajeros esperados y los recursos requeridos para los próximos 30 días del horizonte.")
    from app.services.forecast_service import escenario, rutas

    catalogo = rutas().set_index("ruta_id")
    if catalogo.empty:
        st.info("El módulo de demanda no tiene rutas disponibles.")
        return

    ruta = st.selectbox("Ruta", catalogo.index.tolist(), format_func=lambda id_: catalogo.at[id_, "nombre"])
    with st.spinner("Calculando el pronóstico y el plan operativo…"):
        tabla_base, referencia = escenario(ruta)
        ocupacion_base = float(referencia["parametros_operacion"]["target_occupancy"])
        izquierda, derecha = st.columns(2)
        ocupacion = izquierda.slider(
            "Ocupación objetivo (%)", 1.0, 100.0, round(100 * ocupacion_base, 2), 0.1, format="%.1f %%"
        )
        politica = derecha.selectbox("Demanda usada para planear", ["P90", "Media pronosticada"])
        cuantil = 0.9 if politica == "P90" else None
        if cuantil == 0.9 and abs(ocupacion / 100 - ocupacion_base) < 1e-8:
            tabla, resumen = tabla_base, referencia
        else:
            tabla, resumen = escenario(ruta, cuantil, ocupacion / 100)

    st.caption(
        f"Origen del horizonte: {resumen['origen']} · Último dato disponible: {resumen['ultimo_dato']} "
        f"· Modelo utilizado: {resumen['modelo']}"
    )
    for aviso in resumen.get("advertencias", []):
        st.warning(aviso)

    total_despachos = int(tabla["despachos"].sum())
    despachos_base = int(tabla_base["despachos"].sum())
    flota = resumen["flota_corredor"]
    conductores = resumen["plantilla_conductores"]
    a, b, c = st.columns(3)
    a.metric("Despachos de la ruta", total_despachos, f"{total_despachos - despachos_base:+d}", delta_color="off")
    b.metric("Flota del corredor", flota, f"{flota - referencia['flota_corredor']:+d}", delta_color="off")
    c.metric(
        "Plantilla de conductores",
        conductores,
        f"{conductores - referencia['plantilla_conductores']:+d}",
        delta_color="off",
    )
    st.caption(f"Cambios frente al escenario base: P90 con ocupación del {ocupacion_base:.1%}.")

    st.subheader("Pronóstico de pasajeros")
    st.altair_chart(grafico_demanda(tabla), use_container_width=True)
    st.caption("La zona sombreada muestra la separación entre la media y el P90, el percentil 90 de la demanda estimada.")

    st.subheader("Operación día a día")
    st.caption("La flota y los conductores del corredor cubren ambos sentidos. Los despachos corresponden a la ruta elegida.")
    st.line_chart(
        tabla.rename(columns={"vehiculos": "Vehículos", "conductores": "Conductores"}),
        x="fecha",
        y=["Vehículos", "Conductores"],
    )
    columnas = {
        "fecha": "Fecha",
        "pronostico": "Media",
        "p90": "P90",
        "base_plan": "Pasajeros para planear",
        "despachos": "Despachos",
        "vehiculos": "Vehículos",
        "conductores": "Conductores-día",
    }
    detalle = tabla[list(columnas)].rename(columns=columnas)
    detalle[["Media", "P90", "Pasajeros para planear"]] = detalle[["Media", "P90", "Pasajeros para planear"]].round(1)
    st.dataframe(
        detalle,
        hide_index=True,
        use_container_width=True,
        column_config={"Fecha": st.column_config.DateColumn(format="DD/MM/YYYY")},
    )


try:
    mostrar()
except (ImportError, OSError, ValueError, RuntimeError) as error:
    st.error(f"No se pudo consultar el módulo de demanda: {error}")
