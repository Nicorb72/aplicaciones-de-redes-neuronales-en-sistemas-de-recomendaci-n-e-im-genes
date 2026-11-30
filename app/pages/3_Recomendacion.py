"""Recomendaciones para viajeros existentes y perfiles nuevos."""

import streamlit as st


PREFERENCIAS = {
    "Beaches, Historical": "Playas y patrimonio histórico",
    "City, Historical": "Ciudades y patrimonio histórico",
    "Nature, Adventure": "Naturaleza y aventura",
}
TIPOS = {
    "Adventure": "Aventura",
    "Beach": "Playa",
    "City": "Ciudad",
    "Historical": "Histórico",
    "Nature": "Naturaleza",
}


def etiqueta_preferencia(valor):
    return PREFERENCIAS.get(valor, valor)


def mostrar():
    st.title("Destinos recomendados")
    st.write("Explora destinos en India a partir del historial de un viajero o de sus preferencias.")

    from app.services.recsys_service import opciones, recomendar

    usuarios, preferencias, maximo = opciones()
    perfil = st.radio("Tipo de perfil", ["Usuario existente", "Perfil nuevo"], horizontal=True)
    izquierda, derecha = st.columns([2, 1])
    if perfil == "Usuario existente":
        usuario = izquierda.selectbox("Usuario", usuarios, format_func=lambda id_: f"Viajero {id_}")
        preferencia = None
    else:
        usuario = None
        preferencia = izquierda.selectbox("Preferencias de viaje", preferencias, format_func=etiqueta_preferencia)
    k = derecha.slider("Cantidad de destinos", 1, maximo, min(3, maximo))
    with st.spinner("Consultando recomendaciones…"):
        resultado = recomendar(user_id=usuario, preferencias=preferencia, k=k)

    if usuario is not None:
        st.caption(f"Preferencias registradas: {etiqueta_preferencia(resultado['preferencias'])}.")

    st.subheader("Recomendaciones")
    destinos = resultado["recomendaciones"]
    if not destinos:
        st.info("Este usuario ya tiene interacciones registradas con todos los destinos del catálogo.")
    elif len(destinos) < k:
        st.caption(f"Hay {len(destinos)} destinos disponibles para este perfil.")
    for destino in destinos:
        with st.container(border=True):
            st.subheader(f"{destino['posicion']}. {destino['Name']}")
            tipo = destino.get("Type")
            datos = [destino.get("State"), TIPOS.get(tipo, tipo)]
            if temporada := destino.get("BestTimeToVisit"):
                datos.append(f"Temporada sugerida: {temporada}")
            st.write(" · ".join(dato for dato in datos if dato))

    st.subheader("Historial")
    historial = resultado["historial"]
    if historial:
        st.dataframe(
            [
                {"Destino": destino["Name"], "Ubicación": destino.get("State"),
                 "Tipo": TIPOS.get(destino.get("Type"), destino.get("Type"))}
                for destino in historial
            ],
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("Este perfil aún no tiene destinos registrados.")


try:
    mostrar()
except (ImportError, OSError, ValueError, RuntimeError) as error:
    st.error(f"No se pudo consultar el recomendador: {error}")
