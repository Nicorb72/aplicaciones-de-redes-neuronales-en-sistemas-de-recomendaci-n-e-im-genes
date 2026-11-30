"""Punto de entrada de la aplicación integrada."""

import sys
from pathlib import Path

import streamlit as st


# Streamlit antepone la carpeta del script; el paquete app se importa desde la raíz.
raiz_repositorio = str(Path(__file__).resolve().parents[1])
if sys.path[0] != raiz_repositorio:
    sys.path.insert(0, raiz_repositorio)

st.set_page_config(page_title="Transporte | Centro de operación", page_icon="🚌", layout="wide")


def inicio():
    st.title("Centro de operación y viajes")
    st.write("Planea despachos, revisa alertas de conducción y encuentra destinos para tus viajeros.")
    st.divider()
    for column, (title, description, page) in zip(
        st.columns(3),
        [
            ("Demanda y flota", "Consulta el pronóstico a 30 días y compara escenarios de operación.", demanda),
            ("Conducción", "Analiza una imagen del conductor y revisa la decisión de alerta.", conduccion),
            ("Destinos", "Consulta recomendaciones por historial o por preferencias de viaje.", recomendacion),
        ],
    ):
        with column.container(border=True):
            st.subheader(title)
            st.write(description)
            st.page_link(page, label=f"Abrir {title.lower()}")
    st.page_link(acerca, label="Reporte y materiales del proyecto")


demanda = st.Page("pages/1_Demanda.py", title="Demanda y flota", url_path="demanda")
conduccion = st.Page("pages/2_Conduccion.py", title="Conducción", url_path="conduccion")
recomendacion = st.Page("pages/3_Recomendacion.py", title="Destinos", url_path="destinos")
acerca = st.Page("pages/4_Acerca.py", title="Acerca del proyecto", url_path="acerca")
st.navigation([st.Page(inicio, title="Inicio", default=True), demanda, conduccion, recomendacion, acerca]).run()
