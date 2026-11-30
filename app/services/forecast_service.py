"""Adaptación del contrato de demanda para Streamlit."""

import streamlit as st

from m1_demanda.predict import forecast, list_routes


@st.cache_data(show_spinner=False)
def rutas():
    return list_routes()


@st.cache_data(show_spinner=False, max_entries=64)
def escenario(ruta_id, cuantil=0.9, ocupacion=None):
    parametros = None if ocupacion is None else {"target_occupancy": ocupacion}
    tabla = forecast(ruta_id, quantile=cuantil, op_params=parametros)
    return tabla, dict(tabla.attrs)
