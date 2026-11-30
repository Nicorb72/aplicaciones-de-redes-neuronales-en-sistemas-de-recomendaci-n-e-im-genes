"""Referencias y materiales de la entrega."""

import os

import streamlit as st


REPO = "https://github.com/Nicorb72/aplicaciones-de-redes-neuronales-en-sistemas-de-recomendaci-n-e-im-genes"

st.title("Acerca del proyecto")
st.write("Trabajo 3 de Redes Neuronales y Algoritmos Bioinspirados · Universidad Nacional de Colombia.")

for etiqueta, variable in [
    ("Reporte técnico publicado", "TRABAJO3_REPORTE_URL"),
    ("Video promocional", "TRABAJO3_VIDEO_PROMOCIONAL_URL"),
    ("Videos de contribuciones individuales", "TRABAJO3_VIDEOS_CONTRIBUCIONES_URL"),
]:
    enlace = os.environ.get(variable, "").strip()
    if enlace:
        st.link_button(etiqueta, enlace)
    else:
        st.caption(f"{etiqueta} · Enlace pendiente de publicación")

st.subheader("Documentación de los módulos")
st.link_button("Demanda y operación", f"{REPO}/blob/main/m1_demanda/README.md")
st.link_button("Informe de conducción distractiva", f"{REPO}/blob/main/docs/m2_informe_tecnico.md")
st.link_button("Recomendación de destinos", f"{REPO}/blob/main/m3_recomendacion/README.md")
st.link_button("Repositorio del proyecto", REPO)
