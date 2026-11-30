"""Opciones de la interfaz y acceso al recomendador guardado."""

from m3_recomendacion.predict import obtener_preferencias, obtener_servicio, recomendar


def opciones():
    servicio = obtener_servicio()
    return sorted(servicio.neural.user_map), obtener_preferencias(), len(servicio.catalogo)


__all__ = ["opciones", "recomendar"]
