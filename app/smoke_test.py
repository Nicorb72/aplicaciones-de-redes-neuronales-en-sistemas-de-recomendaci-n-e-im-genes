"""Verifica las páginas y los artefactos guardados sin reentrenar."""

from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from app.services.driver_service import alert_threshold, analyze_image
from app.services.forecast_service import escenario, rutas
from app.services.recsys_service import opciones, recomendar


APP = Path(__file__).resolve().parent


def verificar_demanda():
    ruta = rutas().iloc[0]["ruta_id"]
    base, resumen = escenario(ruta)
    assert len(base) == 30 and base["horizonte"].tolist() == list(range(1, 31))
    assert resumen["modelo"] in {"mlp", "rnn", "mlp+ingenuo_estacional", "ingenuo_estacional+rnn"}
    puntual, _ = escenario(ruta, cuantil=None)
    assert puntual["base_plan"].equals(puntual["pronostico"])
    ocupacion, _ = escenario(ruta, ocupacion=0.5)
    assert ocupacion["despachos"].sum() > base["despachos"].sum()

    pagina = AppTest.from_file(str(APP / "pages/1_Demanda.py")).run(timeout=60)
    assert not pagina.exception and not pagina.error
    assert len(pagina.dataframe[0].value) == 30
    pagina.selectbox[1].set_value("Media pronosticada").run(timeout=60)
    assert not pagina.exception and not pagina.error
    tabla = pagina.dataframe[0].value
    assert (tabla["Pasajeros para planear"] == tabla["Media"]).all()


def verificar_conduccion():
    imagen = Image.new("RGB", (128, 128), "#667783")
    resultado = analyze_image(imagen, alert_threshold())
    probabilidades = resultado["probabilidades"]
    assert len(probabilidades) == 5 and abs(sum(probabilidades.values()) - 1) < 1e-5
    assert resultado["clase"] in probabilidades
    assert resultado["gradcam"].ndim == 2 and resultado["gradcam"].size
    assert resultado["alerta"] == (resultado["riesgo"] >= resultado["umbral"])
    pagina = AppTest.from_file(str(APP / "pages/2_Conduccion.py")).run(timeout=60)
    assert not pagina.exception and not pagina.error and not pagina.info


def verificar_destinos():
    usuarios, preferencias, maximo = opciones()
    assert usuarios and len(preferencias) >= 2 and maximo > 1
    existente = recomendar(user_id=usuarios[0], k=3)
    vistos = {destino["item_id"] for destino in existente["historial"]}
    assert existente["tipo_usuario"] == "existente" and vistos
    assert vistos.isdisjoint(destino["item_id"] for destino in existente["recomendaciones"])
    nuevo = recomendar(preferencias=preferencias[0], k=3)
    assert nuevo["tipo_usuario"] == "nuevo" and len(nuevo["recomendaciones"]) == 3

    pagina = AppTest.from_file(str(APP / "pages/3_Recomendacion.py")).run(timeout=60)
    assert not pagina.exception and not pagina.error and pagina.dataframe
    pagina.radio[0].set_value("Perfil nuevo").run(timeout=60)
    pagina.selectbox[0].set_value(preferencias[-1]).run(timeout=60)
    pagina.slider[0].set_value(2).run(timeout=60)
    assert not pagina.exception and not pagina.error
    assert len(pagina.subheader) == 4


if __name__ == "__main__":
    verificar_demanda()
    print("Demanda: pronóstico, controles y dimensionamiento verificados.")
    verificar_conduccion()
    print("Conducción: modelo LFS, clasificación y Grad-CAM verificados.")
    verificar_destinos()
    print("Destinos: recomendaciones e historial de usuarios existentes, y preferencias de perfiles nuevos verificados.")
