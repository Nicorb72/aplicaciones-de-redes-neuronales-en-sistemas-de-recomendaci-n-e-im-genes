# Aplicación integrada

La aplicación de Streamlit reúne la planeación de demanda, la clasificación de conducción distractiva y la recomendación de destinos. Usa los modelos y datos versionados de los tres módulos.

## Ejecutar localmente

Desde la raíz del repositorio, con Python 3.12 y [Git LFS](https://git-lfs.com/):

```powershell
git lfs install
git lfs pull --include="models/m2_conduccion/best.pt" --exclude=""
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

En Linux o macOS se activa el entorno con `source .venv/bin/activate`. Después de instalar las dependencias y descargar el checkpoint, el último comando basta para arrancar la aplicación. El requisito de Git LFS corresponde al modelo de conducción. También se usan el modelo final marcado en `models/m1_demanda/modelo_final.json` y los dos artefactos guardados en `artifacts/m3/`.

La validación de los tres módulos se puede repetir con `python -m app.smoke_test`.

## Publicar desde GitHub

En [Streamlit Community Cloud](https://share.streamlit.io/), selecciona el repositorio, la rama que contiene la integración y `app/app.py` como punto de entrada. En la configuración avanzada, selecciona Python 3.12. La aplicación instala las dependencias de `app/requirements.txt`.

En la configuración de secretos de Streamlit, añade los enlaces aprobados por el equipo como variables de nivel superior. Las mismas claves funcionan como variables de entorno en una ejecución local:

| Variable | Enlace |
| --- | --- |
| `TRABAJO3_REPORTE_URL` | Entrada publicada del reporte técnico |
| `TRABAJO3_VIDEO_PROMOCIONAL_URL` | Video promocional |
| `TRABAJO3_VIDEOS_CONTRIBUCIONES_URL` | Página o lista donde se puedan abrir los videos individuales |

La sección **Acerca del proyecto** muestra los enlaces configurados y la documentación de cada módulo.
