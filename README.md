# Trabajo 3 · Redes neuronales aplicadas a una empresa de transporte de pasajeros

Tres módulos y una aplicación web que los reúne:

| Módulo | Qué hace | Carpeta |
|---|---|---|
| **M1 · Demanda** | Pronostica los pasajeros diarios de 10 rutas a 30 días y calcula flota y conductores. Compara un MLP y una GRU con un ingenuo estacional y un GLM de Poisson. | [`m1_demanda/`](m1_demanda/README.md) |
| **M2 · Conducción** | Clasifica imágenes de conducción distractiva, emite alertas con un umbral y explica con Grad-CAM. | [`m2_conduccion/`](m2_conduccion/README.md) |
| **M3 · Recomendación** | Recomienda destinos turísticos con popularidad, filtrado colaborativo y un recomendador neuronal. | [`m3_recomendacion/`](m3_recomendacion/README.md) |
| **Aplicación** | Una página por módulo y una página "Acerca". Usa los modelos guardados, sin reentrenar y sin internet. | [`app/`](app/README.md) |

Documentación: [datos y EDA de M1](docs/m1_datos_y_eda.md) · [discusión y flota de M1](docs/m1_discusion_y_flota.md) · [informe de M2](docs/m2_informe_tecnico.md) · [fundamentos matemáticos](docs/math_foundations.md) · [ética](docs/ethics.md) · [uso de IA](docs/ai_usage.md) · [cacería de la alucinación](docs/hallucination_hunt.md) · [referencias](docs/references.md) · [esquema del informe](docs/report_outline.md).

## 1. Requisitos

* **Python 3.12.**
* **Git** y **[Git LFS](https://git-lfs.com/)**. Sin LFS no se descargan el modelo de M2 (`models/m2_conduccion/best.pt`) ni su caché de imágenes (`data/m2_conduccion/processed/imagenes_112.npy`).
* Unos 2 GB libres: el entorno ocupa cerca de 1 GB en macOS (PyTorch y Streamlit) y el repositorio con sus modelos y datos, algo más.
* No hace falta GPU ni internet: todo corre en CPU con los datos y modelos del repositorio.

## 2. Instalación

Desde una terminal. Elige el bloque de tu sistema.

**Windows (PowerShell)**

```powershell
git lfs install
git clone https://github.com/Nicorb72/aplicaciones-de-redes-neuronales-en-sistemas-de-recomendaci-n-e-im-genes.git
cd aplicaciones-de-redes-neuronales-en-sistemas-de-recomendaci-n-e-im-genes
git lfs pull
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r app/requirements.txt
python -m pip install pytest==9.2.0 holidays==0.109
```

Si PowerShell bloquea el script de activación, ejecuta antes `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

**macOS o Linux**

```bash
git lfs install
git clone https://github.com/Nicorb72/aplicaciones-de-redes-neuronales-en-sistemas-de-recomendaci-n-e-im-genes.git
cd aplicaciones-de-redes-neuronales-en-sistemas-de-recomendaci-n-e-im-genes
git lfs pull
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r app/requirements.txt
python -m pip install pytest==9.2.0 holidays==0.109
```

Todos los comandos siguientes se ejecutan **desde la raíz del repositorio y con el entorno activado**. Son iguales en Windows y en macOS/Linux.

### Archivos de dependencias

| Archivo | Para qué sirve |
|---|---|
| [`app/requirements.txt`](app/requirements.txt) | **Entorno recomendado.** Sirve para la aplicación, las demostraciones de los tres módulos y las pruebas. |
| [`requirements.txt`](requirements.txt) | Versiones con las que se desarrollaron M1 (datos, modelos y operación) y M3. Solo hace falta para reproducir el entrenamiento de M1 con las mismas versiones (PyTorch 2.15.0). |
| [`requirements-m2.txt`](requirements-m2.txt) | Entorno independiente de M2 para reproducir su entrenamiento. Sus versiones chocan con las de los otros dos archivos: no se instalan en el mismo entorno. |

## 3. Demostraciones (menos de 1 minuto cada una)

Cargan los modelos guardados y no reentrenan.

| Módulo | Comando | Qué muestra |
|---|---|---|
| M1 | `python -m m1_demanda.run --mode demo` | Pronóstico a 30 días de las 10 rutas, con la media y el P90, y la flota y plantilla de conductores por corredor. |
| M2 | `python -m m2_conduccion.run --mode demo` | Clasifica una imagen de prueba: clase, probabilidades, riesgo y alerta. Con `--image ruta/imagen.jpg` clasifica la tuya. |
| M3 | `python -m m3_recomendacion.predict --preferencias "Nature, Adventure" --k 3` | Tres destinos recomendados a un usuario nuevo. Con `--usuario 1` recomienda a un usuario existente. |

## 4. Aplicación web

```
python -m streamlit run app/app.py
```

Se abre en `http://localhost:8501`. Para comprobar que los tres módulos responden sin abrir el navegador: `python -m app.smoke_test`. La publicación en Streamlit Community Cloud y los enlaces de la sección "Acerca" se explican en [`app/README.md`](app/README.md).

## 5. Pruebas

```
python -m pytest tests -q
```

Son pruebas sin internet que usan los datos versionados. Con el entorno recomendado pasan todas (238 en la última comprobación).

## 6. Reproducir los experimentos

Cada módulo explica sus comandos completos en su README. Resumen de M1 (los parámetros están en `configs/`, sin editar el código):

```
python -m m1_demanda.data.build_series              # series, calendario y particiones desde los datos versionados (sin internet)
python -m m1_demanda.eda                            # figuras y tablas del análisis descriptivo
python -m m1_demanda.run --mode evaluate --modelo glm   # evaluar un modelo (ingenuo, glm, mlp o rnn)
python -m m1_demanda.run --mode search --modelo mlp     # búsqueda aleatoria de hiperparámetros
python -m m1_demanda.run --mode final               # 30 semillas de las 2 mejores configuraciones de cada familia (tarda; la GRU es lo más lento)
python -m m1_demanda.data.download                  # solo si faltan los datos crudos; requiere internet (~7 min)
```

* **Semillas.** La semilla base y el número de semillas están en [`configs/global.yaml`](configs/global.yaml) (`seed: 2026`, `num_seeds: 30`). Las 30 semillas son la base más 0 a 29.
* **Dispositivo.** CPU por defecto. En M1 la GPU de Apple (`mps`) es 3 veces más lenta y no reproduce la misma semilla.
* **Atajos con `make`.** El `Makefile` tiene atajos como `make demo-m1`, `make data-m1` y `make app`. Windows no trae `make`; los comandos de arriba hacen lo mismo y funcionan en todos los sistemas. Los objetivos `demo-m3` y `train-m3` del `Makefile` apuntan a `m3_recomendacion/run.py`, que no existe: usa el comando de M3 de la sección 3 y los de [`m3_recomendacion/COMANDOS.md`](m3_recomendacion/COMANDOS.md).

## 7. Estructura

```
app/                  aplicación Streamlit (páginas, servicios, componentes)
common/               utilidades compartidas: semillas, multi-semilla, presupuesto de búsqueda, configuración
configs/              parámetros por módulo en YAML (global.yaml, m1_*.yaml, m2_*.yaml, m3_*.yaml)
m1_demanda/           pronóstico de demanda, operación (flota y conductores), predict.py y run.py
m2_conduccion/        clasificación de conducción distractiva
m3_recomendacion/     recomendación de destinos
data/<módulo>/        datos crudos, externos y procesados, versionados para no depender de internet
models/<módulo>/      modelos entrenados que cargan los predict.py y la aplicación
reports/              figuras (reports/figures/<módulo>) y tablas (reports/tables)
docs/                 informes, fundamentos, ética, uso de IA y referencias
tests/                pruebas de datos, de contratos de predict.py y de la aplicación
```

## 8. Dependencias entre personas

- Persona 1 entrega primero: datos procesados y particiones fijas de los 3 módulos. Sin esto nadie puede entrenar.
- Persona 2 usa esas particiones para los baselines de los 3 módulos, que fijan la línea base de comparación.
- Personas 3 y 4 usan las mismas particiones y comparan contra los baselines de la Persona 2.

## 9. Enlaces de entrega

| Entrega | Enlace |
|---|---|
| Reporte técnico (entrada de blog) | *pendiente de publicar* |
| Aplicación publicada | *pendiente de publicar* |
| Video promocional | *pendiente de grabar* |
| Videos de contribución individual | *pendiente de grabar* |

## 10. Estado de las pruebas por sistema

Comprobado en macOS (Apple Silicon) con Python 3.12 y las versiones de `app/requirements.txt`: instalación, las tres demostraciones, `python -m app.smoke_test` y `python -m pytest tests -q`. **No se ha probado en Windows ni en un clon limpio de otra máquina.** Los comandos de Windows siguen los de los README de M2 y de la aplicación, pero falta ejecutarlos antes de la entrega.
