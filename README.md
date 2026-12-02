# Trabajo 3 · Redes neuronales aplicadas a una empresa de transporte de pasajeros

Tres módulos y una aplicación web que los reúne:

| Módulo | Qué hace | Carpeta |
|---|---|---|
| **M1 · Demanda** | Pronostica los pasajeros diarios de 10 rutas a 30 días y calcula flota y conductores. Compara un MLP y una GRU con un ingenuo estacional y un GLM de Poisson. | [`m1_demanda/`](m1_demanda/README.md) |
| **M2 · Conducción** | Clasifica imágenes de conducción distractiva, emite alertas con un umbral y explica con Grad-CAM. | [`m2_conduccion/`](m2_conduccion/README.md) |
| **M3 · Recomendación** | Recomienda destinos turísticos con popularidad, filtrado colaborativo y un recomendador neuronal. | [`m3_recomendacion/`](m3_recomendacion/README.md) |
| **Aplicación** | Una página por módulo y una página "Acerca". Usa los modelos guardados, sin reentrenar y sin internet. | [`app/`](app/README.md) |

Documentación: [datos y EDA de M1](docs/m1_datos_y_eda.md) · [discusión, aprendizajes y flota de M1](docs/m1_discusion_y_flota.md) · [informe de M2](docs/m2_informe_tecnico.md) · [fundamentos matemáticos](docs/math_foundations.md) · [ética](docs/ethics.md) · [uso de IA](docs/ai_usage.md) · [cacería de la alucinación](docs/hallucination_hunt.md) · [referencias](docs/references.md) · [esquema del informe](docs/report_outline.md).

## 1. Requisitos

* **Python 3.12.**
* **Git** y **[Git LFS](https://git-lfs.com/)**. Sin LFS el clon falla o deja sin descargar el modelo de M2 (`models/m2_conduccion/best.pt`) y su caché de imágenes (`data/m2_conduccion/processed/imagenes_112.npy`).
* Unos 2 GB libres: el clon pesa unos 700 MB (304 MB son archivos de LFS) y el entorno unos 1 GB.
* No hace falta GPU. Todo corre en CPU con los datos y modelos del repositorio. Solo hay un caso con internet: reentrenar M2 descarga una vez los pesos de ResNet-18 de ImageNet (unos 45 MB, los baja `torchvision`).

## 2. Instalación

Elige el bloque de tu sistema. Descargar y crear el entorno tarda de 1 a 5 minutos según la conexión.

**Windows (PowerShell)**

```powershell
git lfs install
git clone https://github.com/Nicorb72/aplicaciones-de-redes-neuronales-en-sistemas-de-recomendaci-n-e-im-genes.git
cd aplicaciones-de-redes-neuronales-en-sistemas-de-recomendaci-n-e-im-genes
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r app/requirements.txt
python -m pip install pytest==9.2.0 holidays==0.109
```

Si PowerShell bloquea el script de activación, ejecuta antes `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`. Si un comando falla con `UnicodeEncodeError` al imprimir símbolos como "→", ejecuta antes `$env:PYTHONUTF8 = "1"`.

**macOS o Linux**

```bash
git lfs install
git clone https://github.com/Nicorb72/aplicaciones-de-redes-neuronales-en-sistemas-de-recomendaci-n-e-im-genes.git
cd aplicaciones-de-redes-neuronales-en-sistemas-de-recomendaci-n-e-im-genes
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r app/requirements.txt
python -m pip install pytest==9.2.0 holidays==0.109
```

Si ya clonaste sin tener Git LFS, instálalo y ejecuta `git lfs install` y `git lfs pull` dentro del repositorio.

Todos los comandos siguientes se ejecutan **desde la raíz del repositorio y con el entorno activado**. Son iguales en Windows y en macOS/Linux. En macOS y Linux también existe el atajo `make` (sección 8).

### Archivos de dependencias

| Archivo | Para qué sirve |
|---|---|
| [`app/requirements.txt`](app/requirements.txt) | **Entorno recomendado.** Sirve para la aplicación, las demostraciones de los tres módulos, las pruebas y para regenerar figuras y tablas desde los modelos guardados. |
| [`requirements.txt`](requirements.txt) | Versiones con las que se entrenó M1 (PyTorch 2.15.0). **Úsalo para reentrenar M1**: con estas versiones el reentrenamiento da los mismos números registrados (sección 6). No incluye Streamlit. |
| [`requirements-m2.txt`](requirements-m2.txt) | Entorno independiente de M2 para reproducir su entrenamiento. Sus versiones chocan con las de los otros dos archivos: no se instalan en el mismo entorno. |

Para reentrenar M1 crea un entorno aparte (`python -m venv .venv-m1`, actívalo e instala `requirements.txt`).

## 3. Demostraciones

Cargan los modelos guardados y no reentrenan. Medido en un clon limpio desde GitHub (Mac con chip Apple, CPU).

| Módulo | Comando | Qué muestra | Tiempo |
|---|---|---|---|
| M1 | `python -m m1_demanda.run --mode demo` | Pronóstico a 30 días de las 10 rutas, con la media y el P90, y la flota y plantilla de conductores por corredor. | 9 s |
| M2 | `python -m m2_conduccion.run --mode demo` | Clasifica una imagen de prueba: clase, probabilidades, riesgo y alerta. Con `--image ruta/imagen.jpg` clasifica la tuya. | 13 s |
| M3 | `python -m m3_recomendacion.predict --preferencias "Nature, Adventure" --k 3` | Tres destinos recomendados a un usuario nuevo. Con `--usuario 1` recomienda a un usuario existente. | 1 s |

## 4. Aplicación web

```
python -m streamlit run app/app.py
```

Se abre en `http://localhost:8501`. Para comprobar que los tres módulos responden sin abrir el navegador: `python -m app.smoke_test` (4 s). La publicación en Streamlit Community Cloud y los enlaces de la sección "Acerca" se explican en [`app/README.md`](app/README.md).

## 5. Pruebas

```
python -m pytest tests -q
```

Son pruebas sin internet que usan los datos versionados. Con el entorno recomendado pasan las 238 (35 s).

## 6. Reproducir los experimentos

Los parámetros están en `configs/` (YAML) o en la línea de comandos, sin editar el código. La semilla base y el número de semillas están en [`configs/global.yaml`](configs/global.yaml) (`seed: 2026`, `num_seeds: 30`); las 30 semillas son la base más 0 a 29. Cada módulo explica todos sus comandos en su propio README. Los tiempos son de un Mac con chip Apple, en CPU.

### Módulo 1

```
python -m m1_demanda.data.build_series                  # series, calendario y particiones desde los datos versionados (1 s, sin internet)
python -m m1_demanda.eda                                # figuras y tablas del análisis descriptivo (2 s)
python -m m1_demanda.run --mode evaluate --modelo glm   # evaluar un modelo: ingenuo, glm, mlp o rnn
python -m m1_demanda.reporte                            # figuras del reporte desde los modelos guardados (95 s)
python -m m1_demanda.valor                              # valor del pronóstico, temporada alta y sensibilidad (9 s)
python -m m1_demanda.sobredispersion                    # diagnóstico de sobredispersión (2 s)
python -m m1_demanda.run --mode train --modelo mlp      # una semilla con los hiperparámetros del YAML (unos 10 s)
python -m m1_demanda.run --mode search --modelo mlp     # búsqueda aleatoria: MLP 144 s; con --modelo rnn, 1.009 s
python -m m1_demanda.run --mode final                   # 30 semillas de las 2 mejores configuraciones de cada familia: MLP 458 s, GRU 3.407 s
python -m m1_demanda.data.download                      # solo si faltan los datos crudos; requiere internet (~7 min)
```

`--mode final` sobrescribe `models/m1_demanda/`, las tablas `m1_semillas_*.csv` y `m1_comparacion.csv`, y las figuras de M1. Para probar sin tocar nada, hazlo en un clon.

### Módulo 2

```
python -m m2_conduccion.run --mode figures --reuse-data                  # figuras desde el modelo guardado (5 s)
python -m m2_conduccion.run --mode train --reuse-data --device cpu       # búsqueda y entrenamiento (12 min en CPU)
python -m m2_conduccion.run --mode stability --reuse-data --device cpu   # 30 semillas por red
```

Usa `--device cpu`. Con `--device auto` en un Mac el entrenamiento falla: `Adaptive pool MPS: input sizes must be divisible by output sizes`.

**Reentrenar M2 en CPU no reproduce las cifras publicadas.** En un clon limpio, el entrenamiento terminó bien en 12 min, pero el modelo de transferencia quedó con exactitud 0,433 y F1 macro 0,295 en prueba, frente a 0,494 y 0,447 del modelo versionado, y eligió el umbral 0,50 en lugar de 0,40. El modelo publicado se entrenó en una GPU CUDA (`reports/tables/m2_tiempos_busqueda.csv`, columna `device`). La demostración, la aplicación y las figuras usan el modelo versionado `models/m2_conduccion/best.pt` y sí coinciden con el informe. Más comandos en [`m2_conduccion/README.md`](m2_conduccion/README.md).

### Módulo 3

```
python -m m3_recomendacion.data.prepare                  # 0,2 s
python -m m3_recomendacion.data.split                    # 0,2 s
python -m m3_recomendacion.experiments.train --embedding-dim 8 --hidden-dim 16 --dropout 0.1 --lr 0.001 --epochs 100 --seed 42 --patience 15 --k 3   # 3 s
python -m m3_recomendacion.evaluation.metrics_by_k       # 2 s
python -m m3_recomendacion.models.cold_start             # 0,2 s
python -m m3_recomendacion.analysis.embedding_visualization   # figuras: 8 s
```

Más comandos (búsqueda, estabilidad con 30 semillas, ablación) en [`m3_recomendacion/COMANDOS.md`](m3_recomendacion/COMANDOS.md).

### Qué se reproduce exactamente

Comprobado en un clon limpio desde GitHub, con el entorno recomendado:

| Qué | Resultado |
|---|---|
| Series y particiones de M1 | Idénticas a las versionadas. |
| Tablas de M1 derivadas de los pesos guardados (valor del pronóstico, temporada alta, censura, sobredispersión) | Coinciden hasta 1e-14. |
| Reentrenar M1 con las versiones de `requirements.txt` (PyTorch 2.15.0) | Idéntico: el MLP y la GRU con la semilla 2026 dan el mismo MASE y el mismo número de épocas que lo registrado. |
| Reentrenar M1 con el entorno de la app (PyTorch 2.10.0) | **No es idéntico**: el MASE cambia en la segunda cifra decimal (por ejemplo 0,877 pasa a 0,894 en validación), del tamaño de la desviación entre semillas. Para reentrenar M1 usa `requirements.txt`. |
| Reentrenar M2 en CPU | **No reproduce** las cifras del informe (F1 macro 0,295 frente a 0,447; el publicado se entrenó en CUDA). |
| Datos y particiones de M3 | Idénticos a los versionados. |
| Entrenamiento de M3 | Mismas métricas; la historia de entrenamiento cambia al nivel de 1e-7. |
| Figuras (PNG) | Se regeneran con el mismo contenido, pero los bytes cambian según la versión de matplotlib. |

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

## 8. Atajos con `make` (macOS y Linux)

Windows no trae `make`; los comandos de las secciones anteriores funcionan en todos los sistemas. Con `make` y el entorno activado:

| Atajo | Qué hace |
|---|---|
| `make setup` | Instala el entorno recomendado. |
| `make demos` | Las tres demostraciones (`demo-m1`, `demo-m2`, `demo-m3`). |
| `make app` | Levanta la aplicación. |
| `make test` | Todas las pruebas. |
| `make figures` | Regenera figuras y tablas de M1, M2 y M3 desde los modelos guardados. |
| `make data-m1`, `make eda-m1` | Datos y análisis descriptivo de M1. |
| `make train-m1`, `make search-m1`, `make final-m1` | Entrenamiento de M1: una semilla, búsqueda y 30 semillas. |
| `make train-m2`, `make train-m3` | Entrenamiento de M2 y M3. |

## 9. Cómo se repartió el trabajo

- Persona 1: datos, limpieza, calendario, particiones y análisis exploratorio de M1.
- Persona 2: modelos (ingenuo, GLM, MLP y GRU) y operación (flota y conductores) de M1, `predict.py` y `run.py` de M1, y `common/`.
- Persona 3: M2. Persona 4: M3.
- Persona 5: integración de los módulos y aplicación web.

## 10. Enlaces de entrega

| Entrega | Enlace |
|---|---|
| Reporte técnico (entrada de blog) | *pendiente de publicar* |
| Aplicación publicada | *pendiente de publicar* |
| Video promocional | *pendiente de grabar* |
| Videos de contribución individual | *pendiente de grabar* |

## 11. Qué se probó y dónde

Probado en un clon limpio desde GitHub, en macOS (Apple Silicon) con Python 3.12: clonado con Git LFS (44 s), instalación con `pip` desde `app/requirements.txt` (1 min), las tres demostraciones, `python -m app.smoke_test`, las 238 pruebas, y la regeneración de datos, figuras y tablas de M1, M2 y M3. También el reentrenamiento de M1 en un entorno nuevo creado desde `requirements.txt`.

**No se probó en Windows.** Los comandos de Windows siguen los de los README de M2 y de la aplicación. El código de M1 usa `pathlib` y `encoding="utf-8"` al leer y escribir archivos, pero falta ejecutar todo en una máquina Windows antes de la entrega.
