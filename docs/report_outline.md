# Esquema del informe

El reporte técnico se publica como entrada de blog (enunciado, sección Entregables). Este esquema ordena lo que el enunciado exige y apunta al archivo donde ya está cada pieza. Estado: el Módulo 1 está mapeado por completo; las filas de M2 y M3 las completan las Personas 3 y 4. Los títulos son propuestas.

## Reglas transversales del enunciado

* Bibliografía APA 7.ª ed.; todas las referencias deben existir, ser verificables y estar citadas en el texto (`docs/references.md`).
* Figuras y tablas numeradas, con título y fuente, y **todas citadas en el texto**. No se aceptan figuras huérfanas. Hay que numerarlas al armar el blog; los nombres de archivo de abajo no son la numeración.
* Cada módulo muestra para sus redes finales: arquitectura, curvas de aprendizaje, resultados de la búsqueda de hiperparámetros y comparación entre modelos con las 30 semillas.
* En cada módulo: presupuesto de búsqueda (configuraciones y tiempo), 30 semillas con media, desviación, mejor y peor, y número de parámetros.

## Estructura propuesta

| # | Sección | Contenido | Dónde está hoy | Responsable |
|---|---|---|---|---|
| 1 | Resumen y enlaces | Qué se hizo, resultado principal por módulo; enlaces al repositorio, la aplicación y el video | Pendiente | Persona 5 |
| 2 | Contexto del problema | Empresa de transporte intermunicipal y objetivo de cada módulo | `README.md`, sección de producto | Persona 5 |
| 3 | Fundamentación matemática común | Neurona artificial y activaciones usadas; backpropagation y ecuaciones del optimizador (Adam); regularización (dropout, decaimiento de pesos, parada temprana) | `docs/math_foundations.md` (cubre lo propio del M1; la parte común debe confirmarse) | Persona 5 con aportes de todos |
| 4 | Metodología de comparación justa | Mismos datos y particiones, presupuesto de búsqueda, 30 semillas, parámetros entrenables | `docs/m1_discusion_y_flota.md` sec. 1 y 2, `reports/tables/m1_comparacion.csv` | Cada módulo |
| 5 | Módulo 1: datos y análisis exploratorio | Fuente, limpieza (R1–R8), series, calendario, particiones, pruebas de hipótesis | `docs/m1_datos_y_eda.md`, `reports/figures/m1/eda_01` a `eda_11` | Persona 1 |
| 6 | Módulo 1: modelos | Ingenuo estacional, GLM Poisson, MLP, GRU, pérdida Poisson, cabeza P90, búsqueda | `m1_demanda/README.md`, `docs/math_foundations.md` §1 a §6, `docs/m1_discusion_y_flota.md` sec. 1 | Persona 2 |
| 7 | Módulo 1: resultados | MASE, MAE, RMSE, pinball y cobertura; error por horizonte, por ruta y en `post_hueco` | `reports/tables/m1_comparacion.csv`, `m1_error_tramos.csv`, `m1_horizonte_*.csv` | Persona 2 |
| 8 | Módulo 1: preguntas de negocio | Flota y vehículos por día, conductores, sensibilidad ±10 %, valor del pronóstico, temporada alta, flota propia/arrendada/convenio | `docs/m1_discusion_y_flota.md` sec. 3, `m1_sensibilidad.csv`, `m1_valor_pronostico.csv`, `m1_temporada_alta.csv` | Persona 2 |
| 9 | Módulo 1: discusión y aprendizajes | ¿Qué aportó la red frente al GLM?; lista de aprendizajes | `docs/m1_discusion_y_flota.md` sec. 2 y sec. 4 (lista de aprendizajes) | Persona 2 |
| 10 | Módulo 2: conducción distractiva | Datos, división sin fuga, modelos, política de alertas, Grad-CAM, discusión | `docs/m2_informe_tecnico.md` | Persona 3 |
| 11 | Módulo 3: recomendación | Datos, popularidad y filtrado colaborativo, recomendador neuronal, NDCG@3, discusión | `m3_recomendacion/README.md` | Persona 4 |
| 12 | Aplicación web y repositorio | Cómo levantar la app con un comando, modelos guardados, semillas, demo en menos de 2 minutos, prueba en un clon limpio | `README.md`, `Makefile`, `app/` | Persona 5 |
| 13 | Ética | Datos, privacidad, sesgos, riesgos por módulo | `docs/ethics.md` (M1, M2 y M3 redactados; M2 y M3 por revisar por sus responsables) | Cada módulo |
| 14 | Uso de IA | Principales prompts y discusión de su impacto | `docs/ai_usage.md` | Todos |
| 15 | Cacería de la alucinación | Al menos 5 hallazgos, uno por módulo y 3 categorías, con prompt literal y evidencia | `docs/hallucination_hunt.md` (**falta pegar los prompts literales** en las entradas H-M1-5 a H-M1-17) | Todos |
| 16 | Referencias | Lista APA verificada | `docs/references.md` | Todos |

## Figuras y tablas del Módulo 1 que el texto debe citar

| Para qué sirve | Archivo |
|---|---|
| Series de las rutas; descomposición; efecto de festivos y Semana Santa | `reports/figures/m1/eda_02_series_rutas.png`, `eda_03_descomposicion_50001-11001.png`, `eda_07_semana_santa_fin_anio.png` |
| Arquitectura de cada red final | `m1_arquitectura_mlp.png`, `m1_arquitectura_rnn.png` |
| Curvas de aprendizaje con la parada temprana | `m1_curvas_aprendizaje_mlp.png`, `m1_curvas_aprendizaje_rnn.png` |
| Resultados de la búsqueda de hiperparámetros | `m1_busqueda_resultados.png` |
| Comparación entre modelos con 30 semillas | `m1_cajas_semillas.png` |
| Pronóstico frente a observado, con banda del P90 | `m1_pronostico_vs_observado.png`, `m1_pronostico_rutas_2023-10-15.png`, `m1_pronostico_rutas_2023-12-02.png`, `m1_cobertura_por_ruta.png` |
| Error por horizonte | `m1_error_por_horizonte.png` |
| Flota y conductores por día | `m1_flota_conductores_dia.png` |
| Sensibilidad | `m1_sensibilidad_flota.png`, `sensibilidad_tornado.png` |
| Valor del pronóstico | `m1_valor_pronostico.png` |
| Tablas de resultados | `reports/tables/m1_comparacion.csv`, `m1_semillas_*.csv`, `m1_valor_pronostico.csv`, `m1_temporada_alta.csv` |

## Pendientes que bloquean la entrega del informe

* Pegar los prompts **literales** en la cacería de la alucinación (el enunciado los exige).
* Redactar la lista de aprendizajes de M2 y M3 (la de M1 está en `docs/m1_discusion_y_flota.md`, sec. 4).
* Revisar las partes de M2 y M3 de `docs/ethics.md` y `docs/references.md`: confirmar que cada referencia se cite en el texto.
* Confirmar las páginas finales de dos referencias y las normas de la tabla de pendientes de `docs/references.md`.
* Numerar figuras y tablas, y verificar que cada una se cite en el texto.
* Enlaces al repositorio, a la aplicación publicada y al video promocional.
