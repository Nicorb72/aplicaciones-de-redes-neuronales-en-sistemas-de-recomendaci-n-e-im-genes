# M1: modelos entregados, discusión y recomendación de flota

Responsable: Persona 2. Todas las cifras salen de `reports/tables/` (se citan los archivos) y de `models/m1_demanda/`. Los costos y las capacidades son **supuestos [S]** de `configs/m1_operacion.yaml`; cualquier conclusión de costos depende de ellos.

## 1. Qué modelos se entregan y por qué

| Artefacto en `models/m1_demanda/` | ¿Se versiona? | Motivo |
|---|---|---|
| `rnn_final.pt/.json`, `rnn_final_seleccion.json` | Sí | Modelo que sirve la app (GRU, ventana 84, 103.204 parámetros). |
| `mlp_final.pt/.json`, `mlp_final_seleccion.json` | Sí | Comparador de las tablas y figuras; `predict.py` lo usaría si `modelo_final.json` apuntara a él. |
| `modelo_final.json` | Sí | Marca qué familia sirve la app (hoy `rnn`). |
| `mejor_config_mlp.json`, `mejor_config_rnn.json` | Sí | Configuración ganadora de cada búsqueda; permite reproducir `--mode final`. |
| `ingenuo.json` | Sí | Respaldo de `predict.py` cuando una ruta no tiene 84 días de historia contigua. |
| `mlp.pt/.json`, `rnn.pt/.json` | **No** | Corridas sueltas de una semilla con ventana 28 de la primera versión. Ninguna prueba ni la app las carga; se regeneran con `make train-m1`. |
| GLM | No se guarda | Tiene 580 parámetros y se reajusta en segundos con `run.py`. |

Los pesos suman 1,7 MB, así que no necesitan Git LFS (`.gitattributes` solo lo usa para archivos de M2).

**Por qué la GRU y no la MLP.** La regla se fijó antes de ver el test: gana la familia con menor MASE medio de **validación** entre las 30 semillas de su configuración final. Resultó GRU 0,836 frente a MLP 0,847. Esa diferencia (0,011) es menor que la desviación entre semillas (0,018 a 0,021), así que es un empate técnico. Se mantiene la GRU porque cambiar de modelo después de ver que la MLP queda mejor en test (MASE 0,897 frente a 0,905) sería elegir con el conjunto de prueba. Un desempate a favor de la GRU que no usa el test: tiene menos parámetros (103.204 frente a 155.876). En test la GRU tiene menor RMSE (406,0 frente a 412,3) y la MLP menor MASE y pinball; se informa en la sección 2 pero no decide.

**Alternativas descartadas.**
* *Servir el GLM.* Es el mejor en MASE de test y de `post_hueco`, pero el enunciado pide una red como modelo principal y `predict.py` no tiene ruta de GLM. Se conserva como línea base obligatoria de comparación.
* *Mezclar por ruta* (red donde gana, GLM donde no). Se decidiría con el test; no es una selección limpia.

## 2. Discusión: qué aportó la red frente al modelo de referencia

**Resultado.** Con 30 semillas por configuración, en test (`reports/tables/m1_comparacion.csv`, media de las semillas; el GLM tiene una sola corrida porque es determinista):

| Modelo | MASE | MAE | RMSE | Pinball escalada | Cobertura P90 |
|---|---|---|---|---|---|
| Ingenuo estacional | 1,350 | 380,4 | 622,1 | 0,422 | 0,799 |
| GLM Poisson (580 par.) | **0,884** | 258,9 | 431,0 | 0,243 | 0,809 |
| MLP cfg1 (155.876 par.) | 0,897 ± 0,019 | 253,4 | 412,3 | **0,225** | 0,821 |
| MLP cfg2 (345.552 par.) | 0,886 ± 0,013 | **248,2** | 412,5 | 0,226 | 0,838 |
| GRU cfg2 (103.204 par.), servida | 0,905 ± 0,018 | 251,9 | **406,0** | 0,227 | 0,829 |

* **Mixto, no un empate limpio.** Las redes pierden por poco en MASE (0,886 a 0,905 frente a 0,884) y ganan en MAE (2 % a 4 %), RMSE (4 % a 6 %) y pinball (7 %). MASE promedia las rutas con el mismo peso; MAE y RMSE pesan más las rutas grandes. Es coherente con lo que se ve por ruta (`m1_metricas_*.csv`, red final de una semilla): la red gana por mucho en Bogotá → Girardot (MASE 0,48 frente a 0,76 del GLM) y pierde en Pasto → Ipiales (1,09 a 1,20 frente a 0,84). Ganan en 3 de 10 rutas por MASE y en 4 de 10 por MAE.
* **La ventaja no se sostiene fuera del periodo de validación.** En `post_hueco` (2025-01 a 2026-03) el GLM es mejor en MASE (0,871 frente a 0,920 de la GRU y 0,923 de la MLP) y en MAE (248,5 frente a 257,0 y 260,9). En validación las redes ganan con claridad (0,836 a 0,847 frente a 0,957), pero esa partición se usó para elegir configuración, así que está sesgada a su favor.
* **Variabilidad.** La desviación entre semillas es de 0,013 a 0,019 de MASE. Solo 6 de 30 semillas de la MLP y 2 de 30 de la GRU le ganan al GLM en MASE de test; ninguna lo hace en `post_hueco`. Elegir una semilla "buena" es ruido.
* **Costo de cómputo e interpretabilidad.** El GLM entrena en segundos, con 580 coeficientes que se leen directamente (efecto de festivo, día de la semana, ruta). La GRU tarda unos 95 s por semilla y 1.009 s la búsqueda; no ofrece coeficientes interpretables. Presupuesto de búsqueda declarado: MLP 46 configuraciones, GRU 41, GLM 1.
* **Cobertura.** Ningún modelo llega al 0,90 nominal del P90 en test (0,81 a 0,84). El plan con P90 deja menos pasajeros sin atender de lo que se obtendría con la media, pero no tan pocos como sugiere el nombre.
* **Probable causa.** Pocas series (10), unos 900 días de entrenamiento por serie y una señal dominada por el calendario. Es una hipótesis: no se hizo la curva de aprendizaje ni el híbrido GLM + red que la comprobarían.

**Valor para el negocio** (`m1_valor_pronostico.csv`, 30 días, promedio de 10 orígenes de test; el oráculo planea con la demanda real):

| Plan | Pasajeros sin atender | Vehículos-día sobrantes | Costo frente al oráculo |
|---|---|---|---|
| GLM, media | 3.393 | 596 | +1,3 % |
| MLP, media | 6.107 | 306 | −6,1 % |
| GRU, media | 5.285 | 394 | −3,6 % |
| GLM, P90 | 1.549 | 1.108 | +12,8 % |
| MLP, P90 | 1.711 | 905 | +8,6 % |
| GRU, P90 | 1.387 | 1.068 | +12,0 % |

* Con los costos supuestos, los planes con la media de las redes son los más baratos en los cinco factores de costo del pasajero no atendido probados (0,25 a 4 veces el supuesto; `m1_valor_costo_no_atendido.csv`). **Pero esa ventaja viene de planear menos vehículos** (flota media de 295 con la MLP y 323 con la GRU, frente a 385 del GLM y 388 del oráculo), no de pronosticar mejor, y deja entre 56 % y 80 % más pasajeros sin atender que el GLM. Si perder un pasajero cuesta más que el supuesto de 30.000 COP, la comparación cambia.
* El oráculo no es el plan más barato (documentado en H-M1-10), por eso hay costos "negativos" frente a él. Con los costos supuestos el cuantil de decisión óptimo es ≈ 0,72, no 0,90 (`docs/math_foundations.md`, sec. 4).

**Conclusión para el informe.** Las redes aportan una mejora modesta y desigual: menor error absoluto y de cuantil, sobre todo en las rutas de mayor volumen y en los picos de Bogotá ↔ Girardot, a cambio de más parámetros, más tiempo de cómputo, menor interpretabilidad y una ventaja que no se mantiene en `post_hueco`. No justifican por sí solas la complejidad si el criterio es MASE. Sí se justifican donde importan los picos de volumen. Una red más grande o más búsqueda no es la vía obvia: la brecha entre validación y test apunta a poca información, no a falta de capacidad.

## 3. Recomendación: flota propia, arrendada o por convenio

**Qué muestran los datos.**
* La temporada alta ocupa entre 88 y 100 días al año (2022 a 2025, `data/m1_demanda/external/calendario_colombia.csv`), cerca de un cuarto.
* Entre el 53 % y el 81 % de los pasajeros sin atender de cada plan cae en temporada alta (`m1_temporada_alta.csv`, columna `frac_no_atendidos_en_alta`).
* El oráculo necesita en promedio 71 vehículos y 102 conductores adicionales en temporada alta, sobre una flota de 388 (18 %).
* La flota del horizonte es el **máximo diario**, así que unos pocos días fijan el tamaño de todo el mes. En el horizonte de producción (2026-03-31 a 2026-04-29, GRU, plan P90) el corredor 2 (Girardot ↔ Bogotá) necesita 86 vehículos el 1 de abril frente a una mediana de 31,5 (`m1_flota_conductores_dia.csv`).

**Propuesta por capas** (producción, GRU; corredores: 1 Villavicencio, 2 Girardot, 3 Pereira–Armenia, 4 Pasto–Ipiales, 5 Duitama–Sogamoso):

| Capa | Cómo se define | C1 | C2 | C3 | C4 | C5 | Total |
|---|---|---|---|---|---|---|---|
| **Propia** | Percentil 75 de los vehículos diarios del plan P90, más 10 % de reserva técnica | 93 | 43 | 30 | 64 | 24 | **254** |
| **Arrendada** (firme, contratada con anticipación) | Lo que el plan con la media exige por encima de la propia (picos que el calendario ya anticipa) | 3 | 27 | 2 | 5 | 0 | **37** |
| **Convenio** (opcional, se activa si la demanda observada se acerca al P90) | Lo que separa el plan con la media del plan P90 | 31 | 25 | 6 | 12 | 4 | **78** |
| Flota total del plan P90 | | 127 | 95 | 38 | 81 | 28 | 369 |

Esto implica que casi todo el capital inmovilizado extra se concentra en el corredor 2: el 55 % de su flota es no propia y se usa en 7 de los 30 días (14 % de sus vehículos-día), frente a 2 % a 4 % de los vehículos-día en los otros corredores.

**Conductores.** La plantilla del plan P90 es de 653. Con el mismo cálculo de plantilla aplicado al percentil 75 de conductores diarios (6 de 7 días trabajados y 8 % de ausentismo), el núcleo fijo sería de unos 456 y los ≈ 197 restantes serían vinculación temporal para la temporada alta. Es un cálculo aproximado, no una salida directa de `drivers.py`. Los conductores adicionales deben tener su descanso semanal y su máximo de conducción diaria igual que los fijos.

**Regla de decisión** (los precios reales no se conocen y no se inventan). Un vehículo propio cuesta `c` por día durante todo el año. Uno flexible cuesta `p·c` por día de uso. La flota propia conviene si el vehículo se usa en una fracción `u` de los días con `u > 1/p`. Con temporada alta en ≈ 25 % de los días, un vehículo que solo se necesita en alta compensa ser propio únicamente si `p` supera ≈ 4. Con precios de alquiler más cercanos al costo diario propio, lo racional es arrendar la capa de pico. Para decidirlo la empresa debe aportar `p` real.

**Por qué esta separación entre arrendada y convenio.**
* La capa arrendada es predecible: depende de Semana Santa, puentes, receso de octubre y fin de año, que el calendario conoce con más de 30 días, y coincide con el horizonte del pronóstico. Se puede contratar en firme.
* La capa de convenio cubre la incertidumbre del pronóstico (la banda entre la media y el P90). No tiene sentido contratarla en firme todo el año; conviene un acuerdo con otras empresas habilitadas del corredor que se active cuando el pronóstico semanal o la ocupación observada lo pidan.
* Los corredores 3 y 5 tienen poca capa flexible (8 y 4 vehículos); ahí el trámite de un convenio puede costar más que el beneficio.

**Limitaciones de esta recomendación.**
* Capacidad por clase, tiempos de viaje, ocupación objetivo (0,75), reserva y costos son supuestos [S]. En la sensibilidad de ±10 % la capacidad por clase y la ocupación objetivo mueven la flota total cerca de ±9 % a 11 % (`m1_sensibilidad.csv`, plan `mlp_p90`).
* El reparto sale de **un solo mes** de producción, que cae en Semana Santa. No es representativo de un año. Para dimensionar la flota propia conviene repetir el cálculo en varios orígenes de todo el año.
* Los pasajeros de origen no miden la ocupación real ni la demanda perdida por falta de sillas (`m1_censura_indicios.csv`): el pico real puede ser mayor.
* El plan híbrido (media en días base, P90 en temporada alta) se propone por la concentración de pasajeros sin atender en alta, pero **no se simuló**.
* Las figuras jurídicas de arrendamiento de vehículos y de convenio entre empresas de transporte intermunicipal no se verificaron contra el Decreto 1079 de 2015 ni otra norma; deben revisarse con el área jurídica antes de contratar.
* La Ley 2101 se verificó en su texto oficial (art. 3). Sigue pendiente confirmar si Colombia ratificó el Convenio 153 de la OIT, cuyo máximo de 9 h de conducción se usa como referencia (ver `configs/m1_operacion.yaml`).

## 4. Aprendizajes del Módulo 1

Lista pedida por el enunciado. Cada punto nació de un problema concreto del proceso.

1. **Una sola métrica no resume una comparación.** Con MASE el GLM gana; con MAE, RMSE y pinball ganan las redes; en `post_hueco` vuelve a ganar el GLM; por ruta hay diferencias de más de 0,3 de MASE. Hay que mirar todas las métricas, todas las particiones y el desglose por ruta antes de decir que un modelo supera a otro (H-M1-17).
2. **Con pocos datos, el modelo pequeño es muy fuerte.** Diez series, unos 900 días de entrenamiento y una señal dominada por el calendario le dan ventaja a un GLM de 580 parámetros frente a redes de 100.000 a 345.000. No se demostró la causa; la curva de aprendizaje y un híbrido GLM más red la comprobarían.
3. **La validación se desgasta al elegir sobre ella.** Las redes ganan en validación (0,836 a 0,847 frente a 0,957 del GLM) porque se eligieron ahí; en prueba no mantienen la ventaja. La dispersión entre semillas (0,013 a 0,021) es del tamaño de las diferencias que se querían medir.
4. **El presupuesto de búsqueda es el esfuerzo acumulado**, no el de la última corrida: 46 configuraciones del MLP y 41 de la GRU frente a 1 del GLM (H-M1-16). Ampliar la ventana después de ver los resultados de la primera búsqueda es una decisión que hay que declarar.
5. **El entorno de producción limita el diseño.** La ventana máxima de 84 días la fija el historial continuo disponible en el origen de producción (89 días); 90 o más días dejarían a todas las rutas con el pronóstico de respaldo (H-M1-14).
6. **En flota con ida y regreso, el ciclo es el máximo de los dos sentidos, no la suma**, porque un vehículo que va tiene que volver. Y el plan con la demanda real (oráculo) no es el más barato cuando la ocupación objetivo es menor que 1 (H-M1-10).
7. **Los conteos están sobredispersados.** Por eso la media se entrena con pérdida de Poisson como cuasi-verosimilitud y el P90 con una cabeza de cuantil aparte. Aun así el P90 de las redes cubre 0,81 a 0,84 y no 0,90: la cabeza no está calibrada. Calibrarla sobre validación es un paso pendiente.
8. **Los costos supuestos deciden la recomendación.** Con 30.000 COP por pasajero sin atender, planear con la media sale más barato pero deja entre 56 % y 80 % más pasajeros sin atender; con costos mayores la comparación cambia. Por eso se entrega el barrido de costos.
9. **La demanda está censurada por la oferta.** Quien no consigue silla no aparece en los datos, y los pasajeros de origen no miden la ocupación real. Los picos quedan subestimados justo donde falta capacidad.
10. **Reproducir un entrenamiento exige fijar la versión de PyTorch.** En CPU, con PyTorch 2.15.0, la misma semilla da resultados idénticos en un entorno nuevo. Con PyTorch 2.10.0 cambia el MASE en la segunda cifra decimal. La GPU de Apple (`mps`) fue 3 veces más lenta y no reproducía la misma semilla, por eso el dispositivo por defecto es CPU (H-M1-18).
11. **Una fuente sin abrir no es una fuente verificada.** La Ley 2101 se usó durante semanas apoyada en fuentes secundarias hasta poder abrir su texto oficial (art. 3); la ratificación del Convenio 153 de la OIT por Colombia sigue sin confirmarse (H-M1-6).
12. **Las afirmaciones de la IA se comprueban contra los datos.** Una fecha leída de una figura, un conteo de errores desactualizado y una cifra estimada de memoria resultaron equivocados (H-M1-13, H-M1-15, H-M1-18).
