# Búsqueda de alucinaciones

## Módulo 1 — Datos 

Herramienta: Claude Code (modelo Claude Opus 5.5), sesión del 2026-11-21.
Prompt general de la sesión (literal): *"Ayudame a hacer este trabajo [enunciado del Trabajo 3] teniendo en cuenta que yo soy la persona 1 en la reparticion, basandote en las clases … y todo va a quedar en este repo"*.

### H-M1-1. Códigos DIVIPOLA convertidos a octal (categoría: Código / Datos del mundo real)
1. **Prompt:** el prompt general de la sesión; la IA generó `configs/m1_datos.yaml`.
2. **Respuesta de la IA:** `corredores: - [05001, 05615]  # Medellín – Rionegro`, sin comillas.
3. **Cómo se sospechó:** los códigos DIVIPOLA empiezan con 0 y YAML interpreta los números con cero inicial.
4. **Evidencia (experimento):** `yaml.safe_load('a: [05001, 05615, 50001]')` → `{'a': [2561, 2957, 50001]}`: 05615 se convierte en el entero octal 2957 y se pierde el código de Rionegro. El código lo prueba `tests/test_m1_datos.py::test_yaml_sin_comillas_es_octal`.
5. **Corrección:** códigos entre comillas, más una validación en `m1_demanda/data/utils.py::cargar_config` que rechaza códigos que no sean texto de 5 dígitos.
6. **Lección:** los identificadores con ceros a la izquierda (DIVIPOLA, códigos postales) siempre se tratan como texto, y se valida el tipo al cargar la configuración.

### H-M1-2. Lista de festivos desactualizada (categoría: Datos del mundo real – normativa)
1. **Prompt:** el prompt general de la sesión; la IA implementó `festivos_colombia()` según la Ley 51 de 1983.
2. **Respuesta de la IA:** 18 festivos por año (6 fijos, 2 de Semana Santa y 10 trasladables), sin el 9 de julio.
3. **Cómo se sospechó:** al comparar contra la librería `holidays` 0.109 aparecieron dos fechas que la IA no tenía: 2026-07-13 y 2027-07-12.
4. **Evidencia (fuente primaria):** Ley 2578 del 1 de junio de 2026, art. 6, publicada en el Diario Oficial No. 53.510 del 2 de junio de 2026: declara festivo nacional el Día de Nuestra Señora del Rosario de Chiquinquirá (9 de julio), con traslado según la Ley 51 de 1983.
5. **Corrección:** festivo agregado desde 2026, citado en el código; prueba `test_festivo_ley_2578_de_2026`.
6. **Lección:** las reglas normativas cambian; hay que contrastar contra una fuente independiente y actualizada y luego confirmar en la fuente oficial. No basta con "la ley que todo el mundo conoce".

### H-M1-3. Alias que sombrea una columna en SoQL (categoría: Código)
1. **Prompt:** el prompt general de la sesión; la IA escribió la consulta de agregación de `download.py`.
2. **Respuesta de la IA:** `SELECT ..., sum(despachos) AS despachos, ..., sum(case(pasajeros > 60 * despachos, 1, true, 0)) ...`
3. **Cómo se sospechó:** la API respondió HTTP 400 en todos los reintentos.
4. **Evidencia:** mensaje del servidor: `query.soql.aggregate-in-ungrouped-context; Aggregate function 'sum' used in ungrouped context`. Dentro de `case(...)`, `despachos` se refería al alias (un agregado) y no a la columna.
5. **Corrección:** alias `total_despachos` y `total_pasajeros`, renombrados después en pandas. Además, el código ya no reintenta ante un 400: muestra el mensaje del servidor.
6. **Lección:** nunca reutilizar como alias el nombre de una columna en SQL/SoQL, y leer el cuerpo del error en lugar de reintentar a ciegas.

### H-M1-4. Regla de atípicos que deja pasar fallas de reporte (categoría: Código – preprocesamiento)
1. **Prompt:** el prompt general de la sesión; la IA diseñó la regla R6 de `clean.py`.
2. **Respuesta de la IA:** "si |z| > 5 y el día NO está cerca de un evento de calendario se marca como atípico; los picos de festivos se conservan".
3. **Cómo se sospechó:** al revisar los faltantes que quedaban, Duitama→Sogamoso tenía 19 pasajeros el 2026-01-10 (z = −40) marcado como válido, frente a ~1 000 en un día normal.
4. **Evidencia:** el 10 de enero cae en la ventana de `temporada_fin_anio`, así que la exención por "evento cercano" se aplicaba también a derrumbes que ningún evento explica. La versión corregida produjo el efecto contrario: marcaba como error la caída real del 1-ene en una ruta pendular (81 pasajeros, también real en 2021, 2022 y 2025).
5. **Corrección:** se añadió una regla de "caída extrema" (< 15 % de la mediana del mismo día de la semana) que se aplica incluso cerca de eventos, excepto en los propios festivos y el 24/31-dic.
6. **Lección:** las reglas de limpieza se validan mirando los casos que marcan **y** los que dejan pasar, ruta por ruta, en vez de confiar en una regla que "suena razonable".

## Módulo 1 — Modelos y operación 

Herramienta: Kiro (agente de IA del IDE), modelos Claude Opus 5.5 (planificación) y Claude Sonnet 5.5 (implementación), sesión del 2026-11-22.
Prompts generales de la sesión (resumidos con fidelidad): (1) *"Actúa como planificador técnico… soy la Persona 2… NO escribas código todavía: genera solo un plan"* con el alcance de baselines, redes, operación e interfaces del Módulo 1; (2) *"Implement this plan"* con el plan aprobado (`docs/plan_persona2.md`).

### H-M1-5. Fórmula del rezago del ingenuo estacional con un desfase (categoría: Matemática / Código)
1. **Prompt:** el de planificación; la IA redactó el punto 1 de la lista de verificación del plan.
2. **Respuesta de la IA:** "para horizonte h ≥ 7, usar el mismo día de la semana más reciente antes del origen (**rezago 7·⌈(h+1)/7⌉**)".
3. **Cómo se sospechó:** la IA al implementar `baselines.py::rezago_ingenuo` y comprobar el caso h = 7.
4. **Evidencia:** con h = 1, …, 30 y el primer día pronosticado como h = 1, la fórmula da 14 para h = 7, es decir un rezago de dos semanas; el día de la semana más reciente antes del origen está a 7 días. La fórmula correcta es 7·⌈h/7⌉ (equivale a `7·(⌊k/7⌋+1)` con k = h−1). Lo verifica `tests/test_m1_evaluacion.py::test_rezago_ingenuo` (rezagos 7, 7, 14, 14, 21, 35 para k = 0, 6, 7, 13, 14, 29) y la prueba de que corromper todo dato desde el origen no cambia el pronóstico.
5. **Corrección:** `docs/plan_persona2.md` (lista de verificación, punto 1) y la implementación usan 7·⌈h/7⌉.
6. **Lección:** una fórmula con índices se comprueba con los casos frontera (aquí h = 7 y h = 8) antes de escribirla en un documento; un desfase de uno en un rezago mezcla "mismo día de la semana" con "dos semanas atrás".

### H-M1-6. Norma de conducción atribuida a Colombia sin verificar (categoría: Normativa)
1. **Prompt:** el de planificación; la IA propuso los parámetros de `m1_operacion.yaml` con fuente.
2. **Respuesta de la IA:** que la capacidad por clase y el máximo de conducción diaria saldrían de normativa colombiana ("Decreto 1079 de 2015 para el transporte" y "norma de jornada para conductores de transporte público, por identificar").
3. **Cómo se sospechó:** la propia IA al buscar las fuentes antes de escribir el YAML.
4. **Evidencia:** (a) la búsqueda no halló ningún artículo verificable que fije las sillas por clase de vehículo; (b) la Circular 87 de 2026 (Ministerio de Transporte y Ministerio del Trabajo, 2-mar-2026, https://jurinfo.jep.gov.co/Normograma/compilacion/docs/circular_mintransporte_0087_2026.htm) **no fija ningún número**: remite al Código Sustantivo del Trabajo y al Convenio 153 de la OIT; (c) el art. 6.1 del Convenio 153 (https://compilacionjuridica.antioquia.gov.co/compilacion/compilacion/docs/cv_oit_0153_79.htm) fija 9 h de conducción por día, pero en las fuentes consultadas no se pudo confirmar que Colombia lo haya ratificado.
5. **Corrección:** `capacity_by_class` y `cycle_time.viaje_h` quedan como supuestos [S] declarados; `max_conduccion_dia_h = 9` se cita como estándar internacional de referencia con la salvedad de la ratificación (`configs/m1_operacion.yaml`). Los escalones de la Ley 2101 de 2021 se confirmaron en 6 fuentes secundarias coherentes, pero el texto oficial no se pudo abrir (error de certificado y tiempo de espera): queda marcado "PENDIENTE: contrastar el art. 3 con el texto oficial".
6. **Lección:** "hay una norma que lo dice" no es una fuente; se cita el artículo y se distingue la norma nacional del estándar internacional de referencia. Si no se puede abrir la fuente primaria, se declara en el mismo archivo.

### H-M1-7. Conversión a float64 en un dispositivo que no la soporta (categoría: Código)
1. **Prompt:** el de implementación (Tarea 9, medición CPU frente a MPS).
2. **Respuesta de la IA:** en `m1_demanda/train.py::PronosticadorRed.predecir`: `mus.append(mu.double().cpu().numpy())`.
3. **Cómo se sospechó:** falló el primer `python -m m1_demanda.benchmark_dispositivo` en MPS.
4. **Evidencia:** `TypeError: Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64. Please use float32 instead.` Con CPU funcionaba, por eso las pruebas anteriores no lo mostraron.
5. **Corrección:** `mu.cpu().double().numpy()`: primero a CPU y luego a doble precisión.
6. **Lección:** el código que "funciona en CPU" no está probado en GPU; el orden `.cpu()` antes de cambiar de tipo evita las restricciones de cada backend.

### H-M1-8. Prueba de sobreajuste que suponía una pérdida mínima inexistente (categoría: Matemática / Código)
1. **Prompt:** el de implementación (Tarea 9).
2. **Respuesta de la IA:** `tests/test_m1_mlp.py::test_sobreajusta_un_lote_pequeno` exigía `pérdida_final < 0,6 × pérdida_inicial`.
3. **Cómo se sospechó:** la prueba falló (0,925 frente a 0,6 × 1,070 = 0,642) aunque la red sí aprendía.
4. **Evidencia:** la pérdida de Poisson sin el término constante `log y!` no llega a 0; su mínimo con f = log(y/ℓ) es mean(r·(1 − log r)), r = y/ℓ, que para el lote vale 0,9192. Tras 1.500 pasos la red llega a 0,9194: cierra el 99,7 % de la brecha hasta el mínimo teórico y el pinball baja de 0,0704 a 0,0029.
5. **Corrección:** la prueba compara contra el piso analítico (cierra más del 90 % de la brecha y nunca baja del mínimo); misma lógica en `tests/test_m1_rnn.py`.
6. **Lección:** al probar el sobreajuste, calcular el mínimo alcanzable de la pérdida concreta; "debe bajar a cero" solo vale para pérdidas que tienen el cero como mínimo.

### H-M1-9. `main()` perdida al editar un archivo y no detectada por un `import` (categoría: Código)
1. **Prompt:** el de implementación (Tarea 12, modo `final` de `run.py`).
2. **Respuesta de la IA:** una edición de `m1_demanda/run.py` reemplazó la cabecera `def main(...)` y la creación del `ArgumentParser` por otras funciones.
3. **Cómo se sospechó:** la búsqueda en segundo plano de la RNN terminó de inmediato.
4. **Evidencia:** `NameError: name 'main' is not defined` en `run.py`, línea 264. La comprobación `python -c "import m1_demanda.run"` había dado "ok" porque la parte rota solo falla al ejecutarse como script.
5. **Corrección:** se repuso `main()`; se agregó `tests/test_m1_cli.py`, que ejecuta `python -m m1_demanda.run --help` y otros casos como proceso.
6. **Lección:** un `import` no prueba un punto de entrada; hay que ejecutarlo. Tras reemplazar texto en un archivo, releer el resultado completo y no solo la parte editada.

### H-M1-10. "El oráculo es el plan más barato" (categoría: Matemática / diseño)
1. **Prompt:** el de planificación; la IA redactó la prueba de la Tarea 13.
2. **Respuesta de la IA:** "el oráculo (demanda real) tiene costo ≤ el de los demás planes".
3. **Cómo se sospechó:** la IA al diseñar `forecast_value.py` (con ocupación objetivo φ < 1 el oráculo planea con holgura) y confirmado con los números.
4. **Evidencia:** en `reports/tables/m1_valor_pronostico.csv`, `ingenuo_puntual` cuesta 1,1545·10¹⁰ frente a 1,1610·10¹⁰ del oráculo (−0,56 %) y deja 15.585 pasajeros sin atender frente a 0 del oráculo.
5. **Corrección:** la invariante probada es "el oráculo deja cero pasajeros sin atender" (`tests/test_m1_valor.py::test_el_oraculo_no_deja_pasajeros_sin_atender`); el docstring de `forecast_value.py` explica que un plan con menos capacidad puede costar menos.
6. **Lección:** con holguras (φ < 1) la información perfecta no minimiza el costo total; se prueba la propiedad que sí se cumple y se mide la otra.

### H-M1-11. Edición fuera del alcance en el Makefile (categoría: Código / alcance)
1. **Prompt:** el de implementación (Tarea 2: corregir `demo-m1`/`train-m1`).
2. **Respuesta de la IA:** un `sed` con expresión regular cambió también los objetivos de M2 y M3 (`python -m m2_conduccion.run`, `python -m m3_recomendacion.run`).
3. **Cómo se sospechó:** la IA al leer la salida del `grep` posterior.
4. **Evidencia:** `grep -n run Makefile` mostraba cuatro líneas modificadas de módulos de otras personas.
5. **Corrección:** se revirtieron M2 y M3; `git diff Makefile` muestra solo `demo-m1` y `train-m1`.
6. **Lección:** un cambio con patrón general se acota al alcance pedido (aquí, M1) y se verifica con `git diff` antes de seguir.

### V-M1-1. Verificación (NO es un error de la IA): ecuación de la GRU, puerta de reinicio antes o después de la matriz recurrente (categoría: Conceptos / Matemática)
> Esta entrada documenta una **verificación** que evitó un posible error; la IA no llegó a escribir la forma incorrecta. Se incluye porque el enunciado pide documentar las verificaciones hechas, y no se cuenta como hallazgo de alucinación.

1. **Prompt:** el de implementación (fundamentación matemática de la arquitectura secuencial, pedida por el enunciado).
2. **Qué se consideró:** al preparar las ecuaciones de la GRU había dos formas habituales del candidato: `n_t = tanh(W_in x_t + b_in + W_hn (r_t ⊙ h_{t−1}) + b_hn)` (reinicio *antes* de la matriz recurrente, como en la presentación original) y `n_t = tanh(W_in x_t + b_in + r_t ⊙ (W_hn h_{t−1} + b_hn))` (reinicio *después*).
3. **Por qué se verificó:** las presentaciones de la GRU no coinciden entre sí y la página dinámica de PyTorch no se pudo leer (la herramienta devolvió vacío), así que no se podía confiar en recordar cuál usa la librería.
4. **Evidencia (experimento):** un paso de `nn.GRU` con pesos aleatorios, comparado contra ambas fórmulas con los pesos de la propia capa: la forma "reinicio después" reproduce la salida con tolerancia 10⁻⁶ (`True`); la forma "reinicio antes" no la reproduce (`False`). Mismo ejercicio con `nn.LSTM` (orden de puertas `i, f, g, o`): coincide. También se verificó el conteo de parámetros `3(d·h + h² + 2h)` para la GRU (5.952 con d = 28, h = 32) y `4(·)` para la LSTM (7.936) contra `sum(p.numel())`.
5. **Resultado:** `docs/math_foundations.md` (sección 5) escribe la ecuación de PyTorch y aclara que la variante alternativa no coincide con la librería.
6. **Lección:** una ecuación de una arquitectura se verifica contra la implementación que se usa, no contra otra presentación de la misma idea; basta con un paso con pesos aleatorios.

### H-M1-12. Evaluar una red con ventana de 56 días fallaba por la línea de comandos (categoría: Código)
1. **Prompt:** el de implementación (Tareas 4, 9 y 12: protocolo de evaluación común a todos los modelos).
2. **Respuesta de la IA:** `evaluate.py::evaluar_modelo` construía siempre las ventanas con `cfg_m1["window"]` (28 días), y `run.py --mode evaluate --modelo mlp` cargaba una red cualquiera sin comprobar su ventana.
3. **Cómo se sospechó:** al cambiar `run.py` para evaluar la red **final** (la que se defiende) en lugar de la corrida suelta de una semilla.
4. **Evidencia:** `python -m m1_demanda.run --mode evaluate --modelo mlp` → `ValueError: El modelo espera ventanas de 56 días, no 28.` La red final (la mejor de la búsqueda) usa ventana de 56; las pruebas anteriores solo evaluaban redes de ventana 28 o pasaban las ventanas a mano, así que el defecto no aparecía. Tras la corrección, la evaluación de la semilla 2026 por CLI da MASE de validación 0,824, igual que en `reports/tables/m1_semillas_mlp.csv`.
5. **Corrección:** `evaluar_modelo` usa `modelo.hp["window"]` cuando el modelo lo declara y difiere de la configuración; prueba `tests/test_m1_mlp.py::test_evaluar_modelo_usa_la_ventana_del_modelo`.
6. **Lección:** un protocolo de evaluación "común" debe probarse con el modelo final real, no solo con modelos de juguete con la configuración por defecto; una función que recibe un modelo y una configuración debe comprobar que son compatibles.

### H-M1-13. Fecha equivocada de la caída de demanda de fin de año en una ruta (categoría: Datos del mundo real)
1. **Prompt:** el de implementación (revisión de la figura `m1_pronostico_rutas_2023-12-02.png`).
2. **Respuesta de la IA:** "el 24–25 de diciembre cae a ~500–700 pasajeros y ningún modelo lo anticipa […] por ejemplo en Ipiales → Pasto y Sogamoso → Duitama", leído a ojo de la figura.
3. **Cómo se sospechó:** la IA, al preparar la explicación de los resultados, comprobó la afirmación contra los datos en lugar de contra la figura.
4. **Evidencia:** `data/m1_demanda/processed/series_diarias.csv.gz`, mínimo diario del 2 al 31 de diciembre de 2023. Ipiales → Pasto (`52356-52001`): 508 pasajeros el **20 de diciembre** (27 % de la mediana del mes), no el 24 o 25. Sí caen el 25 de diciembre `11001-25307` (650), `11001-50001` (669), `15238-15759` (580) y `15759-15238` (573), y el 24 `25307-11001` (957). `50001-11001` y `52001-52356` tienen su mínimo el 31 de diciembre, y `63001-66001` y `66001-63001` el 14 de diciembre.
5. **Corrección:** se corrige la afirmación: la caída de Navidad (24–25 de diciembre) ocurre en 5 de las 10 rutas y no en Ipiales → Pasto; el resto tiene su mínimo en otras fechas. Además, la frase "ningún modelo la anticipa (la banda del P90 no baja)" se comprobó con los pronósticos del origen 2023-12-02 para el 25 de diciembre en las 4 rutas con caída ese día: **ningún modelo anticipa la caída en la media** (p. ej. `15238-15759`: real 580; media del ingenuo 2.025, del GLM 1.535, de la MLP 1.950 y de la GRU 2.339), pero el P90 **sí cubre** el valor real en las 4 rutas y los 4 modelos, trivialmente, porque el real queda muy por debajo. El defecto es el sesgo de la media en ese día, no la cobertura.
6. **Lección:** una fecha o una cifra leída de una figura se verifica contra los datos antes de citarla en un texto.

### H-M1-14. Propuse ampliar la ventana hasta 112 días sin comprobar el historial de producción, y usé "presupuesto" sin precisar qué parte cambia (categoría: Conceptos / Código)
1. **Prompt:** *"Porque en la busqueda de hiperparametros el parametro window es 28 o 56"* y después *"Cambiar el presupuesto implica cambios para mis compañeros?"*
2. **Respuesta de la IA:** "la forma barata es ampliar `search.common.window` a `[28, 56, 84, 112]` […] Cambia el presupuesto declarado, así que hay que decidirlo antes de correrlo."
3. **Cómo se sospechó:** la pregunta de la Persona 2 sobre el presupuesto; al responderla, la IA comprobó qué cambiaría de verdad y qué le pasaría al pronóstico de producción con ventanas largas.
4. **Evidencia:** (a) `configs/m1_demanda.yaml`: `search.budget: 30` es el número de configuraciones y es independiente de `search.common.window`. Ampliar la lista de valores no cambia ese número (solo cambiaría si se sube `budget`); cambia el espacio, el tiempo de cómputo (la otra parte del presupuesto según el enunciado) y cuántas configuraciones caen en cada valor (≈ 7,5 con 4 valores frente a ≈ 15 con 2). (b) Rutas con historial válido en el origen de producción 2026-03-31, calculado con `construir_ventanas(..., con_objetivo=False)`: ventana 28 → 10/10; 56 → 10/10; 84 → 9/10 (cae `15238-15759`, por el hueco del 8 al 23 de enero de 2026); 90 y 112 → **0/10**, porque el historial cruza diciembre de 2025, que no tiene datos: el tramo contiguo más largo antes del 31 de marzo son 89 días, desde el 1 de enero.
5. **Corrección:** se aclaró a la Persona 2 que ampliar el espacio de ventanas no cambia el número de configuraciones (30) pero sí el tiempo, que una ventana de 90 días o más no se puede usar en producción con los datos actuales (todas las rutas caerían al respaldo del ingenuo) y que 84 deja una ruta con ese respaldo. No se modificó ningún archivo de código ni de configuración.
6. **Lección:** antes de proponer un cambio de hiperparámetro, comprobar sus restricciones aguas abajo (aquí, el historial disponible en el origen de producción); y al hablar de "presupuesto" decir qué componente cambia: número de configuraciones, tiempo o espacio de búsqueda.

### H-M1-15. Conteo de hallazgos desactualizado en `docs/ai_usage.md` (categoría: Código / documentación)
1. **Prompt:** *"Si, agrega 84 a la ventana para ver si las redes pueden mejorar"* (al actualizar la documentación tras la nueva corrida).
2. **Respuesta de la IA:** `docs/ai_usage.md`, sección del Módulo 1: "**Ocho** errores concretos y verificables […] (H-M1-5 a H-M1-12 […])".
3. **Cómo se sospechó:** la IA, al buscar cifras desactualizadas en los documentos después de la corrida con ventana 84.
4. **Evidencia:** `grep -c` sobre `docs/hallucination_hunt.md` devuelve **10** entradas H-M1-5 a H-M1-14 en el momento de la revisión (las entradas H-M1-13 y H-M1-14 se habían agregado dos turnos antes y el conteo no se actualizó).
5. **Corrección:** `docs/ai_usage.md` ahora dice "Once errores […] (H-M1-5 a H-M1-15)" e incluye los tres hallazgos nuevos.
6. **Lección:** un conteo que se escribe a mano en un documento se queda atrás; hay que derivarlo del archivo fuente (`grep -c`) cada vez que se agrega una entrada, o evitar escribirlo.

### H-M1-16. Presupuesto de búsqueda declarado en 30 cuando se habían explorado 46 y 41 configuraciones (categoría: Conceptos / reproducibilidad)
1. **Prompt:** *"Crees que el trabajo es más completo con estos cambios?"* (tras repetir la búsqueda con ventana en `{28, 56, 84}`).
2. **Respuesta de la IA:** en `docs/plan_persona2.md` (secciones 11 y 12), en `m1_demanda/README.md` y en la columna `configuraciones_evaluadas` de `reports/tables/m1_comparacion.csv`: "30 configuraciones por familia" / "Misma semilla de búsqueda y mismo presupuesto (30 configuraciones por familia)", después de haber hecho **dos** búsquedas de 30 entrenamientos.
3. **Cómo se sospechó:** la IA, al valorar si el trabajo había quedado más completo, contó las configuraciones realmente exploradas entre las dos búsquedas.
4. **Evidencia:** comparación de `reports/tables/historial/m1_busqueda_<familia>_v1_ventana_28_56.csv` con `reports/tables/m1_busqueda_<familia>.csv` (todos los hiperparámetros): MLP, 60 entrenamientos y **46 configuraciones distintas** (14 repetidas, 16 nuevas), 157 s + 144 s = 301 s; GRU, 60 entrenamientos y **41 distintas** (19 repetidas, 11 nuevas), 921 s + 1.009 s = 1.930 s. El enunciado exige declarar cuántas configuraciones se entrenaron por familia porque una red que "gana tras 200 intentos" frente a un baseline ajustado una vez no es una comparación justa sin esa aclaración.
5. **Corrección:** `configs/m1_demanda.yaml` (`search.previous_only_configs`), `m1_demanda/run.py::presupuestos_declarados`, `reports/tables/m1_comparacion.csv` regenerada (solo cambió esa columna: 46 y 41), README y plan actualizados, tablas de la primera búsqueda guardadas en `reports/tables/historial/`, y pruebas `tests/test_m1_final.py::test_presupuesto_declarado_suma_las_busquedas_previas` y `::test_el_presupuesto_declarado_coincide_con_las_tablas_de_busqueda`.
6. **Lección:** el presupuesto de búsqueda es el esfuerzo acumulado, no el de la última corrida; cada vez que se repite una búsqueda hay que sumar lo explorado antes, y guardar las tablas de las búsquedas previas para poder verificarlo.
### H-M1-17. "Las redes no superan al GLM en test" dicho solo con MASE (categoría: Conceptos / interpretación de resultados)
1. **Prompt:** *"Crees que el trabajo es más completo con estos cambios?"* y después *"Porque las redes no mejoran, se debe a los datos y como se podria hacer que superaran estas dificultades?"*
2. **Respuesta de la IA:** "Las redes siguen sin superar al GLM en test. MASE de test: GLM 0,884, MLP 0,897, GRU 0,905" y en la pregunta siguiente se trató ese resultado como "las redes no mejoran", sin mirar las demás métricas de la misma tabla.
3. **Cómo se sospechó:** la IA, al redactar la discusión de `docs/m1_discusion_y_flota.md`, leyó todas las columnas de `reports/tables/m1_comparacion.csv` en lugar de solo el MASE.
4. **Evidencia:** `reports/tables/m1_comparacion.csv`, partición `test` (media de 30 semillas): MAE GLM 258,9 frente a 253,4 (MLP cfg1), 248,2 (MLP cfg2) y 251,9 (GRU cfg2); RMSE GLM 431,0 frente a 412,3, 412,5 y 406,0; pinball escalada GLM 0,243 frente a 0,225, 0,226 y 0,227. Por ruta (`m1_metricas_*.csv`), Bogotá → Girardot tiene MASE 0,76 en el GLM y 0,46 a 0,48 en las redes. En `post_hueco` el GLM sí es mejor en las tres métricas (MASE 0,871 frente a 0,920 y 0,923; MAE 248,5 frente a 257,0 y 260,9).
5. **Corrección:** el resultado correcto es mixto: las redes pierden por poco en MASE y ganan en MAE, RMSE y pinball de test, y pierden en `post_hueco`. Así quedó en `docs/m1_discusion_y_flota.md` (sec. 2) y en `docs/plan_persona2.md`. No cambió ningún código ni tabla.
6. **Lección:** una métrica agregada que promedia rutas con el mismo peso no resume el resultado; antes de afirmar que un modelo "no supera" a otro hay que comparar todas las métricas de la tabla, la partición `post_hueco` y el desglose por ruta.


## Módulo 2 — Clasificación de conducción distractiva

Herramienta: asistente de IA en VS Code, durante la revisión del Módulo 2 (noviembre de 2026).

### H-M2-1. Confundir el alcance del caso de uso con la implementación de un sistema vehicular (categoría: Interpretación del enunciado / alcance)
1. **Prompt:** «1. Caso de uso. Describe quién recibe la alerta, en qué momento, qué acción desencadena y qué restricciones impone el vehículo (cámara, cómputo disponible, latencia).»
2. **Respuesta de la IA:** «La alerta temporal y la integración vehicular son propuestas, no funciones implementadas», y lo presenté como algo que impedía considerar completo el módulo.
3. **Cómo se sospechó:** al releer el requisito, se observó que pide **describir** el caso de uso y sus restricciones; no exige implementar una cámara en vivo ni un sistema de alertas instalado en un vehículo.
4. **Evidencia:** `docs/m2_informe_tecnico.md`, sección “Caso de uso y presupuesto de operación”, identifica al conductor como destinatario, describe la acción esperada y especifica cámara, procesamiento en borde y metas de latencia. El informe distingue esas decisiones de diseño para el piloto de las funciones del prototipo.
5. **Corrección:** la ausencia de integración vehicular no incumple por sí sola el requisito académico de describir el caso de uso. Sí limita la preparación para una instalación real; son conclusiones distintas.
6. **Lección:** antes de evaluar un requisito, hay que respetar su verbo y entregable. “Describir” no equivale a “implementar”; también hay que distinguir cumplimiento académico de preparación para producción.

### H-M2-2. Tratar la falta temporal del checkpoint como incumplimiento del módulo (categoría: Interpretación del enunciado / reproducibilidad)
1. **Prompt:** «5. Redes neuronales. Construye y compara: (a) una red convolucional diseñada y entrenada por ustedes desde cero, y (b) una red preentrenada con ajuste fino (transfer learning). Optimicen arquitectura, aumento de datos, regularización, optimizador y tasa de aprendizaje con un método de búsqueda justificado.»
2. **Respuesta de la IA:** «El checkpoint no está publicado […] Para probar la demo desde un clon se debe entrenar primero o disponer del checkpoint», y lo incluí entre las razones para no considerar el módulo completo.
3. **Cómo se sospechó:** el requisito pide construir, ajustar y comparar redes; no dice que los pesos entrenados deban publicarse. El README también documenta cómo entrenar el modelo.
4. **Evidencia:** `m2_conduccion/run.py` guarda `models/m2_conduccion/best.pt` al terminar el entrenamiento. La ausencia del checkpoint en GitHub en el momento de aquella revisión afectaba la ejecución inmediata de la demo, no demostraba que faltara implementar la tarea. Desde entonces, `models/m2_conduccion/best.pt` está publicado con Git LFS en el repositorio.
5. **Corrección:** debí describir la falta temporal del archivo como una limitación de distribución y reproducibilidad inmediata, no como incumplimiento del requisito de entrenamiento y comparación.
6. **Lección:** hay que separar los requisitos funcionales de los artefactos opcionales de distribución, comprobar qué pide literalmente la rúbrica y fechar las observaciones que pueden cambiar con publicaciones posteriores.

## Módulo 3 — Sistema de recomendación

Herramienta: ChatGPT, durante el desarrollo y la revisión del recomendador neuronal C5.

### V-M3-1. Comparación de pérdidas BCE sobre conjuntos con distinta composición (categoría: Matemática / Conceptos — metodología de evaluación)

> El prompt y la respuesta siguientes son reconstrucciones simuladas del problema metodológico. La evidencia experimental corresponde al trabajo realizado, pero el intercambio no es una transcripción auténtica. Esta entrada se registra como verificación metodológica y no se cuenta como hallazgo confirmado de alucinación.

1. **Prompt (reconstrucción):** «¿Cómo puedo graficar y comparar la pérdida BCE de entrenamiento y validación de mi recomendador neuronal para detectar sobreajuste, si entrenamiento tiene ejemplos positivos y negativos, pero validación solo positivos?»
2. **Respuesta de la IA (reconstrucción simulada):** «Calcula la pérdida BCE de cada época utilizando las muestras disponibles en entrenamiento y validación. Grafica ambas curvas y compáralas directamente. Si la pérdida de entrenamiento disminuye mientras la de validación aumenta, significa que el modelo está presentando sobreajuste y puedes utilizar esta diferencia para determinar cuándo detener el entrenamiento».
3. **Cómo se sospechó:** al revisar la composición de las particiones se identificó que entrenamiento contiene 426 interacciones positivas y 1.014 negativas, mientras que validación contiene únicamente 51 positivas. Aunque ambas pérdidas se calculen mediante Binary Cross-Entropy (BCE), sus valores no constituyen evaluaciones equivalentes; la divergencia entre las curvas no demuestra por sí sola sobreajuste.
4. **Evidencia (experimento):** `data/m3_recomendacion/processed/train.csv`, `data/m3_recomendacion/processed/val.csv`, `m3_recomendacion/experiments/train.py` y `reports/figures/m3/fig_m3_14_train_val_positive_loss_original.png`. Durante el entrenamiento se observó que la BCE de entrenamiento disminuía mientras la BCE de validación sobre positivos aumentaba. Esta tendencia no puede atribuirse exclusivamente al sobreajuste, dadas las diferencias en la composición de las muestras.
5. **Corrección:** se conservó la BCE de validación sobre positivos como diagnóstico parcial, con su limitación explícita en el código y la figura. Se mantuvo NDCG@3 como criterio de selección y parada temprana: mejor NDCG@3 de 0,7423 en la época 5 y parada en la época 20, con paciencia de 15 épocas. La selección no dependió de comparar directamente ambas curvas BCE.
6. **Lección:** una solución ejecutable puede conducir a interpretaciones metodológicas incorrectas. Antes de comparar pérdidas se debe revisar la composición de las muestras y el significado de cada medición. En un sistema de recomendación, NDCG@K permite evaluar la calidad del ordenamiento de los destinos relevantes.

## Integración de la aplicación web — Sebastián Cataño

### Fallo de importación al abrir Demanda y flota (categoría: Código)

1. **Prompt literal.** «Implementa una aplicación en Streamlit que integre los módulos de demanda y flota, conducción distractiva y recomendación de destinos. Utiliza los modelos guardados por el equipo, reutiliza la pantalla de conducción existente y verifica que los tres módulos funcionen al navegar desde el menú principal.
2. **Respuesta de la IA.** ChatGPT generó el archivo de arranque `app/app.py` y la página de demanda con la importación `from app.services.forecast_service import escenario, rutas`.
3. **Cómo lo detecté.** Las pruebas de las páginas por separado pasaron. Abrí la aplicación completa y, al entrar a **Demanda y flota** desde el menú, la pantalla quedó sin pronóstico.
4. **Evidencia.** Al iniciar con `python -m streamlit run app/app.py` y entrar a esa página, apareció `No module named 'app.services'; 'app' is not a package`. Streamlit buscaba primero en la carpeta del archivo de entrada y Python encontraba `app/app.py` al intentar importar el paquete `app`.
5. **Corrección.** Agregamos `app/__init__.py` y pusimos la raíz del repositorio primero en la ruta de importación. Reinicié la aplicación y comprobé que el pronóstico aparecía y que los despachos aumentaban al bajar la ocupación del 75 % al 50 %. [Corrección en el commit ecf8225](https://github.com/Nicorb72/aplicaciones-de-redes-neuronales-en-sistemas-de-recomendaci-n-e-im-genes/blob/ecf82253bfb185d9ecf0357858c89e8a7ff34849/app/app.py#L9)
6. **Lección.** Además de las pruebas por separado, hay que arrancar la aplicación completa y abrir los módulos desde el menú, tal como lo haría un usuario.
### H-M1-18. "Reentrenar con otra versión de PyTorch cambia la tercera o cuarta decimal" (categoría: Conceptos / reproducibilidad)
1. **Prompt:** *"Todo es reproducible y hay comandos y explicaciones claras?"*
2. **Respuesta de la IA:** "Reentrenar con otra versión de PyTorch o en otro sistema operativo puede cambiar la tercera o cuarta decimal. Los modelos se entrenaron con PyTorch 2.15.0 en Mac y la app usa 2.10.0."
3. **Cómo se sospechó:** la IA, al probar un clon limpio desde GitHub, reentrenó una semilla registrada en los dos entornos en vez de suponer el tamaño de la diferencia.
4. **Evidencia:** reentrenar la configuración final 1 del MLP con la semilla 2026 (`reports/tables/m1_semillas_mlp.csv`). Con PyTorch 2.15.0: MASE de validación, prueba y `post_hueco` de 0,8770, 0,8826 y 0,9179, idénticos a lo registrado (diferencia 0,0000), 64 épocas. Con PyTorch 2.10.0: 0,8943, 0,8682 y 0,9073, es decir +0,0173, −0,0144 y −0,0106, con las mismas 64 épocas. Esas diferencias están en la **segunda** cifra decimal y son del tamaño de la desviación entre semillas (0,013 a 0,021). Con PyTorch 2.15.0 en un entorno virtual nuevo creado desde `requirements.txt`, la GRU (configuración 2, semilla 2026) también reproduce exactamente (0,8342, 0,9124 y 0,9247). Las tablas que se regeneran desde los pesos guardados (`m1_valor_pronostico.csv`, `m1_temporada_alta.csv`, etc.) coinciden hasta 1e-14 en ambos entornos.
5. **Corrección:** el `README.md` raíz dice que los números de entrenamiento solo se reproducen con las versiones de `requirements.txt` (PyTorch 2.15.0) y que con otras versiones cambian al nivel del ruido entre semillas, mientras que la aplicación y las tablas derivadas de los pesos guardados no dependen de eso.
6. **Lección:** el tamaño de una diferencia entre versiones o entornos se mide con un reentrenamiento de una semilla conocida; no se estima de memoria.
