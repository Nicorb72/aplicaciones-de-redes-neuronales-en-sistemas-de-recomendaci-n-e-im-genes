# Ética

El enunciado pide una sección de ética con manejo de datos, privacidad de conductores y usuarios, sesgos de los conjuntos de datos y riesgos de cada sistema si se implementara. Esta página tiene una parte por módulo. Las tres partes están redactadas. La del Módulo 1 es de la Persona 2; las de M2 y M3 se redactaron a pedido del equipo a partir de `docs/m2_informe_tecnico.md` y `m3_recomendacion/README.md`, y las Personas 3 y 4 deben revisarlas.

Las cifras salen de `reports/tables/` y de `docs/m1_discusion_y_flota.md`. Las normas citadas están en `docs/references.md`.

## Módulo 1: pronóstico de demanda y dimensionamiento de flota

### 1. Datos y privacidad

* **No hay datos personales en los datos de entrada.** El conjunto de la Superintendencia de Transporte (`eh75-8ah6`, datos.gov.co) tiene 10 variables: terminal, clase de vehículo, nivel de servicio, municipio de origen y de destino, fecha, hora, tipo de despacho, número de despachos y número de pasajeros (`reports/tables/m1_diccionario_variables.csv`). Son conteos por terminal, ruta, hora y clase de vehículo. No identifican a pasajeros ni a conductores, y el módulo no los cruza con otras fuentes.
* **Riesgo residual bajo.** Un conteo por terminal, hora y clase de vehículo en horas de poco tráfico podría describir el servicio de una sola empresa. Es una observación, no un caso comprobado. Los modelos trabajan con totales diarios por ruta, no con ese nivel de detalle.
* **Conductores como cifras agregadas.** La plantilla se calcula como un número por corredor a partir de la demanda, la jornada, el descanso y un ausentismo supuesto de 8 %. El código no usa datos individuales de ningún conductor.
* **Si se implementara con datos reales de la empresa** (nombres, horarios, incapacidades, rutas asignadas por persona), esos datos serían personales y estarían bajo la Ley Estatutaria 1581 de 2012 (protección de datos personales). Habría que definir e informar la finalidad y pedir el consentimiento previo, expreso e informado (art. 4). Este sistema no debería usarse para evaluar a conductores individuales: no está diseñado ni validado para eso.

### 2. Conductores: condiciones de trabajo y seguridad vial

* El cálculo de la plantilla respeta tres límites: la jornada semanal de la Ley 2101 de 2021 (47, 46, 44 y 42 h según la fecha; verificada en el texto oficial), un día de descanso a la semana (se modela con 6 de 7 días trabajados) y un máximo de 9 h de conducción al día tomado del Convenio 153 de la OIT. De estos, **no se confirmó que Colombia haya ratificado el Convenio 153**, así que el límite de 9 h es una referencia y no una norma nacional verificada.
* **Un supuesto demasiado laxo termina en conductores con horas de más.** En la sensibilidad (`m1_sensibilidad.csv`, plan `mlp_p90`), bajar 10 % el máximo de conducción diaria sube la plantilla 10,9 %. Si la empresa usara un límite más alto que el real, la plantilla saldría corta y la diferencia se cubriría con horas extra y fatiga.
* **Contratación temporal en temporada alta.** La recomendación de flota propone conductores temporales para los picos (unos 197 de 653 en el plan P90 de producción). Deben tener los mismos descansos y límites de conducción que los fijos. Un plan que dependa de temporales con peores condiciones traslada el costo del pico a los trabajadores.

### 3. Sesgos y límites de los datos

* **Huecos de reporte.** El periodo con reporte completo es 2021-01-01 a 2023-12-31, 2025-01-01 a 2025-11-29 y 2026-01-01 a 2026-03-30 (`docs/m1_datos_y_eda.md`). Todo 2024 falta. Los modelos se entrenan con datos de 2021 a mediados de 2023 y se validan y prueban en el segundo semestre de 2023. La demanda de 2025 y 2026 se evalúa aparte (`post_hueco`) y ahí las redes rinden peor que el GLM.
* **Demanda censurada.** El pasajero que no consigue silla no aparece en los datos. Los picos quedan subestimados justo donde la oferta es más escasa. No se modela la censura; se miden indicios (`m1_censura_indicios.csv`).
* **Solo pasajeros de origen.** El dato cuenta pasajeros que abordan en la terminal de origen del despacho, no la ocupación real del vehículo ni a quien sube en tránsito. Las capacidades por clase de vehículo y la ocupación de 0,75 son supuestos.
* **Cobertura limitada.** Son 5 corredores y 10 series de las empresas que reportan a la Superintendencia. No describen el transporte informal ni otras regiones.
* **Error desigual entre rutas.** En test, la red final baja el MASE de Bogotá → Girardot de 0,76 (GLM) a 0,48, pero en Pasto → Ipiales queda en 1,09 a 1,20 frente a 0,84 del GLM. Si se usara el mismo modelo para todas las rutas sin vigilar su error por ruta, la calidad del servicio planeado variaría entre regiones.

### 4. Riesgos si el sistema se implementara

* **Pasajeros sin atender.** Con los costos supuestos, los planes con la media de las redes dejan entre 5.285 y 6.107 pasajeros sin atender por horizonte de 30 días (promedio de 10 orígenes de test), frente a 3.393 del GLM. Entre el 53 % y el 81 % de los pasajeros sin atender de cada plan cae en temporada alta, cuando más personas necesitan viajar (`m1_temporada_alta.csv`).
* **El plan más barato no es el más justo.** Que un plan salga más barato depende de que perder un pasajero cueste 30.000 COP, un supuesto. Cuánto vale un pasajero varado es una decisión de la empresa y del regulador, no de un modelo. Por eso se entrega el barrido de costos (`m1_valor_costo_no_atendido.csv`) y no una única recomendación.
* **Cobertura del P90 menor a la nominal.** Cubre entre 0,81 y 0,84, no 0,90. Un gerente que lea "P90" como "casi seguro" subestimaría el riesgo.
* **Exceso de confianza en un solo mes.** El reparto de flota (propia, arrendada, convenio) sale de un mes de producción que cae en Semana Santa. No debe extrapolarse a un año.
* **Efectos ambientales y de congestión.** Planear con el P90 cuesta entre 9 % y 13 % más que el plan perfecto y supone más despachos y vehículos. No se estimaron emisiones ni congestión.
* **Cambio en los datos.** La demanda cambia (pospandemia, eventos, nuevas rutas). Una ruta como Duitama → Sogamoso ya cae al pronóstico ingenuo en producción por un hueco de datos de enero de 2026. Sin seguimiento, el modelo envejece sin que nadie lo note.

### 5. Mitigaciones propuestas

* Las decisiones de flota las toma una persona que ve el pronóstico, la banda y los supuestos. El sistema recomienda, no decide.
* Reportar siempre el P90 junto con su cobertura observada y reentrenar o recalibrar si baja.
* Reemplazar los supuestos [S] de `configs/m1_operacion.yaml` por datos de la empresa antes de usar el resultado.
* Vigilar el error por ruta, no solo el promedio.
* Mantener iguales los límites de descanso y conducción para conductores fijos y temporales.
* Revisión jurídica de la figura de arrendamiento y de convenio entre empresas antes de contratar. No se verificó contra el Decreto 1079 de 2015 ni otra norma.

### 6. Uso de inteligencia artificial

El uso de IA en este módulo, incluidos los errores que cometió y cómo se detectaron, está en `docs/ai_usage.md` y `docs/hallucination_hunt.md` (H-M1-5 a H-M1-17 para la Persona 2).

## Módulo 2: clasificación de imágenes de conducción

Base: `docs/m2_informe_tecnico.md` (cifras y política de alertas). Redactado por la Persona 2 a pedido del equipo; las Personas 3 y 4 deben revisarlo contra su trabajo.

### 1. Datos y privacidad

* **Son fotos de personas.** El conjunto es el de Afridi y colaboradores (artículo con DOI 10.1016/j.dib.2025.111529; datos en Mendeley Data, DOI 10.17632/mzb4b6dff3.1): según los autores, 178 conductores de 20 a 50 años fotografiados en Ashulia (Dhaka) en carros particulares y buses públicos. Las imágenes muestran cara, manos y cabina.
* **No se documentó el consentimiento.** El informe técnico no dice si los conductores autorizaron el uso de su imagen ni bajo qué licencia se publican las fotos. Eso debe confirmarse en el artículo y en la ficha de Mendeley antes de publicar. Las figuras 1 y 3 del informe reproducen fotos del conjunto.
* **Sin identificadores de conductor.** El archivo no trae identificador de conductor, de sesión ni de foto original. Es imposible comprobar si una misma persona aparece en entrenamiento y en prueba (ver el apartado de sesgos).
* **Si se usara en una flota colombiana**, las imágenes de la cabina serían datos personales y, por mostrar el rostro, podrían considerarse datos biométricos. La Ley Estatutaria 1581 de 2012 los incluye entre los datos sensibles (art. 5) y prohíbe su tratamiento salvo excepciones, entre ellas la autorización explícita del titular (art. 6). Si la imagen cuenta como biométrica según su uso (la clasificación de conducta no identifica a la persona) es una pregunta jurídica que debe resolver el área legal antes de un piloto.
* **Lo que propone el informe técnico**: procesar en un equipo en el vehículo, enviar a supervisión solo conteos y marcas de tiempo por defecto, y restringir el acceso y la retención de cualquier clip de revisión.

### 2. Sesgos y límites de los datos

* **Contexto distinto al de la empresa.** Los datos se tomaron en Bangladesh con dos modelos de teléfono, y no en cabinas de buses colombianos. El informe señala que la posición de la cámara, el lado del volante, la cabina, los uniformes y las rutas pueden cambiar la apariencia de las clases y su prevalencia.
* **Origen parcial incierto.** El 91,1 % de las imágenes legibles (6.629) tiene resolución 640 × 480 y no trae el campo EXIF de cámara. Sus nombres y su encuadre lateral de cabina son compatibles con la competición State Farm Distracted Driver Detection de Kaggle, anterior a la recolección declarada. Es un indicio, no una comprobación. Si fueran fotos de esa competición, cambian la autoría, la licencia y el consentimiento aplicables.
* **Etiquetas ambiguas.** En 51 de los 544 grupos de imágenes casi idénticas aparecen varias etiquetas. La clase «otros» (16,3 % de las imágenes) agrupa conductas distintas, y el informe advierte que su uso para alertar debe validarse por subtipo.
* **La prueba mide poco.** Un grupo reúne 6.188 imágenes y queda entero en entrenamiento, por eso el reparto real es 85,2 % / 7,4 % / 7,4 % en lugar de 70 / 15 / 15. La prueba tiene 536 imágenes y 260 grupos visuales. El informe la describe como una prueba de cambio de encuadre dentro del archivo y no de generalización a otros conductores. La comprobación de fuga cubre las transformaciones probadas y, por ejemplo, no recuperó recortes asimétricos al 80 % desde una esquina.
* **Una clase se trata como «sin alerta».** «Giro» queda sin alerta porque mirar espejos o puntos ciegos es esperable. Es una decisión de diseño con consecuencias: una distracción real al girar la cabeza no se alertaría.

### 3. Riesgos si el sistema se implementara

* **Rendimiento insuficiente para alertar en cabina.** El mejor modelo (ResNet-18 con ajuste fino) alcanza 49,4 % de exactitud y 0,447 de F1 macro en prueba. Al umbral 0,40 da 388,1 falsas alarmas por 1.000 imágenes y ninguna omisión en esa muestra: alerta en el 95,9 % de las fotos, incluido el 90,4 % de las que no tienen distracción. Con el umbral 0,75, las falsas alarmas bajan a 54,1 por 1.000, pero omite el 70,3 % de las distracciones. La sensibilidad para «hablar» es de 17,8 %. El propio informe limita el uso a evaluación offline.
* **Fatiga por alertas.** Un conductor que recibe avisos casi todo el tiempo aprende a ignorarlos, y la falsa sensación de vigilancia puede restar atención a una alerta real. El informe pide medirla en un piloto antes de emitir avisos sonoros.
* **Vigilancia laboral.** Una cámara en cabina que evalúa la conducta de un trabajador puede usarse para sancionar, presionar o comparar a conductores. Con tantas falsas alarmas, el riesgo es sancionar a personas que no estaban distraídas. Un evento marcado nunca debería producir una consecuencia disciplinaria sin revisión humana.
* **Costo asimétrico supuesto.** El umbral parte de que omitir una distracción cuesta 5 veces más que una falsa alarma. Es un supuesto de valor y no un dato; cambiarlo cambia el umbral y quién carga con las falsas alarmas.
* **Interpretabilidad limitada.** El mapa de Grad-CAM muestra qué regiones influyeron en la decisión, pero no prueba que el modelo use la conducta correcta. Un mapa convincente no sustituye la validación con datos propios.

### 4. Mitigaciones

* Mantener el sistema en evaluación offline hasta cumplir los criterios de un piloto.
* Piloto en sombra (sin avisos al conductor) con buses y vehículos livianos de varias rutas y turnos, doble anotación de eventos y una tercera persona para resolver desacuerdos, como propone el informe. Reservar conductores, vehículos y trayectos completos para una prueba independiente.
* Fijar con Seguridad Vial los límites de aceptación (falsas alarmas por hora, omisiones por 100 eventos) antes del piloto.
* Procesamiento local, conteos y marcas de tiempo en lugar de video por defecto, acceso restringido y retención limitada de clips.
* Informar a los conductores, obtener autorización cuando corresponda y consultar al área jurídica sobre la Ley 1581 de 2012.
* No usar las alertas como único criterio para decisiones laborales.
* Confirmar el consentimiento y la licencia del conjunto, y la procedencia de la serie 640 × 480, antes de publicar imágenes.

## Módulo 3: recomendación de destinos

Base: `m3_recomendacion/README.md`, incluida su sección 14. Redactado por la Persona 2 a pedido del equipo; las Personas 3 y 4 deben revisarlo contra su trabajo.

### 1. Datos y privacidad

* **Fuente.** *Travel Recommendation Dataset (India Travel Recommender System Dataset)* de Aman Mehra, en Kaggle: 999 usuarios, 5 destinos únicos tras consolidar el catálogo y 1.644 pares usuario–destino. El propio README advierte que **debe verificarse si los registros son reales o sintéticos** y que el repositorio no acredita observaciones de clientes reales.
* **Si fueran reales**, el historial de viajes y las calificaciones de una persona revelan sus hábitos y ubicaciones, y estarían bajo la Ley 1581 de 2012: finalidad legítima e informada al titular y consentimiento previo, expreso e informado (art. 4). **Si son sintéticos**, no hay personas afectadas, pero las conclusiones no se pueden presentar como comportamiento de clientes.
* **La aplicación muestra el historial de cada usuario** junto con sus recomendaciones, como pide el enunciado. En un servicio real eso solo debería ocurrir con el propio usuario autenticado. El README ya indica no mostrar historiales de terceros sin autorización.
* **Los destinos son de India**, y la empresa del caso es colombiana. Los resultados no se transfieren a los destinos reales de la empresa.

### 2. Sesgos y límites de los datos

* **Catálogo mínimo.** Con 5 destinos y K = 3, el sistema recomienda más de la mitad del catálogo a cada usuario, así que las métricas de ranking (NDCG@3, Recall@3) son poco exigentes. Recall@3 en prueba va de 0,88 a 0,96 en los tres modelos.
* **Muestras pequeñas.** La validación tiene 51 usuarios, la prueba 52, y los usuarios nuevos 9 (validación) y 36 (prueba). Las diferencias entre modelos son inestables: con la semilla 42 el colaborativo lidera en validación (NDCG@3 0,7474), y en prueba gana la popularidad (0,7640 frente a 0,6774 del recomendador neuronal y 0,6440 del colaborativo). El README advierte que no se debe afirmar que el modelo neuronal superó a las líneas base en prueba.
* **Sesgo de popularidad.** La línea base más simple, recomendar lo más frecuente, queda primera en la prueba final. Eso muestra cuánto del comportamiento observado se explica por los destinos dominantes, y también que un recomendador puede reforzarlos.
* **Perfiles discretos.** Un usuario nuevo solo puede elegir entre tres perfiles de preferencias (por ejemplo, `Beaches, Historical`). Un gusto fuera de esas combinaciones no está representado. En usuarios nuevos, la estrategia global solo cubre el 60 % del catálogo (cobertura 0,6000), frente a 1,0 de la basada en preferencias.
* **Solo calificaciones observadas.** Los negativos son interacciones observadas con calificación menor a 4; los destinos no visitados no cuentan como rechazo. Es una decisión razonable, pero omite a quien no visitó un destino por precio, distancia o desconocimiento.

### 3. Riesgos si el sistema se implementara

* **Bucle de retroalimentación.** Si se recomienda lo popular y los usuarios eligen lo recomendado, los datos futuros refuerzan esos mismos destinos. Los menos frecuentes quedan menos expuestos, con efecto sobre las comunidades que dependen de ellos.
* **Intereses comerciales.** Una empresa puede querer promover los destinos de mayor margen. El modelo no distingue entre lo que le conviene al usuario y lo que le conviene a la empresa, y el usuario no vería esa diferencia.
* **Puntaje mal interpretado.** El modelo neuronal produce un *logit* que se pasa por una sigmoide. El README aclara que no es una probabilidad comercial calibrada. Mostrarlo como "92 % de afinidad" engañaría al usuario.
* **Métricas que no miden satisfacción.** NDCG y popularidad no miden compra, conversión ni satisfacción real.
* **Usuario desconocido.** Un perfil no observado recibe un error claro y no una recomendación inventada. Es la decisión correcta y debe mantenerse.

### 4. Mitigaciones

* Verificar y citar en el informe si los datos son reales o sintéticos antes de describir los resultados como comportamiento de clientes.
* Mostrar el historial solo al usuario autenticado, con finalidad informada y retención limitada.
* Medir la exposición por destino y la concentración de las recomendaciones, no solo NDCG, y revisarlas periódicamente.
* Explicar al usuario por qué se le recomienda un destino y no presentar el puntaje como probabilidad.
* Permitir que el usuario corrija su perfil o lo reinicie.
* Ampliar el catálogo y evaluar con muestras mayores antes de sacar conclusiones sobre qué modelo es mejor.
* Conservar versiones de datos, semillas y métricas, como indica el README.
