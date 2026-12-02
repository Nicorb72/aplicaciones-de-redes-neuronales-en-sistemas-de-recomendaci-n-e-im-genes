# Referencias

Formato APA 7.ª edición. El enunciado exige que cada referencia exista, se pueda verificar y esté citada en el texto: una referencia inexistente se penaliza. Cada entrada indica **dónde se usa** y **cómo se verificó**. Quien agregue una referencia debe abrirla (DOI, página de la revista o texto oficial) antes de incluirla, y si no puede, ponerla en "Pendientes de verificación", no en la lista.

Estado: las secciones 1 y 2 cubren el Módulo 1 y la 3 los Módulos 2 y 3.

## 1. Referencias del Módulo 1

### 1.1 Métodos y modelos (Persona 2)

* Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research, 13*, 281–305. https://jmlr.org/papers/v13/bergstra12a.html
  *Se usa en:* búsqueda aleatoria de hiperparámetros (decisión D8). *Verificada* el 2026-12-01 en la página de la revista (volumen y páginas).
* Cho, K., van Merrienboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., & Bengio, Y. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing (EMNLP)* (pp. 1724–1734). Association for Computational Linguistics. https://doi.org/10.3115/v1/D14-1179
  *Se usa en:* definición de la GRU (`docs/math_foundations.md`, sec. 5). *Verificada* en Crossref (autores, título, actas y páginas).
* Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
  *Se usa en:* definición de la LSTM (variante disponible en `nn_models.py`). *Verificada* en Crossref.
* Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
  *Se usa en:* definición del MASE (`docs/math_foundations.md`, sec. 2). *Verificada* en Crossref.
* Kingma, D. P., & Ba, J. (2014). *Adam: A method for stochastic optimization* (arXiv:1412.6980). arXiv. https://arxiv.org/abs/1412.6980
  *Se usa en:* optimizador de las redes (`optimizer: adam` en `configs/m1_demanda.yaml`). *Verificada* en la página de arXiv (autores, título, fecha). La versión de conferencia es de ICLR 2015.
* Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643
  *Se usa en:* pérdida de cuantil (pinball) del P90 (`docs/math_foundations.md`, sec. 6). *Verificada* en Crossref (título, autores, volumen, número, año). **Las páginas finales (50) no se pudieron confirmar**: Crossref y OpenAlex solo registran la primera (33). Confirmar en JSTOR antes de entregar.
* Nelder, J. A., & Wedderburn, R. W. M. (1972). Generalized linear models. *Journal of the Royal Statistical Society: Series A (General), 135*(3), 370–384. https://doi.org/10.2307/2344614
  *Se usa en:* modelo de referencia GLM con distribución de Poisson (`baselines.py`). *Verificada* en Crossref. Crossref solo registra la página inicial (370); el rango final (384) debe confirmarse en JSTOR.
* Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., … Chintala, S. (2019). *PyTorch: An imperative style, high-performance deep learning library* (arXiv:1912.01703). arXiv. https://arxiv.org/abs/1912.01703
  *Se usa en:* implementación de las redes. *Verificada* en la página de arXiv (21 autores; se listan los 19 primeros y el último, como exige APA 7).
* Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. In *Proceedings of the 9th Python in Science Conference* (pp. 92–96). https://doi.org/10.25080/Majora-92bf1922-011
  *Se usa en:* ajuste del GLM (`m1_demanda/baselines.py`) y descomposición MSTL (`m1_demanda/eda.py`). *Verificada* en Crossref.
* Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*, 1929–1958. https://jmlr.org/papers/v15/srivastava14a.html
  *Se usa en:* regularización por dropout. *Verificada* en la página de la revista (volumen y páginas).

### 1.2 Normativa y operación (Persona 2)

* Congreso de Colombia. (2021, 15 de julio). *Ley 2101 de 2021, por medio de la cual se reduce la jornada laboral semanal de manera gradual, sin disminuir el salario de los trabajadores y se dictan otras disposiciones*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=166506
  *Se usa en:* jornada semanal de los conductores (`configs/m1_operacion.yaml`). *Verificada* el 2026-12-01 en el texto oficial: el artículo 3 fija 47 h a los 2 años, 46 h a los 3 años y reducciones de 2 h por año desde el cuarto hasta 42 h.
* Congreso de la República de Colombia. (2012, 17 de octubre). *Ley Estatutaria 1581 de 2012, por la cual se dictan disposiciones generales para la protección de datos personales*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=49981
  *Se usa en:* sección de ética (`docs/ethics.md`). *Verificada* el 2026-12-01 en Función Pública (título y fecha).
* Ministerio de Transporte & Ministerio del Trabajo. (2026, 2 de marzo). *Circular 87 de 2026* [sobre límites de conducción y descansos en el transporte terrestre]. https://jurinfo.jep.gov.co/Normograma/compilacion/docs/circular_mintransporte_0087_2026.htm
  *Se usa en:* contexto del máximo de conducción (`configs/m1_operacion.yaml`). Se abrió el texto en la sesión del hallazgo H-M1-6: remite al Código Sustantivo del Trabajo y al Convenio 153 de la OIT y **no fija un número**. El título exacto y el orden de los ministerios deben contrastarse con el documento antes de entregar.
* Organización Internacional del Trabajo. (1979). *Convenio sobre duración del trabajo y períodos de descanso (transportes por carretera) (núm. 153)*. https://compilacionjuridica.antioquia.gov.co/compilacion/compilacion/docs/cv_oit_0153_79.htm
  *Se usa en:* máximo de 9 h de conducción por día (art. 6.1), como **referencia**. El texto se abrió y se cita en la configuración. **No se confirmó que Colombia lo haya ratificado**: la consulta de ratificaciones en NORMLEX no se pudo leer (página dinámica). No debe presentarse como norma nacional.

### 1.3 Datos, calendario y estadística (Persona 1)

Copiadas de `docs/m1_datos_y_eda.md`, donde la Persona 1 registró su verificación (2026-11-21). Persona 1 debe mantener esa lista y este bloque en sincronía.

* Bandara, K., Hyndman, R. J., & Bergmeir, C. (2021). *MSTL: A seasonal-trend decomposition algorithm for time series with multiple seasonal patterns* (arXiv:2107.13462). arXiv. https://doi.org/10.48550/arXiv.2107.13462
* Cleveland, R. B., Cleveland, W. S., McRae, J. E., & Terpenning, I. (1990). STL: A seasonal-trend decomposition procedure based on loess. *Journal of Official Statistics, 6*(1), 3–73.
* Congreso de Colombia. (1983, 6 de diciembre). *Ley 51 de 1983, por la cual se traslada el descanso remunerado de algunos días festivos*. https://www.funcionpublica.gov.co/eva/gestornormativo/norma.php?i=4954
* Congreso de Colombia. (2026, 1 de junio). *Ley 2578 de 2026, por medio de la cual se vincula a la Nación en el homenaje al municipio de Chiquinquirá…* Diario Oficial No. 53.510.
* Departamento Administrativo Nacional de Estadística [DANE]. (2025). *DIVIPOLA – Códigos municipios* [Conjunto de datos]. datos.gov.co. https://www.datos.gov.co/d/gdxc-w37w
* Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3rd ed.). OTexts. https://otexts.com/fpp3/
* Kruskal, W. H., & Wallis, W. A. (1952). Use of ranks in one-criterion variance analysis. *Journal of the American Statistical Association, 47*(260), 583–621. https://doi.org/10.1080/01621459.1952.10483441
* Meeus, J. (1991). *Astronomical algorithms*. Willmann-Bell.
* Ministerio de Educación Nacional. (2007). *Decreto 1373 de 2007, por el cual se establece una semana de receso estudiantil*.
* Ministerio de Educación Nacional. (2015). *Decreto 1075 de 2015, Decreto Único Reglamentario del Sector Educación*.
* Superintendencia de Transporte. (2026). *Operación de pasajeros y despacho de vehículos en la modalidad de transporte de pasajeros por carretera* [Conjunto de datos]. datos.gov.co. https://www.datos.gov.co/d/eh75-8ah6
* Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin, 1*(6), 80–83. https://doi.org/10.2307/3001968

Pendiente de la Persona 1 (según su nota): confirmar los Decretos 1373 de 2007 y 1075 de 2015 y el artículo exacto sobre el receso.

## 2. Pendientes de verificación (no citar hasta resolver)

| Fuente | Dónde se usa | Qué falta |
|---|---|---|
| Código Sustantivo del Trabajo, art. 172 (descanso dominical de 24 h) | `dias_trabajo_por_semana: 6` en `configs/m1_operacion.yaml` | Contrastar con el texto de la Secretaría del Senado y citar la norma que adopta el Código con su fecha. |
| Decreto 1469 del 29 de diciembre de 2025 (salario mínimo 2026: $1.750.905) y Decreto 0159 del 19 de febrero de 2026 | `costs.smmlv` | Contrastar con el Diario Oficial; hoy solo hay fuentes secundarias. |
| Ratificación del Convenio 153 por Colombia | Máximo de 9 h de conducción | Consultar NORMLEX de la OIT (no se pudo leer). |
| Páginas finales de Koenker & Bassett (1978) y de Nelder & Wedderburn (1972) | Sección 1.1 | Confirmar en JSTOR y en el índice de JMLR. |

## 3. Referencias de los Módulos 2 y 3

Redactadas por la Persona 2 a pedido del equipo. Cada una se verificó el 2026-12-01 en Crossref, DataCite o la página de la conferencia. Las Personas 3 y 4 deben confirmar que cada una se cita en el texto de su informe y quitar las que no usen. Si su informe usa otra fuente, debe entrar a esta lista con el mismo criterio de verificación.

### 3.1 Módulo 2

* Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2025). A multi-class driver behavior dataset for real-time detection and road safety enhancement. *Data in Brief, 60*, Article 111529. https://doi.org/10.1016/j.dib.2025.111529
  *Se usa en:* descripción del conjunto de datos (`docs/m2_informe_tecnico.md`, sección "Datos y construcción"). *Verificada* en Crossref (autores, título, revista, volumen y número de artículo).
* Afridi, A. S., Kafy, A., Moon, N. N., & Shakil, M. S. (2024). *Multi-class driver behavior image dataset* (Version 1) [Conjunto de datos]. Mendeley Data. https://doi.org/10.17632/mzb4b6dff3.1
  *Se usa en:* los archivos del módulo (7.286 imágenes en 5 clases). *Verificada* en DataCite (título, autores, año de publicación 2024, editor).
* He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. In *2016 IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 770–778). IEEE. https://doi.org/10.1109/CVPR.2016.90
  *Se usa en:* la ResNet-18 de transferencia. *Verificada* en Crossref.
* Ioffe, S., & Szegedy, C. (2015). Batch normalization: Accelerating deep network training by reducing internal covariate shift. In *Proceedings of the 32nd International Conference on Machine Learning* (pp. 448–456). PMLR. https://proceedings.mlr.press/v37/ioffe15.html
  *Se usa en:* la normalización por lotes de la CNN propia y de la ResNet. *Verificada* en la página de PMLR.
* Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *2017 IEEE International Conference on Computer Vision (ICCV)* (pp. 618–626). IEEE. https://doi.org/10.1109/ICCV.2017.74
  *Se usa en:* el mapa de interpretabilidad. *Verificada* en Crossref.
* State Farm. (s. f.). *State Farm distracted driver detection* [Competición de datos]. Kaggle. https://www.kaggle.com/competitions/state-farm-distracted-driver-detection/data
  *Se usa en:* la nota sobre la posible procedencia de la serie de 640 × 480 (`docs/m2_informe_tecnico.md`). El enlace es el que cita el informe de M2. No se confirmó el año ni el editor en la página; por eso va con "s. f.".

### 3.2 Módulo 3

* Järvelin, K., & Kekäläinen, J. (2002). Cumulated gain-based evaluation of IR techniques. *ACM Transactions on Information Systems, 20*(4), 422–446. https://doi.org/10.1145/582415.582418
  *Se usa en:* la métrica NDCG@3. *Verificada* en Crossref.
* Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization techniques for recommender systems. *Computer, 42*(8), 30–37. https://doi.org/10.1109/MC.2009.263
  *Se usa en:* el filtrado colaborativo por factorización (8 factores latentes). *Verificada* en Crossref.
* Mehra, A. (s. f.). *Travel recommendation dataset (India travel recommender system dataset)* [Conjunto de datos]. Kaggle. https://www.kaggle.com/datasets/amanmehra23/travel-recommendation-dataset
  *Se usa en:* los datos del módulo. Es la referencia que da `m3_recomendacion/README.md` (sección 16). Ese README advierte que la fecha de publicación y la descripción de cómo se generaron los datos (reales o sintéticos) **deben confirmarse en la ficha original** antes de fijar esta referencia.
