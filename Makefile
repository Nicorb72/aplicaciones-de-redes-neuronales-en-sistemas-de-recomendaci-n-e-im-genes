.PHONY: setup data-m1 download-m1 eda-m1 test-m1 test demo-m1 demo-m2 demo-m3 demos train-m1 search-m1 final-m1 train-m2 train-m3 app figures figures-m1 figures-m2 figures-m3 data-m2
# Cada objetivo ejecuta el mismo comando que figura en el README. En Windows, donde `make` no viene
# instalado, copia el comando de la línea correspondiente.
# Con el entorno activado (ver README, sección 2): `python` es el del entorno.

# Instala el entorno recomendado (el mismo que usa la aplicación). Ejecutar con el entorno virtual activado.
setup:
	python -m pip install --upgrade pip
	python -m pip install -r app/requirements.txt
	python -m pip install pytest==9.2.0 holidays==0.109

# --- Módulo 1: datos (Persona 1) ---
# Descarga desde datos.gov.co (solo si faltan los crudos; requiere internet, ~7 min)
download-m1:
	python -m m1_demanda.data.download
# Construye series, calendario y particiones desde los crudos versionados (sin internet, <5 s)
data-m1:
	python -m m1_demanda.data.build_series
# Figuras y tablas del análisis descriptivo (sin internet, <1 min)
eda-m1: data-m1
	python -m m1_demanda.eda
test-m1:
	python -m pytest tests/test_m1_datos.py -q
# Todas las pruebas (sin internet, ~35 s)
test:
	python -m pytest tests -q

# --- Demostraciones (cargan los modelos guardados, menos de 15 s cada una) ---
demo-m1:
	python -m m1_demanda.run --mode demo
demo-m2:
	python -m m2_conduccion.run --mode demo
demo-m3:
	python -m m3_recomendacion.predict --preferencias "Nature, Adventure" --k 3
demos: demo-m1 demo-m2 demo-m3

# --- Entrenamiento ---
# M1: train = una semilla (~10 s el MLP, ~1 min la GRU); search = búsqueda aleatoria (MLP ~2 min, GRU ~17 min);
# final = 30 semillas de las 2 mejores configuraciones de cada familia (~1 h; la GRU es lo más lento)
train-m1:
	python -m m1_demanda.run --mode train
search-m1:
	python -m m1_demanda.run --mode search --modelo mlp
	python -m m1_demanda.run --mode search --modelo rnn
final-m1:
	python -m m1_demanda.run --mode final
data-m2:
	python -m m2_conduccion.run --mode data --download
train-m2:
	python -m m2_conduccion.run --mode train --reuse-data --device cpu
train-m3:
	python -m m3_recomendacion.experiments.train --embedding-dim 8 --hidden-dim 16 --dropout 0.1 --lr 0.001 --epochs 100 --seed 42 --patience 15 --k 3

# --- Figuras y tablas regeneradas desde los modelos guardados (sin reentrenar) ---
figures-m1:
	python -m m1_demanda.reporte
	python -m m1_demanda.valor
	python -m m1_demanda.sobredispersion
figures-m2:
	python -m m2_conduccion.run --mode figures --reuse-data
figures-m3:
	python -m m3_recomendacion.analysis.embedding_visualization
	python -m m3_recomendacion.analysis.recommendation_concentration
	python -m m3_recomendacion.analysis.campaign_simulation
figures: figures-m1 figures-m2 figures-m3

# --- Aplicación ---
app:
	python -m streamlit run app/app.py
