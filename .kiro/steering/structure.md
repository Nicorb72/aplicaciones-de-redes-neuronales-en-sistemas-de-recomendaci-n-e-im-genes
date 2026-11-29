# Project Structure

```
app/                     Streamlit app (Persona 5)
  app.py                 entry point
  pages/                 1_Demanda, 2_Conduccion, 3_Recomendacion, 4_Acerca (numeric prefix = page order)
  services/              thin wrappers calling each module's predict.py
  components/            shared UI (charts, sidebar_params)
  assets/
common/                  shared utilities: config_loader, seeds, multiseed, search_budget, plotting
configs/
  global.yaml            seed, num_seeds (30), paths
  m1_datos.yaml          M1 data pipeline: source, corridors, cleaning thresholds, calendar, splits, output paths
  m1_demanda.yaml        M1 model hyperparameters
  m1_operacion.yaml      fleet/driver parameters (capacity, occupancy, cycle time, costs)
  m2_conduccion.yaml     M2 architecture, augmentation, alert threshold
  m3_recomendacion.yaml  M3 embedding dim, negatives, loss, K
m1_demanda/              time-series forecasting
  data/                  download, calendar_features, clean, build_series, split, utils (Persona 1)
  eda.py                 descriptive analysis + hypothesis tests
  baselines.py, nn_models.py, losses.py, train.py, search.py, evaluate.py, rolling_origin.py
  operacion/             fleet, drivers, peak_season, sensitivity, forecast_value
  predict.py, run.py     app contract; CLI (--mode train|demo)
m2_conduccion/           driver image classification
  data/                  download, explore, duplicates_check, split_no_leakage
  baseline_logreg.py, cnn_scratch.py, transfer_learning.py, gradcam.py, alert_policy.py
  train.py, search.py, evaluate.py, predict.py, run.py
m3_recomendacion/        destination recommender
  data/                  download, explore, split
  popularity.py, collaborative.py (baselines), neural_recommender.py, losses.py, embeddings_viz.py
  train.py, search.py, evaluate.py, predict.py, run.py
data/<módulo>/
  raw/                   versioned raw downloads (small/aggregated; .gz for large CSVs)
  external/              external references (e.g. calendario_colombia.csv)
  processed/             pipeline outputs: series_diarias.csv.gz, pasajeros_ancho.csv, rutas.csv, particiones.json, ...
models/<módulo>/         trained artifacts loaded by predict.py
reports/
  figures/m1|m2|m3/      PNGs, named like eda_NN_<tema>.png
  tables/                CSV/JSON tables prefixed by module (m1_*.csv)
docs/                    m1_datos_y_eda.md (full M1 data doc), ai_usage, ethics, hallucination_hunt,
                         math_foundations, references, report_outline
tests/                   test_m1_datos.py (pipeline), test_mN_predict.py (predict contracts), test_app_smoke.py
.kiro/hooks/             hook that requires logging AI errors in docs/hallucination_hunt.md
```

## Organization rules
- All three modules use the same layout: `data/` for acquisition, cleaning and splits (Persona 1), then models, training, search, evaluation, `predict.py` and `run.py`. Keep new files consistent with it.
- Each module has its own `configs/<módulo>*.yaml`, its own `data/`, `models/` and `reports/figures/` subfolder. Outputs go to the paths declared in config (`rutas_salida`), not ad-hoc locations.
- Processed data, figures and tables are committed and must be regenerable with the make targets. Regenerate them instead of editing by hand.
- Module READMEs (`mN_*/README.md`) give the objective, data, commands and script table; detailed write-ups go in `docs/`.
- Respect ownership: edit files owned by another Persona only when asked, and keep the cross-module interfaces (`predict.py` signatures, split files) stable.
