# Tech Stack

- **Python 3.12**, plain scripts and packages. No pyproject or setup.py; run modules from the repo root (`python -m ...`) so imports like `from m1_demanda.data import split` resolve.
- **Build/task runner:** `Makefile`.
- **Dependencies:** `requirements.txt` with exact pins (`paquete==versión`), grouped by module and owner under a comment header. Add new dependencies pinned in your module's section.
  - Current: numpy, pandas, matplotlib, scipy, statsmodels, pyyaml, requests, holidays (used only to cross-check the project's own holiday calendar), pytest.
  - Not yet listed but expected: streamlit (for `make app`) and a deep learning framework for M1/M2/M3 models. Add them pinned when introduced.
- **Config:** YAML in `configs/` read with `yaml.safe_load`. Parameters must come from config, not be hardcoded.
- **Plots:** matplotlib with the `Agg` backend, PNGs saved to `reports/figures/<mN>/` (savefig dpi 150, bbox tight).
- **Tests:** pytest, offline, using versioned data.

## Common commands
```bash
pip install -r requirements.txt
make download-m1   # re-download M1 raw data from datos.gov.co (internet, ~7 min; only if raws are missing)
make data-m1       # build series, calendar and splits from versioned raws (offline, <5 s)
make eda-m1        # M1 figures and tables (runs data-m1 first)
make test-m1       # python -m pytest tests/test_m1_datos.py -q
python -m pytest -q                 # all tests
make train-m1|train-m2|train-m3     # python mN_*/run.py --mode train
make demo-m1|demo-m2|demo-m3        # python mN_*/run.py --mode demo
make app           # streamlit run app/app.py
python -m m1_demanda.data.build_series --config configs/m1_datos.yaml   # custom config
```
`make setup` and `make figures` are still TODO stubs.

## Code conventions
- **Language:** Spanish for identifiers, docstrings, comments, config keys, docs and commit messages (e.g. `cargar_config`, `ruta_abs`, `pasajeros_imp`). English library and framework names stay as they are. Some scaffold config keys are in English (`lr`, `epochs`); keep whatever a file already uses.
- Start every module with a docstring stating its purpose and `Responsable: Persona N.`. Longer docstrings document design decisions, rules (e.g. cleaning rules R1–R8) and sources.
- Use `from __future__ import annotations` and type hints (`str | Path | None`).
- Use `pathlib.Path`. Resolve paths from `RAIZ` (repo root); for M1 use `m1_demanda.data.utils.ruta_abs(cfg, clave)`. Open files with `encoding="utf-8"` and write JSON with `ensure_ascii=False`.
- CLI scripts use `argparse` with a `--config` option, `main(argv=None)` and `if __name__ == "__main__":`.
- Commit messages: `M1 datos: <descripción>` style (module + area prefix, Spanish).

## Domain rules that must not be broken
- **Identifiers with leading zeros (DIVIPOLA codes) are strings.** Quote them in YAML (`"05001"`); unquoted, PyYAML parses them as octal integers. `cargar_config` validates this.
- **Time-series splits are temporal, never random.** Models only see the past. Use the fixed splits in `configs/m1_datos.yaml` / `data/m1_demanda/processed/particiones.json`: train 2021-01-01–2023-06-30, val 2023-07-01–2023-09-30, test 2023-10-01–2023-12-31, post_hueco 2025-01-01–2026-03-30 (extra evaluation only, never for model selection). Forecast horizon: 30 days. Weekly rolling origins over test.
- Missing or under-reported days are NaN, never zero. Long gaps (2024, Dec 2025) split series into segments and are not imputed.
- Unforeseeable events (Paro Nacional 2021) are flags for masking or weighting, never predictors. Calendar features known 30 days ahead (holidays, puentes, Semana Santa, elections) are valid exogenous variables.
- M2 splits must avoid leakage (see `split_no_leakage.py`, `duplicates_check.py`).
- `predict.py` in each module is the integration contract with the app. It loads from `models/<módulo>/`, never retrains and never uses the internet:
  - M1: `forecast(route_id, quantile, op_params)` returns fecha, pronóstico, banda, vehículos, conductores; `list_routes()`.
  - M2: `classify(image, threshold)` returns clase, probabilidades, alerta (bool), Grad-CAM map.
  - M3: `list_users()`, `list_preferences()`, `recommend(user_id | preferences, k)`.
- App services import only from each module's `predict.py`.
- Do not invent data, statistics, laws or references. Cite primary sources (datasets, laws such as Ley 51/1983) in docs and config comments.
