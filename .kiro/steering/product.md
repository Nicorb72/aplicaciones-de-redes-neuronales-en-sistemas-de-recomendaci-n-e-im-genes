# Product

University group assignment ("Trabajo 3", Redes Neuronales): neural network applications for an intercity passenger-transport company in Colombia. Everything is written in Spanish.

## Modules
- **M1 `m1_demanda`, demand forecasting (time series):** forecast daily passengers per route for the next 30 days, then size fleet (vehicles) and drivers from the forecast. Data: Superintendencia de Transporte dataset `eh75-8ah6` on datos.gov.co plus DANE DIVIPOLA municipality codes. 5 corridors × 2 directions = 10 series.
- **M2 `m2_conduccion`, image classification:** classify driving-related images (the classes and dataset are not defined yet; see `m2_conduccion/README.md`), raise alerts with a threshold policy, explain with Grad-CAM. Baseline logistic regression, CNN from scratch, transfer learning.
- **M3 `m3_recomendacion`, recommender system:** recommend destinations to users. Baselines: popularity and collaborative filtering; main model: neural recommender with embeddings.
- **App (`app/`):** Streamlit app with one page per module plus an "Acerca" page. It loads trained models from `models/` and must not retrain or need internet.

## Team roles (each file's docstring has a `Responsable: Persona N` line)
- **Persona 1:** data, EDA and fixed splits for all three modules. Delivers first; nobody can train without it.
- **Persona 2:** baselines for all modules, plus M1 models and operations (fleet/drivers).
- **Persona 3:** M2 models. **Persona 4:** M3 models.
- **Persona 5:** `common/`, `app/`, integration tests.

Personas 3 and 4 must use the same splits as Persona 2 and compare against Persona 2's baselines.

## Deliverable expectations
- Reproducible results: fixed seeds, multi-seed runs (30 seeds), search-budget logging.
- Documented AI usage: `docs/ai_usage.md`, plus `docs/hallucination_hunt.md` for logged AI mistakes. A hook asks the agent to append an entry there whenever it makes an error. Follow that file's format exactly.
- Ethics, math foundations, references and report outline live in `docs/`.
- Current state: M1 data/EDA is implemented. Most other files are placeholders with a `Propósito / Responsable / TODO` docstring.
