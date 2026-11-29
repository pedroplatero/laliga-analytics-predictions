# LaLiga Analytics & Predictions 2026/27

**Football intelligence · Data engineering · Machine learning · Probabilistic forecasting**

[English](README.md) | [Español](README.es.md)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B44?logo=streamlit&logoColor=white) ![scikit--learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?logo=plotly&logoColor=white)

An independent end-to-end football analytics project that combines historical match data, pre-match probability estimation, season simulation and an interactive dashboard. The objective is to quantify uncertainty around match outcomes and final league standings, rather than produce deterministic predictions.

The local V9 dashboard contains ten sections and is operated through a validated Windows update pipeline. The interface is in Spanish. Public hosting and redistribution clearance are pending.

## Highlights

| Indicator | Result |
|---|---:|
| Completed matches processed (reviewed snapshot, 28 Nov 2026) | 4,642 |
| Historical first-division matches available for production training | 2,660 |
| Engineered pre-match features / final ensemble feature union | 65 / 45 |
| Final test accuracy / log loss | 51.84% / 0.97133 |
| Season simulations per production update | 50,000 |
| Historical backtesting simulations | 300,000 |
| Reduction in mean final-points MAE vs. PPG baseline across six scenarios | 24.82% |

## Dashboard

| Section | Purpose |
|---|---|
| Vista general | Season overview, leading teams and players, featured fixtures |
| Clasificación | Standings and animated ranking evolution by date |
| Equipos | Team profiles, recent form and team comparisons |
| Jugadores | Individual statistics and player comparisons |
| Histórico | Historical season performance and promoted-team analysis |
| Predicciones | 1X2 probabilities, scoreline distribution and grouped SHAP explanations |
| Proyección | Projected final standings and championship, Top 4 and relegation probabilities |
| Monte Carlo | Position and points distributions, simulation stability |
| Modelos | Validation, test performance, calibration and interpretability |
| Backtesting | Historical forecast evaluation, actual vs. projected results and uncertainty |

The dashboard uses Streamlit and Plotly, with a red-and-white editorial visual identity, club-specific colours and locally stored graphical assets. Screenshots and a public demo will be added only after the relevant publication rights have been reviewed.

## Architecture

```mermaid
flowchart TD
    A[Raw CSV sources] --> B[ETL and data validation]
    B --> C[Historical and current match datasets]
    C --> D[Temporal feature engineering and adjusted Elo]
    D --> E[Model selection and temporal evaluation]
    E --> F[Frozen model configuration]
    D --> G[Current-season forecasts]
    F --> G
    G --> H[Scoreline distributions]
    H --> I[Monte Carlo season simulation]
    D --> J[Historical backtesting]
    F --> J
    I --> K[Streamlit dashboard]
    J --> K
    E --> K
```

The update pipeline stages data in an isolated copy, runs validation checks and retains a backup before publishing the replacement datasets. Backtesting outputs are stored separately from production predictions.

## Data sources and scope

- **xGTables:** current-season fixtures, player statistics and standings.
- **Football-Data.co.uk:** current and previous match-level data, including four complete second-division seasons.
- **Historical match dataset (`matches_laliga.csv`):** first-division match and advanced-statistics records integrated with Football-Data. Its original provenance and redistribution terms must be confirmed before release.
- **Sportmonks:** identifiers and graphical assets used by the local interface; rights to redistribute images are not assumed.

The reviewed snapshot includes 2,660 historical first-division matches (2019/20–2025/26), 1,848 historical second-division matches (2022/23–2025/26), 134 completed current-season matches and 246 pending fixtures. The result cutoff is **28 November 2026**, from the successful update on 29 November 2026. These are recorded project results, not a live feed.

ETL normalises team identifiers, reconciles overlapping results, separates played and pending fixtures, validates primary/foreign keys and reconstructs standings from results. Missing advanced statistics are retained as missing values rather than fabricated. Provider feeds can be out of sync.

## Predictive methodology

### Feature engineering

All predictive match statistics are constructed from previous results: rolling windows of 3, 5 and 10 matches, season-to-date and home/away averages, shots and shots on target, prior-match counts, league-calendar rest days and Elo ratings. The adjusted Elo uses previous second-division performance to initialise or adjust promoted teams. This adjustment is heuristic, not a learned causal effect. Lagged xG features were evaluated but excluded from the final model after ablation experiments because they did not provide a robust improvement and had incomplete historical coverage.

### Temporal validation

| Stage | Seasons | Matches |
|---|---|---:|
| Initial training | 2019/20–2023/24 | 1,900 |
| Validation | 2024/25 | 380 |
| Final test | 2025/26 | 380 |
| Refit for final test | 2019/20–2024/25 | 2,280 |
| Refit for 2026/27 deployment | 2019/20–2025/26 | 2,660 |

Expanding-window cross-validation is used for model selection. Validation and test predictions use only previous matches when computing pre-match information. The test season was not used for hyperparameter optimisation, although it was already inspected during exploratory analysis; it is therefore not a fully blind external test.

### Final ensemble

| Model | Weight | Features |
|---|---:|---:|
| Poisson goal regression (adjusted Elo) | 25% | 17 |
| Multinomial logistic regression | 25% | 17 |
| XGBoost classifier | 50% | 45 |
| Random forest (evaluated, excluded) | 0% | — |

For each outcome $k$ (home, draw, away), the final probability is

$$p_k = 0.25p_{k,\mathrm{Poisson}}+0.25p_{k,\mathrm{Logistic}}+0.50p_{k,\mathrm{XGB}}.$$

Temperature scaling was evaluated; the original probabilities were retained (T = 1) because the validation gain did not meet the predefined practical threshold. Grouped Shapley values and permutation importance explain model contributions; these are not causal explanations.

### Scoreline and season forecasts

The independent Poisson scoreline distribution is reweighted within each 1X2 outcome so its aggregated probabilities match the ensemble. The resulting distributions are sampled for each remaining fixture. Each production forecast aggregates five batches of 10,000 simulated seasons, yielding expected points, position distributions, P05–P95 intervals and event probabilities.

Team strength and recent form are frozen at the forecast cutoff; scheduled league-calendar rest days vary across future fixtures. Future results are not recursively fed into team ratings. Tie-breaking approximates league rules; Top 4/6/7 are ranking events, not guaranteed UEFA qualification places.

## Match-level evaluation

| Evaluation | Model | Accuracy | Log loss | Multiclass Brier |
|---|---|---:|---:|---:|
| Validation 2024/25 | Ensemble | 54.47% | 0.97144 | 0.57670 |
| Test 2025/26 | Ensemble | 51.84% | 0.97133 | 0.57596 |
| Test 2025/26 | Frequency baseline | 48.95% | 1.05040 | 0.63285 |
| 2026/27, 134 played matches | Ensemble | 54.48% | 0.96416 | 0.56963 |
| 2026/27, 134 played matches | Frequency baseline | 42.54% | 1.07975 | 0.65394 |

Lower log loss and Brier scores are better. The multiclass Brier score sums squared probability errors across the three outcomes before averaging matches. The ensemble improves the test log loss relative to historical class frequencies, but draws remain difficult to predict as the most likely class. Current-season metrics refer to sequential retrospective evaluation at the reviewed cutoff, not independently archived live predictions.

## Season-level backtesting

Two historical seasons are reconstructed at three date-based cuts close to rounds 10, 20 and 30. Training is restricted to seasons prior to the evaluated season; 50,000 simulations are used per cut. The 2024/25 results are exploratory because that season participated in model selection. The 2025/26 results are the main retrospective evaluation.

| Season | Cut | Ensemble points MAE | PPG baseline MAE | Ensemble position MAE | P05–P95 coverage |
|---|---|---:|---:|---:|---:|
| 2024/25 | J10 | 5.37 | 7.17 | 1.90 | 90% |
| 2024/25 | J20 | 6.48 | 7.69 | 3.20 | 65% |
| 2024/25 | J30 | 3.34 | 3.10 | 0.90 | 85% |
| 2025/26 | J10 | 4.30 | 8.46 | 2.50 | 95% |
| 2025/26 | J20 | 4.20 | 5.69 | 2.90 | 90% |
| 2025/26 | J30 | 3.21 | 3.66 | 2.40 | 85% |
| **Mean** | **6 cuts** | **4.48** | **5.96** | **2.30** | **85%** |

The baseline extrapolates points per game to 38 fixtures. The ensemble reduces mean points MAE by 24.82% across the six scenarios and by 34.28% in 2025/26 alone. It wins five of six points-MAE comparisons, but average position MAE improves only slightly (2.30 vs. 2.37). Interval coverage is below the nominal 90%; relegation probabilities in 2025/26 deteriorate across the cuts. Event Brier scores have not yet been compared with an equivalent probabilistic baseline.

The six scenarios share teams and seasons and should not be treated as independent observations. The historical calendars contain final match dates rather than archived schedules as known at each cutoff. Actual standings are reconstructed with the same approximate tie-break logic as simulation. These results are not evidence of betting profitability or guaranteed future performance.

## Repository structure

Key paths of the local implementation (a complete repository audit is pending):

```text
├── app.py                       # Streamlit navigation
├── main.py                      # ETL entry point in the working project
├── actualizar_laliga.py          # Controlled update orchestration
├── actualizar_laliga.cmd         # Windows launcher
├── requirements.txt             # Dependencies (to be verified before release)
├── .streamlit/                  # Theme configuration
├── assets/                      # CSS and local graphical assets
├── notebooks/                   # Exploratory analysis
├── pages/                       # 10 dashboard pages
├── src/                         # Data processing, modelling and dashboard helpers
│   ├── features.py
│   ├── prediction.py
│   ├── optimization.py
│   ├── ablation.py
│   ├── ensemble.py
│   ├── calibration.py
│   ├── explainability.py
│   ├── final_evaluation.py
│   ├── forecast.py
│   ├── simulation.py
│   ├── simulation_stability.py
│   ├── backtesting.py
│   └── update_status.py
├── data/
│   ├── raw/                     # Original datasets (local)
│   ├── processed/               # Features, model configuration and outputs
│   └── backtesting/             # Historical evaluation outputs
└── logs/actualizacion/          # Execution status, logs and backups
```

## Local installation and operation

Core stack: Python, pandas, NumPy, SciPy, scikit-learn, XGBoost, Streamlit and Plotly. The exact tested Python/dependency versions must be captured from the working environment before publication.

From the complete local project root on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501`. These commands assume that the approved input datasets, processed CSVs and frozen model configuration are already available. A fresh public clone is not yet a self-contained reproducible release. Key configuration inputs include `best_hyperparameters.csv`, `ensemble_selected_weights.csv` and `calibration_selected.csv` in `data/processed/`. Do not remove them without regenerating or restoring the selected configuration.

Run a local integration test without downloading or publishing data:

```powershell
python actualizar_laliga.py --sin-descarga --no-publicar --batches 2 --simulations 1000
```

Run a full update (50,000 grouped simulations):

```powershell
python actualizar_laliga.py
```

The Windows Task Scheduler task is configured for 07:00 local time, using the existing virtual environment and an interactive logged-in session. It requires the machine and network to be available. The project is kept outside OneDrive to avoid the observed file-lock issue. Close Streamlit during manual publication to avoid reading partially switched datasets. Failed checks stop publication; filesystem or post-publication logging failures may still require manual recovery. Logs and backups are in `logs/actualizacion/`.

To reproduce the historical evaluation independently of production outputs:

```powershell
python -m src.backtesting --seasons 2024/25 2025/26 --cuts 10 20 30 --simulations 50000
```

## Limitations and future work

- Forecasts are conditional on fixed team states, current data quality and the selected model; Monte Carlo precision is not total model uncertainty.
- No explicit injury, lineup, transfer or tactical information is modelled. Rest days refer to league fixtures rather than all competitions.
- Provider delays and postponed fixtures may prevent a safe update. The current forecast requires both played and pending fixtures and a strictly ordered date cutoff.
- More out-of-sample seasons, dynamic team-strength simulation and probabilistic baselines would strengthen season-level validation.
- Production is currently tied to the 2026/27 season. Public deployment, dependency lock, data provenance and redistribution review remain pending.

## Attribution and usage

Independent educational and portfolio project. Not affiliated with or endorsed by LaLiga, EA Sports, any football club or any data provider. Third-party datasets, logos, crests and photographs remain subject to their respective terms and rights. Local access or successful downloading does not imply permission to redistribute. No project-wide open-source licence has been selected yet. Review source-specific permissions and replace or omit restricted assets before public release.
