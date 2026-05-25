# Premier League Match Outcome Predictor
## Technical Deep Dive

### Document purpose
This document explains the project end to end, with a focus on:

1. Machine learning design and scikit-learn behavior
2. Pandas-based data ingestion, feature engineering, and dataset management
3. Prediction pipelines for completed and upcoming fixtures
4. Runtime artifacts and dashboard consumption

---

## 1) System overview

At a high level, the project is organized into three layers:

- **Core ML layer (`baseline.py`)**
  - Downloads historical EPL results
  - Builds leak-free pre-match features
  - Trains and evaluates the primary classifier
  - Exports row-level predictions and model metrics

- **Forecasting layer (`upcoming.py`)**
  - Trains the same core model from historical data
  - Aggregates future fixtures from multiple sources
  - Builds pre-match feature vectors for each upcoming match
  - Generates probabilities and class predictions

- **Presentation layer (`dashboard/app.py`)**
  - Reads generated CSV and JSON artifacts
  - Provides filtering (teams, confidence threshold, train/test split)
  - Displays key performance metrics and prediction tables

The pipeline is intentionally deterministic in structure: a chronological split is used for offline evaluation, and the trained model is then reused for future fixture inference.

---

## 2) Data ingestion and schema handling (Pandas + requests)

### 2.1 Historical match loading

Historical seasons are pulled from football-data.co.uk in `load_epl_matches(...)`.

```python
def load_epl_matches(season_codes: tuple[str, ...] = SEASON_CODES) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for code in season_codes:
        response = requests.get(_season_url(code), timeout=30)
        response.raise_for_status()
        season_df = pd.read_csv(StringIO(response.text))
        season_df = pd.concat(
            [season_df, pd.Series(code, index=season_df.index, name="season_code")], axis=1
        ).copy()
        frames.append(season_df)
```

### 2.2 Validation and normalization

The loader verifies required columns and normalizes data types:

- `Date` parsed with `pd.to_datetime(..., dayfirst=True, errors="coerce")`
- score fields `FTHG`, `FTAG` cast via `pd.to_numeric(..., errors="coerce")`
- rows with missing essential fields dropped
- final frame sorted chronologically and index-reset

This gives a consistent training frame, even when source data has mixed formatting.

### 2.3 Why this matters for large datasets

Although EPL data size is moderate, the pipeline follows practices that scale:

- typed conversions early (avoids late-stage runtime surprises)
- schema validation before feature engineering
- vectorized DataFrame operations where practical
- explicit sorting by event time to preserve temporal semantics

The same pattern works for much larger periodic economic or event datasets.

---

## 3) Feature engineering logic (Pandas-driven)

Feature engineering is implemented in `build_step1_features(...)` and uses a stateful, row-by-row chronological pass to prevent leakage.

### 3.1 Core feature groups

From `FEATURE_COLUMNS`, major groups are:

- **Recent form**: points/goals for/goals against over recent windows
- **Home/away split form**: venue-specific rolling behavior
- **Momentum**: short-window goal-difference and points trends
- **Persistent strength**: capped longer-window estimates (`strength_window`)
- **Rest/cadence**: days since each team’s previous match
- **Elo ratings**: pre-match home/away Elo and Elo differential

### 3.2 Leak-free construction pattern

The function computes features from each team’s history **before** adding the current match result back into state:

```python
if has_required_history:
    rows.append({
        "home_points_last5": _mean_tail(home_hist, "points", lookback),
        "home_goals_for_last5": _mean_tail(home_hist, "goals_for", lookback),
        "away_goals_against_last5": _mean_tail(away_hist, "goals_against", lookback),
        "elo_diff_pre": home_elo_pre - away_elo_pre,
        "target": _result_to_label(result),
    })

# Update state after feature construction (leak-free)
team_history.setdefault(home, []).append({...})
team_history.setdefault(away, []).append({...})
```

This ordering is one of the most important design choices in the project.

### 3.3 Elo integration

Elo is integrated directly into the feature matrix:

- default team Elo initialization
- match-by-match Elo updates using expected score and actual result
- optional season boundary decay (`DEFAULT_ELO_SEASON_DECAY`)

This creates a persistent team-strength signal beyond short-form windows.

---

## 4) Machine learning architecture (scikit-learn)

### 4.1 Model choice

The project currently uses a single tuned classifier:

- `StandardScaler`
- `LogisticRegression(max_iter=4000, random_state=42, C=1.5)`

in a scikit-learn `Pipeline`.

```python
model = Pipeline(
    steps=[
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=4000, random_state=42, C=1.5)),
    ]
)
```

### 4.2 Chronological split

`train_baseline_model(...)` applies an 80/20 split on ordered rows:

```python
split_idx = int(len(features) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
```

This is critical for realistic temporal evaluation (older matches train, newer matches test).

### 4.3 How scikit-learn generates predictions

For multiclass logistic regression (`away_win`, `draw`, `home_win`):

1. Input features are standardized by `StandardScaler`.
2. Linear logits are computed per class.
3. Softmax converts logits to class probabilities.
4. Highest-probability class becomes `predict(...)`.

In code:

```python
model.fit(X_train[selected_cols], y_train)
all_probs = model.predict_proba(X[selected_cols])
all_preds = model.predict(X[selected_cols])
```

The pipeline also calls `predict_proba` on test rows for `log_loss` computation.

### 4.4 Probability alignment and export

Because class ordering can vary internally, probabilities are aligned to fixed outcome labels:

```python
OUTCOME_LABELS = ["away_win", "draw", "home_win"]
```

`_align_probabilities(...)` ensures consistent column ordering before metric and CSV export.

Probabilities are then rounded to two decimals for output readability.

---

## 5) Completed vs upcoming fixtures

Both completed and future predictions come from the **same trained model** in a given run of `run_upcoming_predictions(...)`.

### Completed predictions

- produced by running the trained model on historical feature rows
- include:
  - `target`
  - `predicted_target`
  - `prediction_correct`
  - `split` (`train` / `test`)

### Upcoming predictions

- fixture list assembled from:
  - short-horizon fixture feed
  - season CSV unplayed fixtures
  - OpenFootball fallback schedule
- normalized team naming and deduplication applied
- pre-match feature vectors generated with same feature schema
- scored via:

```python
probs = model.predict_proba(fixture_features[FEATURE_COLUMNS])
preds = model.predict(fixture_features[FEATURE_COLUMNS])
```

No target exists yet for future rows, so correctness is not computed at inference time.

---

## 6) Pandas usage patterns for dataset management

The project uses pandas in several robust ways:

### 6.1 Schema harmonization

- conditional renaming (for BOM/column variance)
- required-column checks with explicit errors
- type coercion with controlled null handling

### 6.2 Time handling

- all dates normalized to pandas timestamps
- consistent sorting by date/time/team
- date-based filtering for upcoming fixture cutoff (`from_date`)

### 6.3 Record lifecycle management

- concatenate multi-source fixture DataFrames (`pd.concat`)
- remove duplicates by business key (`Date`, `HomeTeam`, `AwayTeam`)
- anti-join behavior using set membership to remove already-completed fixtures

### 6.4 Output artifact generation

Generated DataFrames are saved as CSV/JSON for:

- model reproducibility
- dashboard ingestion
- external inspection in tools like Data Wrangler

---

## 7) Key scripts and runtime flow

### 7.1 Baseline pipeline script

`scripts/run_epl_baseline.py`:

- parses CLI options (`lookback`, `strength_window`, `home_away_lookback`, `elo_season_decay`)
- calls `run_step1_baseline(...)`

### 7.2 Upcoming predictions script

`scripts/predict_upcoming_fixtures.py`:

- parses same core feature params
- optional `--from-date YYYY-MM-DD`
- calls `run_upcoming_predictions(...)`

### 7.3 Dashboard script

`dashboard/app.py`:

- loads processed CSV + metrics JSON
- supports interactive filtering by:
  - team
  - confidence threshold
  - train/test split
- presents model metrics and both prediction tables

---

## 8) Metric interpretation in this project

### Accuracy

Fraction of matches where predicted class equals target class.

### Log loss

Probability-sensitive metric that penalizes overconfident wrong predictions more heavily than low-confidence ones.

This matters in multiclass forecasting because model quality is not only about top-class hit rate, but also calibration and confidence structure.

### Draw prediction rate

Tracked to monitor class behavior and avoid silent collapse into only home/away predictions.

---

## 9) Reproducibility and production-readiness notes

The project has several design choices that support reproducibility:

- deterministic feature generation flow
- explicit train/test split protocol
- serialized model artifact (`joblib`)
- persisted metrics and row-level outputs
- CLI-driven runs with explicit parameters

This structure makes it straightforward to:

- rerun experiments,
- compare outputs over time,
- and package the workflow for deployment-oriented contexts.

---

## 10) Example command sequence

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

python3 scripts/run_epl_baseline.py
python3 scripts/predict_upcoming_fixtures.py
python3 -m streamlit run dashboard/app.py
```

---

## 11) Final summary

This project implements a complete, real-world ML workflow:

- disciplined temporal data handling with pandas
- leakage-aware feature engineering
- scikit-learn multiclass probability modeling
- reproducible CLI pipelines
- user-facing dashboard for prediction review

The codebase is structured so each stage (ingestion, feature construction, training, forecasting, and visualization) is independently inspectable while still working as one end-to-end system.
