# Medical Appointment No-Show Prediction & Demand Forecasting

Two models and one Streamlit app for an outpatient rehabilitation clinic in southern Brazil (109,593 appointments, 2020–2021):

1. **No-show predictor** – scores each appointment's risk of being missed (XGBoost classifier).
2. **Demand forecaster** – forecasts daily appointment volume, overall and for the three largest specialties (XGBoost lag-feature regressor).

## Results (reported as measured)

| Task | Metric | Target | Achieved | Met? |
|---|---|---|---|---|
| No-show classifier | F1 | > 0.70 | 0.640 | No |
| No-show classifier | ROC-AUC | > 0.75 | 0.784 | Yes |
| Demand forecaster (deployable, no weather) | MAPE | < 20% | 443.5% | No |
| Demand forecaster (deployable, no weather) | R² | > 0.65 | 0.204 | No |

Both forecasting targets and the F1 target are **not met**. Why, in short:

- **Classification.** The dataset has no patient ID, booking date or lead time, so the features that usually help most in no-show models cannot be built. LightGBM tied XGBoost, adding city-level prior no-show rates did not help, and choosing the threshold on a validation set gave the same F1 (all reproduced in `Notebook/06_Supplementary_Checks.ipynb`). Two other public attempts on this dataset ended in the same range (F1 about 0.55–0.64). This is evidence that the data limits performance, not proof that 0.70 is impossible.
- **Forecasting.** Daily counts are very irregular (standard deviation about equal to the mean, some days with 1–5 appointments). MAPE divides by the actual count, so those days produce enormous percentage errors; even on days with 50+ appointments MAPE is about 59%. A weather-aware version scores better (R² 0.323) but uses the weather that actually occurred, which would not be known in advance, so it is a benchmark and not the deployed model. Ten approaches are compared one day ahead on the same 68 test days (naive baselines, XGBoost, SARIMA with fixed and `auto_arima` orders, SARIMAX and Prophet); the best no-weather SARIMA reaches R² 0.299 against 0.204 for XGBoost, a gap that reverses when the last five days are left out, so none is clearly better and XGBoost is kept for its multi-day forecasts.

Limits of the evaluation: the final classifier was chosen by test-set F1 (candidates differed by 0.0003), so the test scores are not a single untouched evaluation; a validation-set re-check in `Notebook/06_Supplementary_Checks.ipynb` gives the same F1. The app also rebuilds the under-12, over-60 and companion flags from age, which only approximates the stored flags (F1 0.640 → 0.637 in that notebook).

The notebooks show how each decision was reached and what was tried.

## Data notes found during the analysis

- **Unreliable end of the series.** From 3 April 2021 daily volume collapses to single digits for the remaining 40 days. This looks like an incomplete export, so the series is cut at 2 April 2021 before any modelling (found in `Notebook/02_Time_Series_EDA.ipynb`, Step 5; applied in `Notebook/05_Demand_Forecasting.ipynb`, Step 2). The five days just before the cut (29 Mar – 2 Apr) are unusually high; they are kept, and the notebook shows how much they affect the scores (R² 0.204 → 0.354 without them).
- **`place`.** The column has 26,289 distinct values. Only 11 city names are clearly real; the rest are unrecognised values, so the model uses 11 city indicators plus a "missing" flag and does not lump the rest into a catch-all category.
- **`storm_day_before`.** The flag is set on about 94% of appointments and varies between appointments on the same date, so it is used as supplied and its meaning is uncertain. The app defaults it to the most common value.
- **No leakage.** Age and weather are imputed with medians from the training split only; lag features use `shift(1)`; the forecast split is chronological (85/15).
- **Imbalance.** Class weighting (`scale_pos_weight`) is used. SMOTE was tested and rejected (train F1 0.81 vs. test 0.58).

## Project structure

```
├── app.py                      Streamlit app (sidebar pages with tabs)
├── utils.py                    Feature builder and recursive forecaster used by the app
├── requirements.txt            all dependencies (app and notebooks)
├── Notebook/
│   ├── 01_EDA.ipynb
│   ├── 02_Time_Series_EDA.ipynb
│   ├── 03_Cleaning_Preprocessing.ipynb     writes the cleaned datasets
│   ├── 04_Classification_Model.ipynb       trains and saves the classifier
│   ├── 05_Demand_Forecasting.ipynb         compares ten forecasting approaches, then trains and saves the forecasters
│   └── 06_Supplementary_Checks.ipynb       validation-threshold, LightGBM, prior-rate, chronological-split and app-flag and place-encoding checks
├── Data/                       Raw data and the cleaned datasets
├── Models/                     Saved models, feature lists, metrics, risk-band evidence
├── Report/                     Project report (Word)
├── scripts/build_risk_bands.py Builds Models/no_show_risk_bands.json from the held-out test set
└── Screenshots/
```

## Setup

Python 3.10+ is recommended.

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app loads each model from its `.joblib` file in `Models/` (trained with XGBoost 3.4.1). If a `.joblib` file is missing or cannot be read, for example under a different XGBoost version, it automatically falls back to the `.json` copy of the same model, a format that works across XGBoost versions.

### Re-creating everything from the raw data

Install the packages first (`pip install -r requirements.txt`), then run the notebooks in order from inside `Notebook/` (they use `../Data` and `../Models`), then rebuild the risk-band file from the project root:

```bash
python scripts/build_risk_bands.py
```

Notebook 06 is an optional set of extra checks and does not change any saved file. Notebook 05 re-saves the demand models and overwrites the demand CSVs in `Data/` with the trimmed (reliable) date range.

## The app

Sidebar navigation with four pages:

| Page | What it does |
|---|---|
| **Home** | Key numbers (appointments analysed, no-show rate, reliable demand history, cities identified), the daily volume trend with a 14-day average, and how the app works. |
| **Predictors** | Two tabs. **No-Show Predictor:** form for patient, appointment, health and (optional) weather details, validated inputs, a Low / Medium / High band with a risk gauge and suggested follow-up. **Demand Forecaster:** choose overall or a specialty and 1–14 days ahead; shows the forecast chart, day-1 / peak / total metrics, a daily table compared with the typical load for each weekday, and the model's measured error. Multi-day forecasts are recursive: each predicted day feeds the next. |
| **Insights Dashboard** | Three tabs. **No-Show Patterns:** top model factors and no-show rate by specialty, age group, weekday, reminder SMS and city. **Demand Patterns:** weekday and month averages and demand by specialty. **Outreach Scenario:** an illustrative estimate with an explicit assumed effect. |
| **Model Performance** | Targets vs. achieved, risk-band evidence, and every demand model compared. |

How to read the risk score: the classifier is trained with class weighting, which pushes scores upward (average score 0.45 vs. a real no-show rate of 0.32). So the score is shown as a ranking signal, and each band reports how often appointments in that band were actually missed in held-out data:

| Band | Score | Share of appointments | Actually missed |
|---|---|---|---|
| Low | < 0.30 | 40% | 8.1% |
| Medium | 0.30 – 0.60 | 18% | 30.6% |
| High | ≥ 0.60 | 43% | 54.3% |

Prediction takes a few milliseconds (about 5 ms for feature building plus scoring), well within the 2-second target.

### Screenshots

![Home](Screenshots/01_home.png)
![No-show predictor](Screenshots/02_noshow_predictor.png)
![Demand forecaster](Screenshots/03_demand_forecaster.png)
![Insights: no-show patterns](Screenshots/04_insights_noshow.png)
![Insights: demand patterns](Screenshots/05_insights_demand.png)
![Insights: outreach scenario](Screenshots/07_outreach_scenario.png)
![Model performance](Screenshots/06_model_performance.png)
![Model performance: demand models](Screenshots/08_model_performance_demand.png)

## Data dictionary

**Raw columns (26)**

| Column | Meaning |
|---|---|
| `no_show` | Target: yes = patient missed the appointment |
| `specialty` | Appointment specialty (psychotherapy, speech therapy, physiotherapy, occupational therapy, pedagogo, enf, assist, sem especialidade); about 18% missing |
| `appointment_time` | Appointment hour (7–18) |
| `appointment_shift` | morning / afternoon |
| `appointment_date_continuous` | Appointment date (continuous calendar) |
| `gender` | F / M / I |
| `age` | Age in years; about 21% missing |
| `under_12_years_old`, `over_60_years_old` | Age-band flags supplied in the data |
| `patient_needs_companion` | Whether the patient needs a companion |
| `disability` | Disability type (intellectual / motor); missing or blank treated as "None recorded" |
| `place` | Patient's city (messy, see data notes) |
| `Hipertension`, `Diabetes`, `Alcoholism`, `Handcap` | Binary health flags |
| `Scholarship` | Enrolled in a welfare programme |
| `SMS_received` | Reminder SMS sent |
| `average_temp_day`, `max_temp_day` | Temperature on the appointment day (°C) |
| `average_rain_day`, `max_rain_day` | Rainfall on the appointment day (mm) |
| `heat_intensity`, `rain_intensity` | Categorical weather intensity labels |
| `rainy_day_before`, `storm_day_before` | Weather the day before |

**Engineered features** (`03_Cleaning_Preprocessing.ipynb`): `month`, `is_weekend`, `day_of_week`, `chronic_condition_count` (sum of hypertension, diabetes, alcoholism), 11 `is_<city>` indicators, `place_missing`, and one-hot encodings of gender, shift, specialty, disability, rain/heat intensity and weekday (57 model inputs in total). **Forecasting features** (`05_Demand_Forecasting.ipynb`): `lag_1`, `lag_7`, `rolling_7_avg` (mean of the previous 7 days), `day_of_week_code`, `month`.

## Business use and limits

- **Use as a ranking tool.** The High band holds 43% of appointments but about 73% of all no-shows, so it is a sensible place to focus reminders. Any reduction in no-shows from outreach is an assumption: the data has no record of interventions, and the Insights tab labels its estimate as a scenario.
- **Forecasts are rough planning guidance.** Typical daily error is about 174 appointments overall (MAE) and the model cannot anticipate sudden multi-day surges.
- **Associations, not causes.** Findings describe patterns in historical data.
- **Chronological check.** Re-scoring the classifier on a time-ordered split gave similar results (F1 about 0.64, ROC-AUC about 0.79), which suggests random-split scores are not hiding temporal leakage. This is a consistency check, not validation in live use.
