"""Pure helper functions for the Streamlit app (no Streamlit imports, so they can be tested alone).

Two jobs:
  1. build_feature_row  - turn the form answers into a 57-column row in the classifier's saved column order (age-band and companion flags are derived from age, an approximation)
  2. recursive_forecast - multi-day demand forecast that feeds each prediction back in as a lag
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Classification: encoding rules (these mirror 03_Cleaning_Preprocessing.ipynb)
# ---------------------------------------------------------------------------
# Cities that get their own indicator column in the trained model
CITIES = ["ITAJAÍ", "B. CAMBORIU", "CAMBORIU", "NAVEGANTES", "ITAPEMA", "BOMBINHAS",
          "PENHA", "PORTO BELO", "BALN. PIÇARRAS", "ILHOTA", "LUIZ ALVES"]
PLACE_MISSING = "Location not recorded"
PLACE_OTHER = "Other / unrecognised location"

# Reference category of each one-hot group = the one that has no column of its own
SPECIALTIES = ["Unknown", "assist", "enf", "occupational therapy", "pedagogo", "physiotherapy",
               "psychotherapy", "sem especialidade", "speech therapy"]
DISABILITIES = ["None recorded", "intellectual", "motor"]
RAIN_LEVELS = ["heavy", "moderate", "no_rain", "weak"]
HEAT_LEVELS = ["cold", "heavy_cold", "heavy_warm", "mild", "warm"]
GENDERS = {"Female": "F", "Male": "M", "Not specified": "I"}

# Typical weather used when the user does not have weather information
TYPICAL_RAIN_LEVEL = "no_rain"      # most common value in the training data
TYPICAL_HEAT_LEVEL = "mild"         # most common value in the training data


def validate_classifier_inputs(inp: dict) -> list[str]:
    """Return a list of human-readable problems (empty list = inputs are valid)."""
    problems = []
    age = inp.get("age")
    if age is None or not (0 <= age <= 110):
        problems.append("Age must be between 0 and 110.")
    hour = inp.get("hour")
    if hour is None or not (7 <= hour <= 18):
        problems.append("Appointment hour must be between 7 and 18 (the range seen in the training data).")
    date = inp.get("date")
    if not isinstance(date, (dt.date, dt.datetime)):
        problems.append("Please pick a valid appointment date.")
    if not inp.get("use_typical_weather", True):
        if inp["max_temp"] < inp["avg_temp"]:
            problems.append("Maximum temperature cannot be lower than the average temperature.")
        if inp["max_rain"] < inp["avg_rain"]:
            problems.append("Maximum rainfall cannot be lower than the average rainfall.")
        if min(inp["avg_rain"], inp["max_rain"]) < 0:
            problems.append("Rainfall cannot be negative.")
    if inp.get("place") not in CITIES + [PLACE_MISSING, PLACE_OTHER]:
        problems.append("Please choose a location from the list.")
    return problems


def build_feature_row(inp: dict, columns: list[str], fill_values: dict) -> pd.DataFrame:
    """Build the single-row DataFrame the classifier expects.

    Starts from an all-zero row over the saved column list, so any one-hot column that is not
    switched on stays 0 (= the reference category), exactly as pandas.get_dummies(drop_first=True)
    produced it during training.
    """
    row = dict.fromkeys(columns, 0.0)

    def put(name: str, value) -> None:
        if name not in row:
            raise KeyError(f"Column '{name}' is not in the trained model's feature list")
        row[name] = float(value)

    date = pd.Timestamp(inp["date"])
    age = float(inp["age"])
    hour = int(inp["hour"])

    # --- patient ---
    put("age", age)
    put("under_12_years_old", age <= 12)
    put("over_60_years_old", age >= 60)
    companion = inp.get("companion", "Auto")
    put("patient_needs_companion", (age <= 12 or age >= 60) if companion == "Auto" else companion == "Yes")
    gender = GENDERS[inp["gender"]]
    if gender != "F":
        put(f"gender_{gender}", 1)

    # --- appointment ---
    put("appointment_time", hour)
    if hour < 12:
        put("appointment_shift_morning", 1)
    put("month", date.month)
    day_name = date.day_name()
    put("is_weekend", day_name in ("Saturday", "Sunday"))
    if day_name != "Friday":                      # Friday is the reference day
        put(f"day_of_week_{day_name}", 1)
    if inp["specialty"] != "Unknown":
        put(f"specialty_{inp['specialty']}", 1)
    put("SMS_received", inp["sms"])
    put("Scholarship", inp["scholarship"])

    # --- health ---
    put("Hipertension", inp["hypertension"])
    put("Diabetes", inp["diabetes"])
    put("Alcoholism", inp["alcoholism"])
    put("chronic_condition_count", inp["hypertension"] + inp["diabetes"] + inp["alcoholism"])
    put("Handcap", inp["handicap"])
    if inp["disability"] != "None recorded":
        put(f"disability_{inp['disability']}", 1)

    # --- place: 11 city indicators, a missing flag, or nothing at all for any other value ---
    if inp["place"] in CITIES:
        put(f"is_{inp['place']}", 1)
    elif inp["place"] == PLACE_MISSING:
        put("place_missing", 1)

    # --- weather: either the user's values or the training-set medians ---
    if inp["use_typical_weather"]:
        for col in ("average_temp_day", "average_rain_day", "max_temp_day", "max_rain_day"):
            put(col, fill_values[col])
        put("storm_day_before", 1)       # the most common value in the training data (about 94% of rows)
        rain_level, heat_level = TYPICAL_RAIN_LEVEL, TYPICAL_HEAT_LEVEL
    else:
        put("average_temp_day", inp["avg_temp"])
        put("average_rain_day", inp["avg_rain"])
        put("max_temp_day", inp["max_temp"])
        put("max_rain_day", inp["max_rain"])
        put("storm_day_before", inp["storm"])
        rain_level, heat_level = inp["rain_level"], inp["heat_level"]
    if rain_level != "heavy":
        put(f"rain_intensity_{rain_level}", 1)
    if heat_level != "cold":
        put(f"heat_intensity_{heat_level}", 1)

    return pd.DataFrame([row], columns=columns)


def risk_band(score: float, bands: list[dict]) -> dict:
    """Return the band dictionary (from no_show_risk_bands.json) that contains the score."""
    for b in bands:
        if b["low"] <= score < b["high"] or (b["high"] >= 1.0 and score >= b["low"]):
            return b
    return bands[-1]


# ---------------------------------------------------------------------------
# Forecasting
# ---------------------------------------------------------------------------
# Same codes as `daily['day_of_week'].astype('category').cat.codes` in 05_Demand_Forecasting.ipynb
# (alphabetical order of the weekday names)
DOW_CODE = {"Friday": 0, "Monday": 1, "Saturday": 2, "Sunday": 3,
            "Thursday": 4, "Tuesday": 5, "Wednesday": 6}
FEATURES = ["lag_1", "lag_7", "rolling_7_avg", "day_of_week_code", "month"]


def recursive_forecast(model, history: pd.Series, horizon: int, columns: list[str] | None = None) -> pd.DataFrame:
    """Forecast `horizon` days after the last date in `history`.

    A real forecast cannot use the future actual counts, so each predicted day is appended to the
    history and used to build lag_1, lag_7 and rolling_7_avg for the following day.
    """
    columns = columns or FEATURES
    if not 1 <= horizon <= 60:
        raise ValueError("horizon must be between 1 and 60 days")
    if len(history) < 8:
        raise ValueError("Need at least 8 days of history to build the lag features")
    values = [float(v) for v in history.values]
    next_day = history.index[-1] + pd.Timedelta(days=1)
    out = []
    for step in range(horizon):
        day = next_day + pd.Timedelta(days=step)
        feats = {
            "lag_1": values[-1],
            "lag_7": values[-7],
            "rolling_7_avg": float(np.mean(values[-7:])),    # the 7 days before `day`
            "day_of_week_code": DOW_CODE[day.day_name()],
            "month": day.month,
        }
        pred = float(model.predict(pd.DataFrame([feats])[columns])[0])
        pred = max(pred, 0.0)                                 # a count cannot be negative
        out.append({"date": day, "weekday": day.day_name(), "forecast": pred})
        values.append(pred)
    return pd.DataFrame(out)
