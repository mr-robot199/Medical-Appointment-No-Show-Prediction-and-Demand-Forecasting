"""Medical Appointment Analytics - Streamlit app.

Pages (sidebar navigation):
  Home                 - project overview and key numbers
  Predictors           - tabs: No-Show Predictor | Demand Forecaster
  Insights Dashboard   - tabs: No-Show Patterns | Demand Patterns | Outreach Scenario
  Model Performance    - targets vs. achieved, risk-band evidence, model comparison
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import utils as U

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "Models"
DATA = ROOT / "Data"

st.set_page_config(page_title="Medical Appointment Analytics", page_icon="🩺", layout="wide")

BLUE = "#2563eb"
GREY = "#6b7280"
BAND_COLORS = {"Low": "#2ea043", "Medium": "#d4a72c", "High": "#da3633"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1200px;}
      .band {border-radius: 12px; padding: 16px 20px; margin: 4px 0 8px 0;}
      .band h3 {margin: 0 0 4px 0;}
      .band p {margin: 0;}
      .band-low {background: rgba(46,160,67,.14); border-left: 6px solid #2ea043;}
      .band-medium {background: rgba(212,167,44,.16); border-left: 6px solid #d4a72c;}
      .band-high {background: rgba(218,54,51,.14); border-left: 6px solid #da3633;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Loading (cached)
# ---------------------------------------------------------------------------
def load_xgb(stem: str, kind: str):
    """Load a saved XGBoost model: the joblib file first, with the version-independent JSON copy
    as an automatic fallback if the joblib file is missing or cannot be read."""
    from xgboost import XGBClassifier, XGBRegressor
    try:
        return joblib.load(MODELS / f"{stem}.joblib")
    except Exception:
        model = XGBClassifier() if kind == "classifier" else XGBRegressor()
        model.load_model(str(MODELS / f"{stem}.json"))
        return model


@st.cache_resource(show_spinner=False)
def load_classifier():
    return {
        "model": load_xgb("no_show_model", "classifier"),
        "columns": joblib.load(MODELS / "no_show_model_columns.joblib"),
        "fill": joblib.load(MODELS / "no_show_imputation_values.joblib"),
        "bands": json.loads((MODELS / "no_show_risk_bands.json").read_text()),
    }


DEMAND_SCOPES = {
    "Overall (all specialties)": ("demand_overall_model.joblib", "demand_overall_daily.csv"),
    "Physiotherapy": ("demand_physiotherapy_model.joblib", "demand_physiotherapy_daily.csv"),
    "Psychotherapy": ("demand_psychotherapy_model.joblib", "demand_psychotherapy_daily.csv"),
    "Speech therapy": ("demand_speech_therapy_model.joblib", "demand_speech_therapy_daily.csv"),
}


@st.cache_resource(show_spinner=False)
def load_forecaster(scope: str):
    model_file, data_file = DEMAND_SCOPES[scope]
    model = load_xgb(model_file.replace(".joblib", ""), "regressor")
    hist = pd.read_csv(DATA / data_file, parse_dates=["date"]).set_index("date")["appointment_count"]
    return model, hist


@st.cache_data(show_spinner=False)
def load_metrics():
    return (pd.read_csv(MODELS / "demand_forecast_metrics.csv"),
            pd.read_csv(MODELS / "demand_specialty_metrics.csv"))


@st.cache_data(show_spinner=False)
def load_insight_data():
    """Per-appointment table used for the no-show pattern charts (from the cleaned dataset)."""
    df = pd.read_csv(DATA / "classification_ready.csv")
    spec_cols = [c for c in df.columns if c.startswith("specialty_")]
    dow_cols = [c for c in df.columns if c.startswith("day_of_week_")]
    out = pd.DataFrame({"no_show": df["no_show_flag"]})
    out["Specialty"] = df[spec_cols].idxmax(axis=1).str.replace("specialty_", "", regex=False)
    out.loc[df[spec_cols].sum(axis=1) == 0, "Specialty"] = "Unknown"
    out["Weekday"] = df[dow_cols].idxmax(axis=1).str.replace("day_of_week_", "", regex=False)
    out.loc[df[dow_cols].sum(axis=1) == 0, "Weekday"] = "Friday"
    out["Reminder SMS"] = df["SMS_received"].map({0: "No SMS", 1: "SMS received"})
    out["Age group"] = pd.cut(df["age"], [0, 5, 12, 17, 30, 59, 110],
                              labels=["0-5", "6-12", "13-17", "18-30", "31-59", "60+"], include_lowest=True)
    out["Shift"] = df["appointment_shift_morning"].map({0: "Afternoon", 1: "Morning"})
    out["Chronic conditions"] = df["chronic_condition_count"].astype(int).astype(str)
    city_cols = [f"is_{c}" for c in U.CITIES]     # the 11 city indicators only (not is_weekend)
    out["City"] = df[city_cols].idxmax(axis=1).str.replace("is_", "", regex=False)
    out.loc[df[city_cols].sum(axis=1) == 0, "City"] = None
    return out


def rate_bar(frame: pd.DataFrame, col: str, order=None, horizontal=False):
    g = (frame.dropna(subset=[col]).groupby(col, observed=True)["no_show"].agg(["mean", "size"])
         .reset_index().rename(columns={"mean": "No-show rate", "size": "Appointments"}))
    if order:
        g[col] = pd.Categorical(g[col], categories=order, ordered=True)
        g = g.sort_values(col)
    fig = (px.bar(g, y=col, x="No-show rate", orientation="h", hover_data={"Appointments": ":,"})
           if horizontal else px.bar(g, x=col, y="No-show rate", hover_data={"Appointments": ":,"}))
    fig.update_traces(marker_color=BLUE)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    (fig.update_xaxes if horizontal else fig.update_yaxes)(tickformat=".0%")
    if not horizontal:
        fig.update_xaxes(title=None, tickangle=-35)
    else:
        fig.update_yaxes(title=None)
    return fig


def risk_gauge(score: float) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score * 100, number={"suffix": "", "valueformat": ".0f"},
        title={"text": "Risk score (0–100)"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1f2937", "thickness": 0.25},
               "steps": [{"range": [0, 30], "color": "#bfe5c8"},
                         {"range": [30, 60], "color": "#f3e3a6"},
                         {"range": [60, 100], "color": "#f1b5b3"}]}))
    fig.update_layout(height=260, margin=dict(l=40, r=40, t=50, b=10))
    return fig


try:
    CLF = load_classifier()
    OVERALL_M, SPEC_M = load_metrics()
except Exception as exc:
    st.error("Model files could not be loaded. Check that the `Models/` folder is complete and that the package "
             "versions match `requirements.txt`.")
    st.exception(exc)
    st.stop()

BANDS = CLF["bands"]

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("🩺 Navigation")
st.sidebar.divider()
page = st.sidebar.radio("Select a page", ["🏠 Home", "🔮 Predictors", "📊 Insights Dashboard", "🎯 Model Performance"],
                        label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.info("Outpatient rehabilitation clinic in southern Brazil. Data: 109,593 appointments, 2020–2021.")
st.sidebar.caption("Built with Streamlit · XGBoost · scikit-learn · Plotly")


# ===========================================================================
# HOME
# ===========================================================================
def page_home():
    st.title("🩺 Medical Appointment Analytics")
    st.caption("Predict which appointments are likely to be missed, and forecast daily appointment demand.")

    ins = load_insight_data()
    _, hist = load_forecaster("Overall (all specialties)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Appointments analysed", f"{len(ins):,}")
    k2.metric("No-show rate", f"{ins['no_show'].mean():.1%}")
    k3.metric("Reliable demand history", f"{len(hist)} days",
              help=f"{hist.index[0]:%d %b %Y} to {hist.index[-1]:%d %b %Y}")
    k4.metric("Cities identified", "11")

    st.divider()
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Daily appointment volume")
        roll = hist.rolling(14).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.index, y=hist.values, mode="lines", name="Daily count",
                                 line=dict(color="#9ca3af", width=1)))
        fig.add_trace(go.Scatter(x=roll.index, y=roll.values, mode="lines", name="14-day average",
                                 line=dict(color=BLUE, width=3)))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.1))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("What this app does")
        st.markdown(
            """
| Page | Purpose |
|---|---|
| **Predictors** | Score one appointment's no-show risk, or forecast the next 1–14 days of demand |
| **Insights Dashboard** | Patterns in no-shows and demand, plus an outreach scenario |
| **Model Performance** | Targets vs. achieved, and every model compared |
            """
        )
        st.markdown("**How it works**")
        st.markdown(
            "1. Appointment details go into an XGBoost classifier developed using 109,557 past appointments (80% to train, 20% held out to test).\n"
            "2. The score is placed in a Low / Medium / High band, with how often that band was really missed.\n"
            "3. Demand is forecast one day at a time, feeding each prediction into the next day's inputs."
        )
    st.info("**Reading the results honestly:** the classifier reaches ROC-AUC "
            f"{BANDS['test_metrics_at_0.5']['roc_auc']:.3f} but F1 {BANDS['test_metrics_at_0.5']['f1']:.3f} "
            "(target 0.70), and the demand forecaster misses its MAPE and R² targets. "
            "See **Model Performance** for the full picture.")


# ===========================================================================
# PREDICTORS
# ===========================================================================
def tab_noshow():
    st.subheader("Will this patient miss the appointment?")
    st.write("Fill in the appointment details. The model returns a **risk score** and a band, together with how often "
             "appointments in that band were actually missed in held-out data.")

    with st.form("noshow_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Patient**")
            age = st.number_input("Age (years)", min_value=0, max_value=110, value=10, step=1)
            gender = st.selectbox("Gender", list(U.GENDERS))
            place = st.selectbox("Patient's city", U.CITIES + [U.PLACE_MISSING, U.PLACE_OTHER])
            companion = st.selectbox("Needs a companion?", ["Auto", "Yes", "No"],
                                     help="'Auto' assumes a companion for children (12 and under) and adults 60+. The under-12 and over-60 flags are also estimated from age; the stored flags in the data only partly follow age (see notebook 06).")
        with c2:
            st.markdown("**Appointment**")
            date = st.date_input("Appointment date", value=pd.Timestamp("2021-03-15"),
                                 min_value=pd.Timestamp("2020-01-01"), max_value=pd.Timestamp("2030-12-31"))
            hour = st.slider("Appointment hour (24h)", 7, 18, 9)
            specialty = st.selectbox("Specialty", U.SPECIALTIES)
            sms = st.checkbox("Reminder SMS received")
            scholarship = st.checkbox("Enrolled in welfare programme (Scholarship)")
        with c3:
            st.markdown("**Health**")
            hypertension = st.checkbox("Hypertension")
            diabetes = st.checkbox("Diabetes")
            alcoholism = st.checkbox("Alcoholism")
            handicap = st.checkbox("Handicap flag")
            disability = st.selectbox("Disability type", U.DISABILITIES)

        with st.expander("Weather on the appointment day (optional)"):
            typical = st.checkbox("Use typical weather (training-set medians)", value=True,
                                  help="Untick to enter the weather yourself.")
            w1, w2, w3 = st.columns(3)
            avg_temp = w1.number_input("Average temperature (°C)", -10.0, 50.0, 20.6, 0.1)
            max_temp = w1.number_input("Maximum temperature (°C)", -10.0, 55.0, 23.9, 0.1)
            avg_rain = w2.number_input("Average rainfall (mm)", 0.0, 100.0, 0.0, 0.1)
            max_rain = w2.number_input("Maximum rainfall (mm)", 0.0, 200.0, 0.2, 0.1)
            storm = w3.checkbox("Storm-day-before flag", value=True,
                                help="Set on about 94% of appointments in the training data, so it is ticked by default.")
            rain_level = w3.selectbox("Rain intensity", U.RAIN_LEVELS, index=U.RAIN_LEVELS.index("no_rain"))
            heat_level = w3.selectbox("Heat intensity", U.HEAT_LEVELS, index=U.HEAT_LEVELS.index("mild"))

        submitted = st.form_submit_button("Predict no-show risk", type="primary", width="stretch")

    if submitted:
        inputs = dict(age=age, gender=gender, place=place, companion=companion, date=date, hour=hour,
                      specialty=specialty, sms=int(sms), scholarship=int(scholarship),
                      hypertension=int(hypertension), diabetes=int(diabetes), alcoholism=int(alcoholism),
                      handicap=int(handicap), disability=disability, use_typical_weather=typical,
                      avg_temp=avg_temp, max_temp=max_temp, avg_rain=avg_rain, max_rain=max_rain,
                      storm=int(storm), rain_level=rain_level, heat_level=heat_level)
        problems = U.validate_classifier_inputs(inputs)
        if problems:
            for p in problems:
                st.error(p)
        else:
            try:
                with st.spinner("Scoring appointment..."):
                    row = U.build_feature_row(inputs, CLF["columns"], CLF["fill"])
                    score = float(CLF["model"].predict_proba(row)[0, 1])
                    band = U.risk_band(score, BANDS["bands"])
                st.session_state["noshow_result"] = (score, band, row)
            except Exception as exc:
                st.error("Something went wrong while scoring this appointment. Please check the inputs and try again.")
                st.exception(exc)

    if "noshow_result" in st.session_state:
        score, band, row = st.session_state["noshow_result"]
        name = band["name"]
        overall = BANDS["overall_no_show_rate"]
        st.divider()
        r1, r2, r3 = st.columns([1, 1.1, 1.3])
        with r1:
            st.markdown(
                f"""<div class="band band-{name.lower()}"><h3>{name} risk</h3>
                    <p>Score {score:.2f}</p></div>""", unsafe_allow_html=True)
            st.metric("Missed in this band (held-out data)", f"{band['observed_no_show_rate']:.0%}",
                      delta=f"{band['observed_no_show_rate'] - overall:+.0%} vs. all appointments",
                      delta_color="inverse")
        with r2:
            st.plotly_chart(risk_gauge(score), width="stretch")
        with r3:
            st.markdown("**Suggested follow-up**")
            actions = {
                "Low": ["Standard reminder is likely sufficient.", "No special handling needed."],
                "Medium": ["Send a reminder and confirm attendance.", "Offer an easy way to reschedule."],
                "High": ["Prioritise a personal reminder (call or message).", "Offer rescheduling or transport options.",
                         "Consider this slot when planning backup capacity."],
            }[name]
            st.markdown("\n".join(f"- {a}" for a in actions))
            st.caption("These are suggestions to consider. Their effect on attendance has not been measured.")
        st.caption(
            f"{band['n_test_appointments']:,} held-out appointments scored in the {name} band "
            f"({band['low']:.2f}–{band['high']:.2f}); {overall:.0%} of all held-out appointments were missed. "
            "The score is a ranking signal, not a literal probability: class weighting during training pushes scores "
            f"upward (average {BANDS['mean_model_score']:.2f} vs. a real rate of {overall:.0%}), so use the band's "
            "observed rate as the practical estimate."
        )
        with st.expander("Show the 57 features sent to the model"):
            st.dataframe(row.T.rename(columns={0: "value"}), width="stretch", height=300)


def tab_demand():
    st.subheader("How many appointments should we expect?")
    st.write("Pick a scope and a horizon. The forecast starts the day after the last reliable date in the dataset and "
             "is built **recursively**: each predicted day becomes an input for the next, because real future "
             "counts are not available.")

    d1, d2 = st.columns([2, 1])
    scope = d1.selectbox("Specialty", list(DEMAND_SCOPES))
    horizon = d2.slider("Days ahead", 1, 14, 7)

    try:
        with st.spinner("Generating forecast..."):
            model, history = load_forecaster(scope)
            fc = U.recursive_forecast(model, history, horizon)
    except Exception as exc:
        st.error("The forecast could not be generated. Check that the model and data files for this scope exist.")
        st.exception(exc)
        return

    last_day = history.index[-1]
    st.caption(f"History ends on **{last_day:%d %b %Y}**. Forecast covers "
               f"**{fc['date'].iloc[0]:%d %b}** to **{fc['date'].iloc[-1]:%d %b %Y}**.")

    recent_level, usual_level = history.iloc[-5:].mean(), history.iloc[-33:-5].median()
    if usual_level > 0 and recent_level > 2 * usual_level:
        st.warning(
            f"The last 5 observed days average {recent_level:.0f} appointments a day, versus a typical "
            f"{usual_level:.0f} in the four weeks before. The forecast is built from those days, so it starts high. "
            "The dataset does not show whether that surge was real demand or a data artefact."
        )

    # Typical load for each weekday (mean over the reliable history) for comparison
    typical = history.groupby(history.index.day_name()).mean()
    fc["typical"] = fc["weekday"].map(typical)
    fc["vs_typical"] = fc["forecast"] / fc["typical"] - 1

    peak = fc.loc[fc["forecast"].idxmax()]
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Day 1 ({fc['date'].iloc[0]:%a %d %b})", f"{fc['forecast'].iloc[0]:.0f}",
              delta=f"{fc['vs_typical'].iloc[0]:+.0%} vs. typical {fc['weekday'].iloc[0]}")
    m2.metric("Peak day", f"{peak['forecast']:.0f}", help=f"{peak['date']:%A %d %b %Y}")
    m3.metric(f"Total over {horizon} days", f"{fc['forecast'].sum():,.0f}")

    plot_hist = history.iloc[-60:]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=plot_hist.index, y=plot_hist.values, mode="lines+markers", name="Actual",
                             line=dict(color=GREY), marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=[last_day] + list(fc["date"]), y=[history.iloc[-1]] + list(fc["forecast"]),
                             mode="lines+markers", name="Forecast", line=dict(color=BLUE, width=3)))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Appointments per day",
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")

    def load_label(x):
        return "Busier than usual" if x > 0.25 else ("Quieter than usual" if x < -0.25 else "About typical")

    table = pd.DataFrame({
        "Date": fc["date"].dt.strftime("%a %d %b %Y"),
        "Expected appointments": fc["forecast"].round(0).astype(int),
        "Typical for this weekday": fc["typical"].round(0).astype(int),
        "Load": fc["vs_typical"].map(load_label),
    })
    st.dataframe(table, hide_index=True, width="stretch")

    if scope.startswith("Overall"):
        r = OVERALL_M[OVERALL_M["Model"] == "XGBoost Regressor (No Weather)"].iloc[0]
    else:
        r = SPEC_M[SPEC_M["Model"].str.lower().str.contains(scope.split()[0].lower())].iloc[0]
    st.info(
        f"**How reliable is this?** Measured on the held-out test period (when yesterday's real count was known), "
        f"this model's typical daily error (MAE) was about **{r['MAE']:.0f} appointments** and its R² was "
        f"**{r['R2']:.2f}**. Forecasts several days out use earlier predictions as inputs, so they are less "
        "accurate still. Treat the numbers as rough planning guidance for typical load, not a precise daily "
        "staffing figure."
    )


def page_predictors():
    st.title("🔮 Predictors")
    t1, t2 = st.tabs(["No-Show Predictor", "Demand Forecaster"])
    with t1:
        tab_noshow()
    with t2:
        tab_demand()


# ===========================================================================
# INSIGHTS DASHBOARD
# ===========================================================================
def page_insights():
    st.title("📊 Insights Dashboard")
    st.caption("Patterns are associations in historical data, not proof of cause.")
    ins = load_insight_data()
    t1, t2, t3 = st.tabs(["No-Show Patterns", "Demand Patterns", "Outreach Scenario"])

    with t1:
        a, b = st.columns(2)
        with a:
            st.markdown("**Top factors used by the model**")
            imp = (pd.Series(CLF["model"].feature_importances_, index=CLF["columns"])
                   .sort_values(ascending=False).head(12).rename("Importance").reset_index()
                   .rename(columns={"index": "Feature"}))
            fig = px.bar(imp, x="Importance", y="Feature", orientation="h")
            fig.update_traces(marker_color=BLUE)
            fig.update_yaxes(autorange="reversed", title=None)
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width="stretch")
            st.caption("City indicators dominate. They separate patients by location in this data; they should not be "
                       "read as proof that where someone lives causes them to miss appointments.")
        with b:
            st.markdown("**No-show rate by specialty**")
            st.plotly_chart(rate_bar(ins, "Specialty", horizontal=True), width="stretch")
        c, d = st.columns(2)
        with c:
            st.markdown("**By age group**")
            st.plotly_chart(rate_bar(ins, "Age group"), width="stretch")
        with d:
            st.markdown("**By weekday**")
            st.plotly_chart(rate_bar(ins, "Weekday", WEEKDAYS), width="stretch")
        e, f = st.columns(2)
        with e:
            st.markdown("**By reminder SMS**")
            st.plotly_chart(rate_bar(ins, "Reminder SMS"), width="stretch")
        with f:
            st.markdown("**By city (identified cities)**")
            st.plotly_chart(rate_bar(ins, "City", horizontal=True), width="stretch")
        st.caption(f"Overall no-show rate in the cleaned dataset: {ins['no_show'].mean():.1%}. Age is missing for about "
                   "21% of appointments (left out of the age chart), and about 10% have no recorded city.")

    with t2:
        _, hist = load_forecaster("Overall (all specialties)")
        a, b = st.columns(2)
        with a:
            st.markdown("**Average daily appointments by weekday**")
            wk = hist.groupby(hist.index.day_name()).mean().reindex(WEEKDAYS).rename("Average").reset_index()
            fig = px.bar(wk, x="date", y="Average")
            fig.update_traces(marker_color=BLUE)
            fig.update_xaxes(title=None)
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, width="stretch")
        with b:
            st.markdown("**Average daily appointments by month**")
            mo = hist.groupby(hist.index.month).mean().rename("Average").reset_index().rename(columns={"date": "Month"})
            fig = px.bar(mo, x="Month", y="Average")
            fig.update_traces(marker_color=BLUE)
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(dtick=1))
            st.plotly_chart(fig, width="stretch")
        st.markdown("**Daily demand by specialty (14-day average)**")
        fig = go.Figure()
        for name, color in [("Physiotherapy", "#2563eb"), ("Psychotherapy", "#d4a72c"), ("Speech therapy", "#2ea043")]:
            _, h = load_forecaster(name)
            r14 = h.rolling(14).mean()
            fig.add_trace(go.Scatter(x=r14.index, y=r14.values, mode="lines", name=name, line=dict(color=color, width=2)))
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.1),
                          yaxis_title="Appointments per day")
        st.plotly_chart(fig, width="stretch")
        st.caption("Weekday patterns are the only seasonality the data supports: Sundays are quietest. With about 15 "
                   "months of history, a monthly or yearly pattern can neither be confirmed nor ruled out.")

    with t3:
        st.markdown("**What if outreach targeted the High-risk band?**")
        high = [b for b in BANDS["bands"] if b["name"] == "High"][0]
        captured = high["share_of_test_set"] * high["observed_no_show_rate"] / BANDS["overall_no_show_rate"]
        s1, s2, s3 = st.columns(3)
        s1.metric("Share of appointments in High band", f"{high['share_of_test_set']:.0%}")
        s2.metric("Share of all no-shows in High band", f"{captured:.0%}")
        s3.metric("Low-band no-show rate", f"{BANDS['bands'][0]['observed_no_show_rate']:.0%}")
        effect = st.slider("Assumed share of contacted no-shows that outreach turns into attended visits", 0, 30, 10,
                           format="%d%%",
                           help="This is an assumption, not a measured result: the data has no record of interventions.")
        st.metric("Implied reduction in total no-shows (scenario)", f"{captured * effect / 100:.1%}",
                  help="High-band share of all no-shows × assumed outreach effect")
        st.caption("This is an illustrative scenario with an assumed effect size. The real effect of reminders or "
                   "rebooking would have to be measured, for example with a pilot, before relying on it.")


# ===========================================================================
# MODEL PERFORMANCE
# ===========================================================================
def page_performance():
    st.title("🎯 Model Performance")
    b = BANDS["test_metrics_at_0.5"]
    dep = OVERALL_M[OVERALL_M["Model"] == "XGBoost Regressor (No Weather)"].iloc[0]

    st.subheader("Against the project targets")
    targets = pd.DataFrame([
        {"Module": "No-show classifier", "Metric": "F1", "Target": "> 0.70", "Achieved": f"{b['f1']:.3f}",
         "Status": "Met" if b["f1"] > 0.70 else "Not met"},
        {"Module": "No-show classifier", "Metric": "ROC-AUC", "Target": "> 0.75", "Achieved": f"{b['roc_auc']:.3f}",
         "Status": "Met" if b["roc_auc"] > 0.75 else "Not met"},
        {"Module": "Demand forecaster", "Metric": "MAPE", "Target": "< 20%", "Achieved": f"{dep['MAPE']:.1f}%",
         "Status": "Met" if dep["MAPE"] < 20 else "Not met"},
        {"Module": "Demand forecaster", "Metric": "R²", "Target": "> 0.65", "Achieved": f"{dep['R2']:.3f}",
         "Status": "Met" if dep["R2"] > 0.65 else "Not met"},
    ])
    st.dataframe(targets, hide_index=True, width="stretch")
    st.caption("Results are reported as measured. The notebooks document why the forecasting targets are out of reach "
               "on this data (very irregular daily counts, including near-zero days that dominate MAPE) and how the "
               "unreliable tail of the dataset was identified and excluded.")

    t1, t2 = st.tabs(["No-show classifier", "Demand forecasters"])
    with t1:
        st.markdown("**Test-set metrics at the default 0.5 threshold**")
        c = st.columns(4)
        c[0].metric("F1", f"{b['f1']:.3f}")
        c[1].metric("ROC-AUC", f"{b['roc_auc']:.3f}")
        c[2].metric("Precision", f"{b['precision']:.3f}")
        c[3].metric("Recall", f"{b['recall']:.3f}")
        st.markdown("**Risk bands (held-out test set)**")
        bands_df = pd.DataFrame(BANDS["bands"])
        bands_df = pd.DataFrame({
            "Band": bands_df["name"],
            "Score range": bands_df.apply(lambda x: f"{x['low']:.2f} – {x['high']:.2f}", axis=1),
            "Share of appointments": bands_df["share_of_test_set"].map("{:.0%}".format),
            "Actually missed": bands_df["observed_no_show_rate"].map("{:.1%}".format),
        })
        st.dataframe(bands_df, hide_index=True, width="stretch")
    with t2:
        st.markdown("**Overall demand: all models (68-day chronological test period)**")
        st.dataframe(OVERALL_M.round(3), hide_index=True, width="stretch")
        st.markdown("**Specialty-level models**")
        st.dataframe(SPEC_M.round(3), hide_index=True, width="stretch")

    st.markdown(
        """
**Notes**
- The no-weather demand model is the one used here because it needs only past counts and the calendar. The
  with-weather model scores better, but only because it is given the weather that actually occurred.
- The data contains no patient ID, booking date or lead time, which limits how well no-shows can be predicted.
- Scores describe patterns in historical data. They show association, not cause, and the app does not claim that acting
  on a score will reduce no-shows.
        """
    )


{"🏠 Home": page_home, "🔮 Predictors": page_predictors, "📊 Insights Dashboard": page_insights,
 "🎯 Model Performance": page_performance}[page]()
