"""Builds Models/no_show_risk_bands.json, the evidence the app uses to describe its risk bands.

The classifier is trained with class weighting (scale_pos_weight), which pushes its scores
upwards: the average score on the held-out test set is about 0.45 while the real no-show rate
is about 0.32. So the app shows the score as a *risk score* and reports, for each band, how
often appointments with a score in that band really were no-shows in the held-out test set.

Uses exactly the same split as 04_Classification_Model.ipynb (test_size=0.2, random_state=42,
stratified) and the same training-set imputation values.

Run from the project root:  python scripts/build_risk_bands.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
BAND_EDGES = [0.0, 0.30, 0.60, 1.0001]
BAND_NAMES = ["Low", "Medium", "High"]

df = pd.read_csv(ROOT / "Data" / "classification_ready.csv")
y = df["no_show_flag"]
X = df.drop(columns=["no_show_flag"])

columns = joblib.load(ROOT / "Models" / "no_show_model_columns.joblib")
fill_values = joblib.load(ROOT / "Models" / "no_show_imputation_values.joblib")
# Load from the version-independent JSON file (the joblib copy is only a backup)
model = XGBClassifier()
model.load_model(str(ROOT / "Models" / "no_show_model.json"))

# Same split as the classification notebook
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_test = X_test.fillna(fill_values)[columns]
score = model.predict_proba(X_test)[:, 1]
pred = (score >= 0.5).astype(int)

bands = []
for name, lo, hi in zip(BAND_NAMES, BAND_EDGES[:-1], BAND_EDGES[1:]):
    mask = (score >= lo) & (score < hi)
    bands.append({
        "name": name,
        "low": lo,
        "high": min(hi, 1.0),
        "n_test_appointments": int(mask.sum()),
        "share_of_test_set": round(float(mask.mean()), 4),
        "observed_no_show_rate": round(float(y_test.values[mask].mean()), 4),
    })

out = {
    "source": "Held-out test set (20% stratified split, random_state=42) of classification_ready.csv",
    "test_set_size": int(len(y_test)),
    "overall_no_show_rate": round(float(y_test.mean()), 4),
    "mean_model_score": round(float(score.mean()), 4),
    "bands": bands,
    "test_metrics_at_0.5": {
        "f1": round(float(f1_score(y_test, pred)), 6),
        "precision": round(float(precision_score(y_test, pred)), 6),
        "recall": round(float(recall_score(y_test, pred)), 6),
        "roc_auc": round(float(roc_auc_score(y_test, score)), 6),
    },
}
(ROOT / "Models" / "no_show_risk_bands.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
