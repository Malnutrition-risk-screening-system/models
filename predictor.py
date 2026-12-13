import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import shap

# Locate models directory relative to this file
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODELS = {}
for _cond in ["stunting", "wasting", "underweight"]:
    with open(MODEL_DIR / f"{_cond}_screening.pkl", "rb") as f:
        MODELS[_cond] = pickle.load(f)

EXPLAINERS = {
    cond: shap.TreeExplainer(artifact["pipeline"].named_steps["model"])
    for cond, artifact in MODELS.items()
}

CLEAN_LABELS = {
    "child_age_months": "Child Age (months)",
    "birth_weight_kg": "Birth Weight (kg)",
    "mother_age_years": "Mother's Age (years)",
    "wash_score": "Combined Water & Toilet Score",
    "mother_education": "Mother's Education",
    "wealth_quintile": "Household Wealth Quintile",
    "birth_size": "Perceived Birth Size",
    "child_sex": "Child Sex",
    "had_diarrhea_2wk": "Diarrhea (Last 2 Weeks)",
    "currently_breastfeeding": "Currently Breastfeeding",
    "province": "Province",
    "residence": "Urban / Rural Residence",
    "improved_water": "Improved Drinking Water",
    "improved_toilet": "Improved Toilet Facility",
    "age_group": "Child Age Window",
    "low_birth_weight": "Low Birth Weight (< 2.5 kg)",
}


def prepare_input_df(user_input: dict) -> pd.DataFrame:
    """Converts a single user-input dictionary into a feature-engineered DataFrame."""
    row = user_input.copy()
    row.setdefault("survey_year", 2024)
    if row.get("birth_weight_kg") in ("", None):
        row["birth_weight_kg"] = np.nan

    df = pd.DataFrame([row])

    df["age_group"] = pd.cut(
        df["child_age_months"],
        bins=[-1, 5, 11, 23, 60],
        labels=["0-5m", "6-11m", "12-23m", "24-59m"],
    ).astype(str)

    df["low_birth_weight"] = np.where(
        df["birth_weight_kg"].isna(),
        "Unknown",
        np.where(df["birth_weight_kg"] < 2.5, "Yes", "No"),
    )

    w_score = (df["improved_water"] == "Yes").astype(int)
    t_score = (df["improved_toilet"] == "Yes").astype(int)
    df["wash_score"] = w_score + t_score
    return df


def _format_feature_name(raw_name: str, user_row: dict) -> str:
    name = raw_name.split("__", 1)[-1]
    if name in CLEAN_LABELS:
        val = user_row.get(name, "")
        return f"{CLEAN_LABELS[name]}: {val}" if val != "" else CLEAN_LABELS[name]
    for base_col, nice_label in CLEAN_LABELS.items():
        if name.startswith(base_col + "_"):
            category = name[len(base_col) + 1 :]
            return f"{nice_label}: {category}"
    return name


def predict_all_risks(user_input: dict) -> dict:
    """Returns probabilities and Low/Moderate/High risk labels for stunting, wasting, and underweight."""
    df = prepare_input_df(user_input)
    output = {}

    for cond, artifact in MODELS.items():
        pipe = artifact["pipeline"]
        mod_t = artifact["moderate_threshold"]
        high_t = artifact["high_threshold"]

        prob = float(pipe.predict_proba(df)[0, 1])
        if prob < mod_t:
            level = "Low Risk"
        elif prob < high_t:
            level = "Moderate Risk"
        else:
            level = "High Risk"

        output[cond] = {
            "probability": round(prob, 4),
            "risk_percent": round(prob * 100, 1),
            "risk_level": level,
            "thresholds": {"moderate": mod_t, "high": high_t},
        }
    return output


def explain_child_risk(user_input: dict, condition: str = "stunting", top_n: int = 5) -> list:
    """Returns top SHAP feature contributions for a given condition."""
    df = prepare_input_df(user_input)
    user_row = df.iloc[0].to_dict()

    pipe = MODELS[condition]["pipeline"]
    pre = pipe.named_steps["preprocessor"]
    X_trans = pre.transform(df)
    raw_names = pre.get_feature_names_out()

    shap_vals = EXPLAINERS[condition].shap_values(X_trans)[0]

    records = []
    for raw_name, encoded_val, shap_val in zip(raw_names, X_trans[0], shap_vals):
        if "survey_year" in raw_name:
            continue
        if raw_name.startswith("nom__") and encoded_val == 0:
            continue

        records.append({
            "predictor": _format_feature_name(raw_name, user_row),
            "shap_value": round(float(shap_val), 4),
            "direction": "Increases Risk" if shap_val > 0 else "Reduces Risk",
            "abs_impact": abs(float(shap_val)),
        })

    top_factors = (
        pd.DataFrame(records)
        .sort_values("abs_impact", ascending=False)
        .head(top_n)
        .drop(columns=["abs_impact"])
    )
    return top_factors.to_dict(orient="records")


def run_what_if_analysis(baseline_input: dict, changes: dict) -> dict:
    """Compares baseline risk against a modified input dictionary."""
    before_preds = predict_all_risks(baseline_input)

    modified_input = baseline_input.copy()
    modified_input.update(changes)
    after_preds = predict_all_risks(modified_input)

    comparison = {}
    for cond in ["stunting", "wasting", "underweight"]:
        b = before_preds[cond]
        a = after_preds[cond]
        comparison[cond] = {
            "before_percent": b["risk_percent"],
            "before_level": b["risk_level"],
            "after_percent": a["risk_percent"],
            "after_level": a["risk_level"],
            "change_percent": round(a["risk_percent"] - b["risk_percent"], 1),
        }
    return comparison
