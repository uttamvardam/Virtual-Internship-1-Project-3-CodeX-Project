"""Inference and feature-engineering utilities for CodeX Beverage Price Prediction."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "model.joblib"

AGE_BINS = [18, 25, 35, 45, 55, 70]
AGE_LABELS = ["18-25", "26-35", "36-45", "46-55", "56-70"]

FREQUENCY_MAP: dict[str, int] = {
    "0-2 times": 1,
    "3-4 times": 2,
    "5-7 times": 3,
}

AWARENESS_MAP: dict[str, int] = {
    "0 to 1": 1,
    "2 to 4": 2,
    "above 4": 3,
}

ZONE_MAP: dict[str, int] = {
    "Rural": 1,
    "Semi-Urban": 2,
    "Urban": 3,
    "Metro": 4,
}

INCOME_MAP: dict[str, int] = {
    "Not Reported": 0,
    "<10L": 1,
    "10L - 15L": 2,
    "16L - 25L": 3,
    "26L - 35L": 4,
    "> 35L": 5,
}

PRICE_TIER_ORDER: list[str] = ["50-100", "100-150", "150-200", "200-250"]

PRICE_TIER_META: dict[str, dict[str, str]] = {
    "50-100": {
        "label": "Economy / Entry Tier",
        "summary": "Value-driven segment responsive to accessible pricing and promotions.",
    },
    "100-150": {
        "label": "Core Mainstream Tier",
        "summary": "Balanced everyday segment prioritizing value alongside reliable quality.",
    },
    "150-200": {
        "label": "Upper-Mid Tier",
        "summary": "Quality-conscious buyers willing to pay moderately more for preferred brands.",
    },
    "200-250": {
        "label": "Premium Tier",
        "summary": "High-willingness-to-pay segment aligned with premium positioning and packaging.",
    },
}

MODEL_BENCHMARKS: list[dict[str, Any]] = [
    {"Model": "LightGBM", "Test Accuracy": 0.9235, "Selected": True},
    {"Model": "XGBoost", "Test Accuracy": 0.9227, "Selected": False},
    {"Model": "Random Forest", "Test Accuracy": 0.8950, "Selected": False},
    {"Model": "SVM", "Test Accuracy": 0.8562, "Selected": False},
    {"Model": "Logistic Regression", "Test Accuracy": 0.8121, "Selected": False},
    {"Model": "Gaussian Naive Bayes", "Test Accuracy": 0.6024, "Selected": False},
]


def load_model_artifact(path: Path | str = ARTIFACT_PATH) -> dict[str, Any]:
    """Load the serialized LightGBM model bundle and encoders from disk."""
    return joblib.load(path)


def age_to_group(age: int | float) -> str:
    """Map numeric age to the trained age_group bracket."""
    clamped = min(max(float(age), 18.0), 70.0)
    group = pd.cut(
        [clamped],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=True,
        include_lowest=True,
    )[0]
    return str(group)


def engineer_raw_features(user_inputs: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert raw survey inputs into the 22-column DataFrame expected before encoding."""
    age_group = age_to_group(user_inputs["age"])
    freq_score = FREQUENCY_MAP[user_inputs["consume_frequency(weekly)"]]
    aware_score = AWARENESS_MAP[user_inputs["awareness_of_other_brands"]]
    cf_ab_score = round(freq_score / (aware_score + freq_score), 2)

    zone_score = ZONE_MAP[user_inputs["zone"]]
    income_score = INCOME_MAP[user_inputs["income_levels"]]
    zas_score = zone_score * income_score

    bsi = int(
        (user_inputs["current_brand"] != "Established")
        and (user_inputs["reasons_for_choosing_brands"] in ("Price", "Quality"))
    )

    engineered = {
        "age_group": age_group,
        "frequency_score": freq_score,
        "awareness_score": aware_score,
        "cf_ab_score": cf_ab_score,
        "zone_score": zone_score,
        "income_score": income_score,
        "zas_score": zas_score,
        "bsi": bsi,
    }

    raw_row = {
        "gender": user_inputs["gender"],
        "age_group": age_group,
        "zone": user_inputs["zone"],
        "occupation": user_inputs["occupation"],
        "income_levels": user_inputs["income_levels"],
        "consume_frequency(weekly)": user_inputs["consume_frequency(weekly)"],
        "current_brand": user_inputs["current_brand"],
        "preferable_consumption_size": user_inputs["preferable_consumption_size"],
        "awareness_of_other_brands": user_inputs["awareness_of_other_brands"],
        "reasons_for_choosing_brands": user_inputs["reasons_for_choosing_brands"],
        "flavor_preference": user_inputs["flavor_preference"],
        "purchase_channel": user_inputs["purchase_channel"],
        "packaging_preference": user_inputs["packaging_preference"],
        "health_concerns": user_inputs["health_concerns"],
        "typical_consumption_situations": user_inputs["typical_consumption_situations"],
        "frequency_score": freq_score,
        "awareness_score": aware_score,
        "cf_ab_score": cf_ab_score,
        "zone_score": zone_score,
        "income_score": income_score,
        "zas_score": zas_score,
        "bsi": bsi,
    }
    return pd.DataFrame([raw_row]), engineered


def prepare_model_matrix(raw_df: pd.DataFrame, artifact: dict[str, Any]) -> pd.DataFrame:
    """Apply label encoding, one-hot encoding, column sanitization, and alignment."""
    data = raw_df.copy()
    for col, encoder in artifact["feature_encoders"].items():
        data[col] = encoder.transform(data[col].astype(str))

    data = pd.get_dummies(data, dtype=int)
    data.columns = [re.sub(r"[^A-Za-z0-9_]", "_", str(col)) for col in data.columns]
    return data.reindex(columns=artifact["feature_columns"], fill_value=0)


def _factor_for_column(
    col_name: str,
    user_inputs: dict[str, Any],
    engineered: dict[str, Any],
) -> tuple[str, str]:
    """Map an encoded model column back to its human-readable factor and current value."""
    exact_map: dict[str, tuple[str, str]] = {
        "age_group": ("Age Bracket", str(engineered["age_group"])),
        "income_levels": ("Income Level", str(user_inputs["income_levels"])),
        "income_score": ("Income Level", str(user_inputs["income_levels"])),
        "consume_frequency_weekly_": (
            "Consume Frequency",
            str(user_inputs["consume_frequency(weekly)"]),
        ),
        "frequency_score": (
            "Consume Frequency",
            str(user_inputs["consume_frequency(weekly)"]),
        ),
        "preferable_consumption_size": (
            "Consumption Size",
            str(user_inputs["preferable_consumption_size"]),
        ),
        "health_concerns": ("Health Concerns", str(user_inputs["health_concerns"])),
        "awareness_score": (
            "Brand Awareness",
            str(user_inputs["awareness_of_other_brands"]),
        ),
        "cf_ab_score": ("CF-AB Score", f"{engineered['cf_ab_score']:.2f}"),
        "zone_score": ("Zone", str(user_inputs["zone"])),
        "zas_score": ("Zone Affluence (ZAS)", f"{engineered['zas_score']} / 20"),
        "bsi": (
            "Brand Switching (BSI)",
            "Yes (1)" if engineered["bsi"] == 1 else "No (0)",
        ),
    }
    if col_name in exact_map:
        return exact_map[col_name]

    prefix_map: list[tuple[str, str, str]] = [
        ("gender_", "Gender", "gender"),
        ("zone_", "Zone", "zone"),
        ("occupation_", "Occupation", "occupation"),
        ("current_brand_", "Current Brand", "current_brand"),
        ("awareness_of_other_brands_", "Brand Awareness", "awareness_of_other_brands"),
        ("reasons_for_choosing_brands_", "Brand Choice Reason", "reasons_for_choosing_brands"),
        ("flavor_preference_", "Flavor Preference", "flavor_preference"),
        ("purchase_channel_", "Purchase Channel", "purchase_channel"),
        ("packaging_preference_", "Packaging Preference", "packaging_preference"),
        (
            "typical_consumption_situations_",
            "Consumption Situation",
            "typical_consumption_situations",
        ),
    ]
    for prefix, label, input_key in prefix_map:
        if col_name.startswith(prefix):
            return label, str(user_inputs[input_key])

    return col_name, ""


def analyze_combination(
    user_inputs: dict[str, Any],
    engineered: dict[str, Any],
    model_matrix: pd.DataFrame,
    pred_encoded: int,
    artifact: dict[str, Any],
    top_n: int = 4,
) -> dict[str, Any]:
    """Compute per-factor TreeSHAP contributions for the predicted price range."""
    model = artifact["model"]
    feature_cols = artifact["feature_columns"]
    contrib_raw = model.predict(model_matrix, pred_contrib=True)
    contrib_matrix = contrib_raw.reshape(-1, len(feature_cols) + 1)
    class_contribs = contrib_matrix[int(pred_encoded), :-1]

    grouped: dict[str, dict[str, Any]] = {}
    for col_name, weight in zip(feature_cols, class_contribs):
        factor, value = _factor_for_column(col_name, user_inputs, engineered)
        entry = grouped.setdefault(factor, {"factor": factor, "value": value, "impact": 0.0})
        entry["impact"] += float(weight)

    ranked = sorted(grouped.values(), key=lambda item: item["impact"], reverse=True)
    supporting = [item for item in ranked if item["impact"] > 0][:top_n]
    if not supporting:
        supporting = sorted(grouped.values(), key=lambda item: abs(item["impact"]), reverse=True)[:top_n]

    offsetting = [item for item in reversed(ranked) if item["impact"] < -0.15][:2]
    return {
        "supporting_factors": supporting,
        "offsetting_factors": offsetting,
        "zas_score": engineered["zas_score"],
        "cf_ab_score": engineered["cf_ab_score"],
        "bsi": engineered["bsi"],
        "age_group": engineered["age_group"],
    }


def predict_price_range(
    user_inputs: dict[str, Any],
    artifact: dict[str, Any],
) -> dict[str, Any]:
    """Run end-to-end preprocessing and predict price range with combination analysis."""
    raw_df, engineered = engineer_raw_features(user_inputs)
    model_matrix = prepare_model_matrix(raw_df, artifact)

    model = artifact["model"]
    target_encoder = artifact["target_encoder"]

    pred_encoded = int(model.predict(model_matrix)[0])
    predicted_range = str(target_encoder.inverse_transform([pred_encoded])[0])
    combination_analysis = analyze_combination(
        user_inputs,
        engineered,
        model_matrix,
        pred_encoded,
        artifact,
    )

    raw_probs = model.predict_proba(model_matrix)[0]
    prob_by_class = {
        str(cls): float(prob)
        for cls, prob in zip(target_encoder.classes_, raw_probs)
    }
    ordered_probs = [
        {"price_range": tier, "probability": prob_by_class.get(tier, 0.0)}
        for tier in PRICE_TIER_ORDER
    ]

    return {
        "predicted_range": predicted_range,
        "confidence": prob_by_class.get(predicted_range, 0.0),
        "probabilities": ordered_probs,
        "tier_meta": PRICE_TIER_META.get(
            predicted_range,
            {"label": "Predicted Tier", "summary": ""},
        ),
        "engineered_features": engineered,
        "combination_analysis": combination_analysis,
        "is_logical_outlier": (
            user_inputs["occupation"] == "Student" and engineered["age_group"] == "56-70"
        ),
    }


def get_top_feature_importances(artifact: dict[str, Any], top_n: int = 8) -> pd.DataFrame:
    """Extract top feature importances from the trained LightGBM model."""
    model = artifact["model"]
    importances = pd.DataFrame(
        {
            "Feature": artifact["feature_columns"],
            "Importance": model.feature_importances_,
        }
    )
    return (
        importances.sort_values("Importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
