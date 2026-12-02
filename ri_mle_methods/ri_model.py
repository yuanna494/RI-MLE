"""Fit and evaluate the final 3 h RI-MLE XGBoost classifier from a prepared table."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


FEATURES = (
    "USA_WIND", "USA_PRES", "SST", "SHEAR", "MID_RH", "TEMP200", "VORT850",
    "SLP", "DIVERGENCE", "PRE_SLA", "OSV", "OSKE", "MLD", "DEEP_VORT",
    "PRES_WIND", "SST_SHEAR_RATIO", "ΔSHEAR_6", "SPEED", "SPEED_is_missing",
    "ΔVmax_6", "ΔVmax_6_is_missing", "ΔVmax_12", "ΔVmax_12_is_missing",
    "ΔVmax_24", "ΔVmax_24_is_missing", "ΔPRES_6", "ΔPRES_6_is_missing",
)
METADATA = ("SID", "ISO_TIME", "RI", "SEASON", "LAT", "LON")
FINAL_XGB_PARAMS = {
    "booster": "gbtree",
    "objective": "binary:logistic",
    "n_estimators": 145,
    "max_depth": 3,
    "learning_rate": 0.05320417148174825,
    "subsample": 0.6396719083843849,
    "colsample_bytree": 0.9978563361555338,
    "eval_metric": "aucpr",
    "random_state": 42,
    "n_jobs": -1,
}


def missing_aware_channels(values, reference_values):
    """Return the median-filled value and the pre-imputation missing indicator."""
    median = reference_values.median()
    return values.fillna(median), values.isna().astype(int)


def load_prepared_data(path):
    """Apply the archived unit conversions and season split to model-ready data."""
    table = pd.read_csv(path, dtype={"SID": str}, parse_dates=["ISO_TIME"])
    required = list(METADATA + FEATURES)
    if missing := sorted(set(required) - set(table.columns)):
        raise ValueError(f"Prepared table is missing columns: {missing}")
    table = table[required].copy()
    if table[list(METADATA)].isna().any().any() or table.duplicated(["SID", "ISO_TIME"]).any():
        raise ValueError("Expected complete metadata and unique SID/ISO_TIME keys.")
    if not table["RI"].isin([0, 1]).all() or not table["SEASON"].isin(range(2010, 2025)).all():
        raise ValueError("Expected binary RI labels and seasons from 2010 to 2024.")

    table["SLP"] /= 100
    table["VORT850"] *= 1e5
    table["DIVERGENCE"] *= 1e5
    if not np.isfinite(table[list(FEATURES)].to_numpy(dtype=float)).all():
        raise ValueError("Expected finite, already imputed features.")

    season = table["SEASON"]
    splits = {
        "train": table.loc[season.between(2010, 2020)],
        "validation": table.loc[season.between(2021, 2023)],
        "test": table.loc[season.eq(2024)],
    }
    if any(part["RI"].nunique() != 2 for part in splits.values()):
        raise ValueError("All three study periods must contain both RI and non-RI samples.")
    return splits


def model_matrix(part):
    return part[list(FEATURES)].to_numpy(dtype=float)


def class_weight(labels):
    return float(labels.eq(0).sum() / labels.eq(1).sum())


def binary_scores(labels, probability, threshold):
    tn, fp, fn, tp = confusion_matrix(labels, probability >= threshold, labels=[0, 1]).ravel()
    return {
        "AP": average_precision_score(labels, probability),
        "POD": tp / (tp + fn) if tp + fn else 0.0,
        "FAR": fp / (tp + fp) if tp + fp else 0.0,
        "CSI": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }


def select_threshold(labels, probability):
    """Maximize validation CSI with precision >= 0.25 on the archived grid."""
    best_threshold, best_csi = 0.50, 0.0
    for threshold in np.arange(0.05, 0.80, 0.02):
        tn, fp, fn, tp = confusion_matrix(labels, probability >= threshold, labels=[0, 1]).ravel()
        precision = tp / (tp + fp) if tp + fp else 0.0
        csi = tp / (tp + fp + fn) if tp + fp + fn else 0.0
        if precision >= 0.25 and csi > best_csi:
            best_threshold, best_csi = threshold, csi
    return float(best_threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path, help="Prepared feature and label CSV")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()

    splits = load_prepared_data(args.features)
    training = splits["train"]
    scaler = StandardScaler().fit(model_matrix(training))
    model = XGBClassifier(**FINAL_XGB_PARAMS, scale_pos_weight=class_weight(training["RI"]))
    model.fit(scaler.transform(model_matrix(training)), training["RI"], verbose=False)

    predictions = []
    scores = []
    for split in ("validation", "test"):
        part = splits[split]
        probability = model.predict_proba(scaler.transform(model_matrix(part)))[:, 1]
        if split == "validation":
            threshold = select_threshold(part["RI"], probability)
        scores.append({"split": split, "threshold": threshold,
                       **binary_scores(part["RI"], probability, threshold)})
        predictions.append(part[list(METADATA)].assign(
            split=split, probability=probability, threshold=threshold,
            predicted_RI=(probability >= threshold).astype(int),
        ))

    args.output.mkdir(parents=True, exist_ok=False)
    model.save_model(args.output / "xgboost.json")
    joblib.dump(scaler, args.output / "scaler.joblib")
    pd.concat(predictions).to_csv(args.output / "predictions.csv", index=False)
    pd.DataFrame(scores).to_csv(args.output / "scores.csv", index=False)


if __name__ == "__main__":
    main()
