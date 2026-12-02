"""Compute TreeSHAP, hexagonal summaries and error-regime attribution tables."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from xgboost import XGBClassifier

from ri_model import FEATURES, METADATA, load_prepared_data, model_matrix


FOCUS = [
    "SST", "MLD", "SHEAR", "MID_RH", "VORT850", "OSV", "OSKE", "PRE_SLA",
    "USA_WIND", "USA_PRES", "PRES_WIND", "ΔVmax_6", "ΔVmax_12", "ΔVmax_24",
    "ΔSHEAR_6", "ΔPRES_6",
]


def assign_hexagons(lon, lat):
    """Use the manuscript's 3 degree pointy-top hexagons and fixed origin."""
    size, lon0, lat0 = 3.0, 100.0, 0.0
    x_scale = np.cos(np.deg2rad(22.5))
    x = (lon - lon0) * x_scale
    y = lat - lat0
    q = (np.sqrt(3.0) / 3.0 * x - y / 3.0) / size
    r = (2.0 / 3.0 * y) / size
    s = -q - r
    qr, rr, sr = np.rint(q), np.rint(r), np.rint(s)
    q_error, r_error, s_error = abs(qr - q), abs(rr - r), abs(sr - s)
    round_q = (q_error > s_error) & (q_error > r_error)
    round_s = ~round_q & (s_error > r_error)
    round_r = ~(round_q | round_s)
    qr[round_q] = -sr[round_q] - rr[round_q]
    rr[round_r] = -qr[round_r] - sr[round_r]

    return pd.DataFrame({
        "hex_id": [f"{a}_{b}" for a, b in zip(qr.astype(int), rr.astype(int))],
        "hex_lon": size * np.sqrt(3.0) * (qr + rr / 2.0) / x_scale + lon0,
        "hex_lat": size * 1.5 * rr + lat0,
    })


def tree_explanations(model, x):
    explainer = shap.TreeExplainer(model, model_output="raw")
    values = np.asarray(explainer.shap_values(x))
    expected = float(np.asarray(explainer.expected_value).item())
    margins = model.predict(x, output_margin=True)
    np.testing.assert_allclose(expected + values.sum(axis=1), margins, rtol=1e-4, atol=1e-4)
    return values, expected


def summarize_hexagons(samples, values):
    keys = assign_hexagons(samples["LON"].to_numpy(), samples["LAT"].to_numpy())
    keyed = samples.reset_index(drop=True).join(keys)
    grouped = keyed.groupby("hex_id", sort=True)
    cells = grouped.agg(n=("RI", "size"), storms=("SID", "nunique"),
                        hex_lon=("hex_lon", "first"), hex_lat=("hex_lat", "first"))
    counts = pd.crosstab(keyed["hex_id"], keyed["outcome"]).reindex(
        index=cells.index, columns=["TP", "FP", "FN", "TN"], fill_value=0,
    )
    cells = cells.join(counts)
    cells["POD"] = cells["TP"] / (cells["TP"] + cells["FN"])
    cells["FAR"] = cells["FP"] / (cells["TP"] + cells["FP"])
    cells["CSI"] = cells["TP"] / (cells["TP"] + cells["FP"] + cells["FN"])
    cells["MISS_RATE"] = cells["FN"] / (cells["TP"] + cells["FN"])
    abs_shap = pd.DataFrame(np.abs(values), columns=FEATURES)
    cells = cells.join(abs_shap.groupby(keyed["hex_id"]).mean().add_prefix("mean_abs__"))
    focus = cells[[f"mean_abs__{feature}" for feature in FOCUS]].set_axis(FOCUS, axis=1)
    cells["dominant_feature"] = focus.loc[(cells["n"] >= 10) & (focus.sum(axis=1) > 0)].idxmax(axis=1)
    return cells, focus, keyed


def error_regimes(cells, focus):
    members, rows = [], []
    for regime, metric, count in (("High-FP", "FAR", "FP"), ("High-FN", "MISS_RATE", "FN"),
                                  ("High-CSI", "CSI", "TP")):
        eligible = cells.loc[(cells["n"] >= 10) & (cells[count] >= 3), metric].dropna()
        cutoff = eligible.quantile(0.75)
        selected = eligible.index[eligible >= cutoff]
        members.extend({"regime": regime, "hex_id": cell, "quartile_cutoff": cutoff} for cell in selected)
        mean_abs = focus.loc[selected].mean()
        share = mean_abs / mean_abs.sum() * 100
        rows.extend({"regime": regime, "hexagons": len(selected), "feature": feature,
                     "mean_abs_shap": mean_abs[feature], "share_pct": share[feature]} for feature in FOCUS)

    return pd.DataFrame(rows), pd.DataFrame(members, columns=["regime", "hex_id", "quartile_cutoff"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", type=Path)
    parser.add_argument("model_run", type=Path, help="Directory containing xgboost.json and scaler.joblib")
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--threshold", type=float, default=0.65)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")

    splits = load_prepared_data(args.features)
    evaluation = pd.concat([splits[name].assign(split=name) for name in ("validation", "test")],
                           ignore_index=True)
    scaler = joblib.load(args.model_run / "scaler.joblib")
    model = XGBClassifier()
    model.load_model(args.model_run / "xgboost.json")
    x = scaler.transform(model_matrix(evaluation))
    probability = model.predict_proba(x)[:, 1]
    observed = evaluation["RI"].eq(1)
    predicted = probability >= args.threshold
    samples = evaluation[list(METADATA) + ["split"]].assign(
        probability=probability,
        outcome=np.select([observed & predicted, ~observed & predicted, observed & ~predicted],
                          ["TP", "FP", "FN"], default="TN"),
    )
    values, bias = tree_explanations(model, x)
    cells, focus, keyed = summarize_hexagons(samples, values)
    shares, members = error_regimes(cells, focus)
    signed = pd.DataFrame(values, columns=[f"shap__{feature}" for feature in FEATURES])
    val_mean = np.abs(values[samples["split"].eq("validation")]).mean(axis=0)

    args.output.mkdir(parents=True, exist_ok=False)
    keyed.assign(shap_base_margin=bias).join(signed).to_csv(args.output / "sample_shap.csv", index=False)
    pd.DataFrame({"feature": FEATURES, "mean_abs_shap": val_mean}).sort_values(
        "mean_abs_shap", ascending=False,
    ).to_csv(args.output / "validation_shap_importance.csv", index=False)
    cells.to_csv(args.output / "hexagon_summary.csv")
    shares.to_csv(args.output / "regime_attribution.csv", index=False)
    members.to_csv(args.output / "regime_cells.csv", index=False)


if __name__ == "__main__":
    main()
