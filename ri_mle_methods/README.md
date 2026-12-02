# RI-MLE method code

This repository contains the computational methods for 3 h tropical cyclone rapid intensification prediction. The input is a prepared, labeled feature table. Each script runs from the command line and writes numerical outputs.

| Script | Method |
| --- | --- |
| `ri_model.py` | Missing-aware channel encoding, chronological train/validation/test split, unit conversion, training-set standardization, class-weighted XGBoost, threshold selection and sample-level scores |
| `model_selection.py` | Validation CSI ranking of ten candidate models and an optional rolling-origin Optuna search from the archived search specification |
| `spatial_shap.py` | TreeSHAP on the raw model margin, global mean absolute SHAP, hexagonal aggregation, dominant features and the three spatial error regimes |

## Input

Supply one UTF-8 CSV containing `SID`, `ISO_TIME` in UTC, `RI` as 0 or 1, `SEASON`, `LAT`, `LON` and the 27 named predictors in `ri_model.py`. Preserve the archived row order for a reproduction run. There should be one row per `SID` and `ISO_TIME` pair. Features must already include the derived variables, imputed values and indicators. The five indicator columns are 1 when the corresponding value was missing prior to filling and 0 otherwise. The reference encoder `missing_aware_channels` returns both columns for a derived predictor. The archived features used pre-split medians for the applicable predictors. The model scripts fit the scaler on 2010–2020 and apply it to subsequent seasons.

Use the original, unscaled feature units. In particular, provide `SLP` in Pa and `VORT850` and `DIVERGENCE` in s⁻¹. The model applies the archived unit conversions and scaling. The prepared feature table, labels and fitted model are separate inputs or outputs supplied by the caller.

## Run

```sh
python -m pip install -r requirements.txt
python ri_model.py prepared_features.csv output_model
python spatial_shap.py prepared_features.csv output_model output_shap
```

The model script fits the fixed-seed XGBoost configuration (`random_state=42`) on 2010–2020. It selects the decision threshold on 2021–2023 by maximizing CSI with precision at least 0.25. It applies the same threshold to 2024. `scores.csv` reports average precision (AP), POD, FAR, CSI and the four confusion counts. The local SHAP values are on the raw margin (log-odds) scale. The spatial script uses the manuscript threshold of 0.65 by default. Pass `--threshold` to analyze a model run with a different decision threshold. The four output tables give validation-period global SHAP importance, per-sample SHAP, hexagon summaries and regime attribution, with regime membership provided in a separate CSV.

The optional commands cover comparison and tuning:

```sh
python -m pip install lightgbm catboost optuna
python model_selection.py compare prepared_features.csv validation_models.csv
python model_selection.py tune prepared_features.csv optuna_trials.csv
```

Candidate scores are computed from predictions on the supplied validation set. The original project also contains a preserved results table that was used to populate its historical ranking. This code calculates a new ranking from predictions, which may differ from that table. The Optuna command implements the archived search specification, using the 2018, 2019 and 2020 rolling validation folds and averaging AP. For fidelity to that specification, the scaler and class weight for the search are defined on the full 2010–2020 training pool. The search command is separate from the fixed final-model fit. Historical study logs were unavailable for verification.

The original final-parameter run used Python 3.9.13, XGBoost 2.1.4, scikit-learn 1.0.2, NumPy 1.26.4, pandas 2.3.3 and joblib 1.1.0. A refit in a different environment can yield different probabilities and a different validation-selected threshold. Pass the archived XGBoost JSON and scaler in `model_run` to analyze the archived model with the matching prepared feature table. Load `scaler.joblib` only from a trusted run directory. Historical spatial figure tables from a separate model run require the matching model and its inputs.

## Source mapping

- `ri_predict_test.py` lines 175–204 and 288–343 define the missing-aware channels, model predictors and scaling. Lines 593–612, 784–799 and 835–865 define the threshold, XGBoost fit and pointwise verification.
- `ri_predict_test.py` lines 382–415, 752–768, 804–818 and 1109–1221 define the search specification and candidate settings. Lines 1799–1847 define ranking and the legacy preserved-scores lookup.
- `ri_predict_test.py` lines 2059–2067, 2701–2747, 2955–3043 and 3374–3409 define global and local SHAP, grid assignment and regional aggregation.
