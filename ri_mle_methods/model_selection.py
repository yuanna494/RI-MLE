"""Compare the ten manuscript candidates or run the archived XGBoost search protocol."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from ri_model import (
    FINAL_XGB_PARAMS, binary_scores, class_weight, load_prepared_data,
    model_matrix, select_threshold,
)


def candidate_models(positive_weight):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import (
        AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
        RandomForestClassifier,
    )
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=20, random_state=42)
    ada_params = dict(n_estimators=250, learning_rate=0.05, random_state=42)
    try:
        ada = AdaBoostClassifier(estimator=tree, **ada_params)
    except TypeError:  # scikit-learn 1.0.2
        ada = AdaBoostClassifier(base_estimator=tree, **ada_params)

    return {
        "LR": LogisticRegression(max_iter=2000, C=5, class_weight="balanced", n_jobs=-1),
        "RF": RandomForestClassifier(n_estimators=300, max_depth=10, class_weight="balanced",
                                     random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=500, min_samples_leaf=2,
                                            class_weight="balanced", random_state=42, n_jobs=-1),
        "SVM": SVC(C=2.0, kernel="rbf", gamma="scale", class_weight="balanced",
                   probability=True, random_state=42, cache_size=1000),
        "KNN": KNeighborsClassifier(n_neighbors=31, weights="distance", n_jobs=-1),
        "AdaBoost": ada,
        "GBDT": GradientBoostingClassifier(n_estimators=250, learning_rate=0.04, max_depth=3,
                                           min_samples_leaf=20, subsample=0.8, random_state=42),
        "CatBoost": CatBoostClassifier(iterations=400, depth=4, learning_rate=0.04,
                                       loss_function="Logloss", eval_metric="PRAUC",
                                       auto_class_weights="Balanced", random_seed=42, verbose=False,
                                       allow_writing_files=False, thread_count=-1),
        "LightGBM": LGBMClassifier(n_estimators=137, max_depth=3, learning_rate=0.06015839452051842,
                                   num_leaves=56, random_state=42, n_jobs=4, verbose=-1,
                                   class_weight="balanced"),
        "XGBoost": XGBClassifier(**FINAL_XGB_PARAMS, scale_pos_weight=positive_weight),
    }


def compare_models(training, validation):
    from sklearn.utils.class_weight import compute_sample_weight

    scaler = StandardScaler().fit(model_matrix(training))
    x_train = scaler.transform(model_matrix(training))
    x_val = scaler.transform(model_matrix(validation))
    labels = training["RI"]
    balanced = compute_sample_weight(class_weight="balanced", y=labels)
    rows = []
    for name, model in candidate_models(class_weight(labels)).items():
        fit_kwargs = {"sample_weight": balanced} if name in ("AdaBoost", "GBDT") else {}
        model.fit(x_train, labels, **fit_kwargs)
        probability = model.predict_proba(x_val)[:, 1]
        threshold = select_threshold(validation["RI"], probability)
        rows.append({"model": name, "threshold": threshold,
                     **binary_scores(validation["RI"], probability, threshold)})

    return pd.DataFrame(rows).sort_values(
        ["CSI", "AP", "POD", "FAR"], ascending=[False, False, False, True], kind="stable",
    )


def tune_xgboost(training, trials):
    """Run the search procedure recorded in the historical source comments."""
    import optuna

    x = StandardScaler().fit_transform(model_matrix(training))
    y = training["RI"].to_numpy()
    season = training["SEASON"].to_numpy()
    weight = class_weight(training["RI"])
    folds = [(season <= end, season == end + 1) for end in (2017, 2018, 2019)]
    if any(len(set(y[train])) != 2 or len(set(y[val])) != 2 for train, val in folds):
        raise ValueError("Each rolling fold must contain both RI classes in both subsets.")

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }
        scores = []
        for train, val in folds:
            model = XGBClassifier(**params, scale_pos_weight=weight, eval_metric="aucpr",
                                  random_state=42, n_jobs=4)
            model.fit(x[train], y[train])
            scores.append(average_precision_score(y[val], model.predict_proba(x[val])[:, 1]))
        return sum(scores) / len(scores)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=trials)
    return study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compare", "tune"))
    parser.add_argument("features", type=Path)
    parser.add_argument("output_csv", type=Path, help="New CSV path")
    parser.add_argument("--trials", type=int, default=300)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")

    splits = load_prepared_data(args.features)
    if args.mode == "compare":
        result = compare_models(splits["train"], splits["validation"])
    else:
        result = tune_xgboost(splits["train"], args.trials).trials_dataframe()
    result.to_csv(args.output_csv, index=False, mode="x")


if __name__ == "__main__":
    main()
