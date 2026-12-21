"""Compare 14-day AKI progression models on the original KAT-AKI splits."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, PowerTransformer, SplineTransformer, StandardScaler,
)
from threadpoolctl import threadpool_limits

from train import DATA, MODELS, RESULTS, pipeline, threshold

TARGET = "aki_progression14"
FEATURES = [
    "age_int", "femalesex", "hospital", "ckd_pmhx", "chf_pmhx", "dm_pmhx",
    "htn_pmhx", "cirrhosis_pmhx", "baseline_creat", "age_over_90",
]
SEEDS = (42, 43, 44)
FOLDS = 5
EXPORT_DIR = MODELS.parent / "artifacts" / TARGET


def read_split(directory, name):
    # Do not even load other outcomes, allocation or treatment variables.
    columns = ["record_id", "data_split", *FEATURES, TARGET]
    frame = pd.read_csv(directory / f"real_{name}.csv", usecols=columns, dtype={"record_id": "string"})
    if frame.empty or not frame["data_split"].eq(name).all():
        raise ValueError(f"Unexpected split marker in {name}")
    if frame["record_id"].isna().any() or frame["record_id"].str.strip().eq("").any():
        raise ValueError("Missing record ID")
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError(f"Expected both binary classes in {name}")
    if np.isinf(frame[FEATURES].to_numpy(dtype=float)).any():
        raise ValueError("Infinite feature value")
    if (frame[["age_int", "baseline_creat"]] <= 0).any().any():
        raise ValueError("Age and creatinine must be positive when present")
    return frame


def check_ids(*frames):
    ids = pd.concat([frame["record_id"] for frame in frames], ignore_index=True)
    if ids.str.strip().duplicated().any():
        raise ValueError("Duplicate record ID within or across splits")


def profile_groups(frame):
    # A conservative grouping key. A record identifier is not a patient identifier.
    return frame.groupby(FEATURES, dropna=False, sort=False).ngroup().to_numpy()


def grouped_folds(x, y, seed):
    groups = profile_groups(x)
    cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
    return list(cv.split(x, y, groups))


def transformed_logistic(transform):
    model = pipeline(FEATURES, ["hospital"], False)
    # Only continuous variables get a nonlinear transformation. All fitted
    # transformers live inside the pipeline cloned for each fold.
    continuous = ["age_int", "baseline_creat"]
    processor = model.named_steps["preprocess"]
    binary = [col for col in FEATURES if col not in [*continuous, "hospital"]]
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("transform", transform), ("scale", StandardScaler())])
    processor.transformers = [
        ("continuous", numeric, continuous),
        ("binary", SimpleImputer(strategy="most_frequent"), binary),
        next(item for item in processor.transformers if item[0] == "category"),
    ]
    return model.set_params(classifier__C=0.1)


def candidates():
    models = {
        "ordinary_logistic": pipeline(FEATURES, ["hospital"], False),
        "balanced_logistic": pipeline(FEATURES, ["hospital"], True),
        "log_logistic": transformed_logistic(FunctionTransformer(np.log)),
        "power_logistic": transformed_logistic(PowerTransformer(standardize=False)),
        "spline_logistic": transformed_logistic(
            SplineTransformer(n_knots=4, degree=2, knots="quantile", include_bias=False)
        ),
    }
    for name, estimator in [
        ("random_forest", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=40, random_state=42)),
        ("extra_trees", ExtraTreesClassifier(
            n_estimators=200, min_samples_leaf=40, random_state=42)),
        ("hist_gradient_boosting", HistGradientBoostingClassifier(
            max_iter=70, learning_rate=0.05, max_leaf_nodes=4, min_samples_leaf=60,
            l2_regularization=5, early_stopping=False, random_state=42)),
    ]:
        models[name] = pipeline(FEATURES, ["hospital"], False).set_params(classifier=estimator)
    for size in (80, 160):
        models[f"forest_{size}"] = clone(models["random_forest"]).set_params(
            classifier__min_samples_leaf=size
        )
    for name in ("spline_logistic", "power_logistic", "ordinary_logistic"):
        models[f"blend_{name}"] = VotingClassifier(
            [("linear", models[name]), ("forest", models["random_forest"])], voting="soft"
        )
    return models


def metrics(y, scores, cutoff):
    predicted = scores >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "average_precision": float(average_precision_score(y, scores)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def compare(development, models):
    x = development[FEATURES]
    y = development[TARGET].to_numpy()
    splits = [grouped_folds(x, y, seed) for seed in SEEDS]
    table = {}
    for name, model in models.items():
        scores = np.mean([
            cross_val_predict(model, x, y, cv=folds, method="predict_proba")[:, 1]
            for folds in splits
        ], axis=0)
        cutoff = threshold(y, scores)
        table[name] = {"threshold": cutoff, **metrics(y, scores, cutoff)}
    return table


def choose(table):
    # Both goals get equal weight. This is a selection rule, not an estimate
    # of performance on new data.
    def objective(name):
        row = table[name]
        return (row["roc_auc"] + row["f1"], row["average_precision"])

    return max(table, key=objective)


def develop(train, validation, models):
    check_ids(train, validation)
    development = pd.concat([train, validation], ignore_index=True)
    table = compare(development, models)
    winner = choose(table)
    locked = {}
    # Same training rows and threshold procedure as the selected model.
    for name in dict.fromkeys([winner, "balanced_logistic"]):
        estimator = clone(models[name]).fit(development[FEATURES], development[TARGET])
        locked[name] = (estimator, table[name]["threshold"])

    spec = json.loads((MODELS / f"{TARGET}.json").read_text())
    if spec["features"] != FEATURES or not spec["weighted"]:
        raise ValueError("Historical baseline configuration changed")
    original = pipeline(FEATURES, ["hospital"], True).fit(train[FEATURES], train[TARGET])
    locked["historical_logistic"] = (original, spec["threshold"])
    return development, table, winner, locked


def nested_check(development, models):
    """Evaluate selection itself. Each outer fold has its own inner thresholds."""
    y = development[TARGET].to_numpy()
    outer_seed = 2026
    arms = ("selected", "balanced_logistic")
    probabilities = {arm: np.empty(len(y)) for arm in arms}
    cutoffs = {arm: np.empty(len(y)) for arm in arms}
    folds = []
    for fit, hold in grouped_folds(development[FEATURES], y, outer_seed):
        inner = development.iloc[fit]
        table = compare(inner, models)
        selected = choose(table)
        details = {"selected": selected, "records": len(hold), "positives": int(y[hold].sum())}
        for arm in arms:
            name = selected if arm == "selected" else arm
            model = clone(models[name]).fit(inner[FEATURES], y[fit])
            scores = model.predict_proba(development.iloc[hold][FEATURES])[:, 1]
            cutoff = table[name]["threshold"]
            probabilities[arm][hold] = scores
            cutoffs[arm][hold] = cutoff
            details[f"{arm}_metrics"] = {"threshold": cutoff, **metrics(y[hold], scores, cutoff)}
        folds.append(details)
    return {
        "outer_seed": outer_seed, "folds": folds,
        "pooled": {arm: metrics(y, probabilities[arm], cutoffs[arm]) for arm in arms},
    }


def paired_intervals(y, baseline, candidate, repeats=1000):
    """Percentile intervals for paired, fixed-model differences on the same records."""
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(repeats):
        idx = rng.integers(len(y), size=len(y))
        labels = y[idx]
        if np.unique(labels).size != 2:
            continue
        pair = []
        for scores, cutoff in (baseline, candidate):
            p = scores[idx]
            predicted = p >= cutoff
            f1 = 2 * labels[predicted].sum() / (labels.sum() + predicted.sum())
            pair.append([roc_auc_score(labels, p), f1])
        differences.append(np.subtract(pair[1], pair[0]))
    bounds = np.percentile(differences, [2.5, 97.5], axis=0)
    return {"roc_auc": bounds[:, 0].tolist(), "f1": bounds[:, 1].tolist()}


def evaluate(development, test, locked, winner):
    check_ids(development, test)
    profiles = pd.MultiIndex.from_frame(development[FEATURES])
    unseen = ~pd.MultiIndex.from_frame(test[FEATURES]).isin(profiles)
    y = test[TARGET].to_numpy()
    scores = {
        name: (model.predict_proba(test[FEATURES])[:, 1], cutoff)
        for name, (model, cutoff) in locked.items()
    }

    def summarize(mask):
        rows = {"records": int(mask.sum()), "positives": int(y[mask].sum())}
        if np.unique(y[mask]).size == 2:
            rows["models"] = {
                name: {"threshold": cutoff, **metrics(y[mask], p[mask], cutoff)}
                for name, (p, cutoff) in scores.items()
            }
        return rows

    return {
        "historical_split": summarize(np.ones(len(test), dtype=bool)),
        "overlapping_profiles_rows": int((~unseen).sum()),
        "unseen_profiles": summarize(unseen),
        "paired_delta_95pct_vs_historical": {
            name: paired_intervals(y, scores["historical_logistic"], scores[name])
            for name in dict.fromkeys([winner, "balanced_logistic"])
        },
    }


def export_candidate(directory, name, fitted):
    model, cutoff = fitted
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / f"{TARGET}.joblib", compress=3)
    metadata = {"target": TARGET, "model": name, "features": FEATURES, "threshold": cutoff}
    (directory / f"{TARGET}.json").write_text(json.dumps(metadata, indent=2) + "\n")


def benchmark(directory, models, *, evaluate_test=False, export_dir=None, nested=False):
    train = read_split(directory, "train")
    validation = read_split(directory, "validation")
    development, table, winner, locked = develop(train, validation, models)
    report = {
        "target": TARGET, "features": FEATURES, "folds": FOLDS, "seeds": list(SEEDS),
        "development_records": len(development),
        "development_positives": int(development[TARGET].sum()),
        "development_profiles": int(len(np.unique(profile_groups(development)))),
        "selection": "maximum ROC-AUC + F1, then average precision",
        "development_oof": table, "winner": winner,
    }
    if nested:
        report["nested_cv"] = nested_check(development, models)
    if evaluate_test:
        # Test data first enter the workflow here. No fitting or tuning below.
        test = read_split(directory, "test")
        report["evaluation"] = evaluate(development, test, locked, winner)
    if export_dir is not None:
        for name in dict.fromkeys([winner, "balanced_logistic"]):
            export_candidate(export_dir / name, name, locked[name])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Score the historical test split")
    parser.add_argument("--export", action="store_true", help="Save the research candidate separately")
    parser.add_argument("--nested", action="store_true", help="Audit selection in five outer folds")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        report = benchmark(DATA, candidates(), evaluate_test=args.evaluate, nested=args.nested,
                           export_dir=EXPORT_DIR if args.export else None)
    print(pd.DataFrame(report["development_oof"]).T.round(5).to_string())
    print("Selected:", report["winner"])
    if args.nested:
        print("Nested CV:", report["nested_cv"]["pooled"])
    if args.evaluate:
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS / "aki_progression_benchmark.json"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report["evaluation"], indent=2))


if __name__ == "__main__":
    main()
