"""Reproduce the historical KAT-AKI 14-day progression evaluation."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, roc_auc_score

from train import DATA, MODELS, RESULTS, pipeline


TARGET = "aki_progression14"


def main():
    spec = json.loads((MODELS / f"{TARGET}.json").read_text())
    training = pd.read_csv(DATA / "real_train.csv")
    test = pd.read_csv(DATA / "real_test.csv")

    # Replay the configuration chosen on validation. Fit preprocessing on training rows only.
    features = spec["features"]
    model = pipeline(features, spec["categorical"], spec["weighted"])
    model.fit(training[features], training[TARGET])
    scores = model.predict_proba(test[features])[:, 1]
    predictions = (scores >= spec["threshold"]).astype(int)
    labels = test[TARGET]

    # Verify the replay row by row before summarizing it.
    saved = pd.read_csv(RESULTS / f"{TARGET}_predictions.csv")
    np.testing.assert_array_equal(labels, saved["actual"])
    np.testing.assert_allclose(scores, saved["score"], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(predictions, saved["prediction"])

    row = pd.read_csv(RESULTS / "comparison.csv").set_index("target").loc[TARGET]
    counts = confusion_matrix(labels, predictions, labels=[0, 1])
    np.testing.assert_array_equal(counts.ravel(), row[["tn", "fp", "fn", "tp"]].to_numpy())
    metrics = {
        "roc_auc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
        "f1": f1_score(labels, predictions),
    }
    for name, value in metrics.items():
        np.testing.assert_allclose(value, row[name], rtol=0, atol=1e-6, err_msg=name)

    print(f"{TARGET}: {len(test)} held-out records, {int(labels.sum())} positives")
    print("  ".join(f"{name}={value:.6f}" for name, value in metrics.items()))
    tn, fp, fn, tp = counts.ravel()
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print("Matched the stored scores, classifications and summary metrics.")


if __name__ == "__main__":
    main()
