"""Small synthetic checks. No historical test data required."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import aki_benchmark as bench


def records(split, n=80):
    rng = np.random.default_rng({"train": 1, "validation": 2, "test": 3}[split])
    frame = pd.DataFrame(rng.integers(0, 2, (n, len(bench.FEATURES))), columns=bench.FEATURES)
    frame["age_int"] = rng.integers(20, 90, n)
    frame["baseline_creat"] = rng.uniform(0.5, 2.5, n)
    frame["hospital"] = rng.integers(1, 4, n)
    frame["record_id"] = [f"{split}-{i}" for i in range(n)]
    frame["data_split"] = split
    frame[bench.TARGET] = np.arange(n) % 2
    frame["death14"] = frame[bench.TARGET]
    frame["treatment"] = frame[bench.TARGET]
    return frame


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.train = records("train")
        self.val = records("validation", 40)
        self.models = {"balanced_logistic": bench.pipeline(bench.FEATURES, ["hospital"], True)}

    def write(self, frame, name):
        frame.to_csv(self.root / f"real_{name}.csv", index=False)

    def test_allowlist_excludes_other_outcomes_and_allocation(self):
        self.write(self.train, "train")
        loaded = bench.read_split(self.root, "train")
        self.assertEqual(set(loaded), {"record_id", "data_split", bench.TARGET, *bench.FEATURES})
        self.assertTrue({"record_id", "death14", "treatment", "data_split", bench.TARGET}
                        .isdisjoint(bench.FEATURES))

    def test_bad_split_label_identifier_or_measurement_rejected(self):
        for field, value in [("data_split", "test"), ("record_id", " "), (bench.TARGET, 2),
                             (bench.TARGET, np.nan), ("baseline_creat", 0), ("age_int", -1),
                             ("baseline_creat", np.inf)]:
            with self.subTest(field=field, value=value):
                bad = self.train.copy()
                bad.loc[0, field] = value
                self.write(bad, "train")
                with self.assertRaises(ValueError):
                    bench.read_split(self.root, "train")

    def test_duplicate_ids_are_rejected_even_with_whitespace(self):
        self.val.loc[0, "record_id"] = " train-0 "
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            bench.check_ids(self.train, self.val)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            bench.check_ids(pd.concat([self.train, self.train]))

    def test_duplicate_profiles_stay_together_and_folds_cover_each_row_once(self):
        x = self.train[bench.FEATURES].copy()
        x.loc[0, "baseline_creat"] = np.nan
        x.loc[1] = x.loc[0]
        groups = bench.profile_groups(x)
        self.assertEqual(groups[0], groups[1])
        for seed in bench.SEEDS:
            seen = []
            for fit, hold in bench.grouped_folds(x, self.train[bench.TARGET], seed):
                self.assertFalse(set(groups[fit]) & set(groups[hold]))
                seen.extend(hold)
            self.assertEqual(sorted(seen), list(range(len(x))))

    def test_candidates_handle_unseen_hospital_and_missing_measurement(self):
        x = self.val[bench.FEATURES].copy()
        x["hospital"] = 99
        x.loc[0, "baseline_creat"] = np.nan
        with threadpool_limits(limits=1):
            for name, model in bench.candidates().items():
                with self.subTest(model=name):
                    model.fit(self.train[bench.FEATURES], self.train[bench.TARGET])
                    scores = model.predict_proba(x)
                    self.assertTrue(np.isfinite(scores).all())
                    np.testing.assert_allclose(scores.sum(axis=1), 1)

    def test_fold_medians_use_training_rows_only(self):
        x = self.train[bench.FEATURES]
        y = self.train[bench.TARGET]
        fit, hold = bench.grouped_folds(x, y, 42)[0]
        model = self.models["balanced_logistic"].fit(x.iloc[fit], y.iloc[fit])
        imputer = model["preprocess"].named_transformers_["numeric"]["impute"]
        expected = x.iloc[fit].drop(columns=["hospital"]).median().to_numpy()
        model.predict_proba(x.iloc[hold].assign(baseline_creat=1e6))
        np.testing.assert_allclose(imputer.statistics_, expected)

    def test_equal_weight_rule_and_ap_tiebreak(self):
        rows = {"a": dict(roc_auc=.75, f1=.25, average_precision=.1),
                "b": dict(roc_auc=.625, f1=.375, average_precision=.2),
                "c": dict(roc_auc=.8, f1=.1, average_precision=.4)}
        self.assertEqual(bench.choose(rows), "b")

    def test_development_works_without_test_file_and_export_roundtrips(self):
        self.write(self.train, "train")
        self.write(self.val, "validation")
        report = bench.benchmark(self.root, self.models, export_dir=self.root)
        self.assertNotIn("evaluation", report)
        name = report["winner"]
        output = self.root / name
        spec = json.loads((output / f"{bench.TARGET}.json").read_text())
        model = joblib.load(output / f"{bench.TARGET}.joblib")
        self.assertEqual(spec["threshold"], report["development_oof"][name]["threshold"])
        self.assertEqual(list(model.feature_names_in_), bench.FEATURES)
        self.assertEqual(model.predict_proba(self.val[bench.FEATURES]).shape, (40, 2))

    def test_evaluation_uses_frozen_model_and_reports_profile_overlap(self):
        dev, table, winner, locked = bench.develop(self.train, self.val, self.models)
        test = records("test", 20)
        test.loc[0, bench.FEATURES] = self.train.loc[0, bench.FEATURES]
        with patch.object(bench, "threshold", side_effect=AssertionError("retuning")), \
             patch.object(bench.Pipeline, "fit", side_effect=AssertionError("refitting")), \
             patch.object(bench, "paired_intervals", return_value={}):
            result = bench.evaluate(dev, test, locked, winner)
        self.assertEqual(result["overlapping_profiles_rows"], 1)
        self.assertEqual(result["unseen_profiles"]["records"], 19)
        row = result["historical_split"]["models"][winner]
        self.assertEqual(row["threshold"], table[winner]["threshold"])
        self.assertEqual(sum(row[k] for k in ("tn", "fp", "fn", "tp")), 20)

    def test_nested_fit_never_receives_outer_validation_rows(self):
        dev = pd.concat([self.train, self.val], ignore_index=True)
        with patch.object(bench, "compare", wraps=bench.compare) as inner:
            result = bench.nested_check(dev, self.models)
        folds = bench.grouped_folds(dev[bench.FEATURES], dev[bench.TARGET], result["outer_seed"])
        self.assertEqual(len(inner.call_args_list), len(folds))
        for call, (fit, hold) in zip(inner.call_args_list, folds):
            self.assertEqual(set(call.args[0].index), set(fit))
            self.assertFalse(set(call.args[0].index) & set(hold))
        self.assertEqual(result["pooled"]["selected"], result["pooled"]["balanced_logistic"])

    def test_threshold_inclusive_and_auc_uses_scores(self):
        out = bench.metrics(np.array([0, 0, 1, 1]), np.array([.1, .2, .3, .4]), .2)
        self.assertEqual((out["tp"], out["fp"], out["tn"], out["fn"]), (2, 1, 1, 0))
        self.assertEqual(out["roc_auc"], 1)
        self.assertAlmostEqual(out["f1"], .8)

    def test_paired_intervals_for_identical_models(self):
        y = np.arange(20) % 2
        pair = (y.astype(float), .5)
        delta = bench.paired_intervals(y, pair, pair, repeats=30)
        self.assertEqual(delta, {"roc_auc": [0., 0.], "f1": [0., 0.]})
