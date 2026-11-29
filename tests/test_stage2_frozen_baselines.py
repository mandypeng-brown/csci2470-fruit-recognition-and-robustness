import csv
import importlib.util
import json
import shutil
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "scripts" / "stage2" / "evaluate_frozen_baselines.py"
SPEC = importlib.util.spec_from_file_location("evaluate_frozen_baselines", MODULE_PATH)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


class FrozenBaselineEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.runtime = ROOT / "tests" / "_runtime_stage2_frozen_baselines"
        if self.runtime.exists():
            shutil.rmtree(self.runtime)
        self.runtime.mkdir()

    def tearDown(self):
        if self.runtime.exists():
            shutil.rmtree(self.runtime)

    def test_repository_metadata_is_complete_and_paired(self):
        rows = module.load_metadata(ROOT / "data/stage2/metadata.csv")
        self.assertEqual(len(rows), 691)
        self.assertEqual({int(row["outer_test_fold"]) for row in rows}, set(range(1, 6)))
        for row in rows:
            self.assertEqual(
                len({row[field] for field in module.PATH_FIELDS.values()}), 4
            )

    def test_reproduction_check_uses_image_id_not_csv_order(self):
        metadata = [
            {
                "image_id": "b",
                "outer_test_fold": "2",
            },
            {
                "image_id": "a",
                "outer_test_fold": "1",
            },
        ]
        scores = np.array([[0.4] * 5, [0.1] * 5])
        thresholds = np.array([[0.3] * 5, [0.2] * 5])
        predictions = scores >= thresholds
        results = self.runtime
        folder = results / "model"
        folder.mkdir()
        fields = ["key", "fold"]
        for prefix in ("score", "threshold", "prediction"):
            fields.extend(f"{prefix}_{fruit}" for fruit in module.CLASSES)
        with (folder / "predictions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for key, fold, score, threshold in (("a", 1, 0.1, 0.2), ("b", 2, 0.4, 0.3)):
                row = {"key": key, "fold": fold}
                for fruit in module.CLASSES:
                    row[f"score_{fruit}"] = score
                    row[f"threshold_{fruit}"] = threshold
                    row[f"prediction_{fruit}"] = int(score >= threshold)
                writer.writerow(row)
        report = module.verify_reproduction(
            metadata,
            "model",
            scores,
            thresholds,
            predictions,
            results,
            atol=1e-7,
            rtol=1e-7,
        )
        self.assertTrue(report["passed"])

    def test_settings_reject_wrong_class_order(self):
        results = self.runtime
        folder = results / "model" / "fold_1"
        folder.mkdir(parents=True)
        (folder / "settings.json").write_text(
            json.dumps({"classes": list(reversed(module.CLASSES)), "thresholds": [0] * 5})
        )
        with self.assertRaises(ValueError):
            module.load_settings(results, "model", 1)


if __name__ == "__main__":
    unittest.main()
