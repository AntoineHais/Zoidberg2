"""Focused checks for filename parsing, duplicate detection and fold grouping."""
import importlib.util
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from PIL import Image
from sklearn.datasets import make_classification
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, get_scorer

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_dataset", REPO / "scripts/audit_dataset.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class DatasetValidationTests(unittest.TestCase):
    def test_svm_auc_does_not_require_probability_calibration(self):
        X, y = make_classification(n_samples=120, n_features=10, n_informative=8, random_state=42)
        calibrated = SVC(probability=True, class_weight="balanced", random_state=42).fit(X[:90], y[:90])
        uncalibrated = SVC(probability=False, class_weight="balanced", random_state=42).fit(X[:90], y[:90])
        np.testing.assert_allclose(calibrated.decision_function(X[90:]),
                                   uncalibrated.decision_function(X[90:]), rtol=0, atol=1e-12)
        self.assertEqual(get_scorer("roc_auc")(calibrated, X[90:], y[90:]),
                         get_scorer("roc_auc")(uncalibrated, X[90:], y[90:]))

    def test_notebook_preprocessing_roundtrip_from_empty_data_directory(self):
        nb = json.loads((REPO / "notebooks/Zoidberg.ipynb").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "notebooks").mkdir()
            for split in ["train", "val", "test"]:
                for cls in ["NORMAL", "PNEUMONIA"]:
                    folder = root / "chest_xray" / split / cls
                    folder.mkdir(parents=True)
                    Image.new("RGB", (80, 72), color=(100, 150, 200)).save(folder / "image.jpeg")
            namespace = dict(np=np, os=os, Image=Image, BASE_DIR=str(root / "chest_xray"))
            previous = Path.cwd()
            try:
                os.chdir(root / "notebooks")
                with contextlib.redirect_stdout(io.StringIO()):
                    for index in [14, 16, 20]:
                        exec("".join(nb["cells"][index]["source"]), namespace)
                    expected = {key: namespace[key].copy() for key in
                                ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]}
                    for key in expected:
                        del namespace[key]
                    exec("".join(nb["cells"][22]["source"]), namespace)
                self.assertEqual(len(list((root / "data").glob("*.npy"))), 6)
                self.assertFalse(list(Path.cwd().glob("*.npy")))
                for key, value in expected.items():
                    np.testing.assert_array_equal(namespace[key], value)
                self.assertEqual(namespace["X_train"].shape, (2, 4096))
                np.testing.assert_array_equal(namespace["y_train"], [0, 1])
                self.assertTrue(np.all((namespace["X_train"] >= 0) & (namespace["X_train"] <= 1)))
            finally:
                os.chdir(previous)

    def test_filename_variants_keep_subject(self):
        self.assertEqual(audit.subject_keys("person447_virus_921_1.jpeg"),
                         audit.subject_keys("person447_virus_921.jpeg"))
        self.assertEqual(audit.subject_keys("NORMAL2-IM-0587-0001-0001.jpeg"),
                         audit.subject_keys("NORMAL2-IM-0587-0001-0002.jpeg"))
        self.assertNotEqual(audit.subject_keys("IM-0587-0001.jpeg"),
                            audit.subject_keys("NORMAL2-IM-0587-0001.jpeg"))
        self.assertEqual(audit.subject_keys("unknown.jpeg"), (None, None))

    def test_cross_split_and_label_conflicts_are_visible(self):
        records = [
            {"sha256": "a", "path": "train/NORMAL/a.jpeg", "split": "train", "class": "NORMAL"},
            {"sha256": "a", "path": "test/PNEUMONIA/b.jpeg", "split": "test", "class": "PNEUMONIA"},
            {"sha256": "b", "path": "train/NORMAL/c.jpeg", "split": "train", "class": "NORMAL"},
        ]
        groups = audit.duplicate_groups(records, "sha256", cross_split=True)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["classes"], ["NORMAL", "PNEUMONIA"])

    def test_grouping_unites_subject_and_duplicate_links_transitively(self):
        nb = json.loads((REPO / "notebooks/Zoidberg.ipynb").read_text(encoding="utf-8"))
        code = "".join(nb["cells"][31]["source"])
        code = code[code.index("train_paths ="):code.index("resultats_groupes =")]
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            for cls in ["NORMAL", "PNEUMONIA"]:
                (base / "train" / cls).mkdir(parents=True)
            # Each class has enough independent groups for five validation folds.
            for i in range(12):
                (base / "train/NORMAL" / f"IM-{i:04d}-0001.jpeg").touch()
                (base / "train/PNEUMONIA" / f"person{i+1}_virus_1.jpeg").touch()
            (base / "train/PNEUMONIA/person1_virus_2.jpeg").touch()
            paths = [p for cls in ["NORMAL", "PNEUMONIA"]
                     for p in sorted((base / "train" / cls).glob("*.jpeg"))]
            X = np.arange(len(paths) * 4, dtype=float).reshape(len(paths), 4)
            y = np.array([int(p.parent.name == "PNEUMONIA") for p in paths])
            indexes = {p.name: i for i, p in enumerate(paths)}
            # Duplicate pixels link person2 to person1's second image.
            X[indexes["person2_virus_1.jpeg"]] = X[indexes["person1_virus_2.jpeg"]]
            import hashlib
            import re
            namespace = dict(Path=Path, np=np, hashlib=hashlib, re=re,
                             StratifiedGroupKFold=StratifiedGroupKFold, SEED=42,
                             BASE_DIR=str(base), classes=["NORMAL", "PNEUMONIA"],
                             X_train=X, y_train=y)
            exec(compile(code, "notebook-grouping", "exec"), namespace)
            groups = namespace["groups_train"]
            self.assertEqual(groups[indexes["person1_virus_1.jpeg"]], groups[indexes["person2_virus_1.jpeg"]])
            for train, valid in namespace["group_folds"]:
                self.assertFalse(set(groups[train]) & set(groups[valid]))


if __name__ == "__main__":
    unittest.main()
