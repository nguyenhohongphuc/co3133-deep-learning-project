"""Kiểm tra src/a3/engine.py: metric khớp sklearn và kết quả đã lưu, ghi file atomic, seed.

Chạy từ gốc repo: python -m unittest tests.test_a3_engine -v
Các test dùng dự đoán thật đã lưu sẽ tự bỏ qua nếu file không có trên máy.
"""
import ast
import csv
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support,
                             confusion_matrix as sk_confusion_matrix)

from src.a3.engine import (accuracy_macro_f1, classification_metrics, confusion_matrix, save_checkpoint,
                           seed_all, write_csv, write_json)

REPO = Path(__file__).resolve().parents[1]
K = 12
LABELS = list(range(K))
FUSION_TEST = REPO / "outputs/a3_fusion/concat_seed42/evaluation_best_test"
IMAGE_TEST = REPO / "results/a3_image_only/resnet50"
TEXT_RUN = REPO / "results/a3/text_only_seed42"


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def old_fusion_metrics():
    """classification_metrics của fusion tại tag a3-draft (bản trước refactor), lấy từ git."""
    source = subprocess.run(["git", "show", "a3-draft:src/a3/fusion_engine.py"], cwd=REPO,
                            capture_output=True, text=True, check=True).stdout
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == "classification_metrics")
    namespace = {"torch": torch}
    exec(compile(ast.Module([node], []), "a3-draft:fusion_engine.py", "exec"), namespace)
    return namespace["classification_metrics"]


class MetricTests(unittest.TestCase):
    def assert_matches_sklearn(self, y, p):
        m = classification_metrics(confusion_matrix(y, p, K))
        self.assertEqual(m["accuracy"], accuracy_score(y, p))
        self.assertEqual(m["macro_f1"], f1_score(y, p, labels=LABELS, average="macro", zero_division=0))
        precision, recall, f1, support = precision_recall_fscore_support(y, p, labels=LABELS, zero_division=0)
        for i, row in enumerate(m["per_class"]):
            self.assertEqual((row["precision"], row["recall"], row["f1"], row["support"]),
                             (precision[i], recall[i], f1[i], support[i]))
        self.assertEqual(m["confusion_matrix"], sk_confusion_matrix(y, p, labels=LABELS).tolist())
        self.assertEqual(m["samples"], len(y))
        return m

    def test_random_predictions_match_sklearn_bit_for_bit(self):
        rng = np.random.default_rng(0)
        for trial in range(300):
            n = int(rng.integers(30, 1200))
            y = rng.integers(0, K, n)
            p = np.where(rng.random(n) < rng.random(), y, rng.integers(0, K, n))
            if trial % 3 == 0:  # có lớp vắng mặt ở nhãn thật hoặc dự đoán
                y, p = np.minimum(y, 9), np.minimum(p, 10)
            self.assert_matches_sklearn(y.tolist(), p.tolist())

    def test_accuracy_macro_f1_matches_old_image_only_metrics(self):
        # Bản cũ (src/a3_image_only/utils.py tại a3-draft): accuracy_score + f1_score(labels=range(n),
        # average="macro", zero_division=0), đúng hai khoá.
        rng = np.random.default_rng(1)
        for _ in range(100):
            n = int(rng.integers(30, 600))
            y = rng.integers(0, K, n).tolist()
            p = np.where(rng.random(n) < 0.8, y, rng.integers(0, K, n)).tolist()
            self.assertEqual(accuracy_macro_f1(y, p, K), {
                "accuracy": float(accuracy_score(y, p)),
                "macro_f1": float(f1_score(y, p, labels=LABELS, average="macro", zero_division=0))})

    def test_absent_class_counts_as_zero_f1(self):
        cm = torch.zeros(K, K, dtype=torch.long)
        cm[0, 0], cm[1, 0], cm[1, 1] = 2, 1, 1
        m = classification_metrics(cm)
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertAlmostEqual(m["macro_f1"], (0.8 + 2 / 3) / K)
        self.assertEqual(m["per_class"][2]["f1"], 0)

    def saved_predictions(self):
        sets = {}
        if (FUSION_TEST / "predictions.csv").is_file():
            rows = read_rows(FUSION_TEST / "predictions.csv")
            stored = json.loads((FUSION_TEST / "metrics.json").read_text(encoding="utf-8"))
            sets["fusion"] = ([int(r["label"]) for r in rows], [int(r["prediction"]) for r in rows],
                              stored["accuracy"], stored["macro_f1"])
        if (IMAGE_TEST / "test_predictions.csv").is_file():
            rows = read_rows(IMAGE_TEST / "test_predictions.csv")
            stored = json.loads((IMAGE_TEST / "test_metrics.json").read_text(encoding="utf-8"))
            sets["image-only"] = ([int(r["label"]) for r in rows], [int(r["prediction"]) for r in rows],
                                  stored["accuracy"], stored["macro_f1"])
        if (TEXT_RUN / "text_logits_test.npy").is_file() and (TEXT_RUN / "ids_test.csv").is_file():
            rows = read_rows(TEXT_RUN / "ids_test.csv")
            stored = json.loads((TEXT_RUN / "result.json").read_text(encoding="utf-8"))
            logits = np.load(TEXT_RUN / "text_logits_test.npy")
            sets["text-only"] = ([int(r["label"]) for r in rows], logits.argmax(1).tolist(),
                                 stored["test_acc"], stored["test_f1"])
        if not sets:
            self.skipTest("Không có dự đoán đã lưu trên máy này")
        return sets

    def test_saved_predictions_reproduce_stored_metrics(self):
        for name, (y, p, accuracy, macro_f1) in self.saved_predictions().items():
            with self.subTest(model=name):
                m = self.assert_matches_sklearn(y, p)
                self.assertEqual((m["accuracy"], m["macro_f1"]), (accuracy, macro_f1))

    def test_saved_predictions_match_old_fusion_function(self):
        try:
            old = old_fusion_metrics()
        except (OSError, subprocess.CalledProcessError):
            self.skipTest("Cần git và tag a3-draft")
        for name, (y, p, _, _) in self.saved_predictions().items():
            with self.subTest(model=name):
                cm = confusion_matrix(y, p, K)
                new, before = classification_metrics(cm), old(cm)
                self.assertEqual({k: v for k, v in new.items() if k != "macro_f1"},
                                 {k: v for k, v in before.items() if k != "macro_f1"})
                # Cách cũ lấy trung bình bằng torch.mean: được lệch tối đa 1 bit cuối.
                self.assertLessEqual(abs(new["macro_f1"] - before["macro_f1"]), np.spacing(1.0))


class IoTests(unittest.TestCase):
    def test_write_json_is_atomic_and_keeps_unicode(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "m.json"
            write_json(path, {"tên": "Giày", "path": Path("a/b")})
            expected = {"tên": "Giày", "path": str(Path("a/b"))}  # Path ghi bằng str(), dấu / hay \ theo hệ điều hành
            self.assertEqual(path.read_text(encoding="utf-8"),
                             json.dumps(expected, indent=2, ensure_ascii=False) + "\n")
            self.assertIn('"tên": "Giày"', path.read_text(encoding="utf-8"))
            self.assertEqual([p.name for p in path.parent.iterdir()], ["m.json"])

    def test_write_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "p.csv"
            write_csv(path, [{"item_id": "B01", "label": 3}, {"item_id": "B02", "label": 4}])
            self.assertEqual(path.read_text(encoding="utf-8"), "item_id,label\nB01,3\nB02,4\n")
            write_csv(Path(folder) / "empty.csv", [])
            self.assertFalse((Path(folder) / "empty.csv").exists())

    def test_save_checkpoint_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "best.pt"
            save_checkpoint(path, {"model": {"w": torch.arange(3)}, "epoch": 2})
            state = torch.load(path, weights_only=True)
            self.assertTrue(torch.equal(state["model"]["w"], torch.arange(3)))
            self.assertEqual([p.name for p in Path(folder).iterdir()], ["best.pt"])

    def test_seed_all_is_reproducible(self):
        seed_all(7)
        a = (torch.rand(3), np.random.rand(3))
        seed_all(7)
        b = (torch.rand(3), np.random.rand(3))
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(np.array_equal(a[1], b[1]))


if __name__ == "__main__":
    unittest.main()
