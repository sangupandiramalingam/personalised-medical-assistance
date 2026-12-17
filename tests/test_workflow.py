import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from generate_sample_data import generate
from medical_assistant import FEATURES, chat, load_data, predict, train


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)

    def test_non_numeric_input(self):
        path = self.base / "invalid.csv"
        path.write_text(",".join(FEATURES + ["condition"]) + "\nwrong," + "0," * 12 + "A")
        with self.assertRaisesRegex(ValueError, "fever"):
            load_data(path)

    def test_training_and_prediction(self):
        base = self.base
        dataset = base / "test_patients.csv"
        model = base / "test_model.json"
        report_file = base / "test_evaluation.json"
        try:
            generate(dataset, rows_per_class=30)
            X, y, cleaning = load_data(dataset)
            self.assertEqual(len(X), len(y))
            self.assertGreater(cleaning["duplicates_removed"], 0)
            self.assertGreater(cleaning["missing_symptom_values"], 0)
            report = train(dataset, model, report_file)
            self.assertTrue(model.exists())
            self.assertTrue(report_file.exists())
            self.assertGreaterEqual(report["accuracy"], 0)
            self.assertLessEqual(report["accuracy"], 1)
            steps = []
            answer = predict({name: 0 for name in FEATURES}, model, path=steps)
            self.assertTrue(steps)
            self.assertTrue(all(k in FEATURES and value == 0 for k,value in steps))
            self.assertIn(answer, report["confusion_matrix"]["labels"])
        finally:
            for path in (dataset, model, report_file):
                path.unlink(missing_ok=True)

    def test_invalid_symptom_value_is_rejected(self):
        path = self.base / "test_bad.csv"
        try:
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=FEATURES + ["condition"])
                writer.writeheader()
                for label in ("A", "B"):
                    for index in range(2):
                        row = {name: 0 for name in FEATURES}
                        row["fever"] = 2 if index == 0 else 1
                        row["condition"] = label
                        writer.writerow(row)
            with self.assertRaisesRegex(ValueError, "fever"):
                load_data(path)
        finally:
            path.unlink(missing_ok=True)

    def test_emergency_answer_skips_prediction(self):
        with patch("builtins.input", side_effect=["y"]), \
             patch("medical_assistant.predict") as mocked_predict, \
             patch("builtins.print") as mocked_print:
            model = self.base / "model.json"
            model.touch()
            chat(model)
        mocked_predict.assert_not_called()
        self.assertTrue(any("emergency" in str(call).lower()
                            for call in mocked_print.call_args_list))


if __name__ == "__main__":
    unittest.main()
