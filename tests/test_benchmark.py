import io
import unittest
import zipfile
from benchmark import folds, load
from medical_assistant import evaluate, gini


class BenchmarkTests(unittest.TestCase):
    def test_group_integrity(self):
        rows = [{'a': i % 8} for i in range(32)]
        parts = folds(rows)
        self.assertEqual(parts, folds(rows))
        self.assertEqual(sorted(sum(parts, [])), list(range(32)))
        for key in range(8):
            self.assertEqual(sum(any(rows[i]['a'] == key for i in part)
                                 for part in parts), 1)

    def test_metrics_and_impurity(self):
        self.assertEqual(gini(['a','a','b','b']), .5)
        report = evaluate(['a','a','b'], ['a','b','b'])
        self.assertEqual(report['accuracy'], .6667)
        self.assertEqual(report['confusion_matrix']['values'], [[1,1],[0,1]])

    def test_unknown_archive_fails_closed(self):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, 'w') as z:
            z.writestr('dermatology.data', b'invalid')
        with self.assertRaisesRegex(ValueError, 'version'):
            load(stream.getvalue())
