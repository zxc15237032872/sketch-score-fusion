"""Audit the real data transformation without training or releasing the dataset."""
import csv
from pathlib import Path
import tempfile
import unittest

from text_scope_revision import build_revision, read_rows, validate_revision


class TextScopeTests(unittest.TestCase):
    def test_scores_labels_positive_answers_and_source_are_preserved(self):
        source = Path(__file__).parent.parent / 'csv_data/005sketch_stage1_per_defect_train_002.csv'
        if not source.is_file():
            self.skipTest('private source data not installed')
        original = source.read_bytes()
        with tempfile.TemporaryDirectory() as temporary:
            target, audit = Path(temporary) / '003.csv', Path(temporary) / 'audit.json'
            report = build_revision(source, target, audit)
            self.assertEqual(report['changed_negative_rows'], 19707)
            self.assertEqual(report['positive_rows_unchanged'], 13768)
            self.assertEqual(report['target_sha256'], '4b0434e6415cab7af8d4da15e36c7112b09c278869ba316d73dac98ceb288161')
            build_revision(source, target, audit)
            fields, rows = read_rows(target)
            for field in ('has_defect', 'target_text'):
                altered = [dict(r) for r in rows]
                index = next(i for i, row in enumerate(rows) if row['has_defect'] == '1')
                altered[index][field] = 'tampered'
                with target.open('w', encoding='utf-8-sig', newline='') as handle:
                    writer = csv.DictWriter(handle, fields); writer.writeheader(); writer.writerows(altered)
                with self.assertRaises(ValueError):
                    validate_revision(source, target)
            with self.assertRaises(ValueError):
                build_revision(source, source, audit)
        self.assertEqual(source.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
