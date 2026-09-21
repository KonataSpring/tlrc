"""Matrix manifest contracts, runnable without CUDA or serving packages."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

BENCHMARKS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCHMARKS))
from common.experiment_utils import case_id, validate_matrix_manifest
from common.summarize_results import summarize


class MatrixManifestTests(unittest.TestCase):
    def test_current_manifest(self):
        validate_matrix_manifest({"schema_version": 1, "cases": []})

    def test_legacy_and_invalid_versions(self):
        for version in (None, 0, 2, True, "1"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                validate_matrix_manifest({"schema_version": version, "cases": []})

    def test_source_digest_rejected_even_with_current_version(self):
        with self.assertRaises(ValueError):
            validate_matrix_manifest({"schema_version": 1, "benchmark_source_digest": "old"})

    def test_case_identity_unchanged(self):
        self.assertEqual(case_id({"x": 1}), case_id({"x": 1, "groups": ["a"]}))
        self.assertNotEqual(case_id({"x": 1}), case_id({"x": 2}))

    def test_summary_rejects_old_run_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps({"cases": []}))
            with self.assertRaises(ValueError):
                summarize(root)
            self.assertFalse((root / "summary").exists())

    def test_summary_accepts_current_empty_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps({"schema_version": 1, "cases": []}))
            summarize(root)
            self.assertTrue((root / "summary" / "method.json").exists())


if __name__ == "__main__":
    unittest.main()
