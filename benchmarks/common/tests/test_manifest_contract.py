"""Matrix manifest contracts, runnable without CUDA or serving packages."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

BENCHMARKS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BENCHMARKS))
from common.experiment_utils import case_id, validate_matrix_manifest
from common.summarize_results import summarize
from common import run_matrix


class MatrixManifestTests(unittest.TestCase):
    def test_current_manifest(self):
        validate_matrix_manifest({"schema_version": 2, "cases": []})

    def test_legacy_and_invalid_versions(self):
        for version in (None, 0, 1, 3, True, "2"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                validate_matrix_manifest({"schema_version": version, "cases": []})

    def test_source_digest_rejected_even_with_current_version(self):
        with self.assertRaises(ValueError):
            validate_matrix_manifest({"schema_version": 2, "benchmark_source_digest": "old"})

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
            (root / "manifest.json").write_text(json.dumps({"schema_version": 2, "cases": []}))
            summarize(root)
            self.assertTrue((root / "summary" / "method.json").exists())

    def test_current_representation_and_engine_commands(self):
        config = json.loads((BENCHMARKS / "configs/matrix_config.json").read_text())
        config["gpu"] = 0
        cases = run_matrix.expand(config, ["weight", "e2e"], [config["models"][0]["id"]])
        self.assertEqual({c["representation"] for c in cases if c["kind"] == "weight"}, {"raw", "tlr"})
        encoded = next(c for c in cases if c.get("scenario") == "tlrc")
        for engine in ("vllm", "sglang"):
            command = run_matrix.e2e_command({**encoded, "engine": engine}, Path("unused"), sys.executable)
            self.assertTrue(Path(command[1]).is_file())
            self.assertIn("tlrc", command)
            self.assertIn(f"benchmark_{engine}_lmcache_tlrc.py", command[1])
        config["micro"]["representations"] = ["raw", "bftc"]
        with self.assertRaises(ValueError):
            run_matrix.expand(config, ["weight"], None)

    def test_resume_current_manifest_without_launch_and_reject_old(self):
        config_path = BENCHMARKS / "configs/matrix_config.json"
        config = json.loads(config_path.read_text())
        model = config["models"][0]["id"]
        config["gpu"] = 0
        cases = run_matrix.expand(config, ["weight"], [model])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "BM_results" / "resume"
            root.mkdir(parents=True)
            (Path(tmp) / "model" / model).mkdir(parents=True)
            manifest = {"schema_version": 2, "config": config, "cases": cases,
                        "python": sys.executable, "input_file_metadata": [], "snapshot_export": None}
            for case in cases:
                directory = root / "cases" / case["case_id"]
                directory.mkdir(parents=True)
                (directory / "status.json").write_text(json.dumps({"status": "complete"}))
                (directory / "runs.csv").write_text("status\n")
            argv = ["run_matrix", "--config", str(config_path), "--groups", "weight",
                    "--models", model, "--run-id", "resume", "--resume", "--gpu", "0"]
            for version in (2, 1):
                manifest["schema_version"] = version
                (root / "manifest.json").write_text(json.dumps(manifest))
                with patch.object(run_matrix, "ROOT", Path(tmp)), patch.object(sys, "argv", argv), \
                     patch.object(run_matrix.subprocess, "Popen", side_effect=AssertionError("must not launch")):
                    if version == 2:
                        self.assertEqual(run_matrix.main(), 0)
                    else:
                        with self.assertRaises(SystemExit) as error:
                            run_matrix.main()
                        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
