from pathlib import Path
import csv
import gzip
import importlib.util
import os
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("w3_eval", ROOT / "src/w3/eval.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class EvaluationProfilesTest(unittest.TestCase):
    def test_published_scores_match_campaign_index(self):
        with (runner.ARTIFACTS / "w3-task-outcomes/index.csv").open(newline="") as stream:
            expected = {row["run"]: row for row in csv.DictReader(stream)}
        profiles = [p for p in runner.profiles().values() if p["run"]]
        self.assertCountEqual([p["run"] for p in profiles], expected.keys())
        for profile in profiles:
            with self.subTest(run=profile["run"]):
                row = expected[profile["run"]]
                score = runner.score(profile)
                for field, column in (("arrivals", "arrivals"), ("answered", "answered"),
                                      ("correct", "correct_final_sql")):
                    self.assertEqual(score[field], int(row[column]))

    def test_unmeasured_variant_cannot_inherit_evidence(self):
        variants = runner.profiles()
        self.assertIsNone(variants["qwen14-r8"]["run"])
        self.assertEqual(variants["qwen14-r8"]["model"], variants["qwen14"]["model"])

    def test_pilot_preflight_uses_bundled_records_without_upstream_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stage = root / "w3-router"
            for relative in (
                "w3-router/cpu-router/env/bin/python", "w3-router/cpu-router/versions.txt",
                "w3-router/cpu-router/model/onnx/model.onnx", "w3-router/cpu-router/model/REVISION",
                "w3-router/cpu-router/model/tokenizer.json", "envs/dbkv-env/bin/vllm",
                "w3-router/agent/run_w.py", "w3-router/agent/tools_duckdb.py", "model/config.json",
                "briefs/brief_tpch_compact.txt", "briefs/brief_tpcds_compact.txt",
                "db/tpch/tpch_sf10.duckdb", "db/tpch/tpch_sf100.duckdb", "db/tpcds/tpcds_sf10.duckdb",
            ):
                file = root / relative
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("fixture", encoding="utf-8")
            (stage / "agent-model.path").write_text(str(root / "model"), encoding="utf-8")
            settings = {"SCRATCH": str(root), "W3_DATA": str(root / "briefs"), "W3_DB_ROOT": str(root / "db")}
            with patch.dict(os.environ, settings, clear=True):
                env = runner.environment("preformat", runner.profiles()["preformat"], root)
            bundle = runner.ARTIFACTS / "w3-repeat-and-fewshot/published/pilot-original.jsonl.gz"
            self.assertEqual(env["W3_N"], "1000")
            self.assertEqual(Path(env["W3_STREAM"]).read_bytes(), gzip.decompress(bundle.read_bytes()))
