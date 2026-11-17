"""Validate notebook analysis and IO with known labels; does not run a GPU model."""

import ast
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


class JudgeValidationChecks(unittest.TestCase):
    def setUp(self):
        self.nb = json.loads((ROOT / "notebooks/judge_validation.ipynb").read_text(encoding="utf-8"))
        self.sources = ["".join(c["source"]) for c in self.nb["cells"]]
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.base = Path(self.temp.name).resolve()
        assert self.base.is_relative_to(ROOT)
        self.ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(self.cell("from pathlib import Path"), self.ns)
            exec(self.cell("def sha256_file"), self.ns)
            exec(self.cell("def icc_counts"), self.ns)
        runner_source = self.cell("PROTOCOL =")
        runner = next(node for node in ast.parse(runner_source).body
                      if isinstance(node, ast.FunctionDef) and node.name == "run_validation")
        exec(ast.get_source_segment(runner_source, runner), self.ns)
        self.ns.update(RUN_DIR=self.base / "run", N_BOOT=40, GPU_NAME="fixture-no-gpu",
                       DATA_SHA256="fixture-data", torch=SimpleNamespace(__version__="fixture"))
        self.protocol = {"model_revision": "fixture-model"}
        self.cases = []
        for i in range(20):
            for cid in range(8):
                h = cid % 2
                verdict = h ^ int(cid < i % 9)
                self.cases.append({
                    "group_id": f"g{i:02d}", "prompt_id": f"p{i}", "cid": cid,
                    "question": "What is 1+1?", "gt_answer": "2", "raw_answer": "2" if h else "3",
                    "primary_cat": "small_numeric", "human_label": h,
                    "verdicts": {name: None if name == "numeric" and i == 0 else verdict
                                 for name in self.ns["VERIFIERS"]},
                })

    def tearDown(self):
        assert self.base.is_relative_to(ROOT)
        self.temp.cleanup()

    def cell(self, prefix):
        return next(s for s in self.sources if s.startswith(prefix))

    def records(self):
        return {(c["group_id"], c["cid"]): {
            "correctness": c["human_label"], "judge_label": "A" if c["human_label"] else "B",
            "status": "labeled",
        } for c in self.cases}

    def test_schema_and_exact_rubric_reuse(self):
        parent = json.loads((ROOT / "notebooks/ai_labeling.ipynb").read_text(encoding="utf-8"))
        parent_rubric = next("".join(c["source"]) for c in parent["cells"]
                             if "".join(c["source"]).startswith("RUBRIC ="))
        ours = self.cell("RUBRIC =")
        self.assertEqual(ast.literal_eval(ast.parse(parent_rubric).body[0].value),
                         ast.literal_eval(ast.parse(ours).body[0].value))
        self.assertEqual(len({c["id"] for c in self.nb["cells"]}), len(self.nb["cells"]))
        for i, c in enumerate(self.nb["cells"]):
            if c["cell_type"] == "code":
                self.assertFalse(c["outputs"])
                self.assertIsNone(c["execution_count"])
                compile("".join(c["source"]), f"validation-cell-{i}", "exec")
        self.assertEqual(self.ns["MAX_GROUPS"], 10)

    def test_model_inputs_never_include_human_or_verdicts(self):
        item = self.ns["model_item"](self.cases[0])
        self.assertEqual(set(item), {"group_id", "prompt_id", "cid", "question",
                                     "gold_answer", "candidate_answer", "input_sha256"})
        self.assertNotIn("human_label", item)
        self.assertNotIn("verdicts", item)

    def test_identical_references_have_zero_paired_distortion(self):
        report, _ = self.ns["evaluate"](self.cases, self.records())
        self.assertEqual(report["accuracy"]["accuracy_when_known"], 1)
        self.assertEqual(report["accuracy"]["coverage"], 1)
        self.assertIsNone(report["judge_error_icc"]["icc"])
        self.assertEqual(report["judge_error_icc"]["status"], "undefined_zero_variance")
        for row in report["verifier_distortion"].values():
            self.assertEqual(row["paired"]["delta_ai_minus_human"], 0)
            self.assertEqual(row["paired"]["delta_ci95"], [0, 0])
        self.assertEqual(report["verifier_distortion"]["numeric"]["paired"]["n_groups"], 19)

    def test_uncertainty_changes_coverage_not_error_count(self):
        records = self.records()
        records["g01", 0].update(correctness=None, judge_label="D", status="needs_review")
        report, _ = self.ns["evaluate"](self.cases, records)
        self.assertEqual(report["accuracy"]["unresolved"], 1)
        self.assertEqual(report["accuracy"]["fp"], 0)
        self.assertEqual(report["accuracy"]["fn"], 0)
        row = report["verifier_distortion"]["strict"]
        self.assertEqual(row["human_only_all_eligible"]["n_groups"], 20)
        self.assertEqual(row["paired"]["n_groups"], 19)
        self.assertEqual(row["paired"]["delta_ai_minus_human"], 0)

    def test_nonzero_paired_shift_and_undefined_reporting(self):
        paired = self.ns["paired_icc"]([0, 8] * 10, [4] * 20)
        self.assertAlmostEqual(paired["human_reference_icc"], 1)
        self.assertAlmostEqual(paired["ai_reference_icc"], -1 / 7)
        self.assertAlmostEqual(paired["delta_ai_minus_human"], -8 / 7)
        self.assertEqual(paired["paired_bootstrap_defined"] + paired["paired_bootstrap_undefined"], 40)
        self.assertEqual(self.ns["paired_icc"]([0] * 6, [1] * 6)["status"], "insufficient_groups")
        with self.assertRaises(ValueError):
            self.ns["paired_icc"]([0] * 20, [1] * 19)

    def test_real_author_csv_selection_and_eligibility(self):
        path = ROOT / "author_results/data/gold/gold_set_1p5b_manual_labeled.csv"
        full, summary = self.ns["load_validation_cases"](path, "complete_groups", None, 7)
        self.assertEqual(summary["human_labeled_rows"], 5556)
        self.assertEqual(len(full), 576)
        self.assertEqual(summary["complete_human_groups"], 72)
        report, _ = self.ns["evaluate"](full, {
            (c["group_id"], c["cid"]): {"correctness": c["human_label"], "status": "labeled"}
            for c in full
        })
        self.assertEqual(report["verifier_distortion"]["numeric"]["human_only_all_eligible"]["n_groups"], 6)
        self.assertEqual(report["verifier_distortion"]["flex"]["human_only_all_eligible"]["n_groups"], 7)
        pilot, _ = self.ns["load_validation_cases"](path, "complete_groups", 10, 7)
        self.assertEqual(len(pilot), 80)
        repeat, _ = self.ns["load_validation_cases"](path, "complete_groups", 10, 7)
        self.assertEqual(pilot, repeat)

    def test_checkpoint_resume_and_report_export_with_fake_judge(self):
        calls = []
        def judge(item):
            self.assertNotIn("human_label", item)
            self.assertNotIn("verdicts", item)
            calls.append(item)
            correctness = int(item["candidate_answer"] == "2")
            return {"correctness": correctness, "judge_label": "A" if correctness else "B", "status": "labeled"}
        with contextlib.redirect_stdout(io.StringIO()):
            records = self.ns["run_validation"](self.cases, judge, self.protocol)
            self.ns["run_validation"](self.cases, judge, self.protocol)
        self.assertEqual(len(calls), 160)
        self.ns.update(CASES=self.cases, RECORDS=records, DATA_SUMMARY={"fixture": True})
        with contextlib.redirect_stdout(io.StringIO()):
            exec(self.cell("REPORT, JOINED ="), self.ns)
        out = self.base / "run"
        report = json.loads((out / "validation_report.json").read_text())
        self.assertEqual(report["accuracy"]["accuracy_when_known"], 1)
        with (out / "review_cases.csv").open(newline="") as f:
            self.assertEqual(list(csv.DictReader(f)), [])
        self.assertTrue((out / "results.md").exists())
        self.assertTrue((out / "icc_distortion.csv").exists())


if __name__ == "__main__":
    unittest.main()
