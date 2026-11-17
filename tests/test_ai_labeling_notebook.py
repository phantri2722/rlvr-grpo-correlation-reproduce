"""Exercise notebook IO/control flow with a fake judge; no GPU inference is claimed."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "ai_labeling.ipynb"


class NotebookChecks(unittest.TestCase):
    def setUp(self):
        self.nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.sources = ["".join(c["source"]) for c in self.nb["cells"]]
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.base = Path(self.temp.name).resolve()
        assert self.base.is_relative_to(ROOT)
        self.ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(self.cell("from pathlib import Path"), self.ns)
            exec(self.cell("def sha256_file"), self.ns)
            exec(self.cell("RUBRIC ="), self.ns)
        self.defaults = {key: self.ns[key] for key in ("SMOKE_TEST", "MAX_GROUPS", "PART_NAME")}
        self.ns.update(RUN_DIR=self.base / "run", GPU_NAME="test-no-gpu",
                       torch=SimpleNamespace(__version__="test"),
                       SMOKE_TEST=True, MAX_GROUPS=None)
        self.protocol = {"model_revision": "fixture-only"}
        self.input = self.base / "rollouts.jsonl"
        with self.input.open("w", encoding="utf-8") as f:
            for i in range(20):
                f.write(json.dumps({"group_id": f"group-{i}", "prompt_id": f"p-{i}",
                                    "question": "What is 1+1?", "gt_answer": "2",
                                    "completions": [{"cid": cid, "raw_answer": "2"} for cid in range(8)]}) + "\n")

    def tearDown(self):
        assert self.base.is_relative_to(ROOT)
        self.temp.cleanup()

    def cell(self, prefix):
        return next(s for s in self.sources if s.startswith(prefix))

    def run_quiet(self, judge):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.ns["run_labeling"]([self.input], judge, self.protocol)

    def test_notebook_schema_and_code(self):
        self.assertEqual(self.nb["nbformat"], 4)
        self.assertEqual(len({c["id"] for c in self.nb["cells"]}), len(self.nb["cells"]))
        for i, c in enumerate(self.nb["cells"]):
            if c["cell_type"] == "code":
                self.assertIsNone(c["execution_count"])
                self.assertEqual(c["outputs"], [])
                compile("".join(c["source"]), f"notebook-cell-{i}", "exec")
        self.assertFalse(self.defaults["SMOKE_TEST"])
        self.assertEqual(self.defaults["MAX_GROUPS"], 10)
        self.assertEqual(self.defaults["PART_NAME"], "part_00_10_groups_v3")

    def test_one_label_then_resume_without_regeneration(self):
        calls = []
        def judge(item):
            calls.append(item)
            self.assertNotIn("verdicts", item)
            return {"correctness": 1, "judge_label": "A", "status": "labeled", "judge_response": "A"}
        records = self.run_quiet(judge)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(records), 1)
        self.run_quiet(judge)
        self.assertEqual(len(calls), 1)
        with (self.base / "run/correctness_labels.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["correctness"], "1")
        self.assertEqual(rows[0]["cid"], "0")

    def test_unresolved_exports_blank(self):
        records = self.run_quiet(lambda _: {"correctness": None, "judge_label": "D", "status": "needs_review", "judge_response": "D"})
        self.assertIsNone(next(iter(records.values()))["correctness"])
        with (self.base / "run/correctness_labels.csv").open(newline="") as f:
            self.assertEqual(next(csv.DictReader(f))["correctness"], "")

    def test_worker_partition_keeps_whole_groups(self):
        self.ns["NUM_WORKERS"] = 6
        owners = {}
        for worker in range(6):
            self.ns["WORKER_ID"] = worker
            counts = {}
            for item in self.ns["iter_candidates"]([self.input]):
                gid = item["group_id"]
                counts.setdefault(gid, set()).add(item["cid"])
            for gid, ids in counts.items():
                self.assertNotIn(gid, owners)
                owners[gid] = worker
                self.assertEqual(ids, set(range(8)))
        self.assertEqual(len(owners), 20)

    def test_protocol_change_blocks_resume(self):
        self.run_quiet(lambda _: {"correctness": 1, "judge_label": "A", "status": "labeled", "judge_response": "A"})
        self.protocol["model_revision"] = "different-checkpoint"
        with self.assertRaisesRegex(ValueError, "Inputs/settings changed"):
            self.run_quiet(lambda _: self.fail("Changed protocol must not generate"))

    def test_production_pilot_keeps_eight_completions(self):
        self.ns.update(SMOKE_TEST=False, MAX_GROUPS=1)
        records = self.run_quiet(lambda _: {"correctness": 1, "judge_label": "A", "status": "labeled", "judge_response": "A"})
        self.assertEqual(len(records), 8)
        self.assertEqual({cid for _, cid in records}, set(range(8)))

    def test_parser_does_not_guess_from_explanations(self):
        parse = self.ns["parse_judgment"]
        self.assertEqual(parse(" A\n"), "A")
        self.assertEqual(parse(r"\boxed{B}"), "B")
        self.assertEqual(parse("C"), "C")
        self.assertEqual(parse("D"), "D")
        self.assertIsNone(parse("Maybe A or B"))

    def test_four_way_label_mapping(self):
        interpret = self.ns["interpret_judgment"]
        for label, expected, category in [("A", 1, "correct"), ("B", 0, "incorrect"),
                                          ("C", 0, "invalid"), ("D", None, "uncertain")]:
            row = interpret(label)
            self.assertEqual(row["correctness"], expected)
            self.assertEqual(row["label_category"], category)
        self.assertIsNone(interpret("Maybe A or B")["correctness"])
        self.assertEqual(interpret("Maybe A or B")["status"], "parse_failure")

    def test_mixed_labels_export_binary_and_group_coverage(self):
        self.ns.update(SMOKE_TEST=False, MAX_GROUPS=1)
        def judge(item):
            label = "ABCD"[item["cid"] % 4]
            return {**self.ns["interpret_judgment"](label), "judge_response": label}
        records = self.run_quiet(judge)
        with (self.base / "run/correctness_labels.csv").open(newline="") as f:
            labels = list(csv.DictReader(f))
        self.assertEqual([r["correctness"] for r in labels], ["1", "0", "0", "", "1", "0", "0", ""])
        summary = json.loads((self.base / "run/summary.json").read_text())
        self.assertEqual(summary["fully_processed_eight_completion_groups"], 1)
        self.assertEqual(summary["fully_labeled_eight_completion_groups"], 0)
        self.assertEqual(summary["groups_with_at_least_two_known_labels"], 1)
        self.assertEqual(summary["known_labels_per_group_histogram"], {"6": 1})
        self.assertEqual(summary["binary_label_counts"], {"correct": 2, "incorrect_including_invalid": 4, "unresolved": 2})
        with (self.base / "run/group_coverage.csv").open(newline="") as f:
            coverage = list(csv.DictReader(f))
        self.assertEqual(coverage[0]["known_labels"], "6")
        self.assertEqual(coverage[0]["unresolved_labels"], "2")
        self.assertEqual(len(records), 8)

    def test_all_invalid_group_has_eight_known_labels(self):
        self.ns.update(SMOKE_TEST=False, MAX_GROUPS=1)
        self.run_quiet(lambda _: {**self.ns["interpret_judgment"]("C"), "judge_response": "C"})
        summary = json.loads((self.base / "run/summary.json").read_text())
        self.assertEqual(summary["fully_labeled_eight_completion_groups"], 1)
        self.assertEqual(summary["binary_label_counts"]["incorrect_including_invalid"], 8)

    def test_all_uncertain_group_is_not_lost_from_coverage(self):
        self.ns.update(SMOKE_TEST=False, MAX_GROUPS=1)
        self.run_quiet(lambda _: {**self.ns["interpret_judgment"]("D"), "judge_response": "D"})
        summary = json.loads((self.base / "run/summary.json").read_text())
        self.assertEqual(summary["fully_labeled_eight_completion_groups"], 0)
        self.assertEqual(summary["fully_processed_groups_requiring_review"], 1)
        self.assertEqual(summary["known_labels_per_group_histogram"], {"0": 1})

    def test_real_label_with_following_explanation(self):
        response = " B\n\nThe question asks whether every field \\(\\mathbb{K}\\)"
        self.assertEqual(self.ns["parse_judgment"](response), "B")
        self.assertEqual(self.ns["parse_judgment"]("A\nExplanation follows"), "A")
        self.assertIsNone(self.ns["parse_judgment"]("A or B"))

    def test_generation_stops_when_first_verdict_is_complete(self):
        self.ns.update(
            StoppingCriteria=object, StoppingCriteriaList=list,
            tokenizer=SimpleNamespace(batch_decode=lambda ids, **_: ids),
            torch=SimpleNamespace(tensor=lambda values, **_: values, bool=bool),
        )
        class FakeTokens:
            device = "cpu"
            def __init__(self, responses):
                self.responses = responses
            def __getitem__(self, key):
                return self.responses
        stop = self.ns["make_verdict_stopper"](201)[0]
        self.assertEqual(stop(FakeTokens([" B"]), None), [True])
        self.assertEqual(stop(FakeTokens([" C"]), None), [True])
        self.assertEqual(stop(FakeTokens([" D"]), None), [True])
        self.assertEqual(stop(FakeTokens([" "]), None), [False])
        self.assertEqual(stop(FakeTokens(["Maybe A or B"]), None), [False])

    def test_merge_rejects_overlapping_parts(self):
        self.run_quiet(lambda _: {"correctness": 1, "judge_label": "A", "status": "labeled", "judge_response": "A"})
        merge_dir = self.base / "merge"
        merge_dir.mkdir()
        saved = (self.base / "run/judgments.jsonl").read_text()
        (merge_dir / "part_0.jsonl").write_text(saved)
        (merge_dir / "part_1.jsonl").write_text(saved)
        self.ns["MERGE_DIR"] = merge_dir
        merge_body = self.cell("MERGE_DIR =").split("\n", 1)[1]
        with self.assertRaisesRegex(ValueError, "Overlapping worker outputs"):
            exec(merge_body, self.ns)

    def test_merge_keeps_unresolved_labels_blank(self):
        merge_dir = self.base / "merge"
        merge_dir.mkdir()
        for i, value in enumerate((1, None)):
            row = {"group_id": f"g{i}", "cid": 0, "correctness": value, "protocol_sha256": "same"}
            (merge_dir / f"part_{i}.jsonl").write_text(json.dumps(row)+"\n")
        self.ns["MERGE_DIR"] = merge_dir
        merge_body = self.cell("MERGE_DIR =").split("\n", 1)[1]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(merge_body, self.ns)
        with (merge_dir / "correctness_labels_merged.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["correctness"] for r in rows], ["1", ""])


if __name__ == "__main__":
    unittest.main()
