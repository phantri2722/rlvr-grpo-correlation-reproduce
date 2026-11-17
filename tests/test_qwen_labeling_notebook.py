"""Qwen notebook contract tests with fake inference; no GPU quality claim."""

import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]


class QwenLabelingChecks(unittest.TestCase):
    def setUp(self):
        self.nb = json.loads((ROOT / "notebooks/ai_labeling_qwen3_8b.ipynb").read_text(encoding="utf-8"))
        self.sources = ["".join(c["source"]) for c in self.nb["cells"]]
        self.ns = {}
        with contextlib.redirect_stdout(io.StringIO()):
            for prefix in ["from pathlib import Path", "def sha256_file", "RUBRIC ="]:
                exec(self.cell(prefix), self.ns)
        self.seeds, self.generation_calls, self.chat_calls = [], [], []
        self.response = "checking the values</think>\nFINAL_LABEL: A"
        self.output_length = 20
        outer = self

        class FakeTensor:
            shape = (1, 2)
            device = "cpu"
            def to(self, device):
                return self
            def __getitem__(self, key):
                return list(range(outer.output_length))

        class FakeTokenizer:
            pad_token_id = 0
            eos_token_id = 1
            def apply_chat_template(self, messages, **kwargs):
                outer.chat_calls.append((messages, kwargs))
                return "formatted chat"
            def __call__(self, text, **kwargs):
                return {"input_ids": FakeTensor(), "attention_mask": FakeTensor()}
            def decode(self, tokens, **kwargs):
                outer.decode_kwargs = kwargs
                return outer.response
            def batch_decode(self, tokens, **kwargs):
                return [outer.response]

        def generate(**kwargs):
            self.generation_calls.append(kwargs)
            return FakeTensor()
        self.ns.update(
            DEVICE="cpu", GPU_NAME="fixture-no-gpu", StoppingCriteria=object,
            StoppingCriteriaList=list, tokenizer=FakeTokenizer(),
            model=SimpleNamespace(generate=generate),
            torch=SimpleNamespace(__version__="fixture", bool=bool,
                                  tensor=lambda values, **kwargs: values,
                                  manual_seed=self.seeds.append,
                                  inference_mode=contextlib.nullcontext),
        )
        self.item = {"group_id": "g", "prompt_id": "p", "cid": 0,
                     "question": "What is 2+2?", "gold_answer": "4",
                     "candidate_answer": "4", "input_sha256": "fixture-fingerprint"}

    def cell(self, prefix):
        return next(s for s in self.sources if s.startswith(prefix))

    def test_notebook_is_clean_one_label_default(self):
        self.assertEqual(self.ns["MODEL_ID"], "Qwen/Qwen3-8B")
        self.assertTrue(self.ns["SMOKE_TEST"])
        self.assertTrue(self.ns["ENABLE_THINKING"])
        self.assertGreater(self.ns["MAX_NEW_TOKENS"], 16)
        self.assertEqual(len({c["id"] for c in self.nb["cells"]}), len(self.nb["cells"]))
        for i, c in enumerate(self.nb["cells"]):
            if c["cell_type"] == "code":
                self.assertIsNone(c["execution_count"])
                self.assertEqual(c["outputs"], [])
                compile("".join(c["source"]), f"qwen-cell-{i}", "exec")

    def test_parser_ignores_reasoning_and_accepts_only_final_label(self):
        parse = self.ns["parse_judgment"]
        self.assertIsNone(parse("<think>FINAL_LABEL: A\nMaybe B"))
        self.assertIsNone(parse("FINAL_LABEL: A"))  # Missing thinking closure.
        self.assertEqual(parse("<think>Candidate A? B?</think>\nFINAL_LABEL: C"), "C")
        self.assertEqual(parse("thinking</think>\nFINAL_LABEL: D<|im_end|>"), "D")
        self.assertIsNone(parse("thinking</think>\nFINAL_LABEL: A or B"))
        self.assertIsNone(parse("thinking</think>\nFINAL_LABEL: A\nFINAL_LABEL: B"))

    def test_optional_non_thinking_mode(self):
        self.ns["ENABLE_THINKING"] = False
        self.assertEqual(self.ns["parse_judgment"]("FINAL_LABEL: B"), "B")
        self.assertEqual(self.ns["parse_judgment"](" A"), "A")

    def test_stopper_does_not_stop_inside_reasoning(self):
        class Tokens:
            device = "cpu"
            def __getitem__(self, key):
                return []
        stop = self.ns["make_verdict_stopper"](201)[0]
        self.response = "<think>FINAL_LABEL: B\nI should check this."
        self.assertEqual(stop(Tokens(), None), [False])
        self.response = "checking</think>\nFINAL_LABEL: B"
        self.assertEqual(stop(Tokens(), None), [True])

    def test_seed_is_per_completion_not_run_order(self):
        seed = self.ns["completion_seed"](self.item)
        other = {**self.item, "input_sha256": "another-fingerprint"}
        self.assertNotEqual(seed, self.ns["completion_seed"](other))
        self.assertEqual(seed, self.ns["completion_seed"](self.item))

    def test_judge_uses_chat_sampling_and_preserves_thinking_tags(self):
        result = self.ns["judge_one"](self.item)
        self.assertEqual(result["correctness"], 1)
        self.assertEqual(result["final_answer_text"], "FINAL_LABEL: A")
        self.assertTrue(self.chat_calls[0][1]["enable_thinking"])
        self.assertTrue(self.generation_calls[0]["do_sample"])
        self.assertEqual(self.generation_calls[0]["temperature"], .6)
        self.assertFalse(self.decode_kwargs["skip_special_tokens"])
        self.assertEqual(result["generation_seed"], self.seeds[0])

    def test_unfinished_reasoning_remains_unresolved(self):
        self.response = "<think>Maybe A. I must check FINAL_LABEL: A"
        self.output_length = self.ns["MAX_NEW_TOKENS"]
        result = self.ns["judge_one"](self.item)
        self.assertIsNone(result["correctness"])
        self.assertEqual(result["status"], "reasoning_incomplete")
        self.assertTrue(result["hit_generation_limit"])

    def test_single_label_checkpoint_and_csv_with_fake_judge(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as temp:
            base = Path(temp).resolve()
            assert base.is_relative_to(ROOT)
            source = base / "rollouts.jsonl"
            source.write_text(json.dumps({"group_id":"g", "prompt_id":"p",
                "question":"What is 2+2?", "gt_answer":"4",
                "completions":[{"cid":i,"raw_answer":"4"} for i in range(8)]})+"\n")
            self.ns["RUN_DIR"] = base / "run"
            calls = []
            def judge(item):
                self.assertNotIn("verdicts", item)
                calls.append(item)
                return {**self.ns["interpret_judgment"]("thinking</think>\nFINAL_LABEL: C"),
                        "judge_response":"thinking</think>\nFINAL_LABEL: C"}
            with contextlib.redirect_stdout(io.StringIO()):
                self.ns["run_labeling"]([source], judge, {"model_revision":"fixture-qwen"})
                self.ns["run_labeling"]([source], judge, {"model_revision":"fixture-qwen"})
            self.assertEqual(len(calls), 1)
            with (base / "run/correctness_labels.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["correctness"], "0")
            self.assertTrue((base / "run/group_coverage.csv").exists())


if __name__ == "__main__":
    unittest.main()
