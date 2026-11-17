# rlvr-grpo-correlation-reproduce

CPU-only within-group verifier-disagreement correlation experiment. Existing
rollouts are scored under strict, loose, numeric, and flex; no advantages,
router, training, or model-based verification are run.

For GPU-based reference labeling on Colab/Kaggle, import
[`notebooks/ai_labeling.ipynb`](notebooks/ai_labeling.ipynb). Edit `DATA_PATH`
and `OUTPUT_DIR` near the top. The v3 default `SMOKE_TEST = False` and
`MAX_GROUPS = 10` judges 10 complete groups (80 completions) with
CompassVerifier-3B. Set `SMOKE_TEST = True` for a one-label test. After checking the pilot, use distinct
`PART_NAME` values for manually assigned non-overlapping input shards and
set `MAX_GROUPS = None`. Checkpoint JSONL and CSV outputs support resumption;
keep them on persistent storage or save/download them before sessions end.
The optional merge cell rejects overlapping parts and mixed labeling protocols.
The model does not see rule-verifier verdicts. The v3 rubric distinguishes
A (correct, 1), B (incorrect, 0), C (definitely invalid/incomplete final
answer, 0), and D (genuinely uncertain, blank). Technical failures remain blank.
Do not remap old C labels, which combined invalidity and uncertainty; rerun
under a fresh v3 part name. `group_coverage.csv` and `summary.json` report
complete, partially known, and entirely unresolved groups.
These are model-reference labels, whose accuracy must be assessed independently.

An alternative reasoning judge is available in
[`notebooks/ai_labeling_qwen3_8b.ipynb`](notebooks/ai_labeling_qwen3_8b.ipynb).
It uses Qwen3-8B with 4-bit NF4 weights, float16 computation, batch size 1,
the Qwen chat template, and a bounded thinking budget. The default is one
completion (`SMOKE_TEST = True`); switch to False for the 10-group pilot.
Only a verdict after the thinking block is accepted. Unfinished reasoning
stays unresolved. Seeds are assigned per input for reproducible partitioning
and resume, and the resolved checkpoint, quantization, sampling, and parser
settings are recorded. Keep its output separate from CompassVerifier's and
validate the exact quantized judge before full labeling. GPU memory fit and
throughput must be confirmed in the execution smoke test; a more capable model
does not fix inconsistencies in the author human-label benchmark.

To assess that reference quality before full labeling, import
[`notebooks/judge_validation.ipynb`](notebooks/judge_validation.ipynb).
It embeds the exact v3 judge and can download the pinned author's human CSV.
The default is 10 complete human-labeled groups (80 answers). It reports
AI-versus-human accuracy and coverage, the ICC of the judge's own mistakes,
and paired differences between each verifier's human-reference and AI-reference
error ICC on identical groups. Undefined bootstrap draws and insufficient
group counts are explicit. For all 72 complete groups, set `MAX_GROUPS = None`
and use a fresh run name; a separate `DATA_SCOPE = "all_traces"` run supports
broader accuracy evaluation on 5,556 answers. Only 6 numeric-eligible and 7
flex-eligible complete groups exist in that CSV, below the default ICC guardrail.
This selected benchmark does not replace a later validation sample from our
own generated corpus. Do not tune repeatedly on it and claim held-out accuracy.

For our own experiment, compute one ICC for each verifier's accept/reject
judgments using the already saved verdicts:

```powershell
python -B src/verifier_icc.py --verdicts outputs/correlation_full/verdicts --out_dir outputs/verifier_judgment_icc --n_boot 400 --seed 7
```

This produces four separate ICCs (strict, loose, numeric, flex), category
results, applicability/exclusion counts, bootstrap defined/undefined counts,
and a common-support comparison using the same eligible groups for all four.
Each included group retains all eight completions. A verifier's `null` verdict
is missing, not an incorrect answer. No verifier pairs or fallback references
are used in this calculator.

These are **judgment ICCs**, not error ICCs: shared prompt difficulty and actual
answer correctness can create correlated judgments even for a perfect
verifier. Inverting all accept/reject verdicts does not change ICC, so calling
rejections "errors" does not solve that distinction.

The same calculator supports actual error ICCs when independent per-completion
correctness labels are available:

```powershell
python -B src/verifier_icc.py --verdicts outputs/correlation_full/verdicts --labels correctness_labels.csv --out_dir outputs/verifier_error_icc --n_boot 400 --seed 7
```

The label CSV needs `group_id,cid,correctness`, with correctness `1` for a
mathematically correct candidate and `0` for an incorrect candidate. Blank or
missing labels remain unknown; error-mode eligibility requires all eight
labels in a group. Labels must come from an independent correctness assessment,
not one of the four verdicts under study. A prompt's gold answer string alone
is not such a per-completion correctness label. Error-mode results describe
error relative to the supplied labels and their quality. These results also
remain marginal across prompts, rather than controlling prompt difficulty.

```powershell
python -B -m unittest discover -s tests -v
```

The remainder describes the separate reproduction of the author's published
disagreement-proxy results.

Run the full experiment from the repository root (Python 3.11+, standard
library only):

```powershell
python -B src/run_correlation.py --sample_groups 0 --seed 7 --n_boot 400 --out_dir outputs/correlation_full
python -B src/compare_correlation.py --run_dir outputs/correlation_full --author_dir author_results
```

Use a new or empty output directory for each run. The runner samples whole
groups uniformly without replacement across sorted rollout shards, validates
eight unique completion IDs per group, and retains all completion text and
metadata. It preserves the existing verifier definitions.

Outputs include the sampled groups, all four verdicts per completion, JSON and
Markdown correlation reports, category CSV, stage logs, validation results, and
a manifest containing input/code hashes, sampling seed, and source counts.
The analysis uses a 400-resample **group** bootstrap and reports category ICCs
only for categories with at least 100 groups; categories below that threshold
remain visible with their counts. Constant indicator strata have undefined ICC.

The indicator follows the released pilot implementation: `strict != flex`
when flex applies to every completion in the group, otherwise `strict != loose`
for the entire group. A group's category is its most frequent completion
primary category, with ties resolved by first occurrence. Reports identify this
as a **disagreement proxy**, not adjudicated verifier error. The author's saved
gate JSON contains the proxy ICC and interval that round to the paper's
headline numbers, providing a direct published benchmark. Correlation is marginal
across prompts and does not isolate prompt difficulty or format as a cause.
Negative ICCs are retained; the inherited effective-size calculation caps the
effective size at the nominal group size for negative ICCs.

The three pilot thresholds are diagnostics; failure is saved as a result and
does not discard groups or prevent the correlation report. Gate 1 concerns the
training signal and is not a prerequisite for estimating correlation.

The six supplementary pairwise disagreement analyses include numeric and use
only groups where both compared verifiers apply to all eight completions.
`pairwise.json` records pooled and category estimates plus per-verifier
applicability and acceptance. Applicability populations differ across pairs;
these ICCs are not accuracy rankings or four adjudicated-error ICCs.

For a small run, replace `--sample_groups 0` with `--sample_groups 2000` and
use a new output directory. Full runs retain rollout records in memory;
allow several GB of RAM. The requested smoke output directories and temporary
statistical test file were removed after their checks passed.
