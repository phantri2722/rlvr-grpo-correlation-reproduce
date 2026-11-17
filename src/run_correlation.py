"""CPU-only, reproducible group sampling -> rule verdicts -> proxy ICC report.

The measured indicator matches pilot_gate.py. It is verifier disagreement,
not adjudicated verifier error. No advantages, router, or training are run.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from collections import Counter
from collections import defaultdict
from itertools import combinations

import pilot_gate
import rule_verify


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sample_groups(files, count, seed, model):
    rng = random.Random(seed)
    sample, inputs, seen = [], [], set()
    n = 0
    for filename in files:
        h = hashlib.sha256()
        rows = 0
        with open(filename, "rb") as f:
            for line in f:
                h.update(line)
                if not line.strip():
                    continue
                g = json.loads(line)
                if model and g["model"] != model:
                    continue
                cs = g["completions"]
                if len(cs) != 8 or sorted(c["cid"] for c in cs) != list(range(8)):
                    raise ValueError(f"Incomplete or duplicate completion IDs: {g['group_id']}")
                if g["group_id"] in seen:
                    raise ValueError(f"Duplicate group: {g['group_id']}")
                seen.add(g["group_id"])
                rows += 1
                n += 1
                if count == 0 or len(sample) < count:
                    sample.append(g)
                else:
                    j = rng.randrange(n)
                    if j < count:
                        sample[j] = g
        inputs.append({"path": filename, "sha256": h.hexdigest(), "eligible_groups": rows})
    if not sample or (count and n < count):
        raise ValueError(f"Requested {count} groups but found {n}")
    sample.sort(key=lambda g: g["group_id"])
    return sample, inputs, n


def run_stage(script, arguments, log, allowed=(0,)):
    result = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name(script)),
                             *map(str, arguments)], capture_output=True, text=True,
                            encoding="utf-8")
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode not in allowed:
        raise RuntimeError(f"{script} exited {result.returncode}; see {log}")
    return result.returncode


def validate_verdicts(groups, verdict_dir, report):
    expected = {(g["group_id"], c["cid"]): (g, c)
                for g in groups for c in g["completions"]}
    seen, joined = set(), {}
    for path in verdict_dir.glob("*_verdicts.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = row["group_id"], row["cid"]
            if key in seen or key not in expected:
                raise ValueError(f"Duplicate or unexpected verdict: {key}")
            seen.add(key)
            g, c = expected[key]
            for field in ("prompt_id", "model"):
                if row[field] != g[field]:
                    raise ValueError(f"Verdict metadata mismatch: {key}, {field}")
            if row["primary_cat"] != c["primary_cat"] or row["categories"] != c["categories"]:
                raise ValueError(f"Category mismatch: {key}")
            direct = {name: fn(c["raw_answer"], g["gt_answer"])
                      for name, fn in pilot_gate.VERIFIERS.items()}
            if row["verdicts"] != direct:
                raise ValueError(f"Gate/scoring verifier mismatch: {key}")
            joined[key] = row["verdicts"]
    if seen != expected.keys():
        raise ValueError("Missing verdict rows")

    # Independent balanced ANOVA from saved verdicts, using group error counts.
    totals = []
    for g in groups:
        vs = [joined[g["group_id"], c["cid"]] for c in g["completions"]]
        ref = "flex" if all(v["flex"] is not None for v in vs) else "loose"
        totals.append(sum(v["strict"] != v[ref] for v in vs))
    m, k = len(totals), 8
    mean = sum(totals) / m
    msb = sum((s - mean) ** 2 for s in totals) / (k * (m - 1))
    msw = sum(s - s * s / k for s in totals) / (m * (k - 1))
    denominator = msb + (k - 1) * msw
    independent = (msb - msw) / denominator if denominator else None
    reported = report["preliminary_rho_cat_proxy"]
    if (independent is None) != (reported is None):
        raise ValueError("ICC definedness mismatch")
    if independent is not None and not math.isclose(independent, reported, abs_tol=0.000051):
        raise ValueError("Saved-verdict ICC does not match gate ICC")
    return {"passed": True, "unique_verdict_rows": len(seen),
            "all_four_verifiers_match_gate": True,
            "independent_saved_verdict_icc": independent}, joined


def summarize_errors(errors, n_boot, seed):
    rho, neff, k = pilot_gate.icc_binary(errors)
    ci = pilot_gate.bootstrap_icc(errors, n_boot, seed) if rho is not None else (None, None)
    total = sum(map(len, errors))
    return {"n_groups": len(errors), "n_completions": total,
            "disagreement_count": sum(map(sum, errors)),
            "disagreement_rate": sum(map(sum, errors)) / total if total else None,
            "icc": rho, "n_eff": neff, "k_bar": k,
            "ci95": None if ci[0] is None else list(ci),
            "status": "ok" if rho is not None else "undefined_or_insufficient_groups"}


def pairwise_analysis(groups, joined, n_boot, seed):
    result = {"measurement": "pairwise_verifier_disagreement_within_prompt_group",
              "eligibility": "both verifiers applicable to all eight completions; no fallback",
              "bootstrap": {"unit": "prompt_group", "resamples": n_boot, "seed": seed},
              "min_category_groups": 100, "verifiers": {}, "pairs": {}}
    for name in rule_verify.CONFIGS:
        vals = [v[name] for v in joined.values() if v[name] is not None]
        result["verifiers"][name] = {"applicable_completions": len(vals),
            "coverage": len(vals) / len(joined), "accepted_completions": sum(vals),
            "accept_rate_when_applicable": sum(vals) / len(vals) if vals else None}
    for a, b in combinations(rule_verify.CONFIGS, 2):
        errors, by_cat = [], defaultdict(list)
        for g in groups:
            vs = [joined[g["group_id"], c["cid"]] for c in g["completions"]]
            if any(v[a] is None or v[b] is None for v in vs):
                continue
            e = [int(v[a] != v[b]) for v in vs]
            errors.append(e)
            cat = Counter(c["primary_cat"] for c in g["completions"]).most_common(1)[0][0]
            by_cat[cat].append(e)
        summary = summarize_errors(errors, n_boot, seed)
        summary["excluded_groups"] = len(groups) - len(errors)
        summary["group_coverage"] = len(errors) / len(groups)
        summary["category_group_counts"] = {cat: len(es) for cat, es in by_cat.items()}
        summary["categories"] = {cat: summarize_errors(es, n_boot, seed)
                                  for cat, es in by_cat.items() if len(es) >= 100}
        result["pairs"][f"{a}_vs_{b}"] = summary
        print(f"Pair {a}/{b}: {len(errors)} eligible groups; ICC={summary['icc']}", flush=True)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rollouts", default="data/grpo_groups")
    ap.add_argument("--out_dir", required=True, help="new or empty output directory")
    ap.add_argument("--sample_groups", type=int, default=2000, help="0 selects all groups")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only_model", default="qwen25-1p5b")
    ap.add_argument("--n_boot", type=int, default=400)
    args = ap.parse_args()
    if args.sample_groups < 0 or (0 < args.sample_groups < 10) or args.n_boot < 20:
        ap.error("sample_groups must be 0 or >= 10; n_boot must be >= 20")
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        ap.error("out_dir must be new or empty to prevent stale results")
    files = rule_verify.resolve_files(args.rollouts)
    if not files:
        ap.error("No input rollout files")
    groups, inputs, eligible = sample_groups(files, args.sample_groups, args.seed, args.only_model)
    out.mkdir(parents=True, exist_ok=True)
    sample_path = out / "sample_groups.jsonl"
    with sample_path.open("w", encoding="utf-8") as f:
        for g in groups:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"Sampled {len(groups)} complete groups from {eligible}", flush=True)
    run_stage("rule_verify.py", ["--rollouts", sample_path, "--out_dir", out / "verdicts"],
              out / "rule_verify.log")
    gate_exit = run_stage("pilot_gate.py", ["--rollouts", sample_path, "--out", out / "correlation.json",
                          "--min_cat_groups", 100, "--n_boot", args.n_boot,
                          "--bootstrap_seed", args.seed], out / "pilot_gate.log", allowed=(0, 2))
    report = json.loads((out / "correlation.json").read_text(encoding="utf-8"))
    checks, joined = validate_verdicts(groups, out / "verdicts", report)
    pairs = pairwise_analysis(groups, joined, args.n_boot, args.seed)
    (out / "pairwise.json").write_text(json.dumps(pairs, indent=2), encoding="utf-8")
    with (out / "pairwise.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair", "category", "n_groups", "icc", "ci95_low", "ci95_high", "n_eff", "disagreement_rate", "status"])
        for pair, summary in pairs["pairs"].items():
            for cat, row in [("ALL", summary), *summary["categories"].items()]:
                writer.writerow([pair, cat, row["n_groups"], row["icc"], *(row["ci95"] or [None, None]),
                                 row["n_eff"], row["disagreement_rate"], row["status"]])
    checks["gate_exit_code"] = gate_exit
    (out / "validation.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    manifest = {"arguments": vars(args), "sampling": "uniform reservoir without replacement; all eight completions retained",
                "eligible_groups": eligible, "sample_groups": len(groups),
                "sample_sha256": digest(sample_path), "inputs": inputs,
                "selected_group_ids_sha256": hashlib.sha256("\n".join(g["group_id"] for g in groups).encode()).hexdigest(),
                "python_version": sys.version,
                "code_sha256": {p.name: digest(p) for p in
                                [Path(__file__), Path(pilot_gate.__file__), Path(rule_verify.__file__)]},
                "source_distribution": dict(Counter(g["source"] for g in groups))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with (out / "categories.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "n_groups", "icc", "ci95_low", "ci95_high", "n_eff", "status"])
        for cat, n in sorted(report["category_group_counts"].items()):
            row = report["rho_by_primary_cat"].get(cat, {})
            ci = row.get("ci95") or [None, None]
            writer.writerow([cat, n, row.get("icc"), *ci, row.get("n_eff"),
                             row.get("status", "below_100_groups")])
    lines = ["# Within-group correlation results", "",
             "Measurement: strict-vs-flex disagreement, with whole-group strict-vs-loose fallback.",
             "This reproduces the metric in the author's saved gate report; the indicators are disagreement proxies, not adjudicated verifier errors.", "",
             f"Groups: {len(groups)}; completions: {len(groups) * 8}; sampling seed: {args.seed}.",
             f"Pooled ICC: {report['preliminary_rho_cat_proxy']}; 95% group-bootstrap CI: {report['preliminary_rho_ci95']}.",
             f"Effective sample size per group: {report['kish_n_eff_of_k']} / 8.",
             f"Bootstrap resamples: {args.n_boot}; minimum category size: 100 groups.",
             f"Proxy reference groups: {report['proxy_reference_group_counts']}.",
             f"All three diagnostic gates passed: {report['ALL_GATES_PASS']}.",
             f"Verdict joins, verifier parity, and independent ICC check passed: {checks['passed']}.", "",
             "| Category | Groups | ICC | 95% CI | Effective size |", "|---|---:|---:|---|---:|"]
    for cat, row in report["rho_by_primary_cat"].items():
        lines.append(f"| {cat} | {row['n_groups']} | {row['icc']} | {row['ci95']} | {row['n_eff']} |")
    lines += ["", "Categories below 100 groups are listed in categories.csv but excluded from ICC reporting.",
              "Correlation is marginal across prompts and does not isolate prompt difficulty or format as a cause.",
              "No mixed-group filtering, advantage replay, human labeling, or GPU work is performed."]
    lines += ["", "Supplementary pairwise analyses (complete groups only, no fallback):", "",
              "| Pair | Eligible groups | Coverage | ICC | 95% CI | Effective size |",
              "|---|---:|---:|---:|---|---:|"]
    for pair, row in pairs["pairs"].items():
        lines.append(f"| {pair} | {row['n_groups']} | {row['group_coverage']:.1%} | {row['icc']} | {row['ci95']} | {row['n_eff']} |")
    lines += ["", "Per-verifier acceptance and applicability are in pairwise.json; these are not accuracy estimates.",
              "Pairwise ICCs use different eligible populations and cannot be interpreted as verifier accuracy rankings."]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "validation": checks,
                      "icc": report["preliminary_rho_cat_proxy"], "ci95": report["preliminary_rho_ci95"],
                      "n_eff": report["kish_n_eff_of_k"], "gates_pass": report["ALL_GATES_PASS"]}, indent=2))


if __name__ == "__main__":
    main()
