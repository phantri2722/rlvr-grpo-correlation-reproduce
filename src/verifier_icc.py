"""One within-prompt ICC per verifier, from saved completion-level verdicts.

Default: accept/reject judgment ICC. With --labels: actual error ICC against
independent correctness labels. Never infer correctness from verifier verdicts.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random

from pilot_gate import icc_binary
from rule_verify import CONFIGS, resolve_files


def load_labels(path):
    labels, seen = {}, set()
    if path is None:
        return labels
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"group_id", "cid", "correctness"}.issubset(reader.fieldnames or []):
            raise ValueError("Label CSV requires group_id,cid,correctness columns")
        for row in reader:
            key = row["group_id"], int(row["cid"])
            if key in seen:
                raise ValueError(f"Duplicate correctness label: {key}")
            seen.add(key)
            value = row["correctness"].strip()
            if value == "":
                continue
            if value not in ("0", "1"):
                raise ValueError(f"Correctness must be 0, 1, or blank: {key}")
            labels[key] = int(value)
    return labels


def load_groups(files, only_model=None):
    groups = defaultdict(dict)
    for file in files:
        with open(file, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if only_model and row["model"] != only_model:
                    continue
                gid, cid = row["group_id"], row["cid"]
                if type(cid) is not int or cid not in range(8) or cid in groups[gid]:
                    raise ValueError(f"Invalid or duplicate completion: {gid}/{cid}")
                for name in CONFIGS:
                    value = row["verdicts"][name]
                    if value is not None and (type(value) is not int or value not in (0, 1)):
                        raise ValueError(f"Non-binary verdict: {gid}/{cid}/{name}")
                groups[gid][cid] = row
    models = set()
    for gid, rows in groups.items():
        if set(rows) != set(range(8)):
            raise ValueError(f"Group {gid} does not have all eight completions")
        metadata = {(r["model"], r["prompt_id"]) for r in rows.values()}
        if len(metadata) != 1:
            raise ValueError(f"Inconsistent group metadata: {gid}")
        models.add(rows[0]["model"])
    if not groups or len(models) != 1:
        raise ValueError("Need groups from exactly one model; use --only_model")
    return groups


def summary(counts, n_boot, seed):
    """Counts of ones in complete groups; positions within a group do not affect ICC."""
    m, k = len(counts), 8
    indicators = [[1] * s + [0] * (k - s) for s in counts]
    rho, neff, _ = icc_binary(indicators)
    defined = []
    if rho is not None:
        rng = random.Random(seed)
        for _ in range(n_boot):
            total = total_sq = 0
            for _ in range(m):
                s = rng.choice(counts)
                total += s
                total_sq += s * s
            msb = max(0.0, (total_sq - total * total / m) / (k * (m - 1)))
            msw = max(0.0, (total - total_sq / k) / (m * (k - 1)))
            denom = msb + (k - 1) * msw
            if denom:
                defined.append((msb - msw) / denom)
    defined.sort()
    ci = [defined[int(.025 * len(defined))], defined[int(.975 * len(defined))]] if len(defined) >= 20 else None
    status = "ok" if rho is not None else ("insufficient_groups" if m < 10 else "undefined_zero_variance")
    return {"n_groups": m, "n_completions": m * k, "icc": rho, "ci95": ci,
            "n_eff_of_8": neff, "one_count": sum(counts),
            "one_rate": sum(counts) / (m * k) if m else None,
            "groups_with_both_outcomes": sum(0 < s < k for s in counts),
            "groups_containing_ones": sum(s > 0 for s in counts),
            "group_one_count_histogram": dict(sorted(Counter(counts).items())),
            "bootstrap_defined": len(defined),
            "bootstrap_undefined": n_boot - len(defined) if rho is not None else None,
            "ci_conditional_on_defined_resamples": len(defined) < n_boot if rho is not None else None,
            "status": status}


def analyze(groups, labels=None, n_boot=400, seed=7, min_cat_groups=100):
    mode = "verifier_judgment" if labels is None else "verifier_error"
    counts = {name: [] for name in CONFIGS}
    common = {name: [] for name in CONFIGS}
    by_cat = {name: defaultdict(list) for name in CONFIGS}
    exclusions = {name: Counter() for name in CONFIGS}
    eligible_ids = {name: [] for name in CONFIGS}
    for gid in sorted(groups):
        rows = [groups[gid][cid] for cid in range(8)]
        cat = Counter(r["primary_cat"] for r in rows).most_common(1)[0][0]
        missing_labels = labels is not None and any((gid, cid) not in labels for cid in range(8))
        values = {}
        for name in CONFIGS:
            verdicts = [r["verdicts"][name] for r in rows]
            # Exclusion reasons are mutually exclusive, with applicability checked first.
            if any(v is None for v in verdicts):
                exclusions[name]["inapplicable_verdict"] += 1
                continue
            if missing_labels:
                exclusions[name]["incomplete_correctness_labels"] += 1
                continue
            ones = sum(verdicts) if labels is None else sum(v != labels[gid, cid] for cid, v in enumerate(verdicts))
            counts[name].append(ones)
            by_cat[name][cat].append(ones)
            eligible_ids[name].append(gid)
            values[name] = ones
        if len(values) == len(CONFIGS):
            for name, ones in values.items():
                common[name].append(ones)
    results = {}
    for name in CONFIGS:
        result = summary(counts[name], n_boot, seed)
        result["eligible_group_ids_sha256"] = hashlib.sha256("\n".join(eligible_ids[name]).encode()).hexdigest()
        result["excluded_groups"] = dict(exclusions[name])
        result["group_coverage"] = len(counts[name]) / len(groups)
        result["category_group_counts"] = {cat: len(cs) for cat, cs in by_cat[name].items()}
        result["categories"] = {cat: summary(cs, n_boot, seed) for cat, cs in by_cat[name].items() if len(cs) >= min_cat_groups}
        results[name] = result
        print(f"{name}: groups={len(counts[name])}; ICC={result['icc']}; CI={result['ci95']}", flush=True)
    return {"measurement": mode,
            "indicator": "1=accepted, 0=rejected" if labels is None else "1=verdict differs from independent correctness, 0=matches",
            "interpretation": "Marginal within-prompt judgment clustering; not verifier-error correlation" if labels is None else "Marginal within-prompt verifier-error clustering relative to supplied correctness labels",
            "n_input_groups": len(groups), "bootstrap": {"unit": "prompt_group", "resamples": n_boot, "seed": seed},
            "min_category_groups": min_cat_groups, "verifiers": results,
            "common_support": {name: summary(common[name], n_boot, seed) for name in CONFIGS},
            "common_support_note": "Same fully applicable and, in error mode, fully labeled groups for all four verifiers. This is a selected subset of prompts."}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verdicts", default="outputs/correlation_full/verdicts")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--labels", help="Independent labels CSV: group_id,cid,correctness (0/1)")
    ap.add_argument("--only_model", default=None)
    ap.add_argument("--n_boot", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        ap.error("Use a new or empty output directory")
    if args.n_boot < 20:
        ap.error("n_boot must be >= 20")
    files = resolve_files(args.verdicts)
    groups = load_groups(files, args.only_model)
    labels = load_labels(args.labels) if args.labels else None
    if labels is not None:
        available = {(gid, cid) for gid in groups for cid in range(8)}
        if labels.keys() - available:
            ap.error("Some correctness labels do not match the selected verdicts")
    result = analyze(groups, labels, args.n_boot, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verifier_icc.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (out / "verifier_icc.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["verifier", "population", "category", "n_groups", "icc", "ci95_low", "ci95_high", "n_eff", "one_rate", "bootstrap_undefined", "status"])
        for name, row in result["verifiers"].items():
            for population, category, r in [("own_support", "ALL", row), ("common_support", "ALL", result["common_support"][name]),
                                            *[("own_support", cat, r) for cat, r in row["categories"].items()]]:
                w.writerow([name, population, category, r["n_groups"], r["icc"], *(r["ci95"] or [None, None]),
                            r["n_eff_of_8"], r["one_rate"], r["bootstrap_undefined"], r["status"]])
    inputs = [Path(p) for p in files] + ([Path(args.labels)] if args.labels else [])
    manifest = {"arguments": vars(args), "input_sha256": {},
                "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(__file__).with_name("pilot_gate.py"), Path(__file__).with_name("rule_verify.py")]}}
    for p in inputs:
        with p.open("rb") as f:
            manifest["input_sha256"][str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lines = ["# Per-verifier within-prompt ICC", "", f"Measurement: **{result['measurement']}**.", "", result["interpretation"] + ".", "",
             f"Groups in input: {len(groups):,}. Bootstrap: {args.n_boot} whole-group resamples, seed {args.seed}.",
             "Each verifier has its own ICC; no verifier pairs or fallback references are used.", "",
             "| Verifier | Eligible groups | ICC | 95% CI | Effective size / 8 |", "|---|---:|---:|---|---:|"]
    for name, row in result["verifiers"].items():
        lines.append(f"| {name} | {row['n_groups']} | {row['icc']:.4f} | {row['ci95']} | {row['n_eff_of_8']:.3f} |" if row["icc"] is not None else f"| {name} | {row['n_groups']} | undefined | {row['ci95']} | undefined |")
    lines += ["", "Common-support analysis (same groups for all four verifiers):", "",
              "| Verifier | Groups | ICC | 95% CI |", "|---|---:|---:|---|"]
    for name, row in result["common_support"].items():
        lines.append(f"| {name} | {row['n_groups']} | {row['icc']} | {row['ci95']} |")
    lines += ["", "Interpretation and limitations:", "",
              "- A positive ICC means outcomes from the same prompt resemble one another more than outcomes pooled across prompts.",
              "- Judgment ICC can arise from shared question difficulty or shared actual answer correctness, even with a perfect verifier. It does not demonstrate correlated verifier mistakes.",
              "- Replacing all judgments y with 1-y gives the same ICC; rejection ICC is not a separate error measurement.",
              "- Inapplicable verdicts are missing, not incorrect. Own-support eligibility requires all eight verdicts for that verifier. Common support requires all four verifiers on all eight completions.",
              "- Category results require at least 100 eligible groups; counts and exclusions are in JSON/CSV. Categories use the modal primary category, with ties resolved by first completion occurrence.",
              "- Bootstrap intervals omit undefined zero-variance resamples. Defined/undefined counts are reported; sparse strata require caution.",
              "- Effective size uses the inherited exchangeable-outcome design effect, with negative ICC capped at zero for that calculation only.",
              "- Error mode requires independent correctness labels for every completion in an included group. It measures disagreement with those labels, whose quality determines interpretation."]
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
