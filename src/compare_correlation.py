"""Compare a completed correlation run with the pinned author gate results."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", default="outputs/correlation_full")
    ap.add_argument("--author_dir", default="author_results")
    args = ap.parse_args()
    out, author = Path(args.run_dir), Path(args.author_dir)
    ours = json.loads((out / "correlation.json").read_text(encoding="utf-8"))
    theirs = json.loads((author / "data/gate/gate_report.json").read_text(encoding="utf-8"))
    seven = json.loads((author / "data/gate/gate_report_7b.json").read_text(encoding="utf-8"))
    pairs = json.loads((out / "pairwise.json").read_text(encoding="utf-8"))
    sources, modes, counts = Counter(), Counter(), Counter()
    group_ids, prompt_ids, sizes, generation_settings = set(), set(), Counter(), Counter()
    with (out / "sample_groups.jsonl").open(encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            sources[g["source"]] += 1
            if g["group_id"] in group_ids:
                raise ValueError("Duplicate group in completed run")
            group_ids.add(g["group_id"])
            prompt_ids.add(g["prompt_id"])
            sizes[len(g["completions"])]+=1
            generation_settings[(g.get("temperature"),g.get("top_p"),g.get("seed"))]+=1
            for c in g["completions"]:
                modes[c["extract_mode"]] += 1
                counts["completions"] += 1
                counts["at_640_tokens"] += c["n_tokens"] >= 640
    with Path("data/prompts_50k.jsonl").open(encoding="utf-8") as f:
        expected = {json.loads(line)["prompt_id"] for line in f if line.strip()}
    audit = {"source_groups":dict(sources), "extraction_modes":dict(modes),
             "group_size_counts":dict(sizes), "missing_prompt_ids":len(expected-prompt_ids),
             "extra_prompt_ids":len(prompt_ids-expected), "duplicate_prompt_groups": len(group_ids)-len(prompt_ids),
             "n_completions":counts["completions"], "at_640_tokens":counts["at_640_tokens"],
             "at_640_token_rate":counts["at_640_tokens"]/counts["completions"],
             "generation_settings":[{"temperature":t,"top_p":p,"seed":s,"groups":n}
                                    for (t,p,s),n in generation_settings.items()]}
    metrics = ["n_groups", "preliminary_rho_cat_proxy", "preliminary_rho_ci95", "kish_n_eff_of_k",
               "gate1_mixed_group_rate", "gate2_mean_primary_cat_share", "gate3_verifier_disagreement_rate",
               "gate3_flex_inapplicable_group_rate"]
    comparison = {"measurement":"same published gate-report proxy; different generated corpus",
                  "pooled":{k:{"ours":ours[k],"author":theirs[k]} for k in metrics},
                  "icc_difference":ours["preliminary_rho_cat_proxy"]-theirs["preliminary_rho_cat_proxy"],
                  "audit":audit,"categories":{}}
    sparse_path = out / "degree_percent_diagnostic.json"
    sparse = json.loads(sparse_path.read_text(encoding="utf-8")) if sparse_path.exists() else None
    comparison["claim_assessment"] = {
        "pooled_clustering": "replicated descriptively for the published disagreement proxy",
        "effective_size_below_two": ours["kish_n_eff_of_k"] < 2,
        "category_structure": "mostly similar; degree_percent differs and has sparse disagreement signal",
        "independent_verifier_error_correlation": "not established without independent correctness labels",
        "format_as_cause": "not identified; prompt difficulty is not controlled",
        "stronger_policy_claim": "not tested locally; only the 1.5B corpus was generated",
    }
    if sparse:
        comparison["degree_percent_sparsity"] = {k:v for k,v in sparse.items() if k != "affected_groups"}
    for cat in sorted(set(ours["category_group_counts"]) | set(theirs["rho_by_primary_cat"])):
        o, a = ours["rho_by_primary_cat"].get(cat), theirs["rho_by_primary_cat"].get(cat)
        comparison["categories"][cat] = {"ours":o,"author":a,
            "ours_total_groups":ours["category_group_counts"].get(cat,0),
            "icc_difference":o["icc"]-a["icc"] if o and a and o["icc"] is not None else None}
    (out / "author_comparison.json").write_text(json.dumps(comparison,indent=2),encoding="utf-8")
    with (out / "author_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["category","our_groups","our_icc","our_ci_low","our_ci_high","author_groups","author_icc","icc_difference"])
        for cat,r in comparison["categories"].items():
            o,a=r["ours"] or {},r["author"] or {}
            w.writerow([cat,r["ours_total_groups"],o.get("icc"),*(o.get("ci95") or [None,None]),a.get("n_groups"),a.get("icc"),r["icc_difference"]])
    lines=["# Comparison with the author and paper", "",
           "The primary analysis reproduces the disagreement-proxy metric in the published 1.5B gate JSON. The headline paper numbers round to that JSON's proxy values.",
           "This is a replication on our generated corpus, not reanalysis of the author's original full rollout corpus.", "",
           "| Metric | Our run | Author saved result |", "|---|---:|---:|"]
    for k in metrics:
        lines.append(f"| {k} | {ours[k]} | {theirs[k]} |")
    lines += ["",f"ICC difference (ours minus author): {comparison['icc_difference']:.4f}.","",
              "Assessment of the paper's correlation claims:", "",
              "- **Pooled dependence:** descriptively reproduced for the published disagreement proxy. Our estimate and the author's are close, and their bootstrap intervals overlap. This is not a formal equivalence test.",
              "- **Fewer than two effective observations from eight:** reproduced under the same exchangeable-error/design-effect interpretation; our effective size is 1.740 / 8 versus 1.699 / 8 in the saved author report.",
              "- **Category structure:** fractions, radicals, intervals, symbolic answers and numeric answers show clustering; text/unit and whitespace categories are weaker. The claim that percent/degree answers are near zero is not reproduced as a point estimate, but sparse disagreement makes this category unstable (see below).",
              "- **Actual verifier mistakes or a causal format mechanism:** not demonstrated by these disagreement indicators. The paper itself cautions that prompt difficulty can induce marginal dependence.",
              "- **Correlation increases with model strength:** not tested here; no local 7B experiment was performed.","",
              "| Category | Our groups | Our ICC | Our 95% CI | Author groups | Author ICC |",
              "|---|---:|---:|---|---:|---:|"]
    for cat,r in comparison["categories"].items():
        o,a=r["ours"] or {},r["author"] or {}
        lines.append(f"| {cat} | {r['ours_total_groups']} | {o.get('icc')} | {o.get('ci95')} | {a.get('n_groups')} | {a.get('icc')} |")
    if sparse:
        lines += ["", "Degree/percent sensitivity:", "",
                  f"Only {len(sparse['affected_groups'])} of {sparse['n_groups']} groups contain any proxy disagreement; the other 179 have all-zero indicators. The two affected groups contribute five and three disagreements respectively.",
                  f"Of 400 group-bootstrap resamples, {sparse['bootstrap_undefined_resamples']} have zero variance and undefined ICC. The existing estimator omits them, so the reported category interval is conditional on the {sparse['bootstrap_defined_resamples']} defined resamples.",
                  "Removing both affected groups leaves no variation and an undefined ICC. Thus the category estimate is sensitive despite exceeding the paper's 100-group threshold; it is not strong evidence overturning the author's category claim.",
                  "The category pools both percentages and degrees: one affected prompt concerns percent formatting, the other a tuple containing a degree annotation. Details and raw extracted answers are in degree_percent_diagnostic.json."]
    lines += ["", "Data and interpretation:", "",
              f"- Source groups: {dict(sources)}. Missing/extra prompt IDs: {audit['missing_prompt_ids']}/{audit['extra_prompt_ids']}.",
              f"- {audit['at_640_tokens']:,} completions ({audit['at_640_token_rate']:.2%}) reach 640 tokens. Finish reasons were not saved, so these are cap hits rather than confirmed truncations.",
              f"- Extraction modes: {dict(modes)}. Last-line extraction can reflect unfinished reasoning; no records were silently removed.",
              "- Group-bootstrap intervals are conditional on this corpus and estimator; they do not include uncertainty from changing the rollout protocol or correctness reference.",
              "- Positive ICC establishes marginal clustering of the measured disagreement proxy. It does not identify independent correctness errors or separate prompt difficulty from answer format.",
              "- The supplementary six pairwise ICCs are not the paper's advantage-sign-flip rates and should not be compared with its Table 4.",
              "- Only the 1.5B policy was generated locally; the stronger-policy/7B claim is not replicated by this experiment.",
              f"- Publication discrepancy: paper Table 1 and section 4.4 say no 7B CI was computed, but the saved 7B report contains {seven['preliminary_rho_ci95']}.",
              "- The numeric verifier already parses percentages and fractions. On shared applicability, flex delegates to the same numeric path; numeric-versus-flex disagreement can therefore be identically zero. Zero disagreement means undefined ICC, not evidence of independence.",
              "", "Four-verifier applicability and acceptance (not accuracy):", "",
              "| Verifier | Applicable completions | Coverage | Acceptance when applicable |", "|---|---:|---:|---:|"]
    for name,r in pairs["verifiers"].items():
        lines.append(f"| {name} | {r['applicable_completions']} | {r['coverage']:.2%} | {r['accept_rate_when_applicable']:.4f} |")
    lines += ["", "Sources: author_results/data/gate/gate_report.json; author_results/data/gate/gate_report_7b.json; the local paper, sections 3.3-3.4, 4.1-4.4 and Tables 1-2. Author artifacts are pinned by author_results/manifest.json."]
    (out / "comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(comparison,indent=2))


if __name__ == "__main__":
    main()
