# Within-group correlation results

Measurement: strict-vs-flex disagreement, with whole-group strict-vs-loose fallback.
This reproduces the metric in the author's saved gate report; the indicators are disagreement proxies, not adjudicated verifier errors.

Groups: 49864; completions: 398912; sampling seed: 7.
Pooled ICC: 0.514; 95% group-bootstrap CI: [0.4937, 0.5328].
Effective sample size per group: 1.74 / 8.
Bootstrap resamples: 400; minimum category size: 100 groups.
Proxy reference groups: {'flex': 10081, 'loose_fallback': 39783}.
All three diagnostic gates passed: True.
Verdict joins, verifier parity, and independent ICC check passed: True.

| Category | Groups | ICC | 95% CI | Effective size |
|---|---:|---:|---|---:|
| symbolic_other | 15263 | 0.5443 | [0.4955, 0.5843] | 1.663 |
| latex_text_unit | 4736 | 0.0351 | [-0.0005, 0.0711] | 6.421 |
| trailing_whitespace | 3504 | 0.071 | [0.0348, 0.1104] | 5.345 |
| latex_frac | 7692 | 0.4521 | [0.4235, 0.4825] | 1.921 |
| small_numeric | 17145 | 0.42 | [0.3716, 0.466] | 2.03 |
| large_numeric | 462 | 0.4775 | [0.2081, 0.6607] | 1.842 |
| interval_or_tuple | 286 | 0.6693 | [0.6206, 0.7181] | 1.407 |
| latex_sqrt | 539 | 0.6251 | [0.4833, 0.7217] | 1.488 |
| degree_percent | 181 | 0.4629 | [0.2842, 0.5714] | 1.887 |

Categories below 100 groups are listed in categories.csv but excluded from ICC reporting.
Correlation is marginal across prompts and does not isolate prompt difficulty or format as a cause.
No mixed-group filtering, advantage replay, human labeling, or GPU work is performed.

Supplementary pairwise analyses (complete groups only, no fallback):

| Pair | Eligible groups | Coverage | ICC | 95% CI | Effective size |
|---|---:|---:|---:|---|---:|
| strict_vs_loose | 49864 | 100.0% | 0.5021755767759997 | [0.48118232828075663, 0.5215636288675206] | 1.7717816601724239 |
| strict_vs_numeric | 10016 | 20.1% | 0.5952342719652693 | [0.555079210830958, 0.6327003422955718] | 1.5483951173339674 |
| strict_vs_flex | 10081 | 20.2% | 0.6602861714434265 | [0.6254393595611286, 0.6933432890735635] | 1.4229803355238273 |
| loose_vs_numeric | 10016 | 20.1% | 0.5947923370216648 | [0.5458928026694565, 0.6388186219416934] | 1.5493227800349143 |
| loose_vs_flex | 10081 | 20.2% | 0.5856643628383712 | [0.5357472367506144, 0.6337287715465445] | 1.5687349431998794 |
| numeric_vs_flex | 10016 | 20.1% | None | None | None |

Per-verifier acceptance and applicability are in pairwise.json; these are not accuracy estimates.
Pairwise ICCs use different eligible populations and cannot be interpreted as verifier accuracy rankings.
