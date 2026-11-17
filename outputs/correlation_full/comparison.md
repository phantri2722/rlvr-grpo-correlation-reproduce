# Comparison with the author and paper

The primary analysis reproduces the disagreement-proxy metric in the published 1.5B gate JSON. The headline paper numbers round to that JSON's proxy values.
This is a replication on our generated corpus, not reanalysis of the author's original full rollout corpus.

| Metric | Our run | Author saved result |
|---|---:|---:|
| n_groups | 49864 | 24998 |
| preliminary_rho_cat_proxy | 0.514 | 0.5298 |
| preliminary_rho_ci95 | [0.4937, 0.5328] | [0.4998, 0.5595] |
| kish_n_eff_of_k | 1.74 | 1.699 |
| gate1_mixed_group_rate | 0.3426 | 0.3521 |
| gate2_mean_primary_cat_share | 0.6978 | 0.6976 |
| gate3_verifier_disagreement_rate | 0.0246 | 0.0261 |
| gate3_flex_inapplicable_group_rate | 0.7978 | 0.808 |

ICC difference (ours minus author): -0.0158.

Assessment of the paper's correlation claims:

- **Pooled dependence:** descriptively reproduced for the published disagreement proxy. Our estimate and the author's are close, and their bootstrap intervals overlap. This is not a formal equivalence test.
- **Fewer than two effective observations from eight:** reproduced under the same exchangeable-error/design-effect interpretation; our effective size is 1.740 / 8 versus 1.699 / 8 in the saved author report.
- **Category structure:** fractions, radicals, intervals, symbolic answers and numeric answers show clustering; text/unit and whitespace categories are weaker. The claim that percent/degree answers are near zero is not reproduced as a point estimate, but sparse disagreement makes this category unstable (see below).
- **Actual verifier mistakes or a causal format mechanism:** not demonstrated by these disagreement indicators. The paper itself cautions that prompt difficulty can induce marginal dependence.
- **Correlation increases with model strength:** not tested here; no local 7B experiment was performed.

| Category | Our groups | Our ICC | Our 95% CI | Author groups | Author ICC |
|---|---:|---:|---|---:|---:|
| degree_percent | 181 | 0.4629 | [0.2842, 0.5714] | 109 | -0.0012 |
| interval_or_tuple | 286 | 0.6693 | [0.6206, 0.7181] | 147 | 0.6642 |
| large_numeric | 462 | 0.4775 | [0.2081, 0.6607] | 243 | 0.6603 |
| latex_frac | 7692 | 0.4521 | [0.4235, 0.4825] | 3826 | 0.4687 |
| latex_sqrt | 539 | 0.6251 | [0.4833, 0.7217] | 270 | 0.6851 |
| latex_text_unit | 4736 | 0.0351 | [-0.0005, 0.0711] | 2444 | -0.0005 |
| set_or_list | 29 | None | None | None | None |
| small_numeric | 17145 | 0.42 | [0.3716, 0.466] | 8648 | 0.381 |
| symbolic_other | 15263 | 0.5443 | [0.4955, 0.5843] | 7550 | 0.5863 |
| trailing_period | 27 | None | None | None | None |
| trailing_whitespace | 3504 | 0.071 | [0.0348, 0.1104] | 1723 | 0.0934 |

Degree/percent sensitivity:

Only 2 of 181 groups contain any proxy disagreement; the other 179 have all-zero indicators. The two affected groups contribute five and three disagreements respectively.
Of 400 group-bootstrap resamples, 56 have zero variance and undefined ICC. The existing estimator omits them, so the reported category interval is conditional on the 344 defined resamples.
Removing both affected groups leaves no variation and an undefined ICC. Thus the category estimate is sensitive despite exceeding the paper's 100-group threshold; it is not strong evidence overturning the author's category claim.
The category pools both percentages and degrees: one affected prompt concerns percent formatting, the other a tuple containing a degree annotation. Details and raw extracted answers are in degree_percent_diagnostic.json.

Data and interpretation:

- Source groups: {'deepmath': 34895, 'gsm8k': 7473, 'math': 7496}. Missing/extra prompt IDs: 0/0.
- 179,422 completions (44.98%) reach 640 tokens. Finish reasons were not saved, so these are cap hits rather than confirmed truncations.
- Extraction modes: {'last_line': 175786, 'boxed': 220222, 'answer_phrase': 2904}. Last-line extraction can reflect unfinished reasoning; no records were silently removed.
- Group-bootstrap intervals are conditional on this corpus and estimator; they do not include uncertainty from changing the rollout protocol or correctness reference.
- Positive ICC establishes marginal clustering of the measured disagreement proxy. It does not identify independent correctness errors or separate prompt difficulty from answer format.
- The supplementary six pairwise ICCs are not the paper's advantage-sign-flip rates and should not be compared with its Table 4.
- Only the 1.5B policy was generated locally; the stronger-policy/7B claim is not replicated by this experiment.
- Publication discrepancy: paper Table 1 and section 4.4 say no 7B CI was computed, but the saved 7B report contains [0.6204, 0.6873].
- The numeric verifier already parses percentages and fractions. On shared applicability, flex delegates to the same numeric path; numeric-versus-flex disagreement can therefore be identically zero. Zero disagreement means undefined ICC, not evidence of independence.

Four-verifier applicability and acceptance (not accuracy):

| Verifier | Applicable completions | Coverage | Acceptance when applicable |
|---|---:|---:|---:|
| strict | 398912 | 100.00% | 0.2485 |
| loose | 398912 | 100.00% | 0.2610 |
| numeric | 136415 | 34.20% | 0.6707 |
| flex | 137806 | 34.55% | 0.6714 |

Sources: author_results/data/gate/gate_report.json; author_results/data/gate/gate_report_7b.json; the local paper, sections 3.3-3.4, 4.1-4.4 and Tables 1-2. Author artifacts are pinned by author_results/manifest.json.
