# Per-verifier within-prompt ICC

Measurement: **verifier_judgment**.

Marginal within-prompt judgment clustering; not verifier-error correlation.

Groups in input: 49,864. Bootstrap: 400 whole-group resamples, seed 7.
Each verifier has its own ICC; no verifier pairs or fallback references are used.

| Verifier | Eligible groups | ICC | 95% CI | Effective size / 8 |
|---|---:|---:|---|---:|
| strict | 49864 | 0.6693 | [0.6647009893950433, 0.6733648135545753] | 1.407 |
| loose | 49864 | 0.6564 | [0.6518139141281244, 0.6608683511684402] | 1.430 |
| numeric | 10016 | 0.4905 | [0.478772530281965, 0.5030462632535586] | 1.804 |
| flex | 10081 | 0.4911 | [0.47970349621199215, 0.5039330855183194] | 1.803 |

Common-support analysis (same groups for all four verifiers):

| Verifier | Groups | ICC | 95% CI |
|---|---:|---:|---|
| strict | 10016 | 0.5067982854125155 | [0.49476356818327133, 0.5190679446337357] |
| loose | 10016 | 0.4975517160714401 | [0.4862962398216508, 0.5095632686666364] |
| numeric | 10016 | 0.4905325817870591 | [0.478772530281965, 0.5030462632535586] |
| flex | 10016 | 0.4905325817870591 | [0.478772530281965, 0.5030462632535586] |

Interpretation and limitations:

- A positive ICC means outcomes from the same prompt resemble one another more than outcomes pooled across prompts.
- Judgment ICC can arise from shared question difficulty or shared actual answer correctness, even with a perfect verifier. It does not demonstrate correlated verifier mistakes.
- Replacing all judgments y with 1-y gives the same ICC; rejection ICC is not a separate error measurement.
- Inapplicable verdicts are missing, not incorrect. Own-support eligibility requires all eight verdicts for that verifier. Common support requires all four verifiers on all eight completions.
- Category results require at least 100 eligible groups; counts and exclusions are in JSON/CSV. Categories use the modal primary category, with ties resolved by first completion occurrence.
- Bootstrap intervals omit undefined zero-variance resamples. Defined/undefined counts are reported; sparse strata require caution.
- Effective size uses the inherited exchangeable-outcome design effect, with negative ICC capped at zero for that calculation only.
- Error mode requires independent correctness labels for every completion in an included group. It measures disagreement with those labels, whose quality determines interpretation.
