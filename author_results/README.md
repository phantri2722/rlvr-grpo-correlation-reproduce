# Author's published results

Downloaded from https://github.com/ethxin0011/rlvr_group_correlation at commit
`83d5f3ed2260e6b659ddd8b79297c6aa43fe6aec`.

The `data/` directory preserves the author's paths and file bytes. All nine
non-placeholder data artifacts were downloaded, excluding the prompt inputs.
`AUTHOR_README.md` is the upstream repository README. `manifest.json` records
source URLs, sizes, commit, download time, SHA-256 hashes, and Git blob hashes.
`download_validation.json` records successful hash and file-format checks.

Useful files:

- `data/gate/gate_report.json`: Qwen2.5-1.5B correlation proxy, 24,998 groups;
  ICC 0.5298, 95% bootstrap interval [0.4998, 0.5595], effective size 1.699 / 8.
- `data/gate/gate_report_7b.json`: partial 7B correlation proxy, 6,500 groups;
  ICC 0.6567, effective size 1.429 / 8.
- `data/final/final_report.json`: human-label/verifier accuracy and router results.
- `data/gold/`: original and manually labeled CSVs (5,556 rows each), plus
  byte-identical copies of the gate reports.
- `data/compass_sample/` and `data/compass_verdicts/`: published Compass sample
  and verdict files (2,525 rows each).

The 1.5B gate report explicitly calls its measurement
`preliminary_rho_cat_proxy`; its point estimate and interval round to the
paper's headline ICC and interval. This identifies a concrete published proxy
benchmark for the reproduction, without establishing independent correctness
labels for every completion. The published 7B JSON includes a confidence
interval even though the paper describes that interval as not computed.

Our experiment's outputs belong in `../outputs/`, not this directory.
