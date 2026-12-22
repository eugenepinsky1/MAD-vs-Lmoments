# Second-revision code (mathematics-4760435)

Place this folder in the repository `MAD-vs-Lmoments` as `revision2/`, next to
`revision/`. The scripts import `risk_estimators.py` from the repository root
and the round-1 modules from `../revision/`. Set `OPENBLAS_NUM_THREADS=1`.

## Reviewer 3, comment 3: the quartile component with a censored node
* `capfix.py`: MAD-Q for Pareto II and IV in which a node whose sample
  quantile sits on the limit u is replaced by the limit-level equation
  Q(1 - c_hat) = u (Section 3.3, Eq. (6)). Uncapped samples are unchanged.
* `rerun_cells.py OUTDIR`: re-runs all 96 Pareto II and IV cells with 20% and
  40% censoring on the original seeds (all four estimators, the round-1
  fixes, MAD-Q before the correction, and MAD-Q with capfix).
* `analyze_r2.py OUTDIR ../supplementary NEWMETRICS`: checks that the re-run
  reproduces the round-1 metrics (384 of 384 rows, to floating-point
  precision), applies the correction, and writes the updated
  `mc_metrics_corrected.csv` and `mc_winners_corrected.csv`.
  Then `python ../revision/mc_new_tables.py NEWMETRICS TABLES` (Table 14,
  Table A1) and `python ../revision/fig_ext.py NEWMETRICS/mc_metrics_corrected.csv mc_extended_censoring.png`
  (Figure 1). `mc_new_tables.py` also expects `mc_winners_submitted.csv` in
  NEWMETRICS; a copy of the round-1 published-block winners serves.

## Reviewer 3, comment 5: k re-estimated in every bootstrap sample
* `BBOOT=300 BGOF=200 python case_studies_r2.py CS_OUT`: case studies in which
  the Pareto IV parameter k is re-estimated by profile likelihood in every
  nonparametric resample and every Anderson-Darling replicate. Pareto I and
  II rows reproduce round 1 exactly (same seed and random stream).
