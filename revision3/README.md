# Third-revision code (mathematics-4760435)

Place this folder in the repository `MAD-vs-Lmoments` as `revision3/`, next to
`revision/` and `revision2/`. The scripts import `risk_estimators.py` from the
repository root and the earlier modules from `../revision/` and
`../revision2/`. Set `OPENBLAS_NUM_THREADS=1`.

## Reviewer 3, third report

* `r3fix.py`
  * Pareto II fits are kept whenever the excess scale sigma + (d - mu) is
    positive (the per-payment law depends only on it); the ground-up quantile
    is used where the ground-up scale is positive as well (comment 1).
  * Uncensored Pareto II MAD-Q: the root of the deviation-ratio equation
    nearest the quartile shape, and the global minimiser of the misfit when
    no root exists (comment 3).
* `rerun_p2.py OUTDIR`: re-runs all 120 Pareto II cells on the original seeds
  and stores, for every replication and estimator, the shape and the excess
  scale (and MAD-Q under the second-revision rule, for the reproduction check).
* `rerun_p4.py OUTDIR`: re-runs the nine Pareto IV cells with any failed fit.
* `analyze_r3.py OUTDIR ../supplementary NEWMETRICS`: reproduces the
  second-revision metrics under the second-revision rules (508 of 516 rows
  exactly; see Section 4.9 of the paper for the other 8), then computes every
  quantile criterion on the replications common to all four estimators and
  writes the updated `mc_metrics_corrected.csv` and `mc_winners_corrected.csv`.
  Then `python ../revision/mc_new_tables.py NEWMETRICS TABLES` and
  `python ../revision/fig_ext.py NEWMETRICS/mc_metrics_corrected.csv mc_extended_censoring.png`.
  `update_grid_tables.py`, `update_summary_tables.py` and
  `update_cs_tables.py` write the new values into the manuscript.
* `BBOOT=300 BGOF=200 python case_studies_r3.py CS_OUT`: case studies with the
  Pareto IV parameter k re-estimated in every bootstrap and Anderson-Darling
  sample by exactly the search used for the fit to the data (comment 5), and
  the Pareto II root rule of `r3fix.py`.
