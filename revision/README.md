# Replication code for the major revision (mathematics-4760435)

Place this folder inside the repository `MAD-vs-Lmoments` (for example as
`revision/`); the scripts import `risk_estimators.py` from the folder above.
Set `OPENBLAS_NUM_THREADS=1` (and `OMP_NUM_THREADS=1`) before running: with
multithreaded BLAS the L-BFGS-B fits are about 30 times slower on small
machines.

## Data
`python fetch_case_study_data.py ../data/processed` downloads the public data
from the GitHub mirrors of the R packages CASdatasets (Danish and Norwegian
fire) and ReIns (Secura Re) and writes `danish_fire.csv`,
`norwegian_fire.csv`, `secura_re.csv`. `rda_reader.py` is a minimal reader for
the R data files, so no R installation is needed.

## Estimators
* `../risk_estimators.py` — estimators as submitted (commit 10f56b6).
* `madq_fix.py` — Pareto IV MAD-Q with the scale search restricted to a
  neighbourhood of the quartile-matching scale under censoring (Lemma 1);
  also contains the Pareto I shape-neighbourhood variant discussed in
  Section 3.6 (not used in the Monte Carlo).
* `lmom_fix.py` — censored L-moment estimators without the alpha > 1 floor.

## Monte Carlo (Section 4, Appendix A)
1. `python ext_mc.py OUTDIR all` — 192 original cells (original seeds) and
   216 new cells; stores every replicate (`*.npz`).
2. `python pIV_fix_mc.py OUTDIR` and `python lmom_fix_mc.py OUTDIR` — the
   corrected estimators on the same simulated samples.
3. `python analyze_mc.py OUTDIR METRICS` — metrics, paired tests
   (`mc_metrics_corrected.csv`, `mc_metrics_submitted.csv`,
   `mc_winners_*.csv`).
4. `python make_tables.py main.tex METRICS` — checks every entry of the eight
   submitted tables against the re-run and patches the corrected entries.
5. `python mc_new_tables.py METRICS TABLES` — Tables 11–15 and A1.
6. `python fig_ext.py METRICS/mc_metrics_corrected.csv mc_extended_censoring.png` — Figure 1.

## Theory (Section 3.6)
`python asymptotics.py are_table.csv` — Table 1 (influence functions,
asymptotic relative efficiency).

## Case studies (Section 5)
`BBOOT=300 BGOF=200 python case_studies.py CS_OUT`, then
`python cs_tables.py CS_OUT TABLES`, `python cs_tables2.py CS_OUT TABLES`
(Tables 18–24) and `python fig_qq.py case_study_qq.png CS_OUT` (Figure 2).
