"""Round-2 summaries: reproduce round 1 on the re-run cells, apply the
quartile-component correction (capfix), and splice the new rows into the
supplementary metric files.

Usage: python analyze_r2.py MCDIR OLD_METRICS_DIR OUTDIR
  MCDIR            output of rerun_cells.py
  OLD_METRICS_DIR  round-1 mc_metrics_corrected.csv, mc_winners_corrected.csv,
                   mc_metrics_submitted.csv
"""
import os, sys, shutil, tempfile
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "revision")); sys.path.insert(0, HERE)
import ext_mc, analyze_mc, rerun_cells

KEY = ["family", "alpha", "k", "Fd", "cens", "n", "block"]

if __name__ == "__main__":
    mcdir, olddir, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    specs = rerun_cells.specs()
    # 1. round-1 estimators on the re-run samples (fixold_ as the MAD-Q fix)
    tmp = tempfile.mkdtemp()
    for s in specs:
        b = ext_mc.cell_name(s)
        os.symlink(os.path.join(mcdir, b), os.path.join(tmp, b))
        if os.path.exists(os.path.join(mcdir, "lfix_" + b)):
            os.symlink(os.path.join(mcdir, "lfix_" + b), os.path.join(tmp, "lfix_" + b))
        os.symlink(os.path.join(mcdir, "fixold_" + b), os.path.join(tmp, "fix_" + b))
    m_old, w_old = analyze_mc.summarize(tmp, specs, corrected=True)
    shutil.rmtree(tmp)
    # 2. corrected
    m_new, w_new = analyze_mc.summarize(mcdir, specs, corrected=True)
    m_old.to_csv(os.path.join(out, "rerun_round1_metrics.csv"), index=False)
    m_new.to_csv(os.path.join(out, "rerun_round2_metrics.csv"), index=False)
    # 3. reproduction check against the published round-1 file
    pub = pd.read_csv(os.path.join(olddir, "mc_metrics_corrected.csv"))
    j = m_old.merge(pub, on=KEY + ["estimator"], suffixes=("_re", "_pub"))
    rep = {}
    for col in ("bias_alpha", "rmse_alpha", "q_logrmse", "qc_logrmse", "q_p_under20", "qc_p_under20", "q_rmse"):
        a, b = j[col + "_re"].to_numpy(float), j[col + "_pub"].to_numpy(float)
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-12)
        rep[col] = (len(j), int(np.sum(rel < 1e-9)), int(np.sum(rel < 5e-3)), float(np.nanmax(rel)))
    print("rows matched:", len(j), "of", len(m_old))
    for c, v in rep.items():
        print(f"  {c:14s} exact {v[1]}/{v[0]}  within 0.5% {v[2]}/{v[0]}  max rel diff {v[3]:.2e}")
    bad = j[np.abs(j.q_logrmse_re - j.q_logrmse_pub) > 5e-3 * np.abs(j.q_logrmse_pub)]
    if len(bad):
        print(bad[KEY + ["estimator", "q_logrmse_re", "q_logrmse_pub"]].to_string(index=False))
    # 4. splice
    mc = pd.read_csv(os.path.join(olddir, "mc_metrics_corrected.csv"))
    wc = pd.read_csv(os.path.join(olddir, "mc_winners_corrected.csv"))
    keys = set(tuple(r) for r in m_new[KEY].itertuples(index=False))
    def keep(df):
        return ~df[KEY].apply(tuple, axis=1).isin(keys)
    mc2 = pd.concat([mc[keep(mc)], m_new[mc.columns]], ignore_index=True)
    wc2 = pd.concat([wc[keep(wc)], w_new[wc.columns]], ignore_index=True)
    order = lambda df: df.sort_values(KEY + ([c for c in ("estimator", "criterion") if c in df]), kind="stable")
    order(mc2).to_csv(os.path.join(out, "mc_metrics_corrected.csv"), index=False)
    order(wc2).to_csv(os.path.join(out, "mc_winners_corrected.csv"), index=False)
    shutil.copy(os.path.join(olddir, "mc_metrics_submitted.csv"), os.path.join(out, "mc_metrics_submitted.csv"))
    print("spliced", len(m_new), "metric rows and", len(w_new), "winner rows")
