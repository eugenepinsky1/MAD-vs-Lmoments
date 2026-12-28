"""Round-3 summaries (Reviewer 3, third report, comment 1).

Every quantile criterion is now computed on the replications in which all
four estimators produced the quantity in question, so the estimators are
compared on the same samples and the winner agrees with the paired test.
For Pareto II a fit is kept whenever its excess scale is positive: the
per-payment quantile uses it, and the ground-up quantile is used where the
implied ground-up scale is positive too.  Shape metrics use every kept fit.

Usage: python analyze_r3.py R3_MCDIR OLD_METRICS_DIR OUTDIR
  R3_MCDIR   output of rerun_p2.py (Pareto II) and of rerun_p4.py (Pareto IV)
  OLD_METRICS_DIR  round-2 supplementary files (for the reproduction check
                   and for every cell not re-run here)
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("..", os.path.join("..", "revision"), os.path.join("..", "revision2"), "."):
    sys.path.insert(0, os.path.join(HERE, p))
import risk_estimators as RE
import ext_mc, analyze_mc, rerun_p2

EST = analyze_mc.EST
KEY = ["family", "alpha", "k", "Fd", "cens", "n", "block"]
P = 0.995


def p2_arrays(z, spec, round2=False):
    """Shape, ground-up quantile and per-payment quantile for each estimator."""
    a_true, d = spec["alpha"], float(z["d"])
    A = z["A"].copy(); SD = z["SD"].copy()
    if round2:
        A[:, 0], SD[:, 0] = z["A2"], z["SD2"]
    sig = SD - d                                   # mu = 0
    with np.errstate(all="ignore"):
        QC = d + SD * ((1 - P) ** (-1.0 / A) - 1.0)
        Q = np.where(sig > 0, sig * ((1 - P) ** (-1.0 / A) - 1.0), np.nan)
    ok_pp = np.isfinite(A) & np.isfinite(SD) & (SD > 0)
    ok_gu = ok_pp & (sig > 0)
    if round2:                                     # round-2 rule: a fit is kept only if sigma > 0
        ok_pp = ok_gu.copy()
    B = np.zeros_like(ok_pp)
    for j, est in enumerate(EST):
        lo = 1.001 if est == "L-moments" else RE.ALPHA_LO
        B[:, j] = [RE._at_alpha_bound(a, lo=lo, hi=RE.ALPHA_HI) if np.isfinite(a) else False for a in A[:, j]]
    q_true = RE._family_q995("Pareto II (GPD)", a_true, 1.0, 0.0, k=1.0)
    qc_true = ext_mc.cond_quantile("Pareto II (GPD)", a_true, 1.0, 0.0, 1.0, d)
    return dict(A=A, Q=Q, QC=QC, B=B, ok_pp=ok_pp, ok_gu=ok_gu, q_true=q_true, qc_true=qc_true)


def p4_arrays(z):
    OK = z["OK"].astype(bool)
    return dict(A=z["A"], Q=np.where(OK, z["Q"], np.nan), QC=np.where(OK, z["QC"], np.nan), B=z["B"],
                ok_pp=OK & np.isfinite(z["QC"]), ok_gu=OK & np.isfinite(z["Q"]),
                q_true=float(z["q_true"]), qc_true=float(z["qc_true"]))


def summarize_cell(spec, X, common=True):
    rows = []
    a_true = spec["alpha"]
    cg = X["ok_gu"].all(1) if common else None
    cp = X["ok_pp"].all(1) if common else None
    for j, est in enumerate(EST):
        r = {k: spec[k] for k in KEY}; r["estimator"] = est
        okj = X["ok_pp"][:, j]
        a = X["A"][:, j][okj]
        r["bias_alpha"] = float(np.mean(a - a_true)) if len(a) else np.nan
        r["rmse_alpha"] = float(np.sqrt(np.mean((a - a_true) ** 2))) if len(a) else np.nan
        r["medbias_alpha"] = float(np.median(a - a_true)) if len(a) else np.nan
        r["rmse_xi"] = float(np.sqrt(np.mean((1 / a - 1 / a_true) ** 2))) if len(a) else np.nan
        r["boundary"] = float(np.mean(X["B"][:, j][okj])) if okj.any() else np.nan
        r["fail"] = float(1 - okj.mean())
        mg = cg if common else X["ok_gu"][:, j]
        mp = cp if common else X["ok_pp"][:, j]
        r.update({f"q_{k}": v for k, v in analyze_mc.metrics(X["Q"][:, j], X["q_true"], mg).items()})
        r.update({f"qc_{k}": v for k, v in analyze_mc.metrics(X["QC"][:, j], X["qc_true"], mp).items()})
        r["q_true"] = X["q_true"]; r["qc_true"] = X["qc_true"]
        rows.append(r)
    df = pd.DataFrame(rows)
    wins = []
    for crit, col, key, mask, errf in (
        ("RMSE", "q_rmse", "Q", cg, lambda q, t: (q - t) ** 2),
        ("logRMSE", "q_logrmse", "Q", cg, lambda q, t: np.log(np.maximum(q, 1e-300) / t) ** 2),
        ("MedARE", "q_medare", "Q", cg, None),
        ("P_under20", "q_p_under20", "Q", cg, None),
        ("pp_logRMSE", "qc_logrmse", "QC", cp, lambda q, t: np.log(np.maximum(q, 1e-300) / t) ** 2),
    ):
        vals = df[col].to_numpy(float)
        if not np.isfinite(vals).any():
            continue
        order = np.argsort(np.where(np.isfinite(vals), vals, np.inf)); w, ru = order[0], order[1]
        t = np.nan
        if errf is not None:
            tr = X["qc_true"] if key == "QC" else X["q_true"]
            okk = X["ok_pp"] if key == "QC" else X["ok_gu"]
            eA = np.where(okk[:, w] & (mask if mask is not None else True), errf(X[key][:, w], tr), np.nan)
            eB = np.where(okk[:, ru] & (mask if mask is not None else True), errf(X[key][:, ru], tr), np.nan)
            t = analyze_mc.paired(eA, eB)
        wins.append({**{k: spec[k] for k in KEY}, "criterion": crit, "winner": EST[w], "runner_up": EST[ru],
                     "t_paired": t, "decisive": bool(np.isfinite(t) and t > 1.96)})
    return df, wins


if __name__ == "__main__":
    r3dir, olddir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    old = pd.read_csv(os.path.join(olddir, "mc_metrics_corrected.csv"))
    oldw = pd.read_csv(os.path.join(olddir, "mc_winners_corrected.csv"))
    M_rep, M_new, W_new = [], [], []
    for s in rerun_p2.specs():
        z = np.load(os.path.join(r3dir, "r3_" + ext_mc.cell_name(s)))
        m0, _ = summarize_cell(s, p2_arrays(z, s, round2=True), common=False)   # round-2 rules
        M_rep.append(m0)
        m1, w1 = summarize_cell(s, p2_arrays(z, s), common=True)
        M_new.append(m1); W_new += w1
    p4 = [s for s in ext_mc.published_specs() + ext_mc.new_specs() if s["family"] == "Pareto IV"]
    for s in p4:
        f = os.path.join(r3dir, ext_mc.cell_name(s))
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        X = p4_arrays(z)
        fx = os.path.join(r3dir, "fix_" + ext_mc.cell_name(s))   # round-1/2 MAD-Q fix, if any
        if os.path.exists(fx):
            g = np.load(fx); okf = g["OK"].astype(bool)
            X["A"][:, 0] = g["A"]; X["Q"][:, 0] = np.where(okf, g["Q"], np.nan); X["QC"][:, 0] = np.where(okf, g["QC"], np.nan)
            X["ok_pp"][:, 0] = okf & np.isfinite(g["QC"]); X["ok_gu"][:, 0] = okf & np.isfinite(g["Q"])
        m0, _ = summarize_cell(s, X, common=False); M_rep.append(m0)
        m1, w1 = summarize_cell(s, X, common=True); M_new.append(m1); W_new += w1
    rep = pd.concat(M_rep); new = pd.concat(M_new); wn = pd.DataFrame(W_new)
    rep.to_csv(os.path.join(out, "r3_round2rules_metrics.csv"), index=False)
    new.to_csv(os.path.join(out, "r3_new_metrics.csv"), index=False)
    j = rep.merge(old, on=KEY + ["estimator"], suffixes=("_re", "_pub"))
    print("reproduction of round-2 metrics under round-2 rules:", len(j), "rows")
    for c in ("bias_alpha", "q_logrmse", "qc_logrmse", "q_p_under20", "qc_p_under20", "fail"):
        a, b = j[c + "_re"].to_numpy(float), j[c + "_pub"].to_numpy(float)
        rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-12); ok = np.isfinite(a) & np.isfinite(b)
        print(f"  {c:12s} exact {int(np.sum(rel[ok] < 1e-9))}/{int(ok.sum())}  max rel diff {np.nanmax(rel[ok]):.2e}")
    new = new.drop(columns=[c for c in ("cens_real",) if c in new]).merge(
        old[KEY + ["estimator", "cens_real"]], on=KEY + ["estimator"], how="left")   # realised censoring is unchanged
    keys = set(tuple(r) for r in new[KEY].itertuples(index=False))
    keep = lambda df: ~df[KEY].apply(tuple, axis=1).isin(keys)
    mc = pd.concat([old[keep(old)], new[old.columns]], ignore_index=True)
    wc = pd.concat([oldw[keep(oldw)], wn[oldw.columns]], ignore_index=True)
    srt = lambda df: df.sort_values(KEY + [c for c in ("estimator", "criterion") if c in df], kind="stable")
    srt(mc).to_csv(os.path.join(out, "mc_metrics_corrected.csv"), index=False)
    srt(wc).to_csv(os.path.join(out, "mc_winners_corrected.csv"), index=False)
    print("spliced", len(new), "metric rows;", len(wn), "winner rows")
