"""Summaries of the extended Monte Carlo (per-replicate files -> metrics, tables)."""
from __future__ import annotations
import os, sys, glob, ast
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext_mc

EST = ["MAD-Q", "MLE", "Quantile", "L-moments"]
FAM_SHORT = {"Pareto I": "ParetoI", "Pareto II (GPD)": "ParetoII", "Pareto IV": "ParetoIV"}


def load_cell(mcdir, spec, corrected=True):
    base = ext_mc.cell_name(spec)
    z = np.load(os.path.join(mcdir, base), allow_pickle=True)
    R = {k: z[k] for k in ("A", "S", "Q", "QC", "B", "OK")}
    R = {k: v.copy() for k, v in R.items()}
    info = {k: float(z[k]) for k in ("q_true", "qc_true", "d", "u")}
    info["ncens_mean"] = float(np.mean(z["ncens"] / np.maximum(z["nobs"], 1)))
    info["nobs_mean"] = float(np.mean(z["nobs"]))
    if corrected:
        for pref, j in (("fix_", 0), ("lfix_", 3)):
            p = os.path.join(mcdir, pref + base)
            if os.path.exists(p):
                f = np.load(p)
                nR = R["A"].shape[0]
                for k in ("A", "S", "Q", "QC", "B", "OK"):
                    # a fix run with more replicates shares the first nR draws
                    R[k][:, j] = f[k][:nR]
                info[pref + "applied"] = True
    return R, info


def metrics(est_vals, true, ok):
    x = est_vals[ok & np.isfinite(est_vals)]
    if len(x) == 0:
        return {}
    e = x - true; rel = x / true - 1.0
    lg = np.log(np.maximum(x, 1e-300) / true)
    R = len(x)
    rmse = float(np.sqrt(np.mean(e ** 2)))
    lrmse = float(np.sqrt(np.mean(lg ** 2)))
    return {
        "bias": float(np.mean(e)), "rmse": rmse,
        "rmse_se": float(np.std(e ** 2, ddof=1) / (2 * rmse * np.sqrt(R))) if rmse > 0 else np.nan,
        "relbias": float(np.mean(rel)), "relrmse": float(np.sqrt(np.mean(rel ** 2))),
        "logbias": float(np.mean(lg)), "logrmse": lrmse,
        "logrmse_se": float(np.std(lg ** 2, ddof=1) / (2 * lrmse * np.sqrt(R))) if lrmse > 0 else np.nan,
        "medare": float(np.median(np.abs(rel))),
        "p_under20": float(np.mean(x < 0.8 * true)), "p_over25": float(np.mean(x > 1.25 * true)),
        "n_used": R,
    }


def paired(errA, errB):
    """t-statistic of mean(errB - errA) on common replicates (A is the leader)."""
    m = np.isfinite(errA) & np.isfinite(errB)
    dlt = errB[m] - errA[m]
    if m.sum() < 10 or np.std(dlt) == 0:
        return np.nan
    return float(np.mean(dlt) / (np.std(dlt, ddof=1) / np.sqrt(m.sum())))


def summarize(mcdir, specs, corrected=True):
    rows, wins = [], []
    for s in specs:
        R, info = load_cell(mcdir, s, corrected)
        a_true = s["alpha"]
        cellrows = []
        for j, est in enumerate(EST):
            ok = R["OK"][:, j]
            r = {k: s[k] for k in ("family", "alpha", "k", "Fd", "cens", "n", "block")}
            r["estimator"] = est
            a = R["A"][:, j][ok]
            r["bias_alpha"] = float(np.mean(a - a_true)) if len(a) else np.nan
            r["rmse_alpha"] = float(np.sqrt(np.mean((a - a_true) ** 2))) if len(a) else np.nan
            r["medbias_alpha"] = float(np.median(a - a_true)) if len(a) else np.nan
            xi = 1.0 / a
            r["rmse_xi"] = float(np.sqrt(np.mean((xi - 1 / a_true) ** 2))) if len(a) else np.nan
            r["boundary"] = float(np.mean(R["B"][:, j][ok])) if ok.any() else np.nan
            r["fail"] = float(1 - ok.mean())
            m = metrics(R["Q"][:, j], info["q_true"], ok)
            r.update({f"q_{k}": v for k, v in m.items()})
            mc = metrics(R["QC"][:, j], info["qc_true"], ok)
            r.update({f"qc_{k}": v for k, v in mc.items()})
            r["q_true"] = info["q_true"]; r["qc_true"] = info["qc_true"]
            r["cens_real"] = info["ncens_mean"]
            cellrows.append(r)
        rows += cellrows
        # winners and paired tests
        df = pd.DataFrame(cellrows)
        for crit, col, errf in (
            ("RMSE", "q_rmse", lambda q: (q - info["q_true"]) ** 2),
            ("logRMSE", "q_logrmse", lambda q: np.log(np.maximum(q, 1e-300) / info["q_true"]) ** 2),
            ("MedARE", "q_medare", None),
            ("P_under20", "q_p_under20", None),
            ("pp_logRMSE", "qc_logrmse", lambda q: np.log(np.maximum(q, 1e-300) / info["qc_true"]) ** 2),
        ):
            vals = df[col].to_numpy(float)
            if not np.isfinite(vals).any():
                continue
            order = np.argsort(np.where(np.isfinite(vals), vals, np.inf))
            w, ru = order[0], order[1]
            t = np.nan
            if errf is not None:
                qkey = "QC" if crit.startswith("pp_") else "Q"
                eA = np.where(R["OK"][:, w], errf(R[qkey][:, w]), np.nan)
                eB = np.where(R["OK"][:, ru], errf(R[qkey][:, ru]), np.nan)
                t = paired(eA, eB)
            wins.append({**{k: s[k] for k in ("family", "alpha", "k", "Fd", "cens", "n", "block")},
                         "criterion": crit, "winner": EST[w], "runner_up": EST[ru], "t_paired": t,
                         "decisive": bool(np.isfinite(t) and t > 1.96)})
    return pd.DataFrame(rows), pd.DataFrame(wins)


if __name__ == "__main__":
    mcdir, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    specs = ext_mc.published_specs() + ext_mc.new_specs()
    have = [s for s in specs if os.path.exists(os.path.join(mcdir, ext_mc.cell_name(s)))]
    print("cells available", len(have), "of", len(specs))
    m, w = summarize(mcdir, have, corrected=True)
    m.to_csv(os.path.join(outdir, "mc_metrics_corrected.csv"), index=False)
    w.to_csv(os.path.join(outdir, "mc_winners_corrected.csv"), index=False)
    m0, w0 = summarize(mcdir, [s for s in have if s["block"] == "published"], corrected=False)
    m0.to_csv(os.path.join(outdir, "mc_metrics_submitted.csv"), index=False)
    w0.to_csv(os.path.join(outdir, "mc_winners_submitted.csv"), index=False)
