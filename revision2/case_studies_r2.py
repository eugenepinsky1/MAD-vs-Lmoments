"""Round-2 case studies (Reviewer 3, comment 5): the Pareto IV parameter k is
re-estimated in every bootstrap sample.

In round 1 the nonparametric bootstrap intervals and the parametric-bootstrap
Anderson-Darling p-values of the Pareto IV rows held k fixed at the value
k_hat profiled on the data, so they ignored the uncertainty in k.  Here each
bootstrap sample gets its own profile-likelihood k (MLE), and the estimator
is then refitted at that k; the bootstrap distribution of k is recorded.
Pareto I and II rows are computed exactly as before (same seed and random
stream), so they reproduce round 1.  The illustrative censored Secura fit
keeps k at the uncensored Secura value, as in round 1, also in its
bootstrap.

Usage: BBOOT=300 BGOF=200 python case_studies_r2.py OUTDIR
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np, pandas as pd
from scipy import optimize
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "revision"))
import case_studies as CS

P = CS.P


def profile_k_fast(y, d, u=None):
    """Profile-likelihood k for a bootstrap sample: 0.2 grid on [0.3, 2.5], then a bounded refinement."""
    grid = np.round(np.arange(0.3, 2.51, 0.2), 3)
    best = None
    for k in grid:
        th = CS.fit("Pareto IV", "MLE", y, d, u, k=float(k))
        ll = CS.loglik("Pareto IV", th, y, d, u) if th else -np.inf
        if th and (best is None or ll > best[1]):
            best = (float(k), ll)
    if best is None:
        return np.nan

    def nll(kk):
        th = CS.fit("Pareto IV", "MLE", y, d, u, k=float(kk))
        return -CS.loglik("Pareto IV", th, y, d, u) if th else 1e300

    r = optimize.minimize_scalar(nll, bounds=(max(0.25, best[0] - 0.2), best[0] + 0.2),
                                 method="bounded", options={"xatol": 0.005})
    return float(r.x)


def analyse(name, y, d, u, layers, lam, B_boot, B_gof, seed, kfix=None):
    rng = np.random.default_rng(seed)
    rows = []
    khat, prof = (CS.profile_k(y, d, u) if kfix is None else (kfix, []))
    for fam in CS.FAMS:
        k = khat if fam == "Pareto IV" else 1.0
        reest = fam == "Pareto IV" and kfix is None
        for est in CS.EST:
            th = CS.fit(fam, est, y, d, u, k=k)
            if th is None:
                rows.append({"data": name, "family": fam, "estimator": est}); continue
            s = CS.summarize(fam, th, d, layers)
            rec = {"data": name, "family": fam, "estimator": est, **th, **s,
                   "loglik": CS.loglik(fam, th, y, d, u), "n": len(y), "d": d, "u": u, "lambda": lam}
            if lam is not None:
                M = 100000
                N = rng.poisson(lam, M); tot = np.zeros(M)
                draws = CS.rsample(fam, th, int(N.sum()), d, rng)
                idx = np.repeat(np.arange(M), N); np.add.at(tot, idx, draws)
                rec["AggVaR_sim"] = float(np.quantile(tot, P))
                rec["AggVaR_SLA"] = float(CS.quant(fam, th, 1 - (1 - P) / lam, d))
                rec["sev_level_SLA"] = 1 - (1 - P) / lam
                rec["annual_layer2"] = lam * s["L2"]
            bs, ks = [], []
            for b in range(B_boot):
                yb = rng.choice(y, len(y), replace=True)
                kb = profile_k_fast(yb, d, u) if reest else k
                thb = CS.fit(fam, est, yb, d, u, k=kb)
                if thb is None:
                    continue
                vb, tb = CS.var_tvar(fam, thb, d)
                bs.append((thb["alpha"], vb, tb, CS.layer(fam, thb, d, *layers[1]))); ks.append(kb)
            bs = np.array(bs) if bs else np.full((1, 4), np.nan)
            for j, nm in enumerate(("alpha", "VaR", "TVaR", "L2")):
                col = bs[:, j]
                rec[f"{nm}_lo"] = float(np.nanquantile(col, 0.025)) if np.isfinite(col).any() else np.nan
                rec[f"{nm}_hi"] = float(np.nanquantile(col, 0.975)) if np.isfinite(col).any() else np.nan
            if reest and ks:
                rec["k_lo"], rec["k_hi"] = float(np.quantile(ks, 0.025)), float(np.quantile(ks, 0.975))
                rec["k_boot_mean"] = float(np.mean(ks))
            rec["TVaR_inf_share"] = float(np.mean(~np.isfinite(bs[:, 2])))
            rec["boot_ok"] = len(bs)
            if u is None and B_gof > 0:
                a0 = CS.ad_stat(fam, th, y, d); cnt, m = 0, 0
                for b in range(B_gof):
                    yb = CS.rsample(fam, th, len(y), d, rng)
                    kb = profile_k_fast(yb, d, None) if reest else k
                    thb = CS.fit(fam, est, yb, d, None, k=kb)
                    if thb is None:
                        continue
                    m += 1; cnt += CS.ad_stat(fam, thb, yb, d) >= a0
                rec["AD"] = a0; rec["AD_p"] = (cnt + 1) / (m + 1)
            rows.append(rec)
            print(name, fam, est, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in rec.items()
                                   if kk in ("alpha", "VaR", "VaR_lo", "VaR_hi", "AD_p", "k_lo", "k_hi")}, flush=True)
    return pd.DataFrame(rows), khat


if __name__ == "__main__":
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    B_boot = int(os.environ.get("BBOOT", "300")); B_gof = int(os.environ.get("BGOF", "200"))
    D = os.environ.get("DATA_DIR", os.path.join(HERE, "..", "data", "processed"))
    dan = pd.read_csv(os.path.join(D, 'danish_fire.csv'))["Loss"].to_numpy(float)
    nf = pd.read_csv(os.path.join(D, 'norwegian_fire.csv'))
    sec = pd.read_csv(os.path.join(D, 'secura_re.csv'))["size"].to_numpy(float)
    nf_x = nf.Loss2012.to_numpy(float); nf_d = 500.0 * (nf.Loss2012 / nf.Loss).to_numpy()
    d_common = float(np.max(nf_d)); nor = nf_x[nf_x >= d_common]
    jobs = [
        ("Danish", dan, 1.0, None, [(5, 5), (15, 5), (30, 5)], len(dan) / 11.0),
        ("Norwegian", nor, d_common, None, [(10000, 10000), (20000, 30000), (50000, 50000)], len(nor) / 21.0),
        ("Secura", sec / 1e6, 1.2, None, [(2.0, 1.0), (3.0, 2.0), (5.0, 5.0)], len(sec) / 14.0),
        ("Secura (u=4)", sec / 1e6, 1.2, 4.0, [(2.0, 1.0), (3.0, 1.0), (3.5, 0.5)], len(sec) / 14.0),
    ]
    which = os.environ.get("ONLY")
    meta = {}
    for name, y, d, u, layers, lam in jobs:
        out = os.path.join(outdir, f"cs_{name.split()[0].lower()}{'_cens' if u else ''}.csv")
        if (which and which != name) or os.path.exists(out):
            if os.path.exists(out):
                meta[name] = float(pd.read_csv(out).k_hat.iloc[0])
            continue
        t0 = time.time()
        kfix = meta.get("Secura") if name == "Secura (u=4)" else None
        df, khat = analyse(name, np.minimum(y, u) if u else y, d, u, layers, lam, B_boot,
                           B_gof if u is None else 0, seed=2026, kfix=kfix)
        df["k_hat"] = khat; df["layers"] = json.dumps(layers)
        df.to_csv(out, index=False); meta[name] = khat
        print("done", name, round(time.time() - t0), "s", flush=True)
