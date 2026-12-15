"""Revised case studies (mathematics-4760435, major revision).

Datasets (public, read from the R data packages' GitHub mirrors):
  * Danish fire 1980-1990 (evir / CASdatasets danishuni), reporting threshold d = 1 MDKK.
  * Norwegian fire 1972-1992 (CASdatasets norfire), losses in 2012 kNOK; the nominal
    reporting threshold 500 kNOK becomes a year-specific threshold d_y = 500 * index_y.
  * Secura Re 1988-2001 (ReIns secura), automobile XL claims above the contractual
    retention d = 1.2 MEUR; also refitted with an illustrative limit u = 4 MEUR.
Families are conditional (per-payment) models above d:
  Pareto I with scale d; Pareto II located at d (excess model); Pareto IV with
  location 0, truncated at d (its conditional law is identified because the family
  is not closed under truncation).  Only per-payment quantities are reported.
"""
from __future__ import annotations
import os, sys, time, json
import numpy as np, pandas as pd
from scipy import integrate, optimize

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import risk_estimators as RE
import madq_fix, lmom_fix as LF
import rda_reader as RR

P = 0.995
EST = ("MAD-Q", "MLE", "Quantile", "L-moments")
FAMS = ("Pareto I", "Pareto II", "Pareto IV")


# ---------------------------------------------------------------- per-payment model
def surv(fam, th, x, d):
    x = np.asarray(x, float); z = np.maximum(x - d, 0.0)
    a, s, k = th["alpha"], th.get("sigma", d), th.get("k", 1.0)
    if fam == "Pareto I":
        return np.where(x <= d, 1.0, (np.maximum(x, d) / d) ** (-a))
    if fam == "Pareto II":
        return (1.0 + z / s) ** (-a)
    # Pareto IV with mu = 0, truncated at d: S0(x) / S0(d)
    S0 = lambda t: (1.0 + (np.maximum(t, 0.0) / s) ** (1.0 / k)) ** (-a)
    return np.where(x <= d, 1.0, S0(np.maximum(x, d)) / S0(d))


def quant(fam, th, p, d):
    a, s, k = th["alpha"], th.get("sigma", d), th.get("k", 1.0)
    t = (1.0 - np.asarray(p, float)) ** (-1.0 / a)
    if fam == "Pareto I":
        return d * t
    if fam == "Pareto II":
        return d + s * (t - 1.0)
    S0d = (1.0 + (d / s) ** (1.0 / k)) ** (-a)
    tt = ((1.0 - np.asarray(p, float)) * S0d) ** (-1.0 / a)
    return s * np.maximum(tt - 1.0, 0.0) ** k


def tail_index(fam, th):
    return th["alpha"] / (th.get("k", 1.0) if fam == "Pareto IV" else 1.0)


def var_tvar(fam, th, d, p=P):
    v = float(quant(fam, th, p, d))
    if tail_index(fam, th) <= 1.0:
        return v, np.inf
    if fam == "Pareto I":
        return v, th["alpha"] / (th["alpha"] - 1.0) * v
    if fam == "Pareto II":
        a, s = th["alpha"], th["sigma"]
        return v, v + (s + (v - d)) / (a - 1.0)
    # Pareto IV: integrate the survival on the probability scale
    f = lambda q: float(quant(fam, th, q, d))
    val, _ = integrate.quad(f, p, 1.0, limit=400)
    return v, val / (1.0 - p)


def layer(fam, th, d, a, w):
    lo = max(a, d); hi = a + w
    if hi <= lo:
        return 0.0
    val, _ = integrate.quad(lambda x: float(surv(fam, th, x, d)), lo, hi, limit=400)
    return float(val)


# ---------------------------------------------------------------- fitting
def fit(fam, est, y, d, u=None, k=1.0):
    """Returns dict alpha, sigma, k (per-payment parametrisation) or None."""
    y = np.asarray(y, float)
    if fam == "Pareto I":
        if est == "L-moments" and u is not None:
            y_obs, _, _ = RE._prepare_sample(y, d, u); a = LF.lmom_pareto_I(y_obs, d, u)
        else:
            a = RE.fit_pareto_I(y, d, u, est, sigma=d).params["alpha"]
        return None if not (np.isfinite(a) and a > 0) else {"alpha": a, "sigma": d}
    if fam == "Pareto II":
        if est == "L-moments" and u is not None:
            y_obs, _, _ = RE._prepare_sample(y, d, u); a, s = LF.lmom_pareto_II_trunc(y_obs, d, d, u)
        else:
            r = RE.fit_pareto_II(y, d, u, est, mu=d); a, s = r.params["alpha"], r.params["sigma"]
        return None if not (np.isfinite(a) and np.isfinite(s) and a > 0 and s > 0) else {"alpha": a, "sigma": s}
    if est == "MAD-Q":
        y_obs, _, _ = RE._prepare_sample(y, d, u); a, s, _ = madq_fix.fit_madq_pareto_IV_fixed(y_obs, d, u, k, 0.0)
    else:
        r = RE.fit_pareto_IV(y, d, u, est, k=k, mu=0.0, with_tvar=False); a, s = r.params["alpha"], r.params["sigma"]
    return None if not (np.isfinite(a) and np.isfinite(s) and a > 0 and s > 0) else {"alpha": a, "sigma": s, "k": k}


def loglik(fam, th, y, d, u=None):
    y = np.asarray(y, float)
    cens = np.zeros(len(y), bool) if u is None else (y >= u - 1e-8)
    x = y[~cens]
    eps = 1e-6 * max(d, 1.0)
    # density by finite difference of log-survival is fragile; use closed forms
    a, s, k = th["alpha"], th.get("sigma", d), th.get("k", 1.0)
    if fam == "Pareto I":
        lf = np.log(a) + a * np.log(d) - (a + 1) * np.log(x)
    elif fam == "Pareto II":
        lf = np.log(a / s) - (a + 1) * np.log1p((x - d) / s)
    else:
        z = x / s; zd = d / s
        lf = (np.log(a / (k * s)) + (1 / k - 1) * np.log(z) - (a + 1) * np.log1p(z ** (1 / k))
              + a * np.log1p(zd ** (1 / k)))
    ll = float(np.sum(lf))
    if cens.any():
        ll += cens.sum() * float(np.log(surv(fam, th, u, d)))
    return ll


def profile_k(y, d, u=None, grid=None):
    grid = np.round(np.arange(0.3, 2.51, 0.05), 3) if grid is None else grid
    best, rows = None, []
    for k in grid:
        th = fit("Pareto IV", "MLE", y, d, u, k=float(k))
        ll = loglik("Pareto IV", th, y, d, u) if th else -np.inf
        rows.append((float(k), ll, th))
        if th and (best is None or ll > best[1]):
            best = (float(k), ll, th)
    r = optimize.minimize_scalar(lambda kk: -loglik("Pareto IV", fit("Pareto IV", "MLE", y, d, u, k=kk) or {"alpha": 1, "sigma": 1, "k": kk}, y, d, u),
                                 bounds=(max(0.25, best[0] - 0.05), best[0] + 0.05), method="bounded")
    return float(r.x), rows


def ad_stat(fam, th, y, d):
    z = np.sort(np.clip(1.0 - surv(fam, th, y, d), 1e-12, 1 - 1e-12)); n = len(z); i = np.arange(1, n + 1)
    return float(-n - np.mean((2 * i - 1) * (np.log(z) + np.log(1 - z[::-1]))))


def rsample(fam, th, n, d, rng):
    return quant(fam, th, rng.uniform(size=n), d)


def summarize(fam, th, d, layers):
    v, t = var_tvar(fam, th, d)
    out = {"VaR": v, "TVaR": t, "tail_index": tail_index(fam, th)}
    for j, (a, w) in enumerate(layers):
        out[f"L{j+1}"] = layer(fam, th, d, a, w)
    return out


def analyse(name, y, d, u, layers, lam, B_boot, B_gof, seed, kfix=None, out_dir="."):
    rng = np.random.default_rng(seed)
    rows, boot_rows = [], []
    if kfix is None:
        khat, prof = profile_k(y, d, u)
    else:
        khat, prof = kfix, []
    for fam in FAMS:
        k = khat if fam == "Pareto IV" else 1.0
        for est in EST:
            th = fit(fam, est, y, d, u, k=k)
            if th is None:
                rows.append({"data": name, "family": fam, "estimator": est}); continue
            s = summarize(fam, th, d, layers)
            rec = {"data": name, "family": fam, "estimator": est, **th, **s,
                   "loglik": loglik(fam, th, y, d, u), "n": len(y), "d": d, "u": u, "lambda": lam}
            # aggregate (compound Poisson) 99.5% VaR, simulation and single-loss approximation
            if lam is not None:
                M = 100000
                N = rng.poisson(lam, M); tot = np.zeros(M)
                draws = rsample(fam, th, int(N.sum()), d, rng)
                idx = np.repeat(np.arange(M), N); np.add.at(tot, idx, draws)
                rec["AggVaR_sim"] = float(np.quantile(tot, P))
                rec["AggVaR_SLA"] = float(quant(fam, th, 1 - (1 - P) / lam, d))
                rec["sev_level_SLA"] = 1 - (1 - P) / lam
                rec["annual_layer2"] = lam * s["L2"]
            # nonparametric bootstrap
            bs = []
            for b in range(B_boot):
                yb = rng.choice(y, len(y), replace=True)
                thb = fit(fam, est, yb, d, u, k=k)
                if thb is None:
                    continue
                vb, tb = var_tvar(fam, thb, d)
                bs.append((thb["alpha"], vb, tb, layer(fam, thb, d, *layers[1])))
            bs = np.array(bs) if bs else np.full((1, 4), np.nan)
            for j, nm in enumerate(("alpha", "VaR", "TVaR", "L2")):
                col = bs[:, j]
                rec[f"{nm}_lo"] = float(np.nanquantile(col, 0.025)) if np.isfinite(col).any() else np.nan
                rec[f"{nm}_hi"] = float(np.nanquantile(col, 0.975)) if np.isfinite(col).any() else np.nan
            rec["TVaR_inf_share"] = float(np.mean(~np.isfinite(bs[:, 2])))
            rec["boot_ok"] = len(bs)
            # parametric bootstrap Anderson-Darling (uncensored samples only)
            if u is None and B_gof > 0:
                a0 = ad_stat(fam, th, y, d); cnt, m = 0, 0
                for b in range(B_gof):
                    yb = rsample(fam, th, len(y), d, rng)
                    thb = fit(fam, est, yb, d, None, k=k)
                    if thb is None:
                        continue
                    m += 1; cnt += ad_stat(fam, thb, yb, d) >= a0
                rec["AD"] = a0; rec["AD_p"] = (cnt + 1) / (m + 1)
            rows.append(rec)
            print(name, fam, est, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in rec.items() if kk in ("alpha", "sigma", "VaR", "TVaR", "AD_p", "VaR_lo", "VaR_hi")}, flush=True)
    return pd.DataFrame(rows), khat, prof


def norwegian_hetero_mle(x, dvec, mu):
    """MLE with observation-specific truncation points (Pareto I, II, IV at mu)."""
    out = {}
    a1 = len(x) / np.sum(np.log(x / dvec)); out["Pareto I"] = {"alpha": a1}

    def nll2(t):
        a, s = np.exp(t)
        return -np.sum(np.log(a / s) - (a + 1) * np.log1p((x - mu) / s) + a * np.log1p((dvec - mu) / s))
    r = optimize.minimize(nll2, np.log([2.0, np.median(x - mu)]), method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-9, "fatol": 1e-9})
    out["Pareto II"] = {"alpha": float(np.exp(r.x[0])), "sigma": float(np.exp(r.x[1])), "nll": float(r.fun)}

    def nll4(t, k):
        a, s = np.exp(t)
        z = x / s; zd = dvec / s  # Pareto IV with location 0
        return -np.sum(np.log(a / (k * s)) + (1 / k - 1) * np.log(z) - (a + 1) * np.log1p(z ** (1 / k)) + a * np.log1p(zd ** (1 / k)))
    best = None
    for k in np.arange(0.3, 2.51, 0.05):
        r = optimize.minimize(nll4, np.log([2.0, np.median(x - mu)]), args=(k,), method="Nelder-Mead", options={"maxiter": 4000})
        if best is None or r.fun < best[1]:
            best = (float(k), float(r.fun), r.x)
    out["Pareto IV"] = {"alpha": float(np.exp(best[2][0])), "sigma": float(np.exp(best[2][1])), "k": best[0], "nll": best[1]}
    return out


if __name__ == "__main__":
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    B_boot = int(os.environ.get("BBOOT", "300")); B_gof = int(os.environ.get("BGOF", "200"))
    D = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed"))
    dan = pd.read_csv(os.path.join(D,'danish_fire.csv'))["Loss"].to_numpy(float)
    nf = pd.read_csv(os.path.join(D,'norwegian_fire.csv'))
    sec = pd.read_csv(os.path.join(D,'secura_re.csv'))["size"].to_numpy(float)
    nf_idx = (nf.Loss2012 / nf.Loss).to_numpy(); nf_x = nf.Loss2012.to_numpy(float); nf_d = 500.0 * nf_idx
    d_common = float(np.max(nf_d)); nor = nf_x[nf_x >= d_common]
    res, meta = [], {}
    jobs = [
        ("Danish", dan, 1.0, None, [(5, 5), (15, 5), (30, 5)], len(dan) / 11.0),
        ("Norwegian", nor, d_common, None, [(10000, 10000), (20000, 30000), (50000, 50000)], len(nor) / 21.0),
        ("Secura", sec / 1e6, 1.2, None, [(2.0, 1.0), (3.0, 2.0), (5.0, 5.0)], len(sec) / 14.0),
        ("Secura (u=4)", sec / 1e6, 1.2, 4.0, [(2.0, 1.0), (3.0, 1.0), (3.5, 0.5)], len(sec) / 14.0),
    ]
    which = os.environ.get("ONLY")
    for name, y, d, u, layers, lam in jobs:
        if which and which != name:
            continue
        t0 = time.time()
        csv_path = os.path.join(outdir, f"cs_{name.split()[0].lower()}{'_cens' if u else ''}.csv")
        if os.path.exists(csv_path):
            meta[name] = {"khat": float(pd.read_csv(csv_path).k_hat.iloc[0]), "profile": [], "secs": 0.0}
            print("skip", name, flush=True); continue
        kfix = meta.get("Secura", {}).get("khat") if name == "Secura (u=4)" else None
        df, khat, prof = analyse(name, np.minimum(y, u) if u else y, d, u, layers, lam, B_boot, B_gof if u is None else 0, seed=2026, kfix=kfix, out_dir=outdir)
        df["k_hat"] = khat
        df["layers"] = json.dumps(layers)
        df.to_csv(os.path.join(outdir, f"cs_{name.split()[0].lower()}{'_cens' if u else ''}.csv"), index=False)
        meta[name] = {"khat": khat, "profile": [(k, ll) for k, ll, _ in prof], "secs": time.time() - t0}
        # k sensitivity (MLE) for Pareto IV
        sens = []
        for k in (0.5, 1.0, 1.5, 2.0, khat):
            th = fit("Pareto IV", "MLE", np.minimum(y, u) if u else y, d, u, k=float(k))
            if th:
                v, t = var_tvar("Pareto IV", th, d)
                sens.append({"data": name, "k": float(k), "alpha": th["alpha"], "tail_index": th["alpha"] / k, "VaR": v, "TVaR": t,
                             "loglik": loglik("Pareto IV", th, np.minimum(y, u) if u else y, d, u)})
        pd.DataFrame(sens).to_csv(os.path.join(outdir, f"cs_ksens_{name.split()[0].lower()}{'_cens' if u else ''}.csv"), index=False)
        print("done", name, round(time.time() - t0, 1), "s", flush=True)
    if not which or which == "Norwegian":
        het = norwegian_hetero_mle(nf_x, nf_d, mu=float(nf_d.min()))
        json.dump(het, open(os.path.join(outdir, "cs_norwegian_hetero_mle.json"), "w"), indent=1)
    json.dump({k: {"khat": v["khat"], "secs": v["secs"]} for k, v in meta.items()}, open(os.path.join(outdir, "cs_meta.json"), "w"), indent=1)
