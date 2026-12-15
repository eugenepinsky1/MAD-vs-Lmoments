"""Extended Monte Carlo for the major revision (mathematics-4760435).

Re-runs the published 192-cell grid with the published seeds (so the
published bias/RMSE are reproduced exactly) and adds new cells:
  * censoring 20% and 40% (n = 100, 250),
  * n = 1000 (censoring 0, 5, 20, 40%),
  * censoring 60% at n = 250 (exercises the >50% node switch),
new cells use F(d) in {0, 0.5}.  Every replicate is stored so that
relative bias, relative RMSE, log-scale error, median absolute relative
error, P(underestimate), Monte Carlo SEs and paired comparisons can be
computed afterwards.  Estimators are the unmodified ones in
risk_estimators.py (repository commit 10f56b6).
"""
from __future__ import annotations
import os, sys, time
import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, REPO)
import risk_estimators as RE  # noqa: E402

EST = RE.ESTIMATORS
P = 0.995


def published_specs():
    specs = []
    for fam in ("Pareto I", "Pareto II (GPD)", "Pareto IV"):
        for k in ([0.5, 2.0] if fam == "Pareto IV" else [1.0]):
            for a in RE.MC_ALPHAS:
                for fd in [0.0, 0.25, 0.5]:
                    for c in [0.0, 0.05]:
                        for n in [100, 250]:
                            specs.append(dict(family=fam, alpha=a, k=k, Fd=fd, cens=c, n=n, n_rep=1000))
    ch = np.random.SeedSequence(42).spawn(len(specs))
    for s, c in zip(specs, ch):
        s["seed"] = int(c.generate_state(1, dtype=np.uint32)[0])
        s["block"] = "published"
    return specs


def new_specs():
    specs = []
    combos = []
    for c in (0.20, 0.40):
        for n in (100, 250):
            combos.append((c, n))
    for c in (0.0, 0.05, 0.20, 0.40):
        combos.append((c, 1000))
    combos.append((0.60, 250))
    for fam in ("Pareto I", "Pareto II (GPD)", "Pareto IV"):
        for k in ([0.5, 2.0] if fam == "Pareto IV" else [1.0]):
            for a in RE.MC_ALPHAS:
                for fd in (0.0, 0.5):
                    for c, n in combos:
                        specs.append(dict(family=fam, alpha=a, k=k, Fd=fd, cens=c, n=n, n_rep=1000))
    ch = np.random.SeedSequence(2026).spawn(len(specs))
    for s, c in zip(specs, ch):
        s["seed"] = int(c.generate_state(1, dtype=np.uint32)[0])
        s["block"] = "new"
    # Computational budget: n = 1000 cells of Pareto II and IV use 250
    # replications (the first 250 of the 1000-replication random stream);
    # Pareto I keeps 1000.  Seeds are assigned before this step.
    for s in specs:
        if s["n"] == 1000 and s["family"] != "Pareto I":
            s["n_rep"] = 250
    # Pareto IV new cells are run with truncation only (F(d) = 0.5); the
    # untruncated Pareto IV cases are in the original grid.
    return [s for s in specs if not (s["family"] == "Pareto IV" and s["Fd"] == 0.0)]


def cond_quantile(family, alpha, sigma, mu, k, d, p=P):
    """Per-payment quantile: p-quantile of X | X > d under the fitted model."""
    if not (np.isfinite(alpha) and np.isfinite(sigma) and alpha > 0 and sigma > 0):
        return np.nan
    if family == "Pareto I":
        base = max(d, sigma)
        return base * (1.0 - p) ** (-1.0 / alpha)
    if family == "Pareto II (GPD)":
        sd = sigma + max(d - mu, 0.0)
        return max(d, mu) + sd * ((1.0 - p) ** (-1.0 / alpha) - 1.0)
    # Pareto IV
    Fd = float(RE.F_pareto_IV(np.array([d]), alpha, k, sigma, mu)[0]) if d > mu else 0.0
    c = Fd + p * (1.0 - Fd)
    return float(RE.Q_pareto_IV(c, alpha, k, sigma, mu))


def run_cell(spec):
    fam, a, k = spec["family"], spec["alpha"], spec["k"]
    rng = np.random.default_rng(spec["seed"])
    sigma, mu = 1.0, 0.0
    theta = {"alpha": a, "sigma": sigma, "mu": mu, "k": k}
    d = RE._calibrate_d(fam, a, sigma, spec["Fd"], mu, k=k)
    u = RE._calibrate_u(fam, a, sigma, d, spec["cens"], mu, k=k)
    q_true = RE._family_q995(fam, a, sigma, mu, k=k)
    qc_true = cond_quantile(fam, a, sigma, mu, k, d)
    retain = max(1.0 - float(spec["Fd"]), 1e-6)
    n_draw = int(np.ceil(spec["n"] / retain))
    R, E = spec["n_rep"], len(EST)
    A = np.full((R, E), np.nan); S = np.full((R, E), np.nan)
    Q = np.full((R, E), np.nan); QC = np.full((R, E), np.nan)
    B = np.zeros((R, E), bool); OK = np.zeros((R, E), bool)
    T = np.full((R, E), np.nan)
    nobs = np.zeros(R, int); ncens = np.zeros(R, int)
    for r in range(R):
        Y, delta = RE.simulate_trunc_censored(rng, fam, theta, d, u, N=n_draw)
        nobs[r] = len(Y); ncens[r] = int((~delta).sum())
        if len(Y) < 8:
            continue
        d_fit = max(d, sigma) if fam == "Pareto I" else d
        for j, est in enumerate(EST):
            try:
                if fam == "Pareto I":
                    fit = RE.fit_pareto_I(Y, d_fit, u, est, sigma=sigma)
                elif fam == "Pareto II (GPD)":
                    fit = RE.fit_pareto_II(Y, d, u, est)
                else:
                    fit = RE.fit_pareto_IV(Y, d, u, est, k=k, with_tvar=False)
            except Exception:
                continue
            ah = fit.params.get("alpha", np.nan)
            if (not fit.converged) or (not np.isfinite(ah)):
                continue
            sh = fit.params.get("sigma", np.nan)
            OK[r, j] = True; A[r, j] = ah; S[r, j] = sh; B[r, j] = fit.boundary
            Q[r, j] = fit.var995; T[r, j] = fit.runtime_ms
            try:
                QC[r, j] = cond_quantile(fam, ah, sh, mu, k, d_fit if fam == "Pareto I" else d)
            except Exception:
                pass
    return dict(A=A, S=S, Q=Q, QC=QC, B=B, OK=OK, T=T, nobs=nobs, ncens=ncens,
                q_true=q_true, qc_true=qc_true, d=d, u=(np.nan if u is None else u))


def cell_name(s):
    return (f"{s['block']}_{s['family'].split(' (')[0].replace(' ', '')}_k{s['k']}_a{s['alpha']}"
            f"_Fd{s['Fd']}_c{s['cens']}_n{s['n']}.npz")


def _job(args):
    spec, outdir = args
    path = os.path.join(outdir, cell_name(spec))
    if os.path.exists(path):
        return path, 0.0
    t = time.time()
    res = run_cell(spec)
    meta = {k: spec[k] for k in ("family", "alpha", "k", "Fd", "cens", "n", "n_rep", "seed", "block")}
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, meta=np.array([repr(meta)]), est=np.array(EST), **res)
    os.replace(tmp, path)
    return path, time.time() - t


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    outdir = sys.argv[1]
    which = sys.argv[2] if len(sys.argv) > 2 else "all"
    os.makedirs(outdir, exist_ok=True)
    specs = []
    if which in ("all", "published"):
        specs += published_specs()
    if which in ("all", "new"):
        specs += new_specs()
    # published cells first, then new cells with n <= 250, then n = 1000
    specs.sort(key=lambda s: (s["block"] != "published", s["n"] == 1000))
    done = 0
    with ProcessPoolExecutor(max_workers=int(os.environ.get("NJOBS", "2"))) as pool:
        for path, dt in pool.map(_job, [(s, outdir) for s in specs], chunksize=1):
            done += 1
            print(f"{done}/{len(specs)} {os.path.basename(path)} {dt:.1f}s", flush=True)
