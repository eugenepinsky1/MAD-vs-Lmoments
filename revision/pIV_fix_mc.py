"""Re-fit corrected MAD-Q on every censored Pareto IV cell, same seeds/samples."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import risk_estimators as RE
import ext_mc, madq_fix


def run(spec, outdir):
    path = os.path.join(outdir, "fix_" + ext_mc.cell_name(spec))
    if os.path.exists(path):
        return path, 0.0
    t = time.time()
    fam, a, k = spec["family"], spec["alpha"], spec["k"]
    rng = np.random.default_rng(spec["seed"])
    theta = {"alpha": a, "sigma": 1.0, "mu": 0.0, "k": k}
    d = RE._calibrate_d(fam, a, 1.0, spec["Fd"], 0.0, k=k)
    u = RE._calibrate_u(fam, a, 1.0, d, spec["cens"], 0.0, k=k)
    n_draw = int(np.ceil(spec["n"] / max(1.0 - spec["Fd"], 1e-6)))
    R = spec["n_rep"]
    A = np.full(R, np.nan); S = np.full(R, np.nan); Q = np.full(R, np.nan); QC = np.full(R, np.nan)
    B = np.zeros(R, bool); OK = np.zeros(R, bool)
    for r in range(R):
        Y, _ = RE.simulate_trunc_censored(rng, fam, theta, d, u, N=n_draw)
        if len(Y) < 8:
            continue
        y_obs, _, _ = RE._prepare_sample(Y, d, u)
        try:
            al, sg, _ = madq_fix.fit_madq_pareto_IV_fixed(y_obs, d, u, k, 0.0)
        except Exception:
            continue
        if not (np.isfinite(al) and np.isfinite(sg) and al > 0 and sg > 0):
            continue
        OK[r] = True; A[r] = al; S[r] = sg; B[r] = RE._at_alpha_bound(al)
        Q[r] = RE.var_tvar_pareto_IV(al, sg, k, 0.0, with_tvar=False)[0]
        QC[r] = ext_mc.cond_quantile(fam, al, sg, 0.0, k, d)
    np.savez_compressed(path, A=A, S=S, Q=Q, QC=QC, B=B, OK=OK)
    return path, time.time() - t


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    outdir = sys.argv[1]
    specs = [s for s in ext_mc.published_specs() + ext_mc.new_specs()
             if s["family"] == "Pareto IV" and s["cens"] > 0]
    specs.sort(key=lambda s: (s["block"] != "published", s["n"] == 1000))
    with ProcessPoolExecutor(max_workers=int(os.environ.get("NJOBS", "1"))) as pool:
        for i, (p, dt) in enumerate(pool.map(run, specs, [outdir] * len(specs))):
            print(f"{i+1}/{len(specs)} {os.path.basename(p)} {dt:.1f}s", flush=True)
