"""Re-fit corrected censored L-moments on every censored Pareto I / II cell (same seeds)."""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import risk_estimators as RE
import ext_mc, lmom_fix as LF


def run(spec, outdir):
    path = os.path.join(outdir, "lfix_" + ext_mc.cell_name(spec))
    if os.path.exists(path):
        return path, 0.0
    t = time.time()
    fam, a = spec["family"], spec["alpha"]
    rng = np.random.default_rng(spec["seed"])
    theta = {"alpha": a, "sigma": 1.0, "mu": 0.0, "k": 1.0}
    d = RE._calibrate_d(fam, a, 1.0, spec["Fd"], 0.0)
    u = RE._calibrate_u(fam, a, 1.0, d, spec["cens"], 0.0)
    n_draw = int(np.ceil(spec["n"] / max(1.0 - spec["Fd"], 1e-6)))
    R = spec["n_rep"]
    A = np.full(R, np.nan); S = np.full(R, np.nan); Q = np.full(R, np.nan); QC = np.full(R, np.nan)
    B = np.zeros(R, bool); OK = np.zeros(R, bool)
    for r in range(R):
        Y, _ = RE.simulate_trunc_censored(rng, fam, theta, d, u, N=n_draw)
        if len(Y) < 8:
            continue
        try:
            if fam == "Pareto I":
                d_fit = max(d, 1.0)
                y_obs, _, _ = RE._prepare_sample(Y, d_fit, u)
                al = LF.lmom_pareto_I(y_obs, d_fit, u); sg = 1.0
                q = RE.var_tvar_pareto_I(al, 1.0)[0] if np.isfinite(al) and al > 0 else np.nan
                qc = ext_mc.cond_quantile(fam, al, 1.0, 0.0, 1.0, d_fit)
            else:
                y_obs, _, _ = RE._prepare_sample(Y, d, u)
                al, sg = LF.lmom_pareto_II_trunc(y_obs, d, 0.0, u)
                q = RE.var_tvar_pareto_II(al, sg, 0.0)[0] if (np.isfinite(al) and np.isfinite(sg)) else np.nan
                qc = ext_mc.cond_quantile(fam, al, sg, 0.0, 1.0, d)
        except Exception:
            continue
        if not (np.isfinite(al) and al > 0 and np.isfinite(sg) and sg > 0):
            continue
        OK[r] = True; A[r] = al; S[r] = sg; Q[r] = q; QC[r] = qc
        B[r] = RE._at_alpha_bound(al)
    np.savez_compressed(path, A=A, S=S, Q=Q, QC=QC, B=B, OK=OK)
    return path, time.time() - t


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    outdir = sys.argv[1]
    specs = [s for s in ext_mc.published_specs() + ext_mc.new_specs()
             if s["family"] in ("Pareto I", "Pareto II (GPD)") and s["cens"] > 0]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("NJOBS", "1"))) as pool:
        for i, (p, dt) in enumerate(pool.map(run, specs, [outdir] * len(specs))):
            print(f"{i+1}/{len(specs)} {os.path.basename(p)} {dt:.1f}s", flush=True)
