"""Round-2 re-run (Reviewer 3, comment 3): every Pareto II and Pareto IV cell
with 20% or 40% censoring, on the original seeds.

For each cell this writes, into OUTDIR,
  <cell>.npz        all four estimators as in ext_mc.run_cell (raw code),
  lfix_<cell>.npz   corrected censored L-moments (Pareto II; round 1),
  fix_<cell>.npz    MAD-Q with the round-2 quartile correction (capfix),
  fixold_<cell>.npz MAD-Q as reported in round 1 (madq_fix for Pareto IV,
                    the unmodified code for Pareto II), used only to check
                    that the re-run reproduces the published round-1 rows.
analyze_mc.load_cell applies fix_ to MAD-Q and lfix_ to L-moments.
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "revision")); sys.path.insert(0, HERE)
import risk_estimators as RE
import ext_mc, madq_fix, lmom_fix_mc, capfix


def specs():
    return [s for s in ext_mc.published_specs() + ext_mc.new_specs()
            if s["family"] in ("Pareto II (GPD)", "Pareto IV") and s["cens"] in (0.20, 0.40)]


def madq_run(spec, outdir, which):
    path = os.path.join(outdir, f"{which}_" + ext_mc.cell_name(spec))
    if os.path.exists(path):
        return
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
            if which == "fix":
                if fam == "Pareto IV":
                    al, sg, _ = capfix.fit_madq_pareto_IV_capfix(y_obs, d, u, k, 0.0)
                else:
                    al, sg, _ = capfix.fit_madq_pareto_II_capfix(y_obs, d, u, 0.0)
            else:
                if fam == "Pareto IV":
                    al, sg, _ = madq_fix.fit_madq_pareto_IV_fixed(y_obs, d, u, k, 0.0)
                else:
                    al, sg, _ = RE._fit_madq_pareto_II(y_obs, d, u, 0.0)
        except Exception:
            continue
        if not (np.isfinite(al) and np.isfinite(sg) and al > 0 and sg > 0):
            continue
        OK[r] = True; A[r] = al; S[r] = sg; B[r] = RE._at_alpha_bound(al)
        if fam == "Pareto IV":
            Q[r] = RE.var_tvar_pareto_IV(al, sg, k, 0.0, with_tvar=False)[0]
        else:
            Q[r] = RE.var_tvar_pareto_II(al, sg, 0.0)[0]
        QC[r] = ext_mc.cond_quantile(fam, al, sg, 0.0, k, d)
    np.savez_compressed(path, A=A, S=S, Q=Q, QC=QC, B=B, OK=OK)


def job(args):
    spec, outdir = args
    t = time.time()
    ext_mc._job((spec, outdir))
    if spec["family"] == "Pareto II (GPD)":
        lmom_fix_mc.run(spec, outdir)
    madq_run(spec, outdir, "fixold")
    madq_run(spec, outdir, "fix")
    return ext_mc.cell_name(spec), time.time() - t


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    S = specs()
    S.sort(key=lambda s: s["n"] == 1000)
    print("cells", len(S), flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("NJOBS", "2"))) as pool:
        for i, (nm, dt) in enumerate(pool.map(job, [(s, outdir) for s in S], chunksize=1)):
            print(f"{i+1}/{len(S)} {nm} {dt:.0f}s", flush=True)
