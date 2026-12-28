"""Round-3 re-run of every Pareto II cell (original and extended grid) on the
original seeds.  For each replication and estimator it stores the shape and
the EXCESS scale sigma_d, so that no fit is discarded merely because the
implied ground-up scale is non-positive; MAD-Q is stored with the round-3
root rule and, for the reproduction check, with the round-2 rule.

Usage: python rerun_p2.py OUTDIR
"""
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("..", os.path.join("..", "revision"), os.path.join("..", "revision2"), "."):
    sys.path.insert(0, os.path.join(HERE, p))
import risk_estimators as RE
import ext_mc, capfix, r3fix

EST = ["MAD-Q", "MLE", "Quantile", "L-moments"]


def specs():
    return [s for s in ext_mc.published_specs() + ext_mc.new_specs() if s["family"] == "Pareto II (GPD)"]


def madq_round2(y_obs, d, u):
    ex, cap = r3fix._excess(y_obs, d, u)
    if cap is None:
        a, sd, _ = RE._fit_madq_lomax(ex, None)
    else:
        a, sd, _ = capfix.fit_madq_lomax_capfix(ex, cap)
    return a, sd


def job(args):
    spec, outdir = args
    path = os.path.join(outdir, "r3_" + ext_mc.cell_name(spec))
    if os.path.exists(path):
        return path, 0.0
    t0 = time.time()
    fam, a = spec["family"], spec["alpha"]
    rng = np.random.default_rng(spec["seed"])
    theta = {"alpha": a, "sigma": 1.0, "mu": 0.0, "k": 1.0}
    d = RE._calibrate_d(fam, a, 1.0, spec["Fd"], 0.0, k=1.0)
    u = RE._calibrate_u(fam, a, 1.0, d, spec["cens"], 0.0, k=1.0)
    n_draw = int(np.ceil(spec["n"] / max(1.0 - spec["Fd"], 1e-6)))
    R = spec["n_rep"]
    A = np.full((R, 4), np.nan); SD = np.full((R, 4), np.nan)
    A2 = np.full(R, np.nan); SD2 = np.full(R, np.nan)
    for r in range(R):
        Y, _ = RE.simulate_trunc_censored(rng, fam, theta, d, u, N=n_draw)
        if len(Y) < 8:
            continue
        y_obs, delta, _ = RE._prepare_sample(Y, d, u)
        if len(y_obs) < 5:
            continue
        for j, est in enumerate(EST):
            try:
                if est == "MLE":
                    al, sg = RE._mle_pareto_II_trunc(y_obs, delta, d, u, 0.0)
                    sd = sg + d if np.isfinite(sg) else np.nan
                else:
                    al, sd = r3fix.fit_pareto_II_excess(est, y_obs, d, u, 0.0)
            except Exception:
                continue
            if np.isfinite(al) and np.isfinite(sd) and al > 0 and sd > 0:
                A[r, j], SD[r, j] = al, sd
        try:
            al, sd = madq_round2(y_obs, d, u)
            if np.isfinite(al) and np.isfinite(sd) and al > 0 and sd > 0:
                A2[r], SD2[r] = al, sd
        except Exception:
            pass
    np.savez_compressed(path, A=A, SD=SD, A2=A2, SD2=SD2, d=d, u=(np.nan if u is None else u))
    return path, time.time() - t0


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    S = specs(); S.sort(key=lambda s: s["n"] == 1000)
    print("cells", len(S), flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("NJOBS", "2"))) as pool:
        for i, (p, dt) in enumerate(pool.map(job, [(s, outdir) for s in S], chunksize=1)):
            print(f"{i+1}/{len(S)} {os.path.basename(p)} {dt:.0f}s", flush=True)
