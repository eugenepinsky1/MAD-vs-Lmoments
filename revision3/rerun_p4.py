"""Round-3 re-run of the nine Pareto IV cells in which an estimator failed in
some replications (all L-moment non-convergence, at most 2.8%), on the
original seeds, so that the quantile criteria can be computed on common
replications (analyze_r3.py).  Writes the raw cell file and the round-1
MAD-Q fix file, as in rounds 1 and 2.

Usage: python rerun_p4.py OUTDIR
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("..", os.path.join("..", "revision"), os.path.join("..", "revision2"), "."):
    sys.path.insert(0, os.path.join(HERE, p))
import ext_mc, pIV_fix_mc

CELLS = [  # (block, k, alpha, F(d), censoring, n)
    ("published", 2.0, 0.8, 0.00, 0.00, 100), ("published", 2.0, 0.8, 0.00, 0.00, 250),
    ("published", 2.0, 0.8, 0.25, 0.00, 100), ("published", 2.0, 0.8, 0.25, 0.00, 250),
    ("published", 2.0, 0.8, 0.50, 0.00, 100), ("published", 2.0, 0.8, 0.50, 0.00, 250),
    ("new", 2.0, 0.8, 0.50, 0.00, 1000),
    ("published", 2.0, 5.0, 0.00, 0.00, 100), ("published", 2.0, 5.0, 0.00, 0.05, 100),
]


def specs():
    out = []
    for s in ext_mc.published_specs() + ext_mc.new_specs():
        if s["family"] == "Pareto IV" and (s["block"], s["k"], s["alpha"], s["Fd"], s["cens"], s["n"]) in CELLS:
            out.append(s)
    return out


if __name__ == "__main__":
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    S = specs(); print("cells", len(S), flush=True)
    for s in S:
        ext_mc._job((s, outdir)); pIV_fix_mc.run(s, outdir)
        print("done", ext_mc.cell_name(s), flush=True)
