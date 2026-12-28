"""Round 3: refresh the eight original-grid Monte Carlo tables.

The printed entries are those of the first submission, which the re-runs
match to rounding.  An entry is changed only where the round-3 metric,
rounded as printed, differs from the round-2 metric rounded the same way;
it is then replaced by the round-3 value and wrapped in \\ZRev.

Usage: python update_grid_tables.py MAIN_TEX ROUND3_METRICS_CSV ROUND2_METRICS_CSV
"""
import os, re, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "revision"))
import make_tables as MT

if __name__ == "__main__":
    tex_path, met3, met2 = sys.argv[1], sys.argv[2], sys.argv[3]
    dic = lambda m: {(*MT.key(r), r["estimator"]): r for _, r in m[m.block == "published"].iterrows()}
    c3, c2 = dic(pd.read_csv(met3)), dic(pd.read_csv(met2))
    tex = open(tex_path).read(); nchg = 0
    for label, (fam, k, kind) in MT.TABLES.items():
        a, b = MT.table_block(tex, label)
        block = tex[a:b]; newblock = block
        for line, alpha, cells in MT.rows_of_block(block):
            Fd, cens, n = float(cells[1]), float(cells[2]), int(cells[3])
            vals = cells[4:12]; newvals = list(vals)
            for j, est in enumerate(MT.EST):
                kk = (fam, k, alpha, Fd, cens, n, est)
                cols = ("bias_alpha", "rmse_alpha") if kind == "alpha" else ("q_bias", "q_rmse")
                for t, col in enumerate(cols):
                    if MT.fmt(c3[kk][col]) != MT.fmt(c2[kk][col]):
                        newvals[2 * j + t] = "\\ZRev{" + MT.fmt(c3[kk][col]) + "}"; nchg += 1
            if newvals != vals:
                newblock = newblock.replace(line, " & ".join(cells[:4] + newvals) + " \\\\", 1)
        tex = tex[:a] + newblock + tex[b:]
    open(tex_path, "w").write(tex)
    print("entries changed:", nchg)
