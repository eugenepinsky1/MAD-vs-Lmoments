"""Round 3: refresh the fit rows of the case-study Tables (Danish, Norwegian,
Secura) and the Pareto rows of the aggregate table from the round-3 case
study output.  A cell whose printed value changes is wrapped in \\ZRev.

Usage: python update_cs_tables.py MAIN_TEX CS_DIR
"""
import os, re, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "revision"))
import cs_tables as CT
import case_studies as CS
from scipy import integrate


def mean_pp(fam, r, d):
    th = {"alpha": r.alpha, "sigma": r.sigma}
    if fam == "Pareto IV":
        th["k"] = r.k
    if CS.tail_index(fam, th) <= 1:
        return np.inf
    return integrate.quad(lambda p: float(CS.quant(fam, th, p, d)), 0, 1, limit=400)[0]

FAMS, EST = CT.FAMS, CT.EST


def row_cells(r, sc, fam, est):
    fl = fam + (f" ($k={r.k:.2f}$)" if fam == "Pareto IV" and est == "MAD-Q" else "")
    return [fl if est == "MAD-Q" else "", est,
            f"{r.alpha:.2f} [{r.alpha_lo:.2f}, {r.alpha_hi:.2f}]", f"{r.tail_index:.2f}",
            f"{CT.f3(r.VaR*sc)} {CT.ci(r.VaR_lo*sc, r.VaR_hi*sc)}", CT.f3(r.TVaR * sc),
            CT.f3(r.L1 * sc), f"{CT.f3(r.L2*sc)} {CT.ci(r.L2_lo*sc, r.L2_hi*sc)}", CT.f3(r.L3 * sc),
            CT.pval(r.get("AD_p", np.nan))]


def merge_row(old_line, new_cells):
    old_cells = [c.strip() for c in old_line.rstrip().rstrip("\\").rstrip().split("&")]
    out, n = [], 0
    for o, nw in zip(old_cells, new_cells):
        if o == nw.strip():
            out.append(o)
        else:
            out.append("\\ZRev{" + nw + "}"); n += 1
    return " & ".join(out) + " \\\\", n


if __name__ == "__main__":
    tex_path, cs = sys.argv[1], sys.argv[2]
    tex = open(tex_path).read(); total = 0
    for name, fn, label in (("Danish", "cs_danish.csv", "tab:cs-danish"),
                            ("Norwegian", "cs_norwegian.csv", "tab:cs-norwegian"),
                            ("Secura", "cs_secura.csv", "tab:cs-secura")):
        df = pd.read_csv(os.path.join(cs, fn)); sc, _ = CT.UNIT[name]
        i = tex.index("\\label{" + label + "}")
        a = tex.index("\\midrule", tex.index("Family & Estimator", i)) + len("\\midrule")
        b = tex.index("Empirical", a)
        block = tex[a:b]
        lines = [l for l in block.split("\n") if "&" in l]
        assert len(lines) == 12, (name, len(lines))
        newblock = block; k = 0
        for fam in FAMS:
            for est in EST:
                r = df[(df.family == fam) & (df.estimator == est)].iloc[0]
                nl, n = merge_row(lines[k], row_cells(r, sc, fam, est)); total += n
                if n:
                    newblock = newblock.replace(lines[k], nl, 1)
                    print(name, fam, est, "cells changed:", n)
                k += 1
        tex = tex[:a] + newblock + tex[b:]
    # aggregate table: Danish (MDKK) and Secura (MEUR)
    i = tex.index("\\label{tab:cs-aggregate}")
    a = tex.index("\\midrule", tex.index("Family & Estimator", i)) + len("\\midrule"); b = tex.index("\\bottomrule", a)
    block = tex[a:b]; lines = [l for l in block.split("\n") if "&" in l]
    dd = pd.read_csv(os.path.join(cs, "cs_danish.csv")); ss = pd.read_csv(os.path.join(cs, "cs_secura.csv"))
    newblock = block; k = 0
    for fam in FAMS:
        for est in EST:
            cells = ["Pareto " + fam.split()[1] if est == "MAD-Q" else "", est]
            for df, d0 in ((dd, 1.0), (ss, 1.2)):
                r = df[(df.family == fam) & (df.estimator == est)].iloc[0]
                slap = r.AggVaR_SLA + (r["lambda"] - 1) * mean_pp(fam, r, d0)
                cells += [CT.f3(r.AggVaR_sim), CT.f3(r.AggVaR_SLA), CT.f3(slap), CT.f3(r.annual_layer2)]
                if df is dd:
                    cells.append("")
            nl, n = merge_row(lines[k], cells); total += n
            if n:
                newblock = newblock.replace(lines[k], nl, 1); print("aggregate", fam, est, "cells changed:", n)
            k += 1
    tex = tex[:a] + newblock + tex[b:]
    open(tex_path, "w").write(tex)
    print("total cells changed:", total)
