"""Update the manuscript's Monte Carlo tables and build the new ones.

* Checks every entry of the eight submitted MC tables against the re-run
  (uncorrected estimators, published seeds) and reports mismatches.
* Replaces only the entries changed by the two corrections, wrapped in the
  reviewer colour macro (\\YRev for the Pareto IV MAD-Q scale fix, \\XRev
  for the censored L-moment fix).
* Writes LaTeX for the new tables to tables/*.tex.
"""
from __future__ import annotations
import os, re, sys
import numpy as np, pandas as pd

EST = ["MAD-Q", "MLE", "Quantile", "L-moments"]
TABLES = {  # label -> (family, k, kind)
    "tab:mc-bias-rmse-pareto1": ("Pareto I", 1.0, "alpha"),
    "tab:mc-q995-pareto1": ("Pareto I", 1.0, "q"),
    "tab:mc-bias-rmse-pareto2": ("Pareto II (GPD)", 1.0, "alpha"),
    "tab:mc-q995-pareto2": ("Pareto II (GPD)", 1.0, "q"),
    "tab:mc-bias-rmse-pareto4": ("Pareto IV", 0.5, "alpha"),
    "tab:mc-q995-pareto4": ("Pareto IV", 0.5, "q"),
    "tab:mc-bias-rmse-pareto4-k2": ("Pareto IV", 2.0, "alpha"),
    "tab:mc-q995-pareto4-k2": ("Pareto IV", 2.0, "q"),
}


def fmt(x):
    if x is None or not np.isfinite(x):
        return "---"
    a = abs(x)
    if a == 0:
        return "0"
    if a < 1e-3:
        m, e = f"{x:.2e}".split("e")
        return f"${m}\\times 10^{{{int(e)}}}$"
    if a < 0.1:
        s = f"{x:.2g}"
        return s
    if a < 10:
        return f"{x:.2f}"
    if a < 100:
        return f"{x:.2f}"
    if a < 1000:
        return f"{x:.1f}"
    if a < 1e4:
        s = f"{x:,.0f}".replace(",", "{,}")
        return s
    m, e = f"{x:.2e}".split("e")
    return f"${m}\\times 10^{{{int(e)}}}$"


def parse_num(tok):
    tok = tok.strip().strip("$")
    m = re.match(r"(-?[\d.]+)\\times 10\^\{(-?\d+)\}", tok)
    if m:
        return float(m.group(1)) * 10 ** int(m.group(2))
    tok = tok.replace("{,}", "")
    try:
        return float(tok)
    except ValueError:
        return np.nan


def table_block(tex, label):
    i = tex.index("\\label{" + label + "}")
    a = tex.index("\\midrule", i)
    b = tex.index("\\bottomrule", i)
    return a, b


def rows_of_block(block):
    out = []
    alpha = None
    for line in block.split("\n"):
        if "&" not in line:
            continue
        cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
        m = re.search(r"\\multirow\{\d+\}\{\*\}\{([\d.]+)\}", cells[0])
        if m:
            alpha = float(m.group(1))
        out.append((line, alpha, cells))
    return out


def key(r):
    return (r["family"], float(r["k"]), float(r["alpha"]), float(r["Fd"]), float(r["cens"]), int(r["n"]))


def update(tex, mcor, msub, tol=0.02):
    report = []
    cor = {(*key(r), r["estimator"]): r for _, r in mcor[mcor.block == "published"].iterrows()}
    sub = {(*key(r), r["estimator"]): r for _, r in msub.iterrows()}
    for label, (fam, k, kind) in TABLES.items():
        a, b = table_block(tex, label)
        block = tex[a:b]
        newblock = block
        for line, alpha, cells in rows_of_block(block):
            Fd, cens, n = float(cells[1]), float(cells[2]), int(cells[3])
            vals = cells[4:12]
            newvals = list(vals)
            for j, est in enumerate(EST):
                kk = (fam, k, alpha, Fd, cens, n, est)
                rs, rc = sub[kk], cor[kk]
                cols = ("bias_alpha", "rmse_alpha") if kind == "alpha" else ("q_bias", "q_rmse")
                for t, col in enumerate(cols):
                    pub = parse_num(vals[2 * j + t])
                    mine = rs[col]
                    if np.isfinite(pub) and np.isfinite(mine):
                        rel = abs(pub - mine) / max(abs(pub), 1e-12)
                        # the table rounds to 2-4 significant figures
                        if rel > tol and abs(pub - mine) > 0.0051:
                            report.append((label, alpha, Fd, cens, n, est, col, pub, mine))
                    changed = cens > 0 and ((est == "MAD-Q" and fam == "Pareto IV") or
                                            (est == "L-moments" and fam in ("Pareto I", "Pareto II (GPD)")))
                    if changed:
                        macro = "\\YRev" if est == "MAD-Q" else "\\XRev"
                        newvals[2 * j + t] = macro + "{" + fmt(rc[col]) + "}"
            if newvals != vals:
                newline = " & ".join(cells[:4] + newvals) + " \\\\"
                newblock = newblock.replace(line, newline, 1)
        tex = tex[:a] + newblock + tex[b:]
    return tex, report


if __name__ == "__main__":
    tex_path, met_dir = sys.argv[1], sys.argv[2]
    mcor = pd.read_csv(os.path.join(met_dir, "mc_metrics_corrected.csv"))
    msub = pd.read_csv(os.path.join(met_dir, "mc_metrics_submitted.csv"))
    tex = open(tex_path).read()
    tex, report = update(tex, mcor, msub)
    print("entries differing from the submitted tables beyond rounding:", len(report))
    for r in report[:40]:
        print(r)
    open(tex_path, "w").write(tex)
