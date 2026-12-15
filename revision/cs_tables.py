"""LaTeX tables for the revised case studies (Section 5)."""
from __future__ import annotations
import os, sys, json
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rda_reader as RR

UNIT = {"Danish": (1.0, "MDKK"), "Norwegian": (1e-3, "MNOK (2012)"), "Secura": (1.0, "MEUR"), "Secura (u=4)": (1.0, "MEUR")}
FAMS = ["Pareto I", "Pareto II", "Pareto IV"]
EST = ["MAD-Q", "MLE", "Quantile", "L-moments"]


def f3(x):
    if x is None or not np.isfinite(x):
        return "$\\infty$" if (x is not None and np.isinf(x)) else "---"
    a = abs(x)
    if a >= 1e4:
        m, e = f"{x:.2e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"
    if a >= 1000:
        return f"{x:,.0f}".replace(",", "{,}")
    if a >= 100:
        return f"{x:.0f}"
    if a >= 10:
        return f"{x:.1f}"
    if a >= 1:
        return f"{x:.2f}"
    if a >= 0.01:
        return f"{x:.3f}"
    return f"{x:.2g}"


def ci(lo, hi):
    return f"[{f3(lo)}, {f3(hi)}]"


def pval(p):
    if not np.isfinite(p):
        return "---"
    return f"{p:.3f}" if p >= 0.005 else "$<0.005$"


def empirical(y, d, layers, B=1000, seed=7):
    rng = np.random.default_rng(seed)
    def stats(z):
        v = np.quantile(z, 0.995); t = z[z >= v].mean()
        L = [np.mean(np.clip(z - a, 0, w)) for a, w in layers]
        return v, t, L
    v, t, L = stats(y)
    bs = np.array([[*stats(yb)[:2], stats(yb)[2][1]] for yb in (rng.choice(y, len(y)) for _ in range(B))])
    return dict(VaR=v, TVaR=t, L=L, VaR_lo=np.quantile(bs[:, 0], .025), VaR_hi=np.quantile(bs[:, 0], .975),
                L2_lo=np.quantile(bs[:, 2], .025), L2_hi=np.quantile(bs[:, 2], .975), n_above=int((y > v).sum()))


def fit_table(df, name, y, d, label, caption):
    sc, unit = UNIT[name]
    layers = json.loads(df.layers.iloc[0])
    emp = empirical(y, d, layers)
    L = []
    L.append("\\begin{table}[!htbp]\n\\begin{adjustwidth}{-\\extralength}{0cm}\n\\centering")
    L.append(f"\\caption{{{caption}}}\n\\label{{{label}}}")
    L.append("{\\scriptsize\\renewcommand{\\arraystretch}{0.9}\\setlength{\\tabcolsep}{2.5pt}")
    L.append("\\begin{tabular}{llcccccccc}\n\\toprule")
    lay = " & ".join(f"$L_{j+1}$" for j in range(3))
    L.append(f"Family & Estimator & $\\hat\\alpha$ [95\\% CI] & Tail idx & $\\mathrm{{VaR}}_{{0.995}}$ [95\\% CI] & $\\mathrm{{TVaR}}_{{0.995}}$ & $L_1$ & $L_2$ [95\\% CI] & $L_3$ & AD $p$ \\\\\n\\midrule")
    for fam in FAMS:
        for est in EST:
            r = df[(df.family == fam) & (df.estimator == est)]
            if r.empty or not np.isfinite(r.alpha.iloc[0]):
                L.append(f"{fam} & {est} & \\multicolumn{{8}}{{c}}{{no fit}} \\\\"); continue
            r = r.iloc[0]
            fl = fam + (f" ($k={r.k:.2f}$)" if fam == "Pareto IV" and est == "MAD-Q" else "")
            L.append(" & ".join([
                fl if est == "MAD-Q" else "", est,
                f"{r.alpha:.2f} [{r.alpha_lo:.2f}, {r.alpha_hi:.2f}]", f"{r.tail_index:.2f}",
                f"{f3(r.VaR*sc)} {ci(r.VaR_lo*sc, r.VaR_hi*sc)}", f3(r.TVaR * sc),
                f3(r.L1 * sc), f"{f3(r.L2*sc)} {ci(r.L2_lo*sc, r.L2_hi*sc)}", f3(r.L3 * sc), pval(r.get("AD_p", np.nan)),
            ]) + " \\\\")
        L.append("\\midrule")
    L.append(" & ".join(["Empirical", "---", "---", "---", f"{f3(emp['VaR']*sc)} {ci(emp['VaR_lo']*sc, emp['VaR_hi']*sc)}",
                         f3(emp["TVaR"] * sc), f3(emp["L"][0] * sc), f"{f3(emp['L'][1]*sc)} {ci(emp['L2_lo']*sc, emp['L2_hi']*sc)}",
                         f3(emp["L"][2] * sc), "---"]) + " \\\\")
    L.append("\\bottomrule\n\\end{tabular}}\n\\end{adjustwidth}\n\\end{table}")
    return "\n".join(L), emp


if __name__ == "__main__":
    res, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    D = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed"))
    dan = pd.read_csv(os.path.join(D,'danish_fire.csv'))["Loss"].to_numpy(float)
    nf = pd.read_csv(os.path.join(D,'norwegian_fire.csv'))
    sec = pd.read_csv(os.path.join(D,'secura_re.csv'))["size"].to_numpy(float) / 1e6
    nfd = 500 * (nf.Loss2012 / nf.Loss).to_numpy(); nfx = nf.Loss2012.to_numpy(float); dc = nfd.max(); nor = nfx[nfx >= dc]
    summ = {}
    for name, fn, y, d in (("Danish", "cs_danish.csv", dan, 1.0), ("Norwegian", "cs_norwegian.csv", nor, dc), ("Secura", "cs_secura.csv", sec, 1.2)):
        df = pd.read_csv(os.path.join(res, fn))
        lay = json.loads(df.layers.iloc[0]); sc, unit = UNIT[name]
        laytxt = ", ".join(f"$L_{j+1}$: {f3(w*sc)} xs {f3(a*sc)}" for j, (a, w) in enumerate(lay))
        cap = (f"{name} data, per-payment quantities above $d={f3(d*sc)}$ {unit} ($n={len(y):,}$".replace(",", "{,}") +
               f"). $L_j$ is the expected layer loss per loss ({laytxt}). Intervals: nonparametric bootstrap, 300 resamples "
               f"(empirical row: 1{{,}}000). AD $p$: parametric-bootstrap Anderson--Darling test, 200 replicates, estimator re-applied to each. "
               f"Tail idx is $\\alpha$ for Pareto~I and II and $\\alpha/k$ for Pareto~IV; TVaR is infinite when it is at most one. "
               f"Pareto~IV uses the profile-likelihood $\\hat k$ for all estimators.")
        tex, emp = fit_table(df, name, y, d, f"tab:cs-{name.lower()}", cap)
        open(os.path.join(out, f"tab_cs_{name.lower()}.tex"), "w").write(tex)
        summ[name] = {"empirical": {k: (float(v) if not isinstance(v, list) else [float(x) for x in v]) for k, v in emp.items()}}
    json.dump(summ, open(os.path.join(out, "cs_empirical.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
