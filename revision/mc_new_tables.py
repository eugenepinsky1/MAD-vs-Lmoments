"""New Monte Carlo tables for the revision (Sections 4.9-4.12, Appendix A)."""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_tables import fmt

EST = ["MAD-Q", "MLE", "Quantile", "L-moments"]
FAMLAB = [("Pareto I", 1.0, "Pareto~I"), ("Pareto II (GPD)", 1.0, "Pareto~II"),
          ("Pareto IV", 0.5, "Pareto~IV, $k=0.5$"), ("Pareto IV", 2.0, "Pareto~IV, $k=2$")]
mdir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
mc = pd.read_csv(os.path.join(mdir, "mc_metrics_corrected.csv"))
ms = pd.read_csv(os.path.join(mdir, "mc_metrics_submitted.csv"))
wc = pd.read_csv(os.path.join(mdir, "mc_winners_corrected.csv"))
ws = pd.read_csv(os.path.join(mdir, "mc_winners_submitted.csv"))
S = {}


def sel(df, fam, k):
    return df[(df.family == fam) & (np.isclose(df.k, k))]


# ---------------- Table: winners by criterion, original grid
crits = [("RMSE", "RMSE"), ("logRMSE", "log-RMSE"), ("MedARE", "MedARE"), ("P_under20", "$P(\\hat q<0.8q)$"), ("pp_logRMSE", "log-RMSE, per payment")]
L = ["\\begin{table}[!htbp]\n\\begin{adjustwidth}{-\\extralength}{0cm}\n\\centering",
     "\\caption{Original $192$-cell grid, corrected estimators: number of cells in which each estimator has the smallest value of each criterion for the ground-up $99.5\\%$ quantile (last column: per-payment quantile). In parentheses: cells in which the leader is decisively better than the runner-up (paired $t>1.96$ on replicate-wise squared errors or squared log errors; not defined for MedARE and $P(\\hat q<0.8q)$). Pareto~I: of the $48$ cells, $16$ are distinct problems (Section~\\ref{sec:truncation-invariance}); the counts over the $16$ cells with $F_\\theta(d)=0$ are given in brackets.}",
     "\\label{tab:mc-wins}", "{\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\begin{tabular}{ll" + "c" * len(crits) + "}\n\\toprule",
     "Family & Estimator & " + " & ".join(c[1] for c in crits) + " \\\\\n\\midrule"]
wpub = wc[wc.block == "published"]
for fam, k, lab in FAMLAB:
    w = sel(wpub, fam, k)
    for est in EST:
        cells = []
        for c, _ in crits:
            ww = w[(w.criterion == c)]
            nwin = int((ww.winner == est).sum())
            ndec = int(((ww.winner == est) & ww.decisive).sum())
            txt = f"{nwin}"
            if c in ("RMSE", "logRMSE", "pp_logRMSE"):
                txt += f" ({ndec})"
            if fam in ("Pareto I", "Pareto II (GPD)"):
                w0 = ww[ww.Fd == 0]
                txt += f" [{int((w0.winner == est).sum())}]"
            cells.append(txt)
            S[f"win_{fam}_{k}_{c}_{est}"] = nwin; S[f"dec_{fam}_{k}_{c}_{est}"] = ndec
        L.append(" & ".join([lab if est == "MAD-Q" else "", est] + cells) + " \\\\")
    L.append("\\midrule" if k != 2.0 else "\\bottomrule")
L.append("\\end{tabular}}\n\\end{adjustwidth}\n\\end{table}")
open(os.path.join(out, "tab_mc_wins.tex"), "w").write("\n".join(L))
for c, _ in crits:
    ww = wpub[wpub.criterion == c]
    for est in EST:
        S[f"tot_{c}_{est}"] = int((ww.winner == est).sum()); S[f"totdec_{c}_{est}"] = int(((ww.winner == est) & ww.decisive).sum())
wsp = ws[ws.criterion == "RMSE"]
for est in EST:
    S[f"sub_tot_RMSE_{est}"] = int((wsp.winner == est).sum())

# ---------------- Table: infinite-mean cells, criteria detail (alpha = 0.8, F(d)=0, n=250)
L = ["\\begin{table}[!htbp]\n\\begin{adjustwidth}{-\\extralength}{0cm}\n\\centering",
     "\\caption{Shape $\\alpha=0.8$, $F_\\theta(d)=0$, $n=250$: criteria for the ground-up $99.5\\%$ quantile, corrected estimators. RelBias: mean of $\\hat q/q-1$; log-RMSE: RMSE of $\\log(\\hat q/q)$; MedARE: median of $|\\hat q/q-1|$; $P_{-20}$: $P(\\hat q<0.8q)$. RMSE with its Monte Carlo standard error. For Pareto~IV with $k=2$ the tail index is $0.4$.}",
     "\\label{tab:mc-under}", "{\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\begin{tabular}{llc cccccc}\n\\toprule",
     "Family & Estimator & Cens. & RMSE (s.e.) & RelBias & log-RMSE & MedARE & $P_{-20}$ & RMSE$(\\hat\\xi)$ \\\\\n\\midrule"]
for fam, k, lab in FAMLAB:
    m = sel(mc[mc.block == "published"], fam, k)
    m = m[(m.alpha == 0.8) & (m.Fd == 0) & (m.n == 250)]
    for cens in (0.0, 0.05):
        for est in EST:
            r = m[(m.cens == cens) & (m.estimator == est)].iloc[0]
            L.append(" & ".join([lab if (est == "MAD-Q" and cens == 0) else "", est, f"{int(cens*100)}\\%",
                                 f"{fmt(r.q_rmse)} ({fmt(r.q_rmse_se)})", f"{r.q_relbias:.2f}", f"{r.q_logrmse:.2f}",
                                 f"{r.q_medare:.2f}", f"{r.q_p_under20:.2f}", f"{r.rmse_xi:.3f}"]) + " \\\\")
            S[f"a08_{fam}_{k}_{cens}_{est}"] = {c: float(r[c]) for c in ("q_rmse", "q_relbias", "q_logrmse", "q_medare", "q_p_under20")}
    L.append("\\midrule" if k != 2.0 else "\\bottomrule")
L.append("\\end{tabular}}\n\\end{adjustwidth}\n\\end{table}")
open(os.path.join(out, "tab_mc_under.tex"), "w").write("\n".join(L))

# ---------------- Table: corrections, before/after
L = ["\\begin{table}[!htbp]\n\\centering",
     "\\caption{Effect of the two corrections on the same simulated samples, $n=250$, $F_\\theta(d)=0.25$. Panel~A: MAD-Q for Pareto~IV with $5\\%$ censoring, ground-up $99.5\\%$ quantile. Panel~B: censored L-moments, $\\alpha=0.8$, bias and RMSE of $\\hat\\alpha$.}",
     "\\label{tab:mc-fixes}", "{\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\begin{tabular}{lc cc cc cc}\n\\toprule",
     "\\multicolumn{8}{l}{\\emph{A. Pareto~IV MAD-Q, $5\\%$ censoring}}\\\\",
     "& & \\multicolumn{2}{c}{Bias of $\\hat q$} & \\multicolumn{2}{c}{RMSE of $\\hat q$} & \\multicolumn{2}{c}{log-RMSE} \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
     "$k$ & $\\alpha$ & submitted & corrected & submitted & corrected & submitted & corrected \\\\\n\\midrule"]
for k in (0.5, 2.0):
    for a in (0.8, 1.2, 2.0, 5.0):
        f = lambda df: df[(df.family == "Pareto IV") & np.isclose(df.k, k) & (df.alpha == a) & (df.Fd == 0.25) & (df.cens == 0.05) & (df.n == 250) & (df.estimator == "MAD-Q")].iloc[0]
        r0, r1 = f(ms), f(mc[mc.block == "published"])
        L.append(" & ".join([f"{k}", f"{a}", fmt(r0.q_bias), fmt(r1.q_bias), fmt(r0.q_rmse), fmt(r1.q_rmse), f"{r0.q_logrmse:.2f}", f"{r1.q_logrmse:.2f}"]) + " \\\\")
        S[f"fixIV_{k}_{a}"] = {"bias0": float(r0.q_bias), "bias1": float(r1.q_bias), "rmse0": float(r0.q_rmse), "rmse1": float(r1.q_rmse), "lr0": float(r0.q_logrmse), "lr1": float(r1.q_logrmse), "qtrue": float(r1.q_true)}
L += ["\\midrule", "\\multicolumn{8}{l}{\\emph{B. Censored L-moments, $\\alpha=0.8$}}\\\\",
      "& & \\multicolumn{2}{c}{Bias of $\\hat\\alpha$} & \\multicolumn{2}{c}{RMSE of $\\hat\\alpha$} & \\multicolumn{2}{c}{log-RMSE of $\\hat q$} \\\\",
      "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
      "Family & Cens. & submitted & corrected & submitted & corrected & submitted & corrected \\\\\n\\midrule"]
for fam, lab in (("Pareto I", "Pareto~I"), ("Pareto II (GPD)", "Pareto~II")):
    for cens, blk in ((0.05, "published"), (0.2, "new"), (0.4, "new")):
        Fd = 0.25 if blk == "published" else 0.5
        f = lambda df: df[(df.family == fam) & (df.alpha == 0.8) & (df.Fd == Fd) & (df.cens == cens) & (df.n == 250) & (df.estimator == "L-moments")]
        r1 = f(mc).iloc[0]
        if blk == "published":
            r0 = f(ms).iloc[0]; b0, s0, l0 = r0.bias_alpha, r0.rmse_alpha, r0.q_logrmse
        else:
            b0 = s0 = l0 = np.nan
        L.append(" & ".join([lab if cens == 0.05 else "", f"{int(cens*100)}\\%" + ("" if blk == "published" else "$^\\dagger$"),
                             fmt(b0) if np.isfinite(b0) else "n.a.", fmt(r1.bias_alpha), fmt(s0) if np.isfinite(s0) else "n.a.", fmt(r1.rmse_alpha),
                             f"{l0:.2f}" if np.isfinite(l0) else "n.a.", f"{r1.q_logrmse:.2f}"]) + " \\\\")
        S[f"fixL_{fam}_{cens}"] = {"bias0": float(b0), "bias1": float(r1.bias_alpha), "rmse0": float(s0), "rmse1": float(r1.rmse_alpha)}
L.append("\\bottomrule\n\\end{tabular}}\n\n\\vspace{0.3em}{\\scriptsize $^\\dagger$ Extended grid, $F_\\theta(d)=0.5$; the submitted estimator was not run there.}\n\\end{table}")
open(os.path.join(out, "tab_mc_fixes.tex"), "w").write("\n".join(L))

# ---------------- Extended grid: wins by censoring level and n, log-RMSE criterion
new = wc[wc.block == "new"]
L = ["\\begin{table}[!htbp]\n\\centering",
     "\\caption{Extended grid: number of cells in which each estimator has the smallest log-RMSE of the ground-up $99.5\\%$ quantile (in parentheses: decisive, paired $t>1.96$), by censoring level and sample size, pooled over families, shapes and $F_\\theta(d)$. Cells per row in the last column.}",
     "\\label{tab:mc-extended}", "{\\footnotesize\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{lc cccc c}\n\\toprule", "Censoring & $n$ & MAD-Q & MLE & Quantile & L-moments & Cells \\\\\n\\midrule"]
nl = new[new.criterion == "logRMSE"]
for (c, n), g in nl.groupby(["cens", "n"]):
    cells = [f"{int((g.winner==e).sum())} ({int(((g.winner==e)&g.decisive).sum())})" for e in EST]
    L.append(" & ".join([f"{int(round(c*100))}\\%", f"{n:,}".replace(",", "{,}")] + cells + [str(len(g))]) + " \\\\")
    for e in EST:
        S[f"ext_{c}_{n}_{e}"] = int((g.winner == e).sum())
    S[f"ext_{c}_{n}_cells"] = len(g)
L.append("\\bottomrule\n\\end{tabular}}\n\\end{table}")
open(os.path.join(out, "tab_mc_extended.tex"), "w").write("\n".join(L))
for e in EST:
    S[f"ext_tot_{e}"] = int((nl.winner == e).sum()); S[f"ext_totdec_{e}"] = int(((nl.winner == e) & nl.decisive).sum())
S["ext_cells"] = len(nl)
for e in EST:
    S[f"ext_RMSE_{e}"] = int((new[new.criterion == "RMSE"].winner == e).sum())

# ---------------- per-payment vs ground-up (Pareto II and IV, F(d)=0.5, no censoring, n=250, MLE + all)
L = ["\\begin{table}[!htbp]\n\\centering",
     "\\caption{Ground-up versus per-payment $99.5\\%$ quantile: log-RMSE, original grid, $F_\\theta(d)=0.5$, no censoring, $n=250$. The per-payment quantile is the $99.5\\%$ quantile of $X\\mid X>d$, which is identified from truncated data; the ground-up quantile also requires the true location or scale (Section~\\ref{sec:sampling-model}).}",
     "\\label{tab:mc-perpayment}", "{\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\begin{tabular}{lc cccc cccc}\n\\toprule",
     "& & \\multicolumn{4}{c}{Ground-up} & \\multicolumn{4}{c}{Per payment} \\\\", "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
     "Family & $\\alpha$ & MAD-Q & MLE & Quant. & L-mom. & MAD-Q & MLE & Quant. & L-mom. \\\\\n\\midrule"]
for fam, k, lab in FAMLAB:
    m = sel(mc[mc.block == "published"], fam, k)
    for a in (0.8, 1.2, 2.0, 5.0):
        mm = m[(m.alpha == a) & (m.Fd == 0.5) & (m.cens == 0) & (m.n == 250)].set_index("estimator")
        L.append(" & ".join([lab if a == 0.8 else "", f"{a}"] + [f"{mm.loc[e,'q_logrmse']:.2f}" for e in EST] + [f"{mm.loc[e,'qc_logrmse']:.2f}" for e in EST]) + " \\\\")
        S[f"pp_{fam}_{k}_{a}"] = {e: (float(mm.loc[e, "q_logrmse"]), float(mm.loc[e, "qc_logrmse"])) for e in EST}
    L.append("\\midrule" if k != 2.0 else "\\bottomrule")
L.append("\\end{tabular}}\n\\end{table}")
open(os.path.join(out, "tab_mc_perpayment.tex"), "w").write("\n".join(L))

# ---------------- heavy censoring detail for appendix (n=250 and n=1000, F(d)=0.5): log-RMSE and P_under
rows = []
L = ["\\begin{table}[!htbp]\n\\begin{adjustwidth}{-\\extralength}{0cm}\n\\centering",
     "\\caption{Extended grid, $F_\\theta(d)=0.5$: log-RMSE of the ground-up $99.5\\%$ quantile and, after the slash, $P(\\hat q<0.8q)$, by censoring level, for $n=250$ (censoring $20$, $40$, $60\\%$) and $n=1{,}000$ ($0$, $20$, $40\\%$). Corrected estimators. The full extended grid is in the supplementary file \\texttt{mc\\_metrics\\_corrected.csv}.}",
     "\\label{tab:appA}", "{\\tiny\\setlength{\\tabcolsep}{2pt}",
     "\\begin{tabular}{llc cccc}\n\\toprule", "Family & $\\alpha$ & (cens., $n$) & MAD-Q & MLE & Quantile & L-moments \\\\\n\\midrule"]
for fam, k, lab in FAMLAB:
    m = sel(mc[mc.block == "new"], fam, k)
    for a in (0.8, 1.2, 2.0, 5.0):
        for c, n in ((0.2, 250), (0.4, 250), (0.6, 250), (0.0, 1000), (0.2, 1000), (0.4, 1000)):
            mm = m[(m.alpha == a) & (m.Fd == 0.5) & (np.isclose(m.cens, c)) & (m.n == n)].set_index("estimator")
            if mm.empty:
                continue
            best = mm.q_logrmse.idxmin()
            vals = []
            for e in EST:
                t = f"{mm.loc[e,'q_logrmse']:.2f}/{mm.loc[e,'q_p_under20']:.2f}"
                vals.append("\\textbf{" + t + "}" if e == best else t)
            L.append(" & ".join([lab if (a == 0.8 and c == 0.2 and n == 250) else "", f"{a}" if (c == 0.2 and n == 250) else "", f"({int(round(c*100))}\\%, {n:,})".replace(",", "{,}")] + vals) + " \\\\")
    L.append("\\midrule" if k != 2.0 else "\\bottomrule")
L.append("\\end{tabular}}\n\\end{adjustwidth}\n\\end{table}")
open(os.path.join(out, "tab_appA.tex"), "w").write("\n".join(L))

# convergence / boundary shares with corrected estimators (original grid)
pub = mc[mc.block == "published"]
for e in EST:
    S[f"fail_{e}"] = float(pub[pub.estimator == e].fail.mean()); S[f"bound_{e}"] = float(pub[pub.estimator == e].boundary.mean())
json.dump(S, open(os.path.join(out, "mc_summary.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in S.items() if k.startswith(("tot", "ext_tot", "ext_cells", "sub_tot", "fail", "bound", "ext_RMSE"))}, indent=1))
