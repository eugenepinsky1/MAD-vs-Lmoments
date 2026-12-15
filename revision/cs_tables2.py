"""Aggregate, k-sensitivity, Norwegian varying-threshold and Secura censoring tables."""
import os, sys, json
import numpy as np, pandas as pd
from scipy import integrate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import case_studies as CS, rda_reader as RR
from cs_tables import f3

R, OUT = sys.argv[1], sys.argv[2]
FAMS = ["Pareto I", "Pareto II", "Pareto IV"]; EST = ["MAD-Q", "MLE", "Quantile", "L-moments"]


def th_of(r):
    th = {"alpha": r.alpha, "sigma": r.sigma}
    if r.family == "Pareto IV":
        th["k"] = r.k
    return th


def mean_pp(fam, th, d):
    if CS.tail_index(fam, th) <= 1:
        return np.inf
    val, _ = integrate.quad(lambda p: float(CS.quant(fam, th, p, d)), 0, 1, limit=400)
    return val


# ---- aggregate table
rows = []
L = ["\\begin{table}[!htbp]\n\\centering",
     "\\caption{Aggregate illustration: compound Poisson annual loss $S=\\sum_{i\\le N}X_i$, $N\\sim\\mathrm{Poisson}(\\lambda)$, "
     "with the fitted per-payment severity. $\\mathrm{VaR}_{0.995}(S)$ is from $10^5$ simulated years; SLA is the single-loss "
     "approximation $F^{-1}(1-0.005/\\lambda)$, and SLA$+$ adds the mean correction $(\\lambda-1)E[X]$ \\citep{degen2010}. "
     "$\\lambda E[L_2]$ is the annual expected loss to layer $L_2$ of Tables~\\ref{tab:cs-danish} and~\\ref{tab:cs-secura}. "
     "Danish: $\\lambda=2{,}167/11=197$ claims a year, MDKK; Secura~Re: $\\lambda=371/14=26.5$, MEUR.}",
     "\\label{tab:cs-aggregate}",
     "{\\scriptsize\\setlength{\\tabcolsep}{3pt}",
     "\\begin{tabular}{ll cccc c cccc}\n\\toprule",
     "& & \\multicolumn{4}{c}{Danish fire} & & \\multicolumn{4}{c}{Secura Re} \\\\",
     "\\cmidrule(lr){3-6}\\cmidrule(lr){8-11}",
     "Family & Estimator & $\\mathrm{VaR}_{0.995}(S)$ & SLA & SLA$+$ & $\\lambda E[L_2]$ & & $\\mathrm{VaR}_{0.995}(S)$ & SLA & SLA$+$ & $\\lambda E[L_2]$ \\\\\n\\midrule"]
dfs = {nm: pd.read_csv(os.path.join(R, f)) for nm, f in (("Danish", "cs_danish.csv"), ("Secura", "cs_secura.csv"))}
dd = {"Danish": 1.0, "Secura": 1.2}
for fam in FAMS:
    for est in EST:
        cells = []
        for nm in ("Danish", "Secura"):
            r = dfs[nm][(dfs[nm].family == fam) & (dfs[nm].estimator == est)].iloc[0]
            th = th_of(r); m = mean_pp(fam, th, dd[nm]); lam = r["lambda"]
            slap = r.AggVaR_SLA + (lam - 1) * m
            cells += [f3(r.AggVaR_sim), f3(r.AggVaR_SLA), f3(slap), f3(r.annual_layer2)]
            rows.append({"data": nm, "family": fam, "estimator": est, "AggVaR_sim": r.AggVaR_sim, "SLA": r.AggVaR_SLA,
                         "SLA_plus": slap, "mean": m, "annual_L2": r.annual_layer2, "sev_level": r.sev_level_SLA})
        L.append(" & ".join([fam if est == "MAD-Q" else "", est] + cells[:4] + [""] + cells[4:]) + " \\\\")
    L.append("\\midrule" if fam != "Pareto IV" else "\\bottomrule")
L.append("\\end{tabular}}\n\\end{table}")
open(os.path.join(OUT, "tab_cs_aggregate.tex"), "w").write("\n".join(L))
pd.DataFrame(rows).to_csv(os.path.join(OUT, "cs_aggregate.csv"), index=False)

# ---- k sensitivity
L = ["\\begin{table}[!htbp]\n\\centering",
     "\\caption{Pareto~IV ($\\mu=0$, truncated at $d$): MLE at fixed $k$ and at the profile-likelihood $\\hat k$ "
     "(search over $[0.25,2.55]$). $\\Delta\\ell$ is the log-likelihood minus its maximum over the rows shown. "
     "$\\mathrm{VaR}$ and $\\mathrm{TVaR}$ are per-payment, at level $0.995$; units as in Tables~\\ref{tab:cs-danish}--\\ref{tab:cs-secura}.}",
     "\\label{tab:cs-ksens}", "{\\footnotesize\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{l ccccc}\n\\toprule", "Data, $k$ & $\\hat\\alpha$ & Tail index $\\hat\\alpha/k$ & $\\mathrm{VaR}_{0.995}$ & $\\mathrm{TVaR}_{0.995}$ & $\\Delta\\ell$ \\\\\n\\midrule"]
for nm, f, sc in (("Danish", "cs_ksens_danish.csv", 1), ("Norwegian", "cs_ksens_norwegian.csv", 1e-3), ("Secura", "cs_ksens_secura.csv", 1)):
    k = pd.read_csv(os.path.join(R, f)); mx = k.loglik.max()
    k = pd.concat([k.iloc[:-1], k.iloc[-1:]])
    for i, r in k.iterrows():
        lab = f"{nm}, $\\hat k={r.k:.2f}$" if i == k.index[-1] else f"{nm}, $k={r.k:.1f}$"
        L.append(" & ".join([lab, f"{r.alpha:.2f}", f"{r.tail_index:.2f}", f3(r.VaR * sc), f3(r.TVaR * sc), f"{r.loglik - mx:.1f}"]) + " \\\\")
    L.append("\\midrule" if nm != "Secura" else "\\bottomrule")
L.append("\\end{tabular}}\n\\end{table}")
open(os.path.join(OUT, "tab_cs_ksens.tex"), "w").write("\n".join(L))

# ---- Norwegian: varying thresholds vs common threshold
D = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "processed"))
nf = pd.read_csv(os.path.join(D,'norwegian_fire.csv'))
nfd = 500 * (nf.Loss2012 / nf.Loss).to_numpy(); nfx = nf.Loss2012.to_numpy(float); dc = nfd.max(); dmin = nfd.min()
het = json.load(open(os.path.join(R, "cs_norwegian_hetero_mle.json")))
nor = pd.read_csv(os.path.join(R, "cs_norwegian.csv"))
rng = np.random.default_rng(11)
# bootstrap the closed-form Pareto I MLE with observation-specific thresholds
bs = []
for b in range(1000):
    i = rng.integers(0, len(nfx), len(nfx)); bs.append(len(i) / np.sum(np.log(nfx[i] / nfd[i])))
a1 = het["Pareto I"]["alpha"]
def var_above(fam, th):
    if fam == "Pareto I":
        return dc * 0.005 ** (-1 / th["alpha"])
    if fam == "Pareto II":  # located at dmin, conditional above dc
        sdc = th["sigma"] + (dc - dmin)
        return dc + sdc * (0.005 ** (-1 / th["alpha"]) - 1)
    return float(CS.quant("Pareto IV", th, 0.995, dc))
rows = []
for fam in FAMS:
    th = dict(het[fam]); v = var_above(fam, th)
    ti = th["alpha"] / th.get("k", 1.0) if fam == "Pareto IV" else th["alpha"]
    rc = nor[(nor.family == fam) & (nor.estimator == "MLE")].iloc[0]
    rows.append({"family": fam, "het_alpha": th["alpha"], "het_k": th.get("k", np.nan), "het_tail": ti, "het_VaR": v,
                 "com_alpha": rc.alpha, "com_tail": rc.tail_index, "com_VaR": rc.VaR, "com_lo": rc.VaR_lo, "com_hi": rc.VaR_hi})
H = pd.DataFrame(rows); H.to_csv(os.path.join(OUT, "cs_norwegian_hetero.csv"), index=False)
alo, ahi = np.quantile(bs, [.025, .975])
L = ["\\begin{table}[!htbp]\n\\centering",
     f"\\caption{{Norwegian fire, MLE with year-specific reporting thresholds $d_i\\in[{dmin:,.0f},{dc:,.0f}]$ kNOK (2012), "
     f"all $n={len(nfx):,}$ claims, against the MLE on the $n={(nfx>=dc).sum():,}$ claims above the largest threshold "
     f"$d={dc:,.0f}$. Pareto~II is located at the smallest threshold; Pareto~IV has $\\mu=0$ and $k$ chosen by profile likelihood. "
     f"$\\mathrm{{VaR}}_{{0.995}}$ is per payment above $d={dc:,.0f}$ kNOK, in MNOK. Pareto~I bootstrap interval for "
     f"$\\hat\\alpha$ with varying thresholds (1{{,}}000 resamples): [{alo:.3f}, {ahi:.3f}].}}".replace(",", "{,}").replace("{{,}}", "{,}"),
     "\\label{tab:cs-norwegian-hetero}", "{\\footnotesize\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{l ccc ccc}\n\\toprule",
     "& \\multicolumn{3}{c}{Varying thresholds, all claims} & \\multicolumn{3}{c}{Common threshold} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
     "Family & $\\hat\\alpha$ & Tail index & $\\mathrm{VaR}_{0.995}$ & $\\hat\\alpha$ & Tail index & $\\mathrm{VaR}_{0.995}$ [95\\% CI] \\\\\n\\midrule"]
for _, r in H.iterrows():
    kk = f" ($\\hat k={r.het_k:.2f}$)" if r.family == "Pareto IV" else ""
    L.append(" & ".join([r.family + kk, f"{r.het_alpha:.3f}", f"{r.het_tail:.2f}", f3(r.het_VaR / 1e3),
                         f"{r.com_alpha:.3f}", f"{r.com_tail:.2f}", f"{f3(r.com_VaR/1e3)} [{f3(r.com_lo/1e3)}, {f3(r.com_hi/1e3)}]"]) + " \\\\")
L.append("\\bottomrule\n\\end{tabular}}\n\\end{table}")
open(os.path.join(OUT, "tab_cs_norwegian_hetero.tex"), "w").write("\n".join(L))
print(H.round(4).to_string()); print("P-I het boot CI", alo, ahi, "sd", np.std(bs))

# ---- Secura with and without the illustrative limit
s0 = pd.read_csv(os.path.join(R, "cs_secura.csv")); s1 = pd.read_csv(os.path.join(R, "cs_secura_cens.csv"))
L = ["\\begin{table}[!htbp]\n\\centering",
     f"\\caption{{Secura~Re, effect of an illustrative policy limit $u=4$ MEUR ({int((pd.read_csv(os.path.join(R,'cs_secura.csv')).n.iloc[0]))} claims, "
     "of which the share above 4 MEUR is censored). Per-payment $\\mathrm{VaR}_{0.995}$ in MEUR with 95\\% bootstrap intervals; "
     "Pareto~IV at $\\hat k$ of the uncensored fit.}",
     "\\label{tab:cs-secura-cens}", "{\\footnotesize\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{ll cc cc}\n\\toprule",
     "& & \\multicolumn{2}{c}{Uncensored} & \\multicolumn{2}{c}{Censored at $u=4$} \\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
     "Family & Estimator & $\\hat\\alpha$ & $\\mathrm{VaR}_{0.995}$ & $\\hat\\alpha$ & $\\mathrm{VaR}_{0.995}$ \\\\\n\\midrule"]
for fam in FAMS:
    for est in EST:
        a = s0[(s0.family == fam) & (s0.estimator == est)].iloc[0]; b = s1[(s1.family == fam) & (s1.estimator == est)].iloc[0]
        L.append(" & ".join([fam if est == "MAD-Q" else "", est, f"{a.alpha:.2f}", f"{f3(a.VaR)} [{f3(a.VaR_lo)}, {f3(a.VaR_hi)}]",
                             f"{b.alpha:.2f}", f"{f3(b.VaR)} [{f3(b.VaR_lo)}, {f3(b.VaR_hi)}]"]) + " \\\\")
    L.append("\\midrule" if fam != "Pareto IV" else "\\bottomrule")
L.append("\\end{tabular}}\n\\end{table}")
open(os.path.join(OUT, "tab_cs_secura_cens.tex"), "w").write("\n".join(L))
print(pd.DataFrame(pd.read_csv(os.path.join(OUT, "cs_aggregate.csv"))).round(3).to_string())
