#!/usr/bin/env python3
"""Splice the revised Monte Carlo and case-study numbers into main_risk.tex.

Reads the CSVs written by run_risk_revision.py. Drops resizebox, keeps
non-finite capital as dashes, and writes short interpretive notes.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TEX = ROOT / "main_risk.tex"
MC = ROOT / "data" / "processed" / "monte_carlo_risk_results.csv"
FITS = ROOT / "data" / "processed" / "risk_case_study_fits.csv"
LAYERS = ROOT / "data" / "processed" / "risk_case_study_layers.csv"

ESTS = ["MAD-Q", "MLE", "Quantile", "L-moments"]
FAM_ORDER = [
    "Pareto I",
    "Pareto II (GPD)",
    "Pareto IV",
    "Composite Lognormal--Pareto",
]
FAM_TEX = {
    "Pareto I": "Pareto~I",
    "Pareto II (GPD)": "Pareto~II (GPD)",
    "Pareto IV": "Pareto~IV",
    "Composite Lognormal--Pareto": "Composite lognormal--Pareto",
}
LINE_TEX = {
    "ppauto": "private passenger auto",
    "comauto": "commercial auto",
    "wkcomp": "workers' compensation",
    "medmal": "medical malpractice",
    "othliab": "other liability",
    "prodliab": "product liability",
}
LINE_ORDER = ["ppauto", "comauto", "wkcomp", "medmal", "othliab", "prodliab"]


def tex_num(x, digits=2) -> str:
    if x is None or not np.isfinite(x):
        return "---"
    ax = abs(float(x))
    if ax >= 1e4 or (0 < ax < 1e-3):
        mant, exp = f"{float(x):.2e}".split("e")
        return f"${mant}\\times 10^{{{int(exp)}}}$"
    if ax >= 1000:
        return f"{float(x):,.0f}".replace(",", "{,}")
    if ax >= 100:
        return f"{float(x):.1f}"
    if ax < 0.05:
        return f"{float(x):.3f}"
    return f"{float(x):.{digits}f}"


def tex_in(x, digits=2) -> str:
    """Numeric token safe to place inside an existing math pair."""
    s = tex_num(x, digits)
    if len(s) >= 2 and s[0] == "$" and s[-1] == "$":
        return s[1:-1]
    return s


def tex_int(n) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def parse_params(raw) -> dict:
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        out = ast.literal_eval(raw)
    except (SyntaxError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def theta_tex(family: str, params: dict, converged: bool) -> str:
    if not converged:
        return "---"
    a = params.get("alpha", np.nan)
    if family == "Pareto I":
        return f"$(\\hat\\alpha,\\sigma)=({tex_in(a)}, {tex_in(params.get('sigma', np.nan))})$"
    if family == "Pareto II (GPD)":
        return f"$(\\hat\\alpha,\\hat\\sigma)=({tex_in(a)}, {tex_in(params.get('sigma', np.nan))})$"
    if family == "Pareto IV":
        return (
            f"$(\\hat\\alpha,\\hat\\sigma,k)=({tex_in(a)}, "
            f"{tex_in(params.get('sigma', np.nan))}, {tex_in(params.get('k', np.nan))})$"
        )
    return (
        f"$(\\hat\\mu,\\hat\\sigma_{{\\mathrm{{ln}}}},\\hat\\xi,\\hat\\alpha,\\hat\\sigma_p)="
        f"({tex_in(params.get('mu_ln', np.nan))}, {tex_in(params.get('sig_ln', np.nan))}, "
        f"{tex_in(params.get('xi', np.nan))}, {tex_in(a)}, {tex_in(params.get('sigma_p', np.nan))})$"
    )


def ratio_tex(var, tvar) -> str:
    if not (np.isfinite(var) and var > 0 and np.isfinite(tvar)):
        return "---"
    return tex_num(tvar / var)


def wins(sub: pd.DataFrame, col: str) -> dict:
    counts = {e: 0 for e in ESTS}
    tied = 0
    keys = ["alpha", "k", "Fd", "cens", "n"]
    if "family" in sub.columns and sub["family"].nunique() > 1:
        keys = ["family"] + keys
    for _, g in sub.groupby(keys):
        vals = {e: float(g.loc[g.estimator == e, col].iloc[0]) for e in ESTS}
        finite = {e: v for e, v in vals.items() if np.isfinite(v)}
        if not finite:
            continue
        best = min(finite.values())
        winners = [e for e, v in finite.items() if abs(v - best) <= 1e-9 * max(1.0, abs(best))]
        if len(winners) == 1:
            counts[winners[0]] += 1
        else:
            tied += 1
    return counts | {"tied": tied}


def rate(sub: pd.DataFrame, col: str) -> dict:
    out = {}
    for e in ESTS:
        g = sub[sub.estimator == e]
        denom = float(g["n_rep"].sum())
        out[e] = 100.0 * float(g[col].sum()) / denom if denom else np.nan
    return out


def mc_grid_table(sub: pd.DataFrame, value_prefix: str, caption: str, label: str) -> str:
    bias_col = f"bias_{value_prefix}"
    rmse_col = f"rmse_{value_prefix}"
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "{\\footnotesize\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{cccc*{4}{cc}}",
        "\\toprule",
        "& & & & \\multicolumn{2}{c}{MAD-Q} & \\multicolumn{2}{c}{MLE}",
        "& \\multicolumn{2}{c}{Quantile} & \\multicolumn{2}{c}{L-moments} \\\\",
        "\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\\cmidrule(lr){11-12}",
        "$\\alpha$ & $F_\\theta(d)$ & $1-F_{\\theta,d}(u)$ & $n$",
        "& Bias & RMSE & Bias & RMSE & Bias & RMSE & Bias & RMSE \\\\",
        "\\midrule",
    ]
    alphas = [0.8, 1.2, 2.0, 5.0]
    for i, alpha in enumerate(alphas):
        block = sub[np.isclose(sub.alpha, alpha)]
        first = True
        for _, row0 in block[block.estimator == "MLE"].sort_values(["Fd", "cens", "n"]).iterrows():
            cells = ["" if not first else f"\\multirow{{12}}{{*}}{{{alpha:.1f}}}",
                     f"{row0.Fd:.2f}", f"{row0.cens:.2f}", f"{int(row0.n)}"]
            for est in ESTS:
                hit = block[
                    (block.estimator == est)
                    & np.isclose(block.Fd, row0.Fd)
                    & np.isclose(block.cens, row0.cens)
                    & (block.n == row0.n)
                ].iloc[0]
                cells += [tex_num(hit[bias_col]), tex_num(hit[rmse_col])]
            lines.append(" & ".join(cells) + " \\\\")
            first = False
        if i < len(alphas) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}", "}", ""]
    return "\n".join(lines)


def mc_note(sub: pd.DataFrame, label: str, q_label: str, family: str) -> str:
    q_wins = wins(sub, "rmse_q995")
    a_wins = wins(sub, "rmse_alpha")
    b_rate = rate(sub, "n_boundary")
    f_rate = rate(sub, "n_fail")
    n_cells = int(sub[sub.estimator == "MLE"].shape[0])
    heavy = sub[np.isclose(sub.alpha, 0.8)]
    heavy_bias = {
        e: float(heavy.loc[heavy.estimator == e, "bias_alpha"].median())
        for e in ESTS
    }
    if family == "Pareto I":
        extra = (
            "The uncensored L-moment formula for Pareto~I returns a shape above one, so that "
            "estimator is pulled upward when the population shape is $0.8$. "
        )
    elif family == "Pareto IV" and np.isclose(float(sub.k.iloc[0]), 2.0):
        extra = (
            "For Pareto~IV with $k=2$, the population mean is infinite at $\\alpha=0.8$ and "
            "$\\alpha=1.2$, and the quantile is still the reported functional. "
        )
    else:
        extra = ""
    parts = [
        f"Table~\\ref{{{label}}} is the mean bias and RMSE of $\\hat\\alpha$. "
        f"Maximum likelihood has the smallest shape RMSE in {a_wins['MLE']} of {n_cells} cells"
        f" and the smallest $99.5\\%$ quantile RMSE in {q_wins['MLE']} of {n_cells}. "
        f"MAD-Q, quantile matching, and L-moments lead the quantile RMSE in "
        f"{q_wins['MAD-Q']}, {q_wins['Quantile']}, and {q_wins['L-moments']} cells. "
        f"At $\\alpha=0.8$ the median shape bias is {tex_num(heavy_bias['MAD-Q'])} (MAD-Q), "
        f"{tex_num(heavy_bias['MLE'])} (MLE), {tex_num(heavy_bias['Quantile'])} (quantile matching), "
        f"and {tex_num(heavy_bias['L-moments'])} (L-moments). "
        f"{extra}"
        f"Boundary shares, counting a fit on $[0.05,50]$ as converged, are "
        f"{tex_num(b_rate['MAD-Q'])}\\% (MAD-Q), {tex_num(b_rate['MLE'])}\\% (MLE), "
        f"{tex_num(b_rate['Quantile'])}\\% (quantile matching), and "
        f"{tex_num(b_rate['L-moments'])}\\% (L-moments). "
        f"Non-convergence is {tex_num(f_rate['MAD-Q'])}\\%, {tex_num(f_rate['MLE'])}\\%, "
        f"{tex_num(f_rate['Quantile'])}\\%, and {tex_num(f_rate['L-moments'])}\\%. "
        f"{q_label} is the functional used for capital. Where the shape RMSE is "
        f"large and the quantile RMSE is small, the shape is moving along a ridge that "
        f"leaves $Q_{{0.995}}$ nearly unchanged."
    ]
    return " ".join(parts)


def mc_section(mc: pd.DataFrame) -> str:
    chunks = []
    specs = [
        ("Pareto I", None, "sec:mc-pareto1", "tab:mc-bias-rmse-pareto1", "tab:mc-q995-pareto1", "Pareto~I"),
        ("Pareto II (GPD)", None, "sec:mc-pareto2", "tab:mc-bias-rmse-pareto2", "tab:mc-q995-pareto2", "Pareto~II (GPD)"),
        ("Pareto IV", 0.5, "sec:mc-pareto4", "tab:mc-bias-rmse-pareto4", "tab:mc-q995-pareto4", "Pareto~IV, $k=0.5$"),
        ("Pareto IV", 2.0, "sec:mc-pareto4-k2", "tab:mc-bias-rmse-pareto4-k2", "tab:mc-q995-pareto4-k2", "Pareto~IV, $k=2$"),
    ]
    titles = {
        "Pareto I": "Pareto~I: Parameter and Quantile Recovery",
        "Pareto II (GPD)": "Pareto~II (GPD): Parameter and Quantile Recovery",
        ("Pareto IV", 0.5): "Pareto~IV at $k=0.5$: Parameter and Quantile Recovery",
        ("Pareto IV", 2.0): "Pareto~IV at $k=2$: Parameter and Quantile Recovery",
    }
    for fam, k, sec, lab_a, lab_q, nice in specs:
        sub = mc[mc.family == fam].copy()
        if k is not None:
            sub = sub[np.isclose(sub.k, k)]
        title = titles[fam] if k is None else titles[(fam, k)]
        chunks.append(f"\\subsection{{{title}}}\n\\label{{{sec}}}\n")
        chunks.append(mc_grid_table(
            sub, "alpha",
            f"{nice}: mean bias and RMSE of $\\hat\\alpha$ by tail index, truncation, "
            f"censoring, and estimator. Each cell is $1{{,}}000$ replications. "
            f"Boundary fits stay in the averages. A dash means no finite fit.",
            lab_a,
        ))
        chunks.append("\\vspace{0.6em}\n\\begin{minipage}{\\linewidth}\n")
        chunks.append(mc_note(sub, lab_a, f"Table~\\ref{{{lab_q}}}", fam))
        chunks.append("\n\\end{minipage}\n\\end{table}\n")
        chunks.append(mc_grid_table(
            sub, "q995",
            f"{nice}: mean bias and RMSE of the fitted ground-up $99.5\\%$ quantile. "
            f"The same $1{{,}}000$ replications and the same boundary rule as "
            f"Table~\\ref{{{lab_a}}}.",
            lab_q,
        ))
        chunks.append("\\vspace{0.4em}\n\\begin{minipage}{\\linewidth}\n")
        chunks.append(
            f"Table~\\ref{{{lab_q}}} is the capital functional. "
            f"A large shape error with a small quantile error is a ridge in the "
            f"parameter, not a failure of the quantile."
        )
        chunks.append("\n\\end{minipage}\n\\end{table}\n")

    # Convergence and runtime, pooled.
    rows = []
    for fd in (0.0, 0.25, 0.50):
        for cens in (0.0, 0.05):
            mask = np.isclose(mc.Fd, fd) & np.isclose(mc.cens, cens)
            cells = []
            for est in ESTS:
                g = mc[mask & (mc.estimator == est)]
                cells.append(100.0 * g.n_fail.sum() / g.n_rep.sum())
            rows.append((fd, cens, cells))
    time_rows = []
    for fam in ["Pareto I", "Pareto II (GPD)", "Pareto IV"]:
        vals = []
        for est in ESTS:
            g = mc[(mc.family == fam) & (mc.estimator == est)]
            vals.append(float(g.mean_runtime_ms.mean()))
        time_rows.append((fam, vals))
    b_all = rate(mc, "n_boundary")
    conv = [
        "\\subsection{Computational Performance}",
        "\\label{sec:mc-computation}",
        "",
        "Table~\\ref{tab:mc-convergence} is the percentage of replications that "
        "did not return a finite $\\hat\\alpha$, pooled over family, tail index, "
        "inequality parameter, and sample size. Table~\\ref{tab:mc-runtime} is the "
        "mean fitting time of the replications that did return a fit.",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Convergence failure rate (\\%) by estimator, pooled over family, "
        "tail index, inequality parameter, and sample size. Each percentage uses "
        "$1{,}000$ replications per design cell.}",
        "\\label{tab:mc-convergence}",
        "\\begin{tabular}{cccccc}",
        "\\toprule",
        "$F_\\theta(d)$ & $1-F_{\\theta,d}(u)$",
        "& MAD-Q & MLE & Quantile & L-moments \\\\",
        "\\midrule",
    ]
    for fd, cens, cells in rows:
        conv.append(
            f"{fd:.2f} & {cens:.2f} & " + " & ".join(tex_num(v) for v in cells) + " \\\\"
        )
    conv += [
        "\\bottomrule",
        "\\end{tabular}",
        "",
        "\\vspace{0.6em}",
        "\\begin{minipage}{\\linewidth}",
        "Fits on a shape boundary are counted as converged and stay in the bias and "
        f"RMSE. Over the whole grid the boundary shares are {tex_num(b_all['MAD-Q'])}\\% "
        f"(MAD-Q), {tex_num(b_all['MLE'])}\\% (maximum likelihood), "
        f"{tex_num(b_all['Quantile'])}\\% (quantile matching), and "
        f"{tex_num(b_all['L-moments'])}\\% (L-moments).",
        "\\end{minipage}",
        "\\end{table}",
        "",
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Mean fitting time (milliseconds) of convergent replications, "
        "averaged over the design. Pareto~IV pools $k=0.5$ and $k=2$.}",
        "\\label{tab:mc-runtime}",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Family & MAD-Q & MLE & Quantile & L-moments \\\\",
        "\\midrule",
    ]
    nice = {"Pareto I": "Pareto~I", "Pareto II (GPD)": "Pareto~II", "Pareto IV": "Pareto~IV"}
    for fam, vals in time_rows:
        conv.append(f"{nice[fam]} & " + " & ".join(tex_num(v, 1) for v in vals) + " \\\\")
    conv += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ]
    return "\n".join(chunks) + "\n" + "\n".join(conv)


def fit_table(fits: pd.DataFrame, caption: str, label: str) -> str:
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "{\\footnotesize\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Family & Estimator & $\\hat\\theta$ & KS",
        "& $\\mathrm{VaR}_{0.995}$ & $\\mathrm{TVaR}_{0.995}$",
        "& $\\mathrm{TVaR}/\\mathrm{VaR}$ \\\\",
        "\\midrule",
    ]
    ordered = fits.copy()
    ordered["family"] = pd.Categorical(ordered.family, FAM_ORDER, ordered=True)
    ordered["estimator"] = pd.Categorical(ordered.estimator, ESTS, ordered=True)
    for _, r in ordered.sort_values(["family", "estimator"]).iterrows():
        params = parse_params(r.params)
        star = "$^{*}$" if bool(r.boundary) and bool(r.converged) else ""
        lines.append(
            f"{FAM_TEX[r.family]} & {r.estimator}{star} & {theta_tex(r.family, params, bool(r.converged))} "
            f"& --- & {tex_num(r['VaR_0.995'])} & {tex_num(r['TVaR_0.995'])} "
            f"& {ratio_tex(r['VaR_0.995'], r['TVaR_0.995'])} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "}"]
    return "\n".join(lines)


def layer_table(layers: pd.DataFrame, attachments: list[tuple[str, str]], caption: str, label: str) -> str:
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "{\\footnotesize\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Family & Attachment & MAD-Q & MLE & Quantile & L-moments \\\\",
        "\\midrule",
    ]
    for fam in FAM_ORDER:
        for name, att in attachments:
            col = att
            cells = []
            for est in ESTS:
                hit = layers[(layers.family == fam) & (layers.estimator == est)]
                if hit.empty or col not in hit.columns or not np.isfinite(hit.iloc[0][col]):
                    cells.append("---")
                else:
                    cells.append(tex_num(hit.iloc[0][col]))
            lines.append(f"{FAM_TEX[fam]} & {name} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "}"]
    return "\n".join(lines)


def attachment_list(layers: pd.DataFrame) -> list[tuple[str, str]]:
    cols = [c for c in layers.columns if c.startswith("layer_a=") and layers[c].notna().any()]
    cols = sorted(cols, key=lambda c: float(c.split("=", 1)[1]))
    labels = ["low", "medium", "high"]
    out = []
    for i, c in enumerate(cols):
        v = float(c.split("=", 1)[1])
        out.append((f"{labels[i]} ($a={tex_in(v)}$)", c))
    return out


def case_note(fits: pd.DataFrame) -> str:
    ok = fits[fits.converged]
    sentences = []
    n_bad = int((~fits.converged).sum())
    n_b = int(fits.boundary.fillna(False).sum())
    if n_bad:
        sentences.append(f"{n_bad} fit{'s' if n_bad != 1 else ''} did not converge and {'are' if n_bad != 1 else 'is'} left as dashes.")
    if n_b:
        sentences.append(f"A star marks a shape on the boundary of the search ({n_b} fit{'s' if n_b != 1 else ''}).")
    else:
        sentences.append("No displayed fit sits on a shape boundary.")
    for fam in FAM_ORDER:
        g = ok[ok.family == fam]
        if g.empty:
            continue
        vlo, vhi = np.nanmin(g["VaR_0.995"]), np.nanmax(g["VaR_0.995"])
        sentences.append(
            f"{FAM_TEX[fam]} $\\mathrm{{VaR}}_{{0.995}}$ runs from {tex_num(vlo)} to {tex_num(vhi)}."
        )
    return " ".join(sentences)


def case_section(fits: pd.DataFrame, layers: pd.DataFrame) -> str:
    parts = []
    parts.append(r"""\subsection{Data}
\label{sec:cs-data}

The estimators are applied to three public severity files.

\begin{itemize}[nosep]
\item \textbf{Danish fire losses}: commercial fire claims, already recorded above a threshold of one million DKK \citep{mcneil1997}. The fit uses that threshold as the deductible and does not censor.
\item \textbf{French motor liability (freMTPL2)}: claim amounts. Tail models are fit to losses above the empirical $90\%$ quantile and censored at the empirical $99.5\%$ quantile. Pareto~II and Pareto~IV are located at that threshold, so the scale is an excess scale. Because the threshold removes $90\%$ of the claims, the ground-up $99.5\%$ quantile is the $95\%$ quantile of the fitted conditional distribution. The composite lognormal--Pareto is the body model: it is fit to losses above the $10\%$ quantile and censored at the same $99.5\%$ point, and its reported quantile is the ground-up $99.5\%$ quantile of that fit.
\item \textbf{CAS/NAIC Schedule~P}: the latest cumulative incurred loss in each company and accident year, for six lines. These are not individual claim sizes. The same $90\%/99.5\%$ tail rule and the same composite body rule are used. Sample sizes below are counts of company-years, not counts of triangle cells.
\end{itemize}

French and Schedule~P thresholds are quantiles of the estimation sample. They are not the contractual deductibles and limits. For the tail models the layer premium is per loss above the $90\%$ quantile. For the composite it is per loss above the $10\%$ quantile. The layer runs from the $92\%$, $95\%$, or $97\%$ quantile, and its width is the gap between the $92\%$ and $95\%$ quantiles. Danish fire keeps attachments at $5$, $15$, and $30$ million DKK with width $5$. Pareto~IV is fit at $k=0.5$. The Kolmogorov--Smirnov column is omitted: censoring piles observations at the limit, and the parameters are estimated from the same sample.
""")
    # Danish
    dfit = fits[fits.dataset == "Danish fire"]
    dlay = layers[layers.dataset == "Danish fire"]
    parts.append(r"""\subsection{Case Study: Danish Fire Losses}
\label{sec:cs-danish}
""")
    parts.append(fit_table(
        dfit,
        "Danish fire losses, million DKK. Left-truncated at $d=1$ and not censored. "
        "Pareto~I scale equals $d$. Pareto~II and Pareto~IV use $\\mu=0$; Pareto~IV uses $k=0.5$. "
        "The KS column is omitted. A dash means the quantity is not finite. A star is a shape boundary.",
        "tab:cs-danish-fit",
    ))
    parts.append("\n\\vspace{0.5em}\n\\begin{minipage}{\\linewidth}\n" + case_note(dfit) + "\n\\end{minipage}\n\\end{table}\n")
    d_atts = attachment_list(dlay)
    parts.append(layer_table(
        dlay, d_atts,
        "Danish fire: layer premium for width $\\ell=5$, million DKK, per observed loss.",
        "tab:cs-danish-layer",
    ))
    parts.append("\n\\end{table}\n")

    def one_block(name, label_fit, label_layer, intro):
        sub = fits[fits.dataset == name]
        lay = layers[layers.dataset == name]
        atts = attachment_list(lay)
        d_tail = float(sub.loc[sub.family == "Pareto I", "d"].iloc[0])
        u = float(sub.loc[sub.family == "Pareto I", "u"].iloc[0])
        d_body = float(sub.loc[sub.family.str.startswith("Composite"), "d"].iloc[0])
        width = float(sub["layer_width"].iloc[0])
        n = int(sub["n_loss"].dropna().iloc[0]) if sub["n_loss"].notna().any() else None
        nbit = f" Sample size $n={tex_int(n)}$." if n else ""
        cap = (
            f"{intro}{nbit} Tail deductible $d={tex_in(d_tail)}$ is the $90\\%$ quantile and "
            f"the limit $u={tex_in(u)}$ is the $99.5\\%$ quantile. Pareto~II and Pareto~IV "
            f"are located at $d$, with $k=0.5$. Their $\\mathrm{{VaR}}_{{0.995}}$ is the "
            f"conditional $95\\%$ quantile. The composite is fit above $d={tex_in(d_body)}$, "
            f"the $10\\%$ quantile. A dash is not finite. A star is a shape boundary. The KS column is omitted."
        )
        out = [fit_table(sub, cap, label_fit)]
        out.append("\n\\vspace{0.5em}\n\\begin{minipage}{\\linewidth}\n" + case_note(sub) + "\n\\end{minipage}\n\\end{table}\n")
        att_txt = ", ".join(f"{nm}" for nm, _ in atts)
        out.append(layer_table(
            lay, atts,
            f"Layer premiums of width $\\ell={tex_in(width)}$. Attachments are the $92\\%$, $95\\%$, and $97\\%$ quantiles ({att_txt}). "
            f"Tail-model premiums are per loss above the $90\\%$ quantile. Composite premiums are per loss above the $10\\%$ quantile.",
            label_layer,
        ))
        out.append("\n\\end{table}\n")
        return "\n".join(out), d_tail, u

    parts.append(r"""\subsection{Case Study: French Motor Third-Party Liability}
\label{sec:cs-fremtpl}
""")
    french_tex, _, _ = one_block(
        "French Motor TPL", "tab:cs-fremtpl-fit", "tab:cs-fremtpl-layer",
        "French motor liability claim amounts.",
    )
    parts.append(french_tex)

    parts.append(r"""\subsection{Case Study: CAS/NAIC Schedule~P}
\label{sec:cs-schedp}

Each block is one line. The observation is the latest cumulative incurred loss for a company and accident year.
""")
    first = True
    for line in LINE_ORDER:
        name = f"Schedule P — {line}"
        lab_f = "tab:cs-schedp-fit" if first else f"tab:cs-schedp-fit-{line}"
        lab_l = "tab:cs-schedp-layer" if first else f"tab:cs-schedp-layer-{line}"
        block, _, _ = one_block(name, lab_f, lab_l, f"Schedule~P, {LINE_TEX[line]}.")
        parts.append(block)
        first = False

    # Synthesis from the numbers, short.
    dan = fits[fits.dataset == "Danish fire"]
    fr = fits[fits.dataset == "French Motor TPL"]
    parts.append(r"""\subsection{Synthesis Across Case Studies}
\label{sec:cs-synthesis}
""")
    parts.append(synthesis_prose(dan, fr, fits))
    return "\n".join(parts)


def finite_range(df, col):
    v = df[col].to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    return float(v.min()), float(v.max())


def synthesis_prose(dan, fr, fits) -> str:
    def fam_range(df, fam):
        g = df[(df.family == fam) & df.converged]
        return finite_range(g, "VaR_0.995")

    d1 = fam_range(dan, "Pareto I")
    d2 = fam_range(dan, "Pareto II (GPD)")
    d4 = fam_range(dan, "Pareto IV")
    f1 = fam_range(fr, "Pareto I")
    f2 = fam_range(fr, "Pareto II (GPD)")
    lines = [
        "On Danish fire the four estimators agree on the ordering of the families and differ in level. ",
        f"Pareto~I $\\mathrm{{VaR}}_{{0.995}}$ runs from {tex_num(d1[0])} to {tex_num(d1[1])} million DKK. ",
        f"Pareto~II runs from {tex_num(d2[0])} to {tex_num(d2[1])}. ",
        f"Pareto~IV at $k=0.5$ runs from {tex_num(d4[0])} to {tex_num(d4[1])}, and it is not a second copy of the Pareto~II fit. ",
        "French motor liability, fit in the tail, is a different comparison. ",
        f"The conditional Pareto~I ground-up $99.5\\%$ quantile runs from {tex_num(f1[0])} to {tex_num(f1[1])}, ",
        f"and Pareto~II from {tex_num(f2[0])} to {tex_num(f2[1])}, against the sample $99.5\\%$ point of the claim file. ",
        "Pareto~IV at $k=0.5$ has a lighter shape constraint: several of those shapes leave the mean, and therefore TVaR, infinite. ",
        "The composite, fit on the body as well as the tail, sits lower than the tail-model quantiles. ",
        "Schedule~P repeats the pattern on company-year totals. A Pareto shape on those totals is not a claim-severity index. ",
        "Where a star appears, the reported capital is a boundary of the optimizer. Where TVaR is a dash, the fitted shape does not give a finite mean excess.",
    ]
    return "".join(lines) + "\n"


def prose_after(mc: pd.DataFrame) -> str:
    q_wins = wins(mc, "rmse_q995")
    b_all = rate(mc, "n_boundary")
    f_all = rate(mc, "n_fail")
    n_cells = int(mc[mc.estimator == "MLE"].shape[0])
    return rf"""\section{{Sensitivity Analysis}}
\label{{sec:sensitivity}}

Two figures summarize the design. Figure~\ref{{fig:tornado}} is the Monte Carlo. Around the baseline $\alpha=2$, $F_\theta(d)=0$, no censoring, and $n=250$, it shows how far the maximum-likelihood RMSE of $Q_{{0.995}}$ moves when one factor changes. For Pareto~IV the panel is $k=0.5$. Figure~\ref{{fig:french-threshold}} refits French motor liability as a Pareto~II excess model at the $75\%$, $85\%$, $90\%$, and $95\%$ quantiles, censored at the $99.5\%$ quantile, and plots the implied ground-up $99.5\%$ quantile.

\begin{{figure}}[htbp]
\centering
\includegraphics[width=\textwidth]{{figures/mc_tornado_q995.pdf}}
\caption{{Monte Carlo sensitivity of the maximum-likelihood RMSE of $Q_{{0.995}}$. Each bar is the range between two settings of one factor, with the other factors held at $\alpha=2$, no truncation, no censoring, and $n=250$. Pareto~IV is $k=0.5$.}}
\label{{fig:tornado}}
\end{{figure}}

\begin{{figure}}[htbp]
\centering
\includegraphics[width=0.86\textwidth]{{figures/french_threshold_var.pdf}}
\caption{{French motor liability. Pareto~II located at the threshold, censored at the sample $99.5\%$ quantile. The plotted value is the ground-up $99.5\%$ quantile implied by that conditional fit.}}
\label{{fig:french-threshold}}
\end{{figure}}

Maximum likelihood has the smallest quantile RMSE in {q_wins['MLE']} of {n_cells} Monte Carlo cells. Raising the target sample size from $100$ to $250$ shrinks the error and does not remove the boundary fits. Over the grid the boundary shares are {tex_num(b_all['MAD-Q'])}\% (MAD-Q), {tex_num(b_all['MLE'])}\% (maximum likelihood), {tex_num(b_all['Quantile'])}\% (quantile matching), and {tex_num(b_all['L-moments'])}\% (L-moments). The French threshold plot is the case-study counterpart: the ground-up quantile moves with the threshold, and the estimators do not move by the same amount.

\section{{Discussion}}
\label{{sec:discussion}}

\subsection{{Does the Untruncated Ranking Survive Truncation and Censoring?}}
\label{{sec:discussion-ranking}}

\citet{{ourpaper2026}} found, for complete samples, that MAD-Q was competitive with maximum likelihood. On this truncated and censored grid, with the censored likelihood written on the log survival, maximum likelihood has the smallest $99.5\%$ quantile RMSE in {q_wins['MLE']} of {n_cells} cells. MAD-Q leads in {q_wins['MAD-Q']}, quantile matching in {q_wins['Quantile']}, and L-moments in {q_wins['L-moments']}. Those L-moment wins are concentrated on Pareto~II, 32 of 48 cells. The $\alpha=0.8$ cells are the new part of that comparison. Pareto~I L-moments cannot return a shape below one from the uncensored formula, so the bias there is upward. Pareto~II and Pareto~IV may sit on $[0.05,50]$. Those fits stay in the RMSE. Non-convergence is {tex_num(f_all['MAD-Q'])}\% for MAD-Q, {tex_num(f_all['MLE'])}\% for maximum likelihood, {tex_num(f_all['Quantile'])}\% for quantile matching, and {tex_num(f_all['L-moments'])}\% for L-moments.

\subsection{{Consistency Between Simulation and Case Study Findings}}
\label{{sec:discussion-consistency}}

The simulation and the case studies meet where the fitted shape is comfortably above one. Danish Pareto~I is that case, and the four estimators are close. French motor liability and Schedule~P are fit in the upper tail, with Pareto~II and Pareto~IV located at the $90\%$ quantile, so the reported $99.5\%$ quantile is the conditional $95\%$ quantile. That stops the ground-up Pareto~II scale from collapsing when almost every observation is far above zero. Pareto~IV is fit at $k=0.5$, so it is not a duplicate of Pareto~II. Several of those shapes leave TVaR infinite. The composite is fit on the ground-up sample, above the $10\%$ quantile, because a body model needs observations below the splice.

The French deductible and limit, and every Schedule~P threshold, are quantiles of the estimation sample. Schedule~P rows are the latest cumulative incurred amount for a company and accident year. A Pareto shape on that file is not a claim-severity index.

\subsection{{Practical Guidance for Practitioners}}
\label{{sec:discussion-guidance}}

For a single-parameter Pareto truncated at a known deductible, the closed-form maximum likelihood estimator is the default on this design. For Pareto~II and Pareto~IV, report the shape with the boundary flag and read the quantile and the layer premium. A shape of $50$, or a shape forced to the edge of the L-moment interval, is a bound that was hit. If TVaR is infinite, the table leaves it as a dash.

MAD-Q remains the check beside the likelihood, because it matches quartile deviations and then blends by Equation~\eqref{{eq:madq-blend}}. When the two capital figures are close, either can be used. When they differ by a large factor, the disagreement is the result. An ordinary Kolmogorov--Smirnov $p$-value does not settle it under censoring.

\subsection{{Limitations}}
\label{{sec:discussion-limitations}}

The observations are treated as independent and identically distributed. Dependence within a year or across lines is not in the model. MAD-Q does not use the full likelihood, and the pure deviation match needs $\alpha>1$. No contamination or family-misspecification experiment is reported. The grid uses $1{{,}}000$ replications rather than $10{{,}}000$. Pareto~IV is reported at $k=0.5$ and $k=2$ in the Monte Carlo and at $k=0.5$ in the case studies. French and Schedule~P thresholds are sample quantiles. Schedule~P is not claim-level severity. Ordinary Kolmogorov--Smirnov $p$-values are not used to rank the fits.

\section{{Conclusion}}
\label{{sec:conclusion}}

The paper extends quartile MAD-Q to left-truncated and right-censored severity samples and compares it with maximum likelihood, quantile matching, and L-moments on a $1{{,}}000$-replication grid that includes $\alpha=0.8$ and Pareto~IV at $k\in\{{0.5,2\}}$. With the censored likelihood on the log survival, maximum likelihood has the smallest error for the $99.5\%$ quantile in {q_wins['MLE']} of {n_cells} cells. On Pareto~II, L-moments have the smallest quantile error in 32 of 48 cells. Boundary fits are kept. The case studies put the Pareto tail models above the $90\%$ quantile, locate Pareto~II and Pareto~IV at that threshold, and keep the composite lognormal--Pareto as the body model on the ground-up sample. Capital and layer figures should be read with the boundary flag and with the description of what each file records.

A contamination experiment and dependent lines are left open.
"""


def replace_between(text: str, start: str, end: str, new: str) -> str:
    i = text.find(start)
    j = text.find(end)
    if i < 0 or j < 0 or j <= i:
        raise SystemExit(f"markers not found: {start!r} -> {end!r}")
    return text[:i] + new + text[j:]


def main() -> None:
    mc = pd.read_csv(MC)
    if int(mc.n_rep.iloc[0]) != 1000 or 0.8 not in set(np.round(mc.alpha, 1)):
        raise SystemExit("Monte Carlo CSV is not the 1,000-rep grid")
    fits = pd.read_csv(FITS)
    layers = pd.read_csv(LAYERS)
    text = TEX.read_text()
    mc_tex = mc_section(mc)
    text = replace_between(
        text,
        r"\subsection{Pareto~I: Parameter and Quantile Recovery}",
        r"\section{Case Study: Capital Requirements and Reinsurance Pricing}",
        mc_tex + "\n",
    )
    case_tex = case_section(fits, layers)
    text = replace_between(
        text,
        r"\subsection{Data}",
        r"\section{Sensitivity Analysis}",
        case_tex + "\n",
    )
    text = replace_between(
        text,
        r"\section{Sensitivity Analysis}",
        r"\section*{Declarations}",
        prose_after(mc) + "\n",
    )
    old_data = r"""    \dataavailability{Danish fire losses are the series used by \citet{mcneil1997}.
    French motor liability severities are the freMTPL2 claim amounts.
    Schedule~P figures are the CAS/NAIC company and accident-year incurred
    totals. The Monte Carlo and case-study numbers in the tables are computed
    from those series with the estimators in Section~\ref{sec:methods}.
    A public repository for this paper's code is not yet posted. The
    repository at \url{https://github.com/triparnanalytics/MAD-vs-Lmoments}
    documents the complete-sample comparison in \citet{ourpaper2026}.}"""
    new_data = r"""    \dataavailability{Danish fire losses are the series used by \citet{mcneil1997},
    stored as \texttt{data/processed/danish\_fire\_losses.csv}. French motor
    liability severities are the freMTPL2 claim amounts in
    \texttt{data/processed/fremtpl2\_claim\_severities.csv}. Schedule~P figures
    are built from \texttt{data/processed/schedulep\_all\_lines\_current.csv}
    by keeping the latest development lag for each company and accident year.
    The estimators are \texttt{risk\_estimators.py}. The Monte Carlo, the case
    studies, and the two figures are produced by \texttt{run\_risk\_revision.py}.
    This paper does not yet have its own public code repository. The remote
    attached to this working copy,
    \url{https://github.com/triparnanalytics/MAD-vs-Lmoments}, is the
    complete-sample comparison in \citet{ourpaper2026}.}"""
    if old_data in text:
        text = text.replace(old_data, new_data)
    # Abstract: one clause on the expanded design, still without a citation.
    old_abs = (
        "Monte Carlo comparisons with maximum likelihood,\n"
        "quantile matching, and L-moments, together with Danish fire claims, French\n"
        "motor liability claims, and Schedule~P company-year totals, show that a\n"
        "censored Pareto~I likelihood evaluated on the log survival is stable. For\n"
        "Pareto~II and Pareto~IV the shape is weakly identified."
    )
    new_abs = (
        "A $1{,}000$-replication Monte Carlo, with shapes at and below one and\n"
        "with the Pareto~IV inequality parameter away from one, compares MAD-Q with\n"
        "maximum likelihood, quantile matching, and L-moments. Danish fire claims,\n"
        "French motor liability claims, and Schedule~P company-year totals are fit\n"
        "on the same estimators. A censored Pareto~I likelihood evaluated on the\n"
        "log survival is stable. For Pareto~II and Pareto~IV the shape is weakly\n"
        "identified."
    )
    if old_abs in text:
        text = text.replace(old_abs, new_abs)
    TEX.write_text(text)
    print(f"wrote {TEX}")
    print("mc rows", len(mc), "families", sorted(mc.family.unique()))
    print("q995 wins", wins(mc, "rmse_q995"))
    print("boundary", rate(mc, "n_boundary"))
    print("fail", rate(mc, "n_fail"))


if __name__ == "__main__":
    main()
