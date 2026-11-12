#!/usr/bin/env python3
"""Rerun the Monte Carlo and the case studies for main_risk.tex.

Monte Carlo: 1,000 replications, alpha in {0.8, 1.2, 2, 5}, Pareto IV at
k in {0.5, 2}. French motor and Schedule P tail models are conditional
on the 90% quantile, with location at that threshold, and censored at
the 99.5% quantile. Their reported 99.5% functionals are the 95%
quantiles of that conditional distribution. The composite lognormal--Pareto
is fit on the ground-up sample above the 10% quantile, censored at 99.5%.
Layer width is the gap between the 92% and 95% quantiles.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from risk_estimators import (
    ESTIMATORS,
    FAMILIES,
    fit_all_families,
    layer_premiums_table,
    results_to_dataframe,
    run_monte_carlo_grid,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "processed"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

CASE_K = 0.5
N_REP = 1000
TAIL_FAMILIES = ("Pareto I", "Pareto II (GPD)", "Pareto IV")
COMPOSITE = ("Composite Lognormal--Pareto",)
# F(d)=0.90, so the ground-up 99.5% quantile is the conditional 95% quantile.
TAIL_LEVEL = 1.0 - (1.0 - 0.995) / 0.10


def _positive(series: pd.Series) -> np.ndarray:
    y = series.to_numpy(dtype=float)
    return y[np.isfinite(y) & (y > 0)]


def _tail_design(y: np.ndarray) -> dict:
    """Threshold at the 90% quantile, censor at the 99.5% quantile."""
    d, a1, a2, a3, u = np.quantile(y, [0.90, 0.92, 0.95, 0.97, 0.995])
    width = float(a2 - a1)
    if not np.isfinite(width) or width <= 0:
        width = float(a1 - d) if a1 > d else float(np.median(y[y >= d]))
    return {
        "d": float(d),
        "u": float(u),
        "attachments": (float(a1), float(a2), float(a3)),
        "layer_width": float(width),
    }


def run_case(
    name: str,
    y: np.ndarray,
    d: float,
    u,
    attachments,
    layer_width,
    extra=None,
    families=FAMILIES,
    mu: float = 0.0,
    p: float = 0.995,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    results = fit_all_families(
        y, d=d, u=u, families=families, estimators=ESTIMATORS,
        pareto_iv_k=CASE_K, mu=mu, p=p,
    )
    fit_df = results_to_dataframe(results)
    fit_df.insert(0, "dataset", name)
    layer_df = layer_premiums_table(results, attachments, layer_width)
    layer_df.insert(0, "dataset", name)
    for frame in (fit_df, layer_df):
        frame["d"] = d
        frame["u"] = u if u is not None else np.nan
        frame["layer_width"] = layer_width
        frame["pareto_iv_k"] = CASE_K
        frame["var_level"] = p
        frame["location"] = mu
        if extra:
            for key, val in extra.items():
                frame[key] = val
    return fit_df, layer_df


def _append_tail_and_body(name, y, fits, layers, extra=None):
    """Tail Pareto models at the 90% quantile, composite on the ground-up sample."""
    design = _tail_design(y)
    meta = dict(extra or {})
    meta["n_loss"] = len(y)
    meta["premium_basis"] = "per loss above the 90% quantile"
    tail_fit, tail_layer = run_case(
        name, y, families=TAIL_FAMILIES, mu=design["d"], p=TAIL_LEVEL,
        extra=meta, **design,
    )
    d_body = float(np.quantile(y, 0.10))
    body_meta = dict(extra or {})
    body_meta["n_loss"] = len(y)
    body_meta["premium_basis"] = "per loss above the 10% quantile"
    body_fit, body_layer = run_case(
        name, y, d=d_body, u=design["u"], attachments=design["attachments"],
        layer_width=design["layer_width"], families=COMPOSITE, mu=0.0, p=0.995,
        extra=body_meta,
    )
    fits.extend([tail_fit, body_fit])
    layers.extend([tail_layer, body_layer])


def case_studies() -> None:
    danish = _positive(pd.read_csv(DATA / "danish_fire_losses.csv")["loss_million_dkk"])
    french = _positive(pd.read_csv(DATA / "fremtpl2_claim_severities.csv")["loss"])
    schedule = pd.read_csv(DATA / "schedulep_all_lines_current.csv")
    schedule = schedule[schedule["incurred_loss"] > 0].copy()
    # Latest cumulative incurred for each company and accident year.
    schedule = (
        schedule.sort_values("development_lag")
        .groupby(["line_of_business", "company_code", "accident_year"], as_index=False)
        .tail(1)
    )

    fits = []
    layers = []
    dfit, dlayer = run_case(
        "Danish fire",
        danish,
        d=1.0,
        u=None,
        attachments=(5.0, 15.0, 30.0),
        layer_width=5.0,
    )
    fits.append(dfit)
    layers.append(dlayer)

    _append_tail_and_body("French Motor TPL", french, fits, layers)

    order = ["ppauto", "comauto", "wkcomp", "medmal", "othliab", "prodliab"]
    for line in order:
        y = _positive(schedule.loc[schedule["line_of_business"] == line, "incurred_loss"])
        _append_tail_and_body(
            f"Schedule P — {line}", y, fits, layers,
            extra={"line_of_business": line},
        )

    fit_df = pd.concat(fits, ignore_index=True)
    layer_df = pd.concat(layers, ignore_index=True)
    fit_df.to_csv(DATA / "risk_case_study_fits.csv", index=False)
    layer_df.to_csv(DATA / "risk_case_study_layers.csv", index=False)
    print(f"case studies: {len(fit_df)} fits, {len(layer_df)} layer rows")

    # Threshold sensitivity for French motor, Pareto II.
    rows = []
    for q in (0.75, 0.85, 0.90, 0.95):
        d = float(np.quantile(french, q))
        u = float(np.quantile(french, 0.995))
        if u <= d or q >= 0.995:
            continue
        # Conditional level whose exceedance probability, times 1-q, is 0.005.
        p = 1.0 - (1.0 - 0.995) / (1.0 - q)
        results = fit_all_families(
            french, d=d, u=u, families=("Pareto II (GPD)",), estimators=ESTIMATORS,
            pareto_iv_k=CASE_K, mu=d, p=p,
        )
        frame = results_to_dataframe(results)
        frame["threshold_q"] = q
        rows.append(frame)
    sens = pd.concat(rows, ignore_index=True)
    sens.to_csv(DATA / "french_threshold_sensitivity.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for est, sub in sens.groupby("estimator"):
        ax.plot(sub["threshold_q"], sub["VaR_0.995"], marker="o", label=est)
    ax.set_xlabel("Tail threshold (sample quantile)")
    ax.set_ylabel(r"Ground-up $\mathrm{VaR}_{0.995}$")
    ax.set_title("French motor liability, Pareto II")
    ax.legend(frameon=False)
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(FIG / "french_threshold_var.pdf")
    fig.savefig(FIG / "french_threshold_var.png", dpi=150)
    plt.close(fig)


def monte_carlo(n_rep: int, n_jobs: int | None) -> None:
    df = run_monte_carlo_grid(n_rep=n_rep, seed=42, n_jobs=n_jobs)
    df.to_csv(DATA / "monte_carlo_risk_results.csv", index=False)
    print(f"monte carlo: {len(df)} rows, reps={n_rep}")
    _tornado(df)


def _tornado(df: pd.DataFrame) -> None:
    """Swing in 99.5% quantile RMSE when each design factor moves off the baseline."""
    base = {"alpha": 2.0, "Fd": 0.0, "cens": 0.0, "n": 250}
    factors = {
        "alpha": (0.8, 5.0),
        "Fd": (0.0, 0.50),
        "cens": (0.0, 0.05),
        "n": (100, 250),
    }
    families = ["Pareto I", "Pareto II (GPD)", "Pareto IV"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=False)
    for ax, fam in zip(axes, families):
        sub = df[df["family"] == fam]
        if fam == "Pareto IV":
            sub = sub[sub["k"] == 0.5]
        labels = []
        lows = []
        highs = []
        for factor, (lo, hi) in factors.items():
            def cell(value, factor=factor):
                mask = np.ones(len(sub), dtype=bool)
                for key, val in base.items():
                    mask &= np.isclose(sub[key], value if key == factor else val)
                chunk = sub.loc[mask]
                return chunk.groupby("estimator")["rmse_q995"].mean()

            low = cell(lo)
            high = cell(hi)
            labels.append(factor)
            lows.append(low)
            highs.append(high)
        # One bar per factor: the range of mean RMSE across estimators is too
        # busy. Plot the MLE range, which is the reference estimator.
        y = np.arange(len(labels))
        for i, factor in enumerate(labels):
            a = float(lows[i].get("MLE", np.nan))
            b = float(highs[i].get("MLE", np.nan))
            left, width = min(a, b), abs(b - a)
            ax.barh(i, width, left=left, color="#4C78A8")
        ax.set_yticks(y)
        ax.set_yticklabels([r"$\alpha$", r"$F(d)$", "censoring", r"$n$"])
        ax.set_xlabel(r"MLE RMSE of $Q_{0.995}$")
        title = fam if fam != "Pareto IV" else "Pareto IV, $k=0.5$"
        ax.set_title(title)
    fig.suptitle("Monte Carlo sensitivity around $\\alpha=2$, no truncation, $n=250$", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "mc_tornado_q995.pdf", bbox_inches="tight")
    fig.savefig(FIG / "mc_tornado_q995.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("all", "cases", "mc"), default="all")
    parser.add_argument("--n-rep", type=int, default=N_REP)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()
    if args.only in ("all", "cases"):
        case_studies()
    if args.only in ("all", "mc"):
        monte_carlo(args.n_rep, args.n_jobs)


if __name__ == "__main__":
    main()
