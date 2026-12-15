"""Corrected MAD-Q for censored Pareto IV (revision, Reviewer 2 comment 6).

In the submitted code the final scale step of the Pareto IV MAD-Q fit
searched log(sigma) over [-18, 18].  Under right-censoring the censored
deviation H_theta(p) is not monotone in sigma: it rises and then falls to
zero as the whole sample is pushed onto the limit, so the matching equation
has a second, spurious root at a very large scale.  The Pareto II code
already restricted the search to [sigma_q/20, 20 sigma_q] around the
quartile-matching scale; this module applies the same restriction to
Pareto IV (and to its joint MAD step).  Nothing else is changed.
"""
import numpy as np
from scipy.optimize import minimize_scalar
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import risk_estimators as RE


def fit_madq_pareto_IV_fixed(y, d, u, k, mu):
    if abs(float(k) - 1.0) < 1e-8:
        return RE._fit_madq_pareto_II(y, d, u, mu)
    y = np.asarray(y, dtype=float)
    cap = u if (u is not None and np.any(y >= u - 1e-8)) else None
    frac = 0.0 if cap is None else float(np.mean(y >= cap - 1e-8))
    note = "lower-quartile MAD-Q" if frac > 0.5 else ""
    nodes = RE._mad_nodes(frac)
    H, q_emp = RE._empirical_H(y, nodes)
    if len(y) < 8 or not np.all(np.isfinite(H)):
        return np.nan, np.nan, note or "insufficient data"
    a_lo = RE.ALPHA_LO if cap is not None else max(RE.MAD_ALPHA_LO, float(k) + 0.02)

    def mad_resid(th):
        Ht = RE._H_pareto_IV(nodes, float(th[0]), float(np.exp(th[1])), k, mu, d, cap)
        if not np.all(np.isfinite(Ht)):
            return np.full(len(nodes), 1e6)
        return (Ht - H) / np.maximum(H, 1e-8)

    def qm_resid(th):
        q_hat = RE._Q_trunc_pareto_IV(nodes, float(th[0]), float(np.exp(th[1])), k, mu, d, cap)
        return RE._ratio(q_hat, q_emp)

    alpha_q, sigma_q = RE._solve_shape_scale(
        qm_resid, 2.0, max(float(np.mean(y - d)), 1e-3), RE.ALPHA_LO, RE.ALPHA_HI)
    hint = sigma_q if (np.isfinite(sigma_q) and sigma_q > 0) else max(float(np.mean(y - d)), 1e-3)
    s_lo, s_hi = (hint / 20.0, hint * 20.0) if cap is not None else (1e-8, 1e10)
    alpha_mad, sigma_mad = RE._solve_shape_scale(
        mad_resid,
        alpha_q if np.isfinite(alpha_q) else max(a_lo + 0.5, 2.0),
        hint, a_lo, RE.ALPHA_HI, s_lo=s_lo, s_hi=s_hi)
    if np.isfinite(alpha_mad) and np.isfinite(sigma_mad):
        q_hat = RE._Q_trunc_pareto_IV(nodes, alpha_mad, sigma_mad, k, mu, d, cap)
        resid = float(np.sum(np.abs(q_hat - q_emp)))
    else:
        resid = np.inf
    Hmed, _ = RE._empirical_H(y, np.array([0.5]))
    alpha = RE._blend_shapes(alpha_mad, alpha_q, resid, float(Hmed[0]), len(y))

    def scale_loss(log_s):
        Ht = RE._H_pareto_IV(nodes, alpha, float(np.exp(log_s)), k, mu, d, cap)
        if not np.all(np.isfinite(Ht)):
            return 1e12
        return float(np.sum((Ht - H) ** 2))

    if not np.isfinite(alpha):
        return alpha, sigma_q, note
    if cap is None:
        sres = minimize_scalar(scale_loss, bounds=(-18.0, 18.0), method="bounded")
        sigma = float(np.exp(sres.x)) if np.isfinite(sres.fun) and sres.fun < 1e11 else sigma_q
        return alpha, sigma, note
    lo, hi = np.log(hint / 20.0), np.log(hint * 20.0)
    grid = np.linspace(lo, hi, 25)
    vals = np.array([scale_loss(g) for g in grid])
    i = int(np.argmin(vals))
    left, right = float(grid[max(0, i - 1)]), float(grid[min(24, i + 1)])
    sres = minimize_scalar(scale_loss, bounds=(left, right), method="bounded")
    sigma = float(np.exp(sres.x)) if np.isfinite(sres.fun) and sres.fun < 1e11 else float(np.exp(grid[i]))
    return alpha, sigma, note


def fit_madq_pareto_I_fixed(y, d, u):
    """Pareto I MAD-Q with the censored shape search restricted to a
    neighbourhood [alpha_Q/3, 3 alpha_Q] of the quartile-matching shape.

    Under censoring the censored deviation H(p; alpha) tends to zero both as
    alpha -> 0 (all mass at u) and as alpha -> infinity (all mass at d), so a
    global search over [0.05, 50] can select a spurious root.  Uncensored
    fits are unchanged.
    """
    from scipy.optimize import minimize_scalar
    y = np.asarray(y, dtype=float)
    cap = u if (u is not None and np.any(y >= u - 1e-8)) else None
    if cap is None:
        return RE._fit_madq_pareto_I(y, d, u)
    note = ""
    if len(y) < 8 or d <= 0:
        return np.nan, "insufficient data"
    frac = float(np.mean(y >= cap - 1e-8))
    if frac > 0.5:
        note = "lower-quartile MAD-Q"
    nodes = RE._mad_nodes(frac)
    H, q_emp = RE._empirical_H(y, nodes)
    if not np.all(np.isfinite(H)):
        return np.nan, note

    def qm_loss(alpha):
        return float(np.sum(RE._ratio(RE._pareto_I_q(nodes, float(alpha), d, cap), q_emp) ** 2))

    qres = minimize_scalar(qm_loss, bounds=(RE.ALPHA_LO, RE.ALPHA_HI), method="bounded")
    alpha_q = float(qres.x) if np.isfinite(qres.fun) else np.nan

    def mad_loss(alpha):
        Ht = RE._H_pareto_I(nodes, float(alpha), d, cap)
        if not np.all(np.isfinite(Ht)):
            return 1e12
        return float(np.sum(((Ht - H) / np.maximum(H, 1e-8)) ** 2))

    if np.isfinite(alpha_q):
        lo, hi = max(RE.ALPHA_LO, alpha_q / 3.0), min(RE.ALPHA_HI, alpha_q * 3.0)
    else:
        lo, hi = RE.ALPHA_LO, RE.ALPHA_HI
    res = minimize_scalar(mad_loss, bounds=(lo, hi), method="bounded")
    alpha_mad = float(res.x) if np.isfinite(res.fun) and res.fun < 1e11 else np.nan
    if np.isfinite(alpha_mad):
        resid = float(np.sum(np.abs(RE._pareto_I_q(nodes, alpha_mad, d, cap) - q_emp)))
    else:
        resid = np.inf
    Hmed, _ = RE._empirical_H(y, np.array([0.5]))
    return RE._blend_shapes(alpha_mad, alpha_q, resid, float(Hmed[0]), len(y)), note
