"""Round-3 corrections (Reviewer 3, third report).

1. Pareto II fits are kept whenever the excess scale sigma_d = sigma + (d - mu)
   is positive.  The per-payment law of X | X > d depends on (alpha, sigma_d)
   only, so the per-payment quantile exists for every such fit.  The
   ground-up scale sigma = sigma_d - (d - mu) is still required to be
   positive for the ground-up quantile.  (Round 1/2 code dropped the whole
   fit when sigma <= 0.)
2. Uncensored Pareto II MAD-Q: the deviation-ratio equation
   A(p2; a) / A(p1; a) = H(p2) / H(p1) has two roots when the true shape is
   above about 2 (the ratio peaks at a = 3.52 and then falls).  The root is
   now the one nearest the quartile shape alpha_Q, the same rule as for the
   scale root of Lemma 1.  When the sample ratio lies outside the range the
   model attains (no root), the shape is the global minimiser of
   |ratio - target| on a grid.  Round 1/2 code minimised |ratio - target| by a
   bounded scalar search, which in most samples stopped at a local minimum
   that is not a root, usually at the upper bound 50.
"""
import os, sys
import numpy as np
from scipy.optimize import brentq, minimize_scalar
HERE = os.path.dirname(os.path.abspath(__file__))
for p in ("..", os.path.join("..", "revision"), os.path.join("..", "revision2")):
    sys.path.insert(0, os.path.join(HERE, p))
import risk_estimators as RE
import capfix
import lmom_fix as LF

GRID = np.exp(np.linspace(np.log(RE.MAD_ALPHA_LO), np.log(RE.ALPHA_HI), 400))


def _ratio(a, nodes):
    A = RE._A_pareto_II_safe(nodes, float(a))
    if not np.all(np.isfinite(A)) or A[0] <= 0:
        return np.nan
    return float(A[-1] / A[0])


def ratio_roots(H, nodes):
    """All roots in [MAD_ALPHA_LO, ALPHA_HI] of the deviation-ratio equation."""
    if not (np.isfinite(H[0]) and H[0] > 0 and np.isfinite(H[-1]) and H[-1] > 0):
        return []
    t = float(H[-1] / H[0])
    g = np.array([_ratio(a, nodes) for a in GRID]) - t
    roots = []
    for i in range(len(GRID) - 1):
        if np.isfinite(g[i]) and np.isfinite(g[i + 1]) and g[i] * g[i + 1] < 0:
            roots.append(brentq(lambda a: _ratio(a, nodes) - t, GRID[i], GRID[i + 1], xtol=1e-10))
        elif g[i] == 0:
            roots.append(float(GRID[i]))
    return roots


def alpha_from_H_ratio_nearest(H, nodes, alpha_q):
    roots = ratio_roots(H, nodes)
    if roots:
        if np.isfinite(alpha_q):
            return float(min(roots, key=lambda r: abs(np.log(r) - np.log(alpha_q))))
        return float(roots[0])
    # No root: the sample ratio lies outside the range the model attains.
    # Take the global minimiser of |ratio - target| (a grid search refined
    # between neighbouring grid points).  The round-1/2 bounded scalar search
    # usually stopped at a local minimum that was not a root, most often at
    # the upper bound of the range.
    if not (np.isfinite(H[0]) and H[0] > 0 and np.isfinite(H[-1]) and H[-1] > 0):
        return np.nan
    t = float(H[-1] / H[0])
    g = np.abs(np.array([_ratio(a, nodes) for a in GRID]) - t)
    if not np.isfinite(g).any():
        return np.nan
    i = int(np.nanargmin(g))
    lo, hi = GRID[max(0, i - 1)], GRID[min(len(GRID) - 1, i + 1)]
    r = minimize_scalar(lambda a: abs(_ratio(a, nodes) - t), bounds=(lo, hi), method="bounded")
    return float(r.x)


def fit_madq_lomax_r3(x, censor_at):
    """MAD-Q on a Lomax excess sample: round-3 root rule when uncensored, capfix when censored."""
    if censor_at is not None:
        return capfix.fit_madq_lomax_capfix(x, censor_at)
    x = np.asarray(x, float); x = x[np.isfinite(x) & (x >= 0)]
    if len(x) < 8:
        return np.nan, np.nan, "insufficient data"
    nodes = RE._mad_nodes(0.0)
    H, q_emp = RE._empirical_H(x, nodes)
    if not np.all(np.isfinite(H)) or np.any(H <= 0):
        return np.nan, np.nan, ""
    alpha_q, sigma_q = RE._qm_lomax(x, None, probs=nodes)
    alpha_mad = alpha_from_H_ratio_nearest(H, nodes, alpha_q)
    if np.isfinite(alpha_mad):
        A = RE._A_pareto_II_safe(nodes, alpha_mad)
        sigma_mad = float(np.mean(H / A)) if np.all(np.isfinite(A)) and np.all(A > 0) else np.nan
    else:
        sigma_mad = np.nan
    if np.isfinite(alpha_mad) and np.isfinite(sigma_mad):
        resid = float(np.sum(np.abs(RE._lomax_q(nodes, alpha_mad, sigma_mad, None) - q_emp)))
    else:
        resid = np.inf
    Hmed, _ = RE._empirical_H(x, np.array([0.5]))
    alpha = RE._blend_shapes(alpha_mad, alpha_q, resid, float(Hmed[0]), len(x))
    hint = sigma_mad if np.isfinite(sigma_mad) and sigma_mad > 0 else sigma_q
    sigma_d = RE._profile_sigma_d(alpha, H, nodes, None, q_emp, sigma_hint=hint)
    if not np.isfinite(sigma_d) or sigma_d <= 0:
        sigma_d = sigma_q if np.isfinite(sigma_q) else sigma_mad
    return alpha, sigma_d, ""


def _excess(y, d, u):
    y = np.asarray(y, float)
    ex = y - d; cap = None
    if u is not None and np.isfinite(u) and np.any(y >= u - 1e-8):
        cap = float(u - d); ex = np.minimum(ex, cap)
    return ex, cap


def fit_pareto_II_excess(est, y, d, u, mu=0.0):
    """(alpha, sigma_d) for every estimator; sigma_d is the excess scale over d."""
    if est == "MLE":
        delta = ~(np.asarray(y) >= (u - 1e-8)) if (u is not None and np.isfinite(u)) else np.ones(len(y), bool)
        a, s = RE._mle_pareto_II_trunc(np.asarray(y, float), delta, d, u, mu)
        return a, (s + (d - mu)) if np.isfinite(s) else np.nan
    if est == "MAD-Q":
        ex, cap = _excess(y, d, u)
        a, sd, _ = fit_madq_lomax_r3(ex, cap)
        return a, sd
    if est == "Quantile":
        return RE._qm_pareto_II_ground(y, d, u, d)        # mu = d: returns the excess scale
    if est == "L-moments":
        return LF.lmom_pareto_II_trunc(y, d, d, u)        # corrected censored L-moments, excess scale
    raise ValueError(est)
