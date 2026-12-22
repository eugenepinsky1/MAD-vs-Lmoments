"""Round-2 correction (Reviewer 3, comment 3): the quartile component of
MAD-Q when the upper node is censored.

With censoring above 25% the sample upper quartile sits on the limit u.
The submitted code then still matched the uncensored quantile ratio
(Pareto II) or a residual that is identically zero for every (alpha, sigma)
whose upper quartile exceeds u (Pareto IV), so the quartile component was
not identified: for Pareto II it was biased towards light tails, and for
Pareto IV it was whatever point the optimiser stopped at.

The correction replaces every node whose sample quantile sits on u by the
one quantile equation that the censored sample does identify: the level of
the limit itself, Q_{theta,d}(1 - c_hat) = u, with c_hat the observed
censoring fraction.  Together with the free lower node this gives two
equations in (alpha, sigma) with a unique solution.  When no node is
capped, the quartile component is exactly as before.  Nothing else in
MAD-Q changes; the deviation component and the blend already use the
censored model.
"""
import os, sys
import numpy as np
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "revision"))
import risk_estimators as RE
import madq_fix

EPS = 1e-8


def _split_nodes(y, nodes, cap):
    """Free nodes, their sample quantiles, and the observed limit level."""
    q_emp = np.quantile(y, nodes)
    if cap is None:
        return nodes, q_emp, None
    free = q_emp < cap - EPS
    c_hat = float(np.mean(y >= cap - EPS))
    level = None if np.all(free) else (1.0 - c_hat)
    return nodes[free], q_emp[free], level


# ---------------------------------------------------------------- Pareto II
def qm_lomax_nodes(x, censor_at, nodes):
    """Quartile component of MAD-Q on a (possibly censored) Lomax excess."""
    x = np.asarray(x, float)
    cap = None if censor_at is None else float(censor_at)
    p_free, q_free, level = _split_nodes(x, nodes, cap)
    if level is None:                       # no node capped: unchanged
        return RE._qm_lomax(x, censor_at, probs=nodes)
    if len(p_free) == 0 or q_free[0] <= EPS or not (0 < level < 1):
        return np.nan, np.nan
    p1, q1 = float(p_free[0]), float(q_free[0])
    target = cap / q1

    def loss(a):
        with np.errstate(all="ignore"):
            num = (1.0 - level) ** (-1.0 / a) - 1.0
            den = (1.0 - p1) ** (-1.0 / a) - 1.0
        if not (np.isfinite(num) and np.isfinite(den) and den > 0):
            return 1e12
        return (np.log(num / den) - np.log(target)) ** 2

    res = minimize_scalar(loss, bounds=(RE.ALPHA_LO, RE.ALPHA_HI), method="bounded")
    if not np.isfinite(res.fun) or res.fun > 1e-6:
        return np.nan, np.nan
    a = float(res.x)
    sigma_d = q1 / ((1.0 - p1) ** (-1.0 / a) - 1.0)
    return a, float(sigma_d)


def fit_madq_lomax_capfix(x, censor_at):
    x = np.asarray(x, float)
    x = x[np.isfinite(x) & (x >= 0)]
    note = ""
    if len(x) < 8:
        return np.nan, np.nan, "insufficient data"
    frac = 0.0 if censor_at is None else float(np.mean(x >= float(censor_at) - EPS))
    if frac > 0.5:
        note = "lower-quartile MAD-Q"
    nodes = RE._mad_nodes(frac)
    H, q_emp = RE._empirical_H(x, nodes)
    if not np.all(np.isfinite(H)) or np.any(H <= 0):
        return np.nan, np.nan, note
    if censor_at is None:
        return RE._fit_madq_lomax(x, censor_at)
    alpha_q, sigma_q = qm_lomax_nodes(x, censor_at, nodes)
    hint = sigma_q if np.isfinite(sigma_q) and sigma_q > 0 else max(float(np.mean(x)), 1e-3)

    def mad_resid(th):
        Ht = RE._H_lomax(nodes, float(th[0]), float(np.exp(th[1])), censor_at)
        if not np.all(np.isfinite(Ht)):
            return np.full(len(nodes), 1e6)
        return (Ht - H) / np.maximum(H, EPS)

    alpha_mad, sigma_mad = RE._solve_shape_scale(
        mad_resid, alpha_q if np.isfinite(alpha_q) else 2.0, hint,
        RE.ALPHA_LO, RE.ALPHA_HI, s_lo=hint / 20.0, s_hi=hint * 20.0)
    if np.isfinite(alpha_mad) and np.isfinite(sigma_mad):
        resid = float(np.sum(np.abs(RE._lomax_q(nodes, alpha_mad, sigma_mad, censor_at) - q_emp)))
    else:
        resid = np.inf
    Hmed, _ = RE._empirical_H(x, np.array([0.5]))
    alpha = RE._blend_shapes(alpha_mad, alpha_q, resid, float(Hmed[0]), len(x))
    h2 = sigma_mad if np.isfinite(sigma_mad) and sigma_mad > 0 else sigma_q
    sigma_d = RE._profile_sigma_d(alpha, H, nodes, censor_at, q_emp, sigma_hint=h2)
    if not np.isfinite(sigma_d) or sigma_d <= 0:
        sigma_d = sigma_q if np.isfinite(sigma_q) else sigma_mad
    return alpha, sigma_d, note


def fit_madq_pareto_II_capfix(y, d, u, mu):
    y = np.asarray(y, float)
    excess = y - d
    censor_at = None
    if u is not None and np.isfinite(u) and np.any(y >= u - EPS):
        censor_at = float(u - d)
        excess = np.minimum(excess, censor_at)
    alpha, sigma_d, note = fit_madq_lomax_capfix(excess, censor_at)
    if not np.isfinite(sigma_d):
        return np.nan, np.nan, note
    sigma = float(sigma_d - (d - mu))
    if not np.isfinite(sigma) or sigma <= 0:
        return np.nan, np.nan, note
    return alpha, sigma, note


# ---------------------------------------------------------------- Pareto IV
def qm_pareto_IV_nodes(y, d, cap, k, mu, nodes):
    """Quartile component for Pareto IV; capped nodes replaced by the limit level."""
    p_free, q_free, level = _split_nodes(y, nodes, cap)
    s0 = max(float(np.mean(y - d)), 1e-3)
    if level is None:
        def resid(th):
            q = RE._Q_trunc_pareto_IV(nodes, float(th[0]), float(np.exp(th[1])), k, mu, d, cap)
            return RE._ratio(q, np.quantile(y, nodes))
        return RE._solve_shape_scale(resid, 2.0, s0, RE.ALPHA_LO, RE.ALPHA_HI)
    if len(p_free) == 0 or not (0 < level < 1):
        return np.nan, np.nan
    probs = np.append(p_free, level)
    target = np.append(q_free, cap)

    def resid(th):   # uncapped truncated quantile function
        q = RE._Q_trunc_pareto_IV(probs, float(th[0]), float(np.exp(th[1])), k, mu, d, None)
        return np.log(np.maximum(q - d, 1e-300)) - np.log(np.maximum(target - d, 1e-300))

    best = (np.inf, np.nan, np.nan)
    for a0 in (0.5, 2.0, 8.0):           # three starts; take the best fit
        a, s = RE._solve_shape_scale(resid, a0, s0, RE.ALPHA_LO, RE.ALPHA_HI)
        if np.isfinite(a):
            f = float(np.sum(resid([a, np.log(s)]) ** 2))
            if f < best[0]:
                best = (f, a, s)
    return best[1], best[2]


def fit_madq_pareto_IV_capfix(y, d, u, k, mu):
    if abs(float(k) - 1.0) < 1e-8:
        return fit_madq_pareto_II_capfix(y, d, u, mu)
    y = np.asarray(y, float)
    cap = u if (u is not None and np.any(y >= u - EPS)) else None
    if cap is None:
        return madq_fix.fit_madq_pareto_IV_fixed(y, d, u, k, mu)
    frac = float(np.mean(y >= cap - EPS))
    note = "lower-quartile MAD-Q" if frac > 0.5 else ""
    nodes = RE._mad_nodes(frac)
    H, q_emp = RE._empirical_H(y, nodes)
    if len(y) < 8 or not np.all(np.isfinite(H)):
        return np.nan, np.nan, note or "insufficient data"
    alpha_q, sigma_q = qm_pareto_IV_nodes(y, d, cap, k, mu, nodes)

    def mad_resid(th):
        Ht = RE._H_pareto_IV(nodes, float(th[0]), float(np.exp(th[1])), k, mu, d, cap)
        if not np.all(np.isfinite(Ht)):
            return np.full(len(nodes), 1e6)
        return (Ht - H) / np.maximum(H, EPS)

    hint = sigma_q if (np.isfinite(sigma_q) and sigma_q > 0) else max(float(np.mean(y - d)), 1e-3)
    alpha_mad, sigma_mad = RE._solve_shape_scale(
        mad_resid, alpha_q if np.isfinite(alpha_q) else 2.0, hint,
        RE.ALPHA_LO, RE.ALPHA_HI, s_lo=hint / 20.0, s_hi=hint * 20.0)
    if np.isfinite(alpha_mad) and np.isfinite(sigma_mad):
        q_hat = RE._Q_trunc_pareto_IV(nodes, alpha_mad, sigma_mad, k, mu, d, cap)
        resid = float(np.sum(np.abs(q_hat - q_emp)))
    else:
        resid = np.inf
    Hmed, _ = RE._empirical_H(y, np.array([0.5]))
    alpha = RE._blend_shapes(alpha_mad, alpha_q, resid, float(Hmed[0]), len(y))
    if not np.isfinite(alpha):
        return alpha, sigma_q, note

    def scale_loss(log_s):
        Ht = RE._H_pareto_IV(nodes, alpha, float(np.exp(log_s)), k, mu, d, cap)
        if not np.all(np.isfinite(Ht)):
            return 1e12
        return float(np.sum((Ht - H) ** 2))

    lo, hi = np.log(hint / 20.0), np.log(hint * 20.0)
    grid = np.linspace(lo, hi, 25)
    vals = np.array([scale_loss(g) for g in grid])
    i = int(np.argmin(vals))
    left, right = float(grid[max(0, i - 1)]), float(grid[min(24, i + 1)])
    sres = minimize_scalar(scale_loss, bounds=(left, right), method="bounded")
    sigma = float(np.exp(sres.x)) if np.isfinite(sres.fun) and sres.fun < 1e11 else float(np.exp(grid[i]))
    return alpha, sigma, note
