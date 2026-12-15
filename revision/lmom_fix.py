"""Censoring-aware L-moment estimators without the alpha > 1 floor.

Revision (Reviewer 1 comment 3, Reviewer 2 comment 4).  For Y = min(X, u)
the L-moments exist for every alpha > 0, so under censoring the shape need
not be restricted to alpha > 1.  The submitted code kept the uncensored
floor alpha >= 1.001 in the censored Pareto I and Pareto II branches.  The
functions below are identical except that, when the sample is censored, the
lower bound is ALPHA_LO = 0.05 and the closed forms are evaluated through
their removable singularities at alpha = 1 and alpha = 1/2.  Uncensored
fits are unchanged (population L-moments require a finite mean).
"""
import numpy as np
from scipy.optimize import brentq, minimize
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import risk_estimators as RE


def _nudge(a, bad):
    return a + 1e-7 if abs(a - bad) < 1e-7 else a


def lomax_censored_lmom(alpha, sigma_d, c):
    a = _nudge(_nudge(float(alpha), 1.0), 0.5)
    s_d = float(sigma_d)
    if a <= 0 or s_d <= 0 or c <= 0:
        return np.nan, np.nan
    surv = (1.0 + c / s_d) ** (-a)
    p_c = 1.0 - surv
    t1 = surv ** ((a - 1.0) / a)
    t2 = surv ** ((2.0 * a - 1.0) / a)
    lam1 = s_d * (a / (a - 1.0) * (1.0 - t1) - p_c) + c * surv
    moment_I = a / (a - 1.0) * (1.0 - t1) - 2.0 * a / (2.0 * a - 1.0) * (1.0 - t2)
    lam2 = s_d * (moment_I - (p_c ** 2 - p_c)) + c * (p_c - p_c ** 2)
    return float(lam1), float(lam2)


def lmom_pareto_I(y, xmin, u=None):
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y) & (y >= xmin)]
    censored = u is not None and np.isfinite(u) and u > xmin and np.any(y >= u - 1e-8)
    if not censored:
        return RE._lmom_pareto_I(y, xmin, None)
    if xmin <= 0 or len(y) < 8:
        return np.nan
    l1, l2, _ = RE.lmoments_sample(y, 3)

    def lam1_pop(alpha):
        a = _nudge(float(alpha), 1.0)
        surv = (xmin / u) ** a
        t1 = surv ** ((a - 1.0) / a)
        return float(xmin * a / (a - 1.0) * (1.0 - t1) + u * surv)

    lo_a, hi_a = RE.ALPHA_LO, RE.ALPHA_HI
    lh, ll = lam1_pop(lo_a), lam1_pop(hi_a)
    if l1 >= lh:
        return float(lo_a)
    if l1 <= ll:
        return float(hi_a)
    return float(brentq(lambda a: lam1_pop(a) - l1, lo_a, hi_a))


def lmom_pareto_II_trunc(y, d, mu=0.0, u=None):
    y = np.asarray(y, dtype=float)
    censor_at = None
    if u is not None and np.isfinite(u) and u > d and np.any(y >= u - 1e-8):
        censor_at = float(u - d)
    if censor_at is None:
        return RE._lmom_pareto_II_trunc(y, d, mu, None)
    excess = y - d
    excess = excess[np.isfinite(excess) & (excess >= 0)]
    if len(excess) < 8:
        return np.nan, np.nan
    l1, l2, _ = RE.lmoments_sample(excess, 3)
    if not (np.isfinite(l1) and np.isfinite(l2) and l1 > 0 and l2 > 0):
        return np.nan, np.nan

    def objective(th):
        lam1, lam2 = lomax_censored_lmom(float(th[0]), np.exp(float(th[1])), censor_at)
        if not (np.isfinite(lam1) and np.isfinite(lam2)) or lam1 <= 0 or lam2 <= 0:
            return 1e6
        return ((lam1 - l1) / l1) ** 2 + ((lam2 - l2) / l2) ** 2

    tau0 = l2 / l1
    if 0.5 < tau0 < 1.0:
        a0 = min(tau0 / (2.0 * tau0 - 1.0), RE.ALPHA_HI - 0.1); s0 = max(l1 * (a0 - 1.0), 1e-3)
    else:
        a0, s0 = 2.0, max(l1, 1e-3)
    starts = [(a0, s0), (1.2, max(l1, 1e-3)), (0.7, max(l1, 1e-3)), (5.0, max(censor_at, l1))]
    best = None
    for a_s, s_s in starts:
        res = minimize(objective, [float(np.clip(a_s, 0.06, RE.ALPHA_HI - 0.01)), np.log(max(s_s, 1e-4))],
                       method="L-BFGS-B", bounds=[(RE.ALPHA_LO, RE.ALPHA_HI), (np.log(1e-6), np.log(1e8))])
        if best is None or res.fun < best.fun:
            best = res
    if best is None or not np.isfinite(best.fun) or best.fun > 0.5:
        return np.nan, np.nan
    alpha, sigma_d = float(best.x[0]), float(np.exp(best.x[1]))
    sigma = sigma_d - (d - mu)
    if not np.isfinite(sigma) or sigma <= 0:
        return np.nan, np.nan
    return alpha, sigma
