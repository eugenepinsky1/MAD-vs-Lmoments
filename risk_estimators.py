#!/usr/bin/env python3
"""Truncation- and censoring-adjusted estimators for main_risk.tex experiments.

Used by ``risk_case_studies.ipynb``.

MLE is the left-truncated, right-censored log-likelihood on the log-survival
scale: every claim, censored or not, is conditioned on X > d, and each
censored claim contributes log S(u). Pareto I uses the closed form. Pareto II
and IV keep alpha in [0.05, 50]; a fit on that bound is flagged ``boundary``.

MAD-Q matches the mean absolute deviation about the quartiles and blends
toward quartile matching when that fit disagrees with the sample quartiles
(the published MAD-Q construction). If the policy limit censors more than
half of the truncated sample, the match uses the 0.125 and 0.25 quantiles.
Quantile matching uses the levels 0.10, 0.25, 0.50, 0.75, and 0.90.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy import stats
from scipy.integrate import quad
from scipy.optimize import brentq, least_squares, minimize, minimize_scalar
from scipy.special import beta as beta_fn, betainc

from case_study_estimators import A_pareto_II, lmoments_sample

PARETO_IV_K = 1.0
ALPHA_LO = 0.05
ALPHA_HI = 50.0
# Population MAD about a quantile is finite only when the mean is finite.
MAD_ALPHA_LO = 1.02
QM_PROBS = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
ESTIMATORS = ("MAD-Q", "MLE", "Quantile", "L-moments")
FAMILIES = (
    "Pareto I",
    "Pareto II (GPD)",
    "Pareto IV",
    "Composite Lognormal--Pareto",
)

_GL_NODES, _GL_WEIGHTS_RAW = np.polynomial.legendre.leggauss(48)
_GL_P = 0.5 * (_GL_NODES + 1.0)
_GL_W = 0.5 * _GL_WEIGHTS_RAW


# ---------------------------------------------------------------------------
# Distribution helpers (ground-up severity X)
# ---------------------------------------------------------------------------
def _as_float_array(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def F_pareto_I(x, alpha: float, sigma: float = 1.0) -> np.ndarray:
    x = _as_float_array(x)
    log_s = np.zeros(np.shape(x), dtype=float)
    above = x > sigma
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_s[above] = -float(alpha) * np.log(x[above] / sigma)
    return 1.0 - np.exp(np.minimum(log_s, 0.0))


def F_pareto_II(x, alpha: float, sigma: float, mu: float = 0.0) -> np.ndarray:
    x = _as_float_array(x)
    log_s = np.zeros(np.shape(x), dtype=float)
    above = x > mu
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        log_s[above] = -float(alpha) * np.log1p((x[above] - mu) / sigma)
    return 1.0 - np.exp(np.minimum(log_s, 0.0))


def f_pareto_I(x, alpha: float, sigma: float = 1.0) -> np.ndarray:
    x = _as_float_array(x)
    out = np.zeros(np.shape(x), dtype=float)
    m = x >= sigma
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        out[m] = np.exp(
            np.log(alpha) + alpha * np.log(sigma) - (alpha + 1.0) * np.log(x[m])
        )
    return out


def f_pareto_II(x, alpha: float, sigma: float, mu: float = 0.0) -> np.ndarray:
    x = _as_float_array(x)
    out = np.zeros(np.shape(x), dtype=float)
    m = x >= mu
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z = (x[m] - mu) / sigma
        out[m] = np.exp(np.log(alpha) - np.log(sigma) - (alpha + 1.0) * np.log1p(z))
    return out


def Q_pareto_I(p, alpha: float, sigma: float = 1.0):
    p = np.clip(_as_float_array(p), 1e-12, 1.0 - 1e-12)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = sigma * np.power(1.0 - p, -1.0 / alpha)
    q = np.clip(q, 0.0, 1e300)
    if q.shape == ():
        return float(q)
    return q


def Q_pareto_II(p, alpha: float, sigma: float, mu: float = 0.0):
    p = np.clip(_as_float_array(p), 1e-12, 1.0 - 1e-12)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = mu + sigma * (np.power(1.0 - p, -1.0 / alpha) - 1.0)
    return np.clip(q, mu, 1e300)


def Q_pareto_IV(p, alpha: float, k: float = PARETO_IV_K, sigma: float = 1.0, mu: float = 0.0):
    """Pareto IV quantile (Arnold; k=1 is Pareto II)."""
    p = np.clip(_as_float_array(p), 1e-12, 1.0 - 1e-12)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        inner = np.maximum(np.power(1.0 - p, -1.0 / alpha) - 1.0, 0.0)
        q = mu + sigma * np.power(inner, k)
    return np.clip(q, mu, 1e300)


def F_pareto_IV(x, alpha: float, k: float = PARETO_IV_K, sigma: float = 1.0, mu: float = 0.0):
    x = _as_float_array(x)
    log_s = _logsf_pareto_IV(x, alpha, k, sigma, mu)
    return 1.0 - np.exp(np.minimum(log_s, 0.0))


def f_pareto_IV(x, alpha: float, k: float = PARETO_IV_K, sigma: float = 1.0, mu: float = 0.0):
    x = _as_float_array(x)
    log_f = _logpdf_pareto_IV(x, alpha, k, sigma, mu)
    out = np.zeros(np.shape(x), dtype=float)
    ok = np.isfinite(log_f)
    out[ok] = np.exp(log_f[ok])
    return out


def _logsf_pareto_I(x, alpha: float, sigma: float) -> np.ndarray:
    x = _as_float_array(x)
    out = np.zeros(np.shape(x), dtype=float)
    above = x > sigma
    with np.errstate(divide="ignore", invalid="ignore"):
        out[above] = -float(alpha) * np.log(x[above] / sigma)
    return out


def _logpdf_pareto_I(x, alpha: float, sigma: float) -> np.ndarray:
    x = _as_float_array(x)
    out = np.full(np.shape(x), -np.inf, dtype=float)
    m = x >= sigma
    with np.errstate(divide="ignore", invalid="ignore"):
        out[m] = np.log(alpha) + alpha * np.log(sigma) - (alpha + 1.0) * np.log(x[m])
    return out


def _logsf_pareto_II(x, alpha: float, sigma: float, mu: float) -> np.ndarray:
    x = _as_float_array(x)
    out = np.zeros(np.shape(x), dtype=float)
    above = x > mu
    with np.errstate(divide="ignore", invalid="ignore"):
        out[above] = -float(alpha) * np.log1p((x[above] - mu) / sigma)
    return out


def _logpdf_pareto_II(x, alpha: float, sigma: float, mu: float) -> np.ndarray:
    x = _as_float_array(x)
    out = np.full(np.shape(x), -np.inf, dtype=float)
    m = x >= mu
    with np.errstate(divide="ignore", invalid="ignore"):
        out[m] = np.log(alpha) - np.log(sigma) - (alpha + 1.0) * np.log1p((x[m] - mu) / sigma)
    return out


def _logsf_pareto_IV(x, alpha: float, k: float, sigma: float, mu: float) -> np.ndarray:
    if abs(float(k) - 1.0) < 1e-12:
        return _logsf_pareto_II(x, alpha, sigma, mu)
    x = _as_float_array(x)
    out = np.zeros(np.shape(x), dtype=float)
    above = x > mu
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z = (x[above] - mu) / sigma
        out[above] = -float(alpha) * np.log1p(np.power(z, 1.0 / k))
    return out


def _logpdf_pareto_IV(x, alpha: float, k: float, sigma: float, mu: float) -> np.ndarray:
    if abs(float(k) - 1.0) < 1e-12:
        return _logpdf_pareto_II(x, alpha, sigma, mu)
    x = _as_float_array(x)
    out = np.full(np.shape(x), -np.inf, dtype=float)
    m = x > mu
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        z = (x[m] - mu) / sigma
        zk = np.power(z, 1.0 / k)
        out[m] = (
            np.log(alpha)
            + np.log(k)
            - np.log(sigma)
            + (1.0 / k - 1.0) * np.log(z)
            - (alpha + 1.0) * np.log1p(zk)
        )
    return out


def _scalar(log_value) -> float:
    return float(np.asarray(log_value, dtype=float).reshape(-1)[0])


def Q_truncated(F_fn: Callable, Q_fn: Callable, p, d: float, theta: dict) -> float:
    """Truncated quantile Q_{theta,d}(p) via inversion of F."""
    p = float(p)
    Fd = float(np.asarray(F_fn(d, **theta), dtype=float).reshape(-1)[0])
    target = (1.0 - p) * Fd + p
    if target <= Fd:
        return d
    if target >= 1.0 - 1e-15:
        return np.inf

    def g(x):
        return float(np.asarray(F_fn(x, **theta), dtype=float).reshape(-1)[0]) - target

    hi = max(d * 2.0, d + 1.0)
    while g(hi) < 0 and hi < 1e12:
        hi *= 2.0
    if g(hi) >= 0:
        return float(brentq(g, d, hi))
    return float(Q_fn(1.0 - (1.0 - target) / max(1.0 - Fd, 1e-15), **theta))


def MAD_truncated(Qd_fn: Callable, p_lo=0.25, p_hi=0.75) -> float:
    """Half the interquartile range. Retained for comparison; MAD-Q does not use it."""
    return 0.5 * (Qd_fn(p_hi) - Qd_fn(p_lo))


def empirical_mad_truncated(x: np.ndarray, p_lo=0.25, p_hi=0.75) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 4:
        return np.nan, np.nan
    q_lo, q_med, q_hi = np.quantile(x, [p_lo, 0.5, p_hi])
    mad = 0.5 * (q_hi - q_lo)
    return float(q_med), float(mad)


def _empirical_H(x: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample MAD about the empirical quantiles at ``probs``."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    probs = np.asarray(probs, dtype=float)
    if len(x) < 4:
        return np.full(probs.shape, np.nan), np.full(probs.shape, np.nan)
    q = np.quantile(x, probs)
    H = np.mean(np.abs(x.reshape(-1, 1) - np.asarray(q, dtype=float).reshape(1, -1)), axis=0)
    return np.asarray(H, dtype=float), np.asarray(q, dtype=float)


def _H_from_q_grid(q_grid: np.ndarray, q_at_p: np.ndarray) -> np.ndarray:
    q_grid = np.asarray(q_grid, dtype=float).reshape(-1, 1)
    q_at_p = np.asarray(q_at_p, dtype=float).reshape(1, -1)
    return np.sum(_GL_W.reshape(-1, 1) * np.abs(q_grid - q_at_p), axis=0)


def A_pareto_I(p, alpha: float) -> np.ndarray:
    """Unit-minimum Pareto I MAD about Q(p). Finite only for alpha > 1."""
    p = _as_float_array(p)
    alpha = float(alpha)
    if alpha <= 1.0:
        return np.full(np.shape(p), np.nan)
    u = np.power(1.0 - p, 1.0 / alpha)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        b01 = beta_fn(alpha - 1.0, 1.0)
        out = (
            2.0 * alpha * betainc(alpha - 1.0, 1.0, u) * b01
            - alpha * b01
            + (2.0 * p - 1.0) * np.power(1.0 - p, -1.0 / alpha)
        )
    return np.asarray(out, dtype=float)


def _A_pareto_II_safe(p, alpha: float) -> np.ndarray:
    p = _as_float_array(p)
    if float(alpha) <= 1.0:
        return np.full(np.shape(p), np.nan)
    try:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            out = np.asarray(A_pareto_II(p, float(alpha)), dtype=float)
    except Exception:
        return np.full(np.shape(p), np.nan)
    if not np.all(np.isfinite(out)):
        return np.full(np.shape(p), np.nan)
    return out


# ---------------------------------------------------------------------------
# Risk measures (ground-up)
# ---------------------------------------------------------------------------
def var_tvar_pareto_I(alpha: float, sigma: float, p: float = 0.995):
    if alpha <= 0 or not np.isfinite(alpha) or sigma <= 0:
        return np.nan, np.nan
    var = float(Q_pareto_I(p, alpha, sigma))
    if alpha <= 1.0:
        tvar = np.inf
    else:
        tvar = alpha / (alpha - 1.0) * var
    return float(var), float(tvar)


def var_tvar_pareto_II(alpha: float, sigma: float, mu: float = 0.0, p: float = 0.995):
    """TVaR = mu + (alpha (VaR - mu) + sigma) / (alpha - 1) for alpha > 1."""
    if alpha <= 0 or sigma <= 0 or not np.isfinite(alpha):
        return np.nan, np.nan
    var = float(np.asarray(Q_pareto_II(p, alpha, sigma, mu)).reshape(-1)[0])
    if alpha <= 1.0:
        tvar = np.inf
    else:
        tvar = mu + (alpha * (var - mu) + sigma) / (alpha - 1.0)
    return float(var), float(tvar)


def _integrate_survival(surv_fn: Callable, lo: float, hi: float) -> float:
    if not np.isfinite(lo) or hi <= lo or not (np.isfinite(hi) or np.isposinf(hi)):
        return 0.0
    val, _ = quad(lambda t: float(surv_fn(t)), lo, hi, epsabs=1e-8, limit=200)
    return float(max(val, 0.0))


def var_tvar_pareto_IV(alpha, sigma, k=PARETO_IV_K, mu=0.0, p=0.995, with_tvar=True):
    if abs(float(k) - 1.0) < 1e-8:
        return var_tvar_pareto_II(alpha, sigma, mu, p)
    if not np.isfinite(alpha) or alpha <= 0 or sigma <= 0:
        return np.nan, np.nan
    var = float(np.asarray(Q_pareto_IV(p, alpha, k, sigma, mu)).reshape(-1)[0])
    # E[X] < infinity iff alpha > k. The tail integral is skipped in the
    # Monte Carlo, which only needs the quantile.
    if (not with_tvar) or alpha <= k:
        return var, (np.inf if alpha <= k else np.nan)

    def surv(x):
        return float(np.exp(min(_scalar(_logsf_pareto_IV(x, alpha, k, sigma, mu)), 0.0)))

    integral = _integrate_survival(surv, var, np.inf)
    return var, float(var + integral / max(1.0 - p, 1e-12))


def layer_premium(
    F_fn: Callable,
    theta: dict,
    attachment: float,
    width: float,
    n_quad: int = 400,
) -> float:
    """E[min((X - a)+, c)] = ∫_a^{a+c} S(x) dx."""
    a = float(attachment)
    span = float(width)
    if span <= 0:
        return 0.0

    def surv(x):
        fx = float(np.asarray(F_fn(x, **theta), dtype=float).reshape(-1)[0])
        if not np.isfinite(fx):
            return 0.0
        return float(np.clip(1.0 - fx, 0.0, 1.0))

    val, _ = quad(surv, a, a + span, epsabs=1e-8, limit=max(int(n_quad), 50))
    return float(max(val, 0.0))


# ---------------------------------------------------------------------------
# Composite lognormal--Pareto (spliced at threshold xi)
# ---------------------------------------------------------------------------
def _composite_logsf(x, mu_ln, sig_ln, xi, alpha, sigma_p) -> float:
    x = float(x)
    if x <= 0 or sig_ln <= 0 or not np.isfinite(mu_ln):
        return 0.0
    scale = float(np.exp(mu_ln))
    if x < xi:
        return float(stats.lognorm.logsf(x, s=sig_ln, scale=scale))
    if sigma_p <= 0 or alpha <= 0:
        return -np.inf
    log_w = float(stats.lognorm.logsf(xi, s=sig_ln, scale=scale))
    return log_w + _scalar(_logsf_pareto_II(x, alpha, sigma_p, xi))


def _composite_logpdf(x, mu_ln, sig_ln, xi, alpha, sigma_p) -> np.ndarray:
    x = _as_float_array(x)
    out = np.full(np.shape(x), -np.inf, dtype=float)
    if sig_ln <= 0 or not np.isfinite(mu_ln):
        return out
    scale = float(np.exp(mu_ln))
    body = (x > 0) & (x < xi)
    tail = x >= xi
    if np.any(body):
        out[body] = stats.lognorm.logpdf(x[body], s=sig_ln, scale=scale)
    if np.any(tail) and sigma_p > 0 and alpha > 0:
        log_w = float(stats.lognorm.logsf(xi, s=sig_ln, scale=scale))
        out[tail] = log_w + _logpdf_pareto_II(x[tail], alpha, sigma_p, xi)
    return out


def composite_lnpdf(x, mu_ln, sig_ln, xi, alpha, sigma_p):
    """Density of the spliced model. The body is the lognormal density and the
    tail is the lognormal survival at xi times a Pareto II density anchored at xi,
    so the density integrates to 1 and matches ``composite_ln_cdf``.
    """
    log_f = _composite_logpdf(x, mu_ln, sig_ln, xi, alpha, sigma_p)
    out = np.zeros(np.shape(log_f), dtype=float)
    ok = np.isfinite(log_f)
    out[ok] = np.exp(np.clip(log_f[ok], -700.0, 700.0))
    return out


def composite_ln_cdf(x, mu_ln, sig_ln, xi, alpha, sigma_p):
    x = _as_float_array(x)
    out = np.zeros(np.shape(x), dtype=float)
    if sig_ln <= 0 or not np.isfinite(mu_ln):
        return out
    scale = float(np.exp(mu_ln))
    pos = x > 0
    out[pos] = stats.lognorm.cdf(x[pos], s=sig_ln, scale=scale)
    tail = x >= xi
    if np.any(tail) and sigma_p > 0 and alpha > 0:
        w = float(stats.lognorm.sf(xi, s=sig_ln, scale=scale))
        out[tail] = (1.0 - w) + w * F_pareto_II(x[tail], alpha, sigma_p, mu=xi)
    return np.clip(out, 0.0, 1.0)


def var_tvar_composite(mu_ln, sig_ln, xi, alpha, sigma_p, p=0.995):
    if not all(np.isfinite(v) for v in (mu_ln, sig_ln, xi, alpha, sigma_p)):
        return np.nan, np.nan
    if sig_ln <= 0 or sigma_p <= 0 or alpha <= 0:
        return np.nan, np.nan
    scale = float(np.exp(mu_ln))
    w = float(stats.lognorm.sf(xi, s=sig_ln, scale=scale))
    if w > 1.0 - p and w > 0:
        var = float(xi + sigma_p * (((1.0 - p) / w) ** (-1.0 / alpha) - 1.0))
    else:
        def F(z):
            return float(np.asarray(composite_ln_cdf(z, mu_ln, sig_ln, xi, alpha, sigma_p)).reshape(-1)[0])

        lo = max(float(xi) * 1e-6, 1e-8)
        if F(lo) >= p:
            return np.nan, np.nan
        hi = max(xi, lo * 2.0)
        while F(hi) < p and hi < 1e12:
            hi *= 2.0
        try:
            var = float(brentq(lambda z: F(z) - p, lo, hi))
        except ValueError:
            return np.nan, np.nan
    if alpha <= 1.0:
        return var, np.inf
    if var >= xi:
        tvar = var + (sigma_p + var - xi) / (alpha - 1.0)
        return float(var), float(tvar)
    body_int = _integrate_survival(
        lambda t: float(stats.lognorm.sf(t, s=sig_ln, scale=scale)),
        var,
        xi,
    )
    tail_int = w * sigma_p / (alpha - 1.0)
    tvar = var + (body_int + tail_int) / max(1.0 - p, 1e-12)
    return float(var), float(tvar)


# ---------------------------------------------------------------------------
# Fitting routines
# ---------------------------------------------------------------------------
@dataclass
class FitResult:
    family: str
    estimator: str
    params: dict
    var995: float = np.nan
    tvar995: float = np.nan
    tvar_var_ratio: float = np.nan
    ks_pvalue: float = np.nan
    runtime_ms: float = np.nan
    converged: bool = True
    notes: str = ""
    boundary: bool = False


def _at_alpha_bound(alpha: float, lo: float = ALPHA_LO, hi: float = ALPHA_HI) -> bool:
    if not np.isfinite(alpha):
        return False
    return float(alpha) <= lo + 1e-3 or float(alpha) >= hi - 1e-2


def _join_notes(*parts: str) -> str:
    return "; ".join(p for p in parts if p)


def _prepare_sample(y: np.ndarray, d: float, u: Optional[float]):
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y) & (y >= d)]
    if u is not None and np.isfinite(u) and u <= d:
        return y[:0], np.zeros(0, dtype=bool), y[:0]
    delta = np.ones(len(y), dtype=bool) if u is None else (y < u)
    y_obs = np.minimum(y, u) if u is not None else y.copy()
    return y_obs, delta, y


def _trunc_cens_nll(logpdf_unc: np.ndarray, log_s_d: float, log_s_u: float, n: int, n_c: int) -> float:
    """Negative log-likelihood. ``log_s_d`` and ``log_s_u`` are log survivals."""
    if n <= 0 or not np.isfinite(log_s_d):
        return 1e30
    if logpdf_unc.size and not np.all(np.isfinite(logpdf_unc)):
        return 1e30
    ll = float(np.sum(logpdf_unc)) - n * float(log_s_d)
    if n_c:
        if not np.isfinite(log_s_u):
            return 1e30
        ll += n_c * float(log_s_u)
    if not np.isfinite(ll):
        return 1e30
    return -ll


def _ratio(q_hat: np.ndarray, q_emp: np.ndarray) -> np.ndarray:
    denom = np.maximum(np.abs(q_emp), 1e-8)
    return (np.asarray(q_hat, dtype=float) - np.asarray(q_emp, dtype=float)) / denom


def _qm_probs_for(y: np.ndarray, u: Optional[float]) -> np.ndarray:
    if u is None or not np.isfinite(u):
        return QM_PROBS.copy()
    p_unc = float(np.mean(np.asarray(y, dtype=float) < u))
    kept = QM_PROBS[QM_PROBS < max(p_unc - 1e-8, 0.0)]
    if len(kept) >= 2:
        return kept
    kept = QM_PROBS[QM_PROBS <= max(float(QM_PROBS[0]), 0.9 * p_unc)]
    return kept if len(kept) >= 1 else QM_PROBS[:2].copy()


def _mad_nodes(frac_censored: float) -> np.ndarray:
    if frac_censored > 0.5:
        return np.array([0.125, 0.25])
    return np.array([0.25, 0.75])


def _blend_shapes(alpha_mad, alpha_q, quartile_abs_resid, h_median, n) -> float:
    """Residual-weighted blend of the MAD shape and the quartile-match shape."""
    if not np.isfinite(alpha_mad) and not np.isfinite(alpha_q):
        return np.nan
    if not np.isfinite(alpha_mad):
        return float(alpha_q)
    if not np.isfinite(alpha_q):
        return float(alpha_mad)
    if not (np.isfinite(h_median) and h_median > 0 and np.isfinite(quartile_abs_resid)):
        return float(alpha_mad)
    delta0 = 1.0 / np.sqrt(max(int(n), 1))
    r = (quartile_abs_resid / h_median) / max(delta0, 1e-15)
    w = r / (1.0 + r)
    return float((1.0 - w) * alpha_mad + w * alpha_q)


def _lomax_q(p, alpha: float, sigma_d: float, censor_at: Optional[float]) -> np.ndarray:
    p = np.clip(_as_float_array(p), 1e-12, 1.0 - 1e-12)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = float(sigma_d) * (np.power(1.0 - p, -1.0 / float(alpha)) - 1.0)
    q = np.clip(q, 0.0, 1e300)
    if censor_at is not None and np.isfinite(censor_at):
        q = np.minimum(q, float(censor_at))
    return q


def _H_lomax(probs, alpha: float, sigma_d: float, censor_at: Optional[float]) -> np.ndarray:
    probs = _as_float_array(probs)
    censored = censor_at is not None and np.isfinite(censor_at)
    if (not censored) and float(alpha) <= 1.0:
        return np.full(np.shape(probs), np.inf)
    if not censored:
        A = _A_pareto_II_safe(probs, alpha)
        if np.all(np.isfinite(A)):
            return float(sigma_d) * A
    q_grid = _lomax_q(_GL_P, alpha, sigma_d, censor_at)
    q_p = _lomax_q(probs, alpha, sigma_d, censor_at)
    if not (np.all(np.isfinite(q_grid)) and np.all(np.isfinite(q_p))):
        return np.full(np.shape(probs), np.nan)
    return _H_from_q_grid(q_grid, q_p)


def _solve_shape_scale(
    resid, a0: float, s0: float, a_lo: float, a_hi: float,
    s_lo: float = 1e-8, s_hi: float = 1e10,
):
    a0 = float(np.clip(a0 if np.isfinite(a0) else 2.0, a_lo + 1e-6, a_hi - 1e-6))
    s_lo = float(max(s_lo, 1e-8))
    s_hi = float(max(s_hi, s_lo * 1.01))
    s0 = float(np.clip(s0 if np.isfinite(s0) and s0 > 0 else 1.0, s_lo, s_hi))
    sol = least_squares(
        resid,
        np.array([a0, np.log(s0)], dtype=float),
        bounds=([a_lo, np.log(s_lo)], [a_hi, np.log(s_hi)]),
        xtol=1e-8,
        ftol=1e-8,
        max_nfev=80,
    )
    if sol.x is None or not np.all(np.isfinite(sol.x)):
        return np.nan, np.nan
    return float(sol.x[0]), float(np.exp(sol.x[1]))


def _alpha_from_unit_ratios(probs, q_emp, lo: float, hi: float) -> float:
    """Shape from scale-free quantile ratios. Avoids the Lomax alpha–sigma ridge."""
    probs = np.asarray(probs, dtype=float)
    q_emp = np.asarray(q_emp, dtype=float)
    ok = np.isfinite(q_emp) & (q_emp > 1e-8)
    probs, q_emp = probs[ok], q_emp[ok]
    if len(probs) < 2:
        return np.nan
    target = q_emp / q_emp[0]

    def loss(alpha):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            unit = np.power(1.0 - probs, -1.0 / float(alpha)) - 1.0
        if np.any(unit <= 0) or not np.all(np.isfinite(unit)):
            return 1e12
        return float(np.sum((unit / unit[0] - target) ** 2))

    res = minimize_scalar(loss, bounds=(lo, hi), method="bounded")
    if not np.isfinite(res.fun) or res.fun >= 1e11:
        return np.nan
    return float(res.x)


def _sigma_from_unit_quantiles(probs, q_emp, alpha: float, censor_at: Optional[float]) -> float:
    probs = np.asarray(probs, dtype=float)
    q_emp = np.asarray(q_emp, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        unit = np.power(1.0 - probs, -1.0 / float(alpha)) - 1.0
    if np.any(unit <= 0) or not np.all(np.isfinite(unit)):
        return np.nan
    if censor_at is None:
        return float(np.sum(q_emp * unit) / np.sum(unit ** 2))
    free = q_emp < float(censor_at) - 1e-8
    if not np.any(free):
        return np.nan
    s0 = float(np.sum(q_emp[free] * unit[free]) / max(np.sum(unit[free] ** 2), 1e-18))
    if not np.isfinite(s0) or s0 <= 0:
        return np.nan

    def loss(log_s):
        qh = _lomax_q(probs, alpha, float(np.exp(log_s)), censor_at)
        return float(np.sum(_ratio(qh, q_emp) ** 2))

    res = minimize_scalar(loss, bounds=(np.log(s0 / 20.0), np.log(s0 * 20.0)), method="bounded")
    if not np.isfinite(res.fun):
        return s0
    return float(np.exp(res.x))


def _qm_lomax(x: np.ndarray, censor_at: Optional[float], probs: Optional[np.ndarray] = None):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x >= 0)]
    if probs is None:
        probs = _qm_probs_for(x, censor_at)
    if len(x) < 8 or len(probs) < 2:
        return np.nan, np.nan
    q_emp = np.quantile(x, probs)
    # Quantiles stuck at the policy limit do not identify the shape.
    if censor_at is not None and np.isfinite(censor_at):
        free = q_emp < float(censor_at) - 1e-8
        if int(np.sum(free)) >= 2:
            shape_p, shape_q = probs[free], q_emp[free]
        else:
            shape_p, shape_q = probs, q_emp
    else:
        shape_p, shape_q = probs, q_emp
    alpha = _alpha_from_unit_ratios(shape_p, shape_q, ALPHA_LO, ALPHA_HI)
    if not np.isfinite(alpha):
        return np.nan, np.nan
    sigma_d = _sigma_from_unit_quantiles(probs, q_emp, alpha, censor_at)
    return alpha, sigma_d


def _profile_sigma_d(
    alpha: float,
    H: np.ndarray,
    nodes: np.ndarray,
    censor_at,
    q_emp: np.ndarray,
    sigma_hint: float = np.nan,
) -> float:
    if not np.isfinite(alpha) or alpha <= 0:
        return np.nan
    censored = censor_at is not None and np.isfinite(censor_at)
    if (not censored) and alpha > 1.0:
        A = _A_pareto_II_safe(nodes, alpha)
        if np.all(np.isfinite(A)) and np.all(A > 0):
            return float(np.mean(H / A))
    if (not censored) and alpha <= 1.0:
        den = (1.0 - float(nodes[0])) ** (-1.0 / alpha) - 1.0
        if den <= 0:
            return np.nan
        return float(q_emp[0] / den)
    if not (np.isfinite(sigma_hint) and sigma_hint > 0):
        sigma_hint = max(float(np.mean(q_emp)), 1e-3)
    # Stay near the quartile scale. A much larger scale only matches H by
    # censoring almost the whole sample, which is a second, spurious basin.
    lo = np.log(sigma_hint / 20.0)
    hi = np.log(sigma_hint * 20.0)

    def loss(log_s):
        Ht = _H_lomax(nodes, alpha, float(np.exp(log_s)), censor_at)
        if not np.all(np.isfinite(Ht)):
            return 1e12
        return float(np.sum((Ht - H) ** 2))

    grid = np.linspace(lo, hi, 25)
    vals = np.array([loss(g) for g in grid])
    i = int(np.argmin(vals))
    left = float(grid[max(0, i - 1)])
    right = float(grid[min(len(grid) - 1, i + 1)])
    if right <= left:
        return float(np.exp(grid[i]))
    res = minimize_scalar(loss, bounds=(left, right), method="bounded")
    if not np.isfinite(res.fun) or res.fun >= 1e11:
        return float(np.exp(grid[i]))
    return float(np.exp(res.x))


def _alpha_from_H_ratio(H: np.ndarray, nodes: np.ndarray) -> float:
    if not (np.isfinite(H[0]) and H[0] > 0 and np.isfinite(H[-1]) and H[-1] > 0):
        return np.nan
    target = float(H[-1] / H[0])

    def loss(alpha):
        A = _A_pareto_II_safe(nodes, float(alpha))
        if not np.all(np.isfinite(A)) or A[0] <= 0:
            return 1e12
        return abs(float(A[-1] / A[0]) - target)

    res = minimize_scalar(loss, bounds=(MAD_ALPHA_LO, ALPHA_HI), method="bounded")
    if not np.isfinite(res.fun) or res.fun >= 1e11:
        return np.nan
    return float(res.x)


def _fit_madq_lomax(x: np.ndarray, censor_at: Optional[float]):
    """Published MAD-Q on a (possibly censored) Lomax sample. Returns excess scale."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x >= 0)]
    note = ""
    if len(x) < 8:
        return np.nan, np.nan, "insufficient data"
    frac = 0.0 if censor_at is None else float(np.mean(x >= float(censor_at) - 1e-8))
    if frac > 0.5:
        note = "lower-quartile MAD-Q"
    nodes = _mad_nodes(frac)
    H, q_emp = _empirical_H(x, nodes)
    if not np.all(np.isfinite(H)) or np.any(H <= 0):
        return np.nan, np.nan, note
    censored = censor_at is not None
    alpha_q, sigma_q = _qm_lomax(x, censor_at, probs=nodes)

    if not censored:
        alpha_mad = _alpha_from_H_ratio(H, nodes)
        if np.isfinite(alpha_mad):
            A = _A_pareto_II_safe(nodes, alpha_mad)
            sigma_mad = float(np.mean(H / A)) if np.all(np.isfinite(A)) and np.all(A > 0) else np.nan
        else:
            sigma_mad = np.nan
    else:
        a_lo = ALPHA_LO
        hint = sigma_q if np.isfinite(sigma_q) and sigma_q > 0 else max(float(np.mean(x)), 1e-3)

        def mad_resid(th):
            Ht = _H_lomax(nodes, float(th[0]), float(np.exp(th[1])), censor_at)
            if not np.all(np.isfinite(Ht)):
                return np.full(len(nodes), 1e6)
            return (Ht - H) / np.maximum(H, 1e-8)

        alpha_mad, sigma_mad = _solve_shape_scale(
            mad_resid,
            alpha_q if np.isfinite(alpha_q) else 2.0,
            hint,
            a_lo,
            ALPHA_HI,
            s_lo=hint / 20.0,
            s_hi=hint * 20.0,
        )
    if np.isfinite(alpha_mad) and np.isfinite(sigma_mad):
        q_hat = _lomax_q(nodes, alpha_mad, sigma_mad, censor_at)
        resid = float(np.sum(np.abs(q_hat - q_emp)))
    else:
        resid = np.inf
    Hmed, _ = _empirical_H(x, np.array([0.5]))
    alpha = _blend_shapes(alpha_mad, alpha_q, resid, float(Hmed[0]), len(x))
    hint = sigma_mad if np.isfinite(sigma_mad) and sigma_mad > 0 else sigma_q
    sigma_d = _profile_sigma_d(alpha, H, nodes, censor_at, q_emp, sigma_hint=hint)
    if not np.isfinite(sigma_d) or sigma_d <= 0:
        sigma_d = sigma_q if np.isfinite(sigma_q) else sigma_mad
    return alpha, sigma_d, note


def _pareto_I_q(p, alpha: float, xmin: float, u: Optional[float]) -> np.ndarray:
    q = _as_float_array(Q_pareto_I(p, alpha, xmin))
    if u is not None and np.isfinite(u):
        q = np.minimum(q, float(u))
    return q


def _H_pareto_I(probs, alpha: float, xmin: float, u: Optional[float]) -> np.ndarray:
    probs = _as_float_array(probs)
    if u is None and float(alpha) <= 1.0:
        return np.full(np.shape(probs), np.inf)
    if u is None:
        A = A_pareto_I(probs, alpha)
        if np.all(np.isfinite(A)):
            return float(xmin) * A
    q_grid = _pareto_I_q(_GL_P, alpha, xmin, u)
    q_p = _pareto_I_q(probs, alpha, xmin, u)
    if not (np.all(np.isfinite(q_grid)) and np.all(np.isfinite(q_p))):
        return np.full(np.shape(probs), np.nan)
    return _H_from_q_grid(q_grid, q_p)


def _fit_madq_pareto_I(y: np.ndarray, d: float, u: Optional[float]):
    y = np.asarray(y, dtype=float)
    note = ""
    if len(y) < 8 or d <= 0:
        return np.nan, "insufficient data"
    cap = u if (u is not None and np.any(y >= u - 1e-8)) else None
    frac = 0.0 if cap is None else float(np.mean(y >= cap - 1e-8))
    if frac > 0.5:
        note = "lower-quartile MAD-Q"
    nodes = _mad_nodes(frac)
    H, q_emp = _empirical_H(y, nodes)
    if not np.all(np.isfinite(H)):
        return np.nan, note
    a_lo = ALPHA_LO if cap is not None else MAD_ALPHA_LO

    def mad_loss(alpha):
        Ht = _H_pareto_I(nodes, float(alpha), d, cap)
        if not np.all(np.isfinite(Ht)):
            return 1e12
        return float(np.sum(((Ht - H) / np.maximum(H, 1e-8)) ** 2))

    res = minimize_scalar(mad_loss, bounds=(a_lo, ALPHA_HI), method="bounded")
    alpha_mad = float(res.x) if np.isfinite(res.fun) and res.fun < 1e11 else np.nan

    probs = nodes

    def qm_loss(alpha):
        return float(np.sum(_ratio(_pareto_I_q(probs, float(alpha), d, cap), q_emp) ** 2))

    qres = minimize_scalar(qm_loss, bounds=(ALPHA_LO, ALPHA_HI), method="bounded")
    alpha_q = float(qres.x) if np.isfinite(qres.fun) else np.nan
    if np.isfinite(alpha_mad):
        resid = float(np.sum(np.abs(_pareto_I_q(nodes, alpha_mad, d, cap) - q_emp)))
    else:
        resid = np.inf
    Hmed, _ = _empirical_H(y, np.array([0.5]))
    alpha = _blend_shapes(alpha_mad, alpha_q, resid, float(Hmed[0]), len(y))
    return alpha, note


def _qm_pareto_I(y: np.ndarray, d: float, u: Optional[float]) -> float:
    y = np.asarray(y, dtype=float)
    cap = u if (u is not None and np.any(y >= u - 1e-8)) else None
    probs = _qm_probs_for(y, cap)
    if len(y) < 8 or d <= 0 or len(probs) < 1:
        return np.nan
    q_emp = np.quantile(y, probs)

    def loss(alpha):
        return float(np.sum(_ratio(_pareto_I_q(probs, float(alpha), d, cap), q_emp) ** 2))

    res = minimize_scalar(loss, bounds=(ALPHA_LO, ALPHA_HI), method="bounded")
    if not np.isfinite(res.fun):
        return np.nan
    return float(res.x)


def _Q_trunc_pareto_IV(p, alpha, sigma, k, mu, d, u: Optional[float]):
    p = np.clip(_as_float_array(p), 1e-12, 1.0 - 1e-12)
    log_s_d = _scalar(_logsf_pareto_IV(d, alpha, k, sigma, mu))
    s_d = float(np.exp(min(log_s_d, 0.0)))
    s_target = np.clip((1.0 - p) * s_d, 1e-300, 1.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        inner = np.maximum(np.power(s_target, -1.0 / float(alpha)) - 1.0, 0.0)
        q = mu + sigma * np.power(inner, k)
    q = np.clip(q, d, 1e300)
    if u is not None and np.isfinite(u):
        q = np.minimum(q, float(u))
    return q


def _H_pareto_IV(probs, alpha, sigma, k, mu, d, u):
    if u is None and float(alpha) <= float(k):
        return np.full(np.shape(_as_float_array(probs)), np.inf)
    q_grid = _Q_trunc_pareto_IV(_GL_P, alpha, sigma, k, mu, d, u)
    q_p = _Q_trunc_pareto_IV(probs, alpha, sigma, k, mu, d, u)
    if not (np.all(np.isfinite(q_grid)) and np.all(np.isfinite(q_p))):
        return np.full(np.shape(_as_float_array(probs)), np.nan)
    return _H_from_q_grid(q_grid, q_p)


def _fit_madq_pareto_IV(y, d, u, k, mu):
    if abs(float(k) - 1.0) < 1e-8:
        alpha, sigma, note = _fit_madq_pareto_II(y, d, u, mu)
        return alpha, sigma, note
    y = np.asarray(y, dtype=float)
    cap = u if (u is not None and np.any(y >= u - 1e-8)) else None
    frac = 0.0 if cap is None else float(np.mean(y >= cap - 1e-8))
    note = "lower-quartile MAD-Q" if frac > 0.5 else ""
    nodes = _mad_nodes(frac)
    H, q_emp = _empirical_H(y, nodes)
    if len(y) < 8 or not np.all(np.isfinite(H)):
        return np.nan, np.nan, note or "insufficient data"
    a_lo = ALPHA_LO if cap is not None else max(MAD_ALPHA_LO, float(k) + 0.02)

    def mad_resid(th):
        Ht = _H_pareto_IV(nodes, float(th[0]), float(np.exp(th[1])), k, mu, d, cap)
        if not np.all(np.isfinite(Ht)):
            return np.full(len(nodes), 1e6)
        return (Ht - H) / np.maximum(H, 1e-8)

    def qm_resid(th):
        q_hat = _Q_trunc_pareto_IV(nodes, float(th[0]), float(np.exp(th[1])), k, mu, d, cap)
        return _ratio(q_hat, q_emp)

    alpha_q, sigma_q = _solve_shape_scale(qm_resid, 2.0, max(float(np.mean(y - d)), 1e-3), ALPHA_LO, ALPHA_HI)
    alpha_mad, sigma_mad = _solve_shape_scale(
        mad_resid,
        alpha_q if np.isfinite(alpha_q) else max(a_lo + 0.5, 2.0),
        sigma_q if np.isfinite(sigma_q) else 1.0,
        a_lo,
        ALPHA_HI,
    )
    if np.isfinite(alpha_mad) and np.isfinite(sigma_mad):
        q_hat = _Q_trunc_pareto_IV(nodes, alpha_mad, sigma_mad, k, mu, d, cap)
        resid = float(np.sum(np.abs(q_hat - q_emp)))
    else:
        resid = np.inf
    Hmed, _ = _empirical_H(y, np.array([0.5]))
    alpha = _blend_shapes(alpha_mad, alpha_q, resid, float(Hmed[0]), len(y))

    def scale_loss(log_s):
        Ht = _H_pareto_IV(nodes, alpha, float(np.exp(log_s)), k, mu, d, cap)
        if not np.all(np.isfinite(Ht)):
            return 1e12
        return float(np.sum((Ht - H) ** 2))

    if np.isfinite(alpha):
        sres = minimize_scalar(scale_loss, bounds=(-18.0, 18.0), method="bounded")
        sigma = float(np.exp(sres.x)) if np.isfinite(sres.fun) and sres.fun < 1e11 else sigma_q
    else:
        sigma = sigma_q
    return alpha, sigma, note


def _qm_pareto_IV(y, d, u, k, mu):
    if abs(float(k) - 1.0) < 1e-8:
        return _qm_pareto_II_ground(y, d, u, mu)
    y = np.asarray(y, dtype=float)
    cap = u if (u is not None and np.any(y >= u - 1e-8)) else None
    probs = _qm_probs_for(y, cap)
    q_emp = np.quantile(y, probs)

    def resid(th):
        q_hat = _Q_trunc_pareto_IV(probs, float(th[0]), float(np.exp(th[1])), k, mu, d, cap)
        return _ratio(q_hat, q_emp)

    return _solve_shape_scale(resid, 2.0, max(float(np.mean(y - d)), 1e-3), ALPHA_LO, ALPHA_HI)


def _fit_madq_pareto_II(y, d, u, mu):
    y = np.asarray(y, dtype=float)
    excess = y - d
    censor_at = None
    if u is not None and np.isfinite(u) and np.any(y >= u - 1e-8):
        censor_at = float(u - d)
        excess = np.minimum(excess, censor_at)
    alpha, sigma_d, note = _fit_madq_lomax(excess, censor_at)
    if not np.isfinite(sigma_d):
        return np.nan, np.nan, note
    sigma = float(sigma_d - (d - mu))
    if not np.isfinite(sigma) or sigma <= 0:
        return np.nan, np.nan, _join_notes(note, "implied ground-up scale non-positive")
    return alpha, sigma, note


def _qm_pareto_II_ground(y, d, u, mu):
    y = np.asarray(y, dtype=float)
    excess = y - d
    censor_at = None
    if u is not None and np.isfinite(u) and np.any(y >= u - 1e-8):
        censor_at = float(u - d)
        excess = np.minimum(excess, censor_at)
    alpha, sigma_d = _qm_lomax(excess, censor_at)
    if not np.isfinite(sigma_d):
        return np.nan, np.nan
    sigma = float(sigma_d - (d - mu))
    if not np.isfinite(sigma) or sigma <= 0:
        return np.nan, np.nan
    return alpha, sigma


def _mle_pareto_I_closed(y_obs: np.ndarray, delta: np.ndarray, d: float) -> float:
    """alpha = r / (sum_{uncensored} log(y_i/d) + n_c log(u/d)), with censored y stored at u."""
    y_obs = np.asarray(y_obs, dtype=float)
    if d <= 0 or len(y_obs) < 5:
        return np.nan
    r = int(np.sum(delta))
    if r < 1:
        return np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.log(y_obs / d)
    logs = logs[np.isfinite(logs) & (logs >= -1e-12)]
    denom = float(np.sum(np.maximum(logs, 0.0)))
    if denom <= 0:
        return np.nan
    return float(r / denom)


def _mle_two_param(nll, starts, a_lo, a_hi):
    best = None
    for a0, s0 in starts:
        a0 = float(np.clip(a0, a_lo + 1e-4, a_hi - 1e-4))
        s0 = float(max(s0, 1e-6))
        res = minimize(
            nll,
            np.array([a0, np.log(s0)], dtype=float),
            method="L-BFGS-B",
            bounds=[(a_lo, a_hi), (np.log(1e-8), np.log(1e10))],
        )
        if best is None or (np.isfinite(res.fun) and res.fun < best.fun):
            best = res
    if best is None or not np.isfinite(best.fun) or best.fun >= 1e29:
        return np.nan, np.nan
    return float(best.x[0]), float(np.exp(best.x[1]))


def _mle_pareto_II_trunc(y, delta, d, u, mu):
    y = np.asarray(y, dtype=float)
    delta = np.asarray(delta, dtype=bool)
    n = len(y)
    n_c = int(np.sum(~delta))
    unc = y[delta]

    def nll(th):
        alpha = float(th[0])
        sigma = float(np.exp(th[1]))
        if sigma <= 0 or d < mu:
            return 1e30
        log_s_d = _scalar(_logsf_pareto_II(d, alpha, sigma, mu))
        log_s_u = _scalar(_logsf_pareto_II(u, alpha, sigma, mu)) if n_c and u is not None else 0.0
        return _trunc_cens_nll(_logpdf_pareto_II(unc, alpha, sigma, mu), log_s_d, log_s_u, n, n_c)

    excess = np.maximum(unc - d, 0.0) if unc.size else np.maximum(y - d, 0.0)
    m = float(np.mean(excess)) if excess.size else 1.0
    m = max(m, 1e-3)
    if unc.size:
        with np.errstate(divide="ignore", invalid="ignore"):
            hill_den = float(np.sum(np.log(np.maximum(unc, d) / d)))
        hill = (len(unc) / hill_den) if hill_den > 0 else 2.0
    else:
        hill = 2.0
    starts = []
    for a0 in (hill, 1.2, 2.0, 5.0):
        sigma0 = m * max(a0 - 1.0, 0.25) - (d - mu)
        starts.append((a0, max(sigma0, 1e-3)))
    return _mle_two_param(nll, starts, ALPHA_LO, ALPHA_HI)


def _mle_pareto_IV_trunc(y, delta, d, u, k, mu):
    if abs(float(k) - 1.0) < 1e-12:
        return _mle_pareto_II_trunc(y, delta, d, u, mu)
    y = np.asarray(y, dtype=float)
    delta = np.asarray(delta, dtype=bool)
    n = len(y)
    n_c = int(np.sum(~delta))
    unc = y[delta]

    def nll(th):
        alpha = float(th[0])
        sigma = float(np.exp(th[1]))
        if sigma <= 0 or d < mu:
            return 1e30
        log_s_d = _scalar(_logsf_pareto_IV(d, alpha, k, sigma, mu))
        log_s_u = _scalar(_logsf_pareto_IV(u, alpha, k, sigma, mu)) if n_c and u is not None else 0.0
        return _trunc_cens_nll(
            _logpdf_pareto_IV(unc, alpha, k, sigma, mu), log_s_d, log_s_u, n, n_c
        )

    m = max(float(np.mean(np.maximum(y - d, 0.0))), 1e-3)
    starts = [(max(k + 0.5, 1.5), m), (2.0, m), (5.0, m)]
    return _mle_two_param(nll, starts, ALPHA_LO, ALPHA_HI)


def _finish(family, estimator, params, var, tvar, t0, converged, notes="", boundary=False) -> FitResult:
    dt = 1000.0 * (time.perf_counter() - t0)
    ratio = tvar / var if np.isfinite(var) and var > 0 and np.isfinite(tvar) else (
        np.inf if np.isfinite(var) and var > 0 and np.isinf(tvar) else np.nan
    )
    return FitResult(
        family, estimator, params, var, tvar, ratio,
        ks_pvalue=np.nan, runtime_ms=dt, converged=converged,
        notes=notes, boundary=boundary,
    )


def fit_pareto_I(
    y: np.ndarray,
    d: float,
    u: Optional[float],
    estimator: str,
    sigma: Optional[float] = None,
    p: float = 0.995,
) -> FitResult:
    if sigma is None:
        sigma = d
    y_obs, delta, _ = _prepare_sample(y, d, u)
    if len(y_obs) < 5:
        return FitResult(
            "Pareto I", estimator, {"alpha": np.nan, "sigma": sigma},
            converged=False, notes="insufficient data",
        )
    t0 = time.perf_counter()
    alpha = np.nan
    notes = ""
    boundary = False
    if estimator == "MLE":
        alpha = _mle_pareto_I_closed(y_obs, delta, d)
    elif estimator == "MAD-Q":
        alpha, notes = _fit_madq_pareto_I(y_obs, d, u)
        boundary = _at_alpha_bound(alpha)
    elif estimator == "Quantile":
        alpha = _qm_pareto_I(y_obs, d, u)
        boundary = _at_alpha_bound(alpha)
    elif estimator == "L-moments":
        alpha = _lmom_pareto_I(y_obs, d, u)
        boundary = _at_alpha_bound(alpha, lo=1.001, hi=ALPHA_HI)
    else:
        raise ValueError(estimator)
    converged = bool(np.isfinite(alpha) and alpha > 0)
    if boundary and converged:
        notes = _join_notes(notes, "boundary")
    var, tvar = var_tvar_pareto_I(alpha, sigma, p) if converged else (np.nan, np.nan)
    return _finish(
        "Pareto I", estimator, {"alpha": alpha, "sigma": sigma},
        var, tvar, t0, converged, notes, boundary and converged,
    )


def fit_pareto_II(
    y: np.ndarray,
    d: float,
    u: Optional[float],
    estimator: str,
    mu: float = 0.0,
    p: float = 0.995,
) -> FitResult:
    y_obs, delta, _ = _prepare_sample(y, d, u)
    t0 = time.perf_counter()
    alpha, sigma = np.nan, np.nan
    notes = ""
    boundary = False
    if len(y_obs) < 5:
        return FitResult(
            "Pareto II (GPD)", estimator, {"alpha": np.nan, "sigma": np.nan, "mu": mu},
            converged=False, notes="insufficient data",
        )
    if estimator == "MLE":
        alpha, sigma = _mle_pareto_II_trunc(y_obs, delta, d, u, mu)
        boundary = _at_alpha_bound(alpha)
    elif estimator in ("MAD-Q", "MAD-Q (excess)"):
        alpha, sigma, notes = _fit_madq_pareto_II(y_obs, d, u, mu)
        boundary = _at_alpha_bound(alpha)
    elif estimator == "Quantile":
        alpha, sigma = _qm_pareto_II_ground(y_obs, d, u, mu)
        boundary = _at_alpha_bound(alpha)
        if not np.isfinite(sigma):
            notes = _join_notes(notes, "implied ground-up scale non-positive")
    elif estimator == "L-moments":
        alpha, sigma = _lmom_pareto_II_trunc(y_obs, d, mu, u=u)
        boundary = _at_alpha_bound(alpha, lo=1.001, hi=ALPHA_HI)
    else:
        raise ValueError(estimator)
    converged = bool(np.isfinite(alpha) and alpha > 0 and np.isfinite(sigma) and sigma > 0)
    if boundary and converged:
        notes = _join_notes(notes, "boundary")
    var, tvar = var_tvar_pareto_II(alpha, sigma, mu, p) if converged else (np.nan, np.nan)
    return _finish(
        "Pareto II (GPD)", estimator, {"alpha": alpha, "sigma": sigma, "mu": mu},
        var, tvar, t0, converged, notes, boundary and converged,
    )


def fit_pareto_IV(
    y: np.ndarray,
    d: float,
    u: Optional[float],
    estimator: str,
    k: float = PARETO_IV_K,
    mu: float = 0.0,
    with_tvar: bool = True,
    p: float = 0.995,
) -> FitResult:
    y_obs, delta, _ = _prepare_sample(y, d, u)
    t0 = time.perf_counter()
    alpha, sigma = np.nan, np.nan
    notes = ""
    boundary = False
    if len(y_obs) < 5:
        return FitResult(
            "Pareto IV", estimator,
            {"alpha": np.nan, "sigma": np.nan, "k": k, "mu": mu},
            converged=False, notes="insufficient data",
        )
    if estimator == "MLE":
        alpha, sigma = _mle_pareto_IV_trunc(y_obs, delta, d, u, k, mu)
        boundary = _at_alpha_bound(alpha)
    elif estimator == "MAD-Q":
        alpha, sigma, notes = _fit_madq_pareto_IV(y_obs, d, u, k, mu)
        boundary = _at_alpha_bound(alpha)
    elif estimator == "Quantile":
        alpha, sigma = _qm_pareto_IV(y_obs, d, u, k, mu)
        boundary = _at_alpha_bound(alpha)
    elif estimator == "L-moments":
        alpha, sigma = _lmom_pareto_IV_trunc(y_obs, d, k, mu, u=u)
        boundary = _at_alpha_bound(alpha, lo=max(1.001, float(k)), hi=ALPHA_HI)
    else:
        raise ValueError(estimator)
    converged = bool(np.isfinite(alpha) and np.isfinite(sigma) and sigma > 0 and alpha > 0)
    if boundary and converged:
        notes = _join_notes(notes, "boundary")
    var, tvar = (
        var_tvar_pareto_IV(alpha, sigma, k, mu, p=p, with_tvar=with_tvar)
        if converged else (np.nan, np.nan)
    )
    return _finish(
        "Pareto IV", estimator, {"alpha": alpha, "sigma": sigma, "k": k, "mu": mu},
        var, tvar, t0, converged, notes, boundary and converged,
    )


def _splice_xi(y_obs: np.ndarray, u: Optional[float], prob: float) -> float:
    base = y_obs if u is None else y_obs[y_obs < u]
    if len(base) < 10:
        base = y_obs
    xi = float(np.quantile(base, prob))
    if u is not None and xi >= u:
        xi = float(np.quantile(base, min(prob, 0.5)))
    return max(xi, 0.0)


def fit_composite_ln_pareto(
    y: np.ndarray,
    d: float,
    u: Optional[float],
    estimator: str,
    p: float = 0.995,
) -> FitResult:
    y_obs, delta, _ = _prepare_sample(y, max(d, 0.0), u)
    t0 = time.perf_counter()
    if len(y_obs) < 8:
        return FitResult(
            "Composite Lognormal--Pareto", estimator, {},
            converged=False, notes="insufficient data",
        )
    xi = _splice_xi(y_obs, u, 0.85 if estimator == "MLE" else 0.90)
    body = y_obs[(y_obs > 0) & (y_obs < xi)]
    if len(body) < 8:
        body = y_obs[y_obs > 0]
    log_body = np.log(body) if len(body) else np.array([0.0])
    mu_ln = float(np.mean(log_body))
    sig_ln = float(np.std(log_body, ddof=1)) if len(log_body) > 2 else 0.5
    alpha, sigma_p = np.nan, np.nan
    notes = ""
    boundary = False
    converged = True

    if estimator == "MLE":
        n = len(y_obs)
        n_c = int(np.sum(~delta))
        unc = y_obs[delta]

        def nll(th):
            mu, sg, a, sp = (float(th[0]), float(th[1]), float(th[2]), float(th[3]))
            if sg <= 0 or sp <= 0 or a <= 0:
                return 1e30
            log_s_d = _composite_logsf(d, mu, sg, xi, a, sp) if d > 0 else 0.0
            log_s_u = _composite_logsf(u, mu, sg, xi, a, sp) if n_c and u is not None else 0.0
            return _trunc_cens_nll(
                _composite_logpdf(unc, mu, sg, xi, a, sp), log_s_d, log_s_u, n, n_c
            )

        x0 = [mu_ln, max(sig_ln, 0.2), 2.0, max(float(np.mean(y_obs[y_obs >= xi] - xi)) if np.any(y_obs >= xi) else xi, 1.0)]
        res = minimize(
            nll,
            x0,
            method="L-BFGS-B",
            bounds=[(-20.0, 20.0), (0.05, 5.0), (ALPHA_LO, ALPHA_HI), (1e-6, 1e8)],
        )
        if np.isfinite(res.fun) and res.fun < 1e29:
            mu_ln, sig_ln, alpha, sigma_p = (float(v) for v in res.x)
            boundary = _at_alpha_bound(alpha)
        else:
            converged = False
    elif estimator in ("MAD-Q", "Quantile", "L-moments"):
        tail_u = u if (u is None or u > xi) else None
        tail = y_obs[y_obs >= xi]
        sub = fit_pareto_II(tail, xi, tail_u, estimator, mu=xi)
        alpha = sub.params.get("alpha", np.nan)
        # Tail location is xi, so the returned sigma is already the Pareto scale.
        sigma_p = sub.params.get("sigma", np.nan)
        notes = sub.notes
        boundary = bool(sub.boundary)
        converged = bool(sub.converged and np.isfinite(sigma_p) and sigma_p > 0)
        if np.isfinite(sigma_p) and sigma_p <= 0:
            notes = _join_notes(notes, "implied ground-up scale non-positive")
            converged = False
    else:
        raise ValueError(estimator)

    if boundary and converged:
        notes = _join_notes(notes, "boundary") if "boundary" not in notes else notes
    params = {
        "mu_ln": mu_ln, "sig_ln": sig_ln, "xi": xi,
        "alpha": alpha, "sigma_p": sigma_p,
    }
    if converged and np.isfinite(alpha) and np.isfinite(sigma_p) and sigma_p > 0:
        var, tvar = var_tvar_composite(mu_ln, sig_ln, xi, alpha, sigma_p, p)
    else:
        var, tvar = np.nan, np.nan
        converged = False
    return _finish(
        "Composite Lognormal--Pareto", estimator, params,
        var, tvar, t0, converged, notes, boundary and converged,
    )


def fit_all_families(
    y: np.ndarray,
    d: float,
    u: Optional[float] = None,
    families: tuple[str, ...] = FAMILIES,
    estimators: tuple[str, ...] = ESTIMATORS,
    pareto_iv_k: float = PARETO_IV_K,
    mu: float = 0.0,
    p: float = 0.995,
) -> list[FitResult]:
    results = []
    for fam in families:
        for est in estimators:
            try:
                if fam == "Pareto I":
                    r = fit_pareto_I(y, d, u, est, sigma=d, p=p)
                elif fam == "Pareto II (GPD)":
                    r = fit_pareto_II(y, d, u, est, mu=mu, p=p)
                elif fam == "Pareto IV":
                    r = fit_pareto_IV(y, d, u, est, k=pareto_iv_k, mu=mu, p=p)
                elif fam == "Composite Lognormal--Pareto":
                    r = fit_composite_ln_pareto(y, d, u, est, p=p)
                else:
                    continue
                results.append(r)
            except Exception as exc:
                results.append(FitResult(fam, est, {}, notes=str(exc), converged=False))
    return results


def results_to_dataframe(results: list[FitResult]) -> "pd.DataFrame":
    import pandas as pd

    rows = []
    for r in results:
        rows.append(
            {
                "family": r.family,
                "estimator": r.estimator,
                "params": r.params,
                "VaR_0.995": r.var995,
                "TVaR_0.995": r.tvar995,
                "TVaR/VaR": r.tvar_var_ratio,
                "KS_pvalue": r.ks_pvalue,
                "runtime_ms": r.runtime_ms,
                "converged": r.converged,
                "boundary": r.boundary,
                "notes": r.notes,
            }
        )
    return pd.DataFrame(rows)


def layer_premiums_table(
    results: list[FitResult],
    attachments: tuple[float, ...],
    width: float,
    F_builders: Optional[dict] = None,
) -> "pd.DataFrame":
    import pandas as pd

    rows = []
    for r in results:
        if not r.converged:
            continue
        F_fn = _F_from_result(r)
        if F_fn is None:
            continue
        row = {"family": r.family, "estimator": r.estimator, "boundary": r.boundary}
        for a in attachments:
            row[f"layer_a={a:g}"] = layer_premium(F_fn, {}, a, width)
        rows.append(row)
    return pd.DataFrame(rows)


def _F_from_result(r: FitResult):
    p = r.params
    if r.family == "Pareto I":
        return lambda x, **_: F_pareto_I(x, p["alpha"], p.get("sigma", 1.0))
    if r.family == "Pareto II (GPD)":
        return lambda x, **_: F_pareto_II(x, p["alpha"], p["sigma"], p.get("mu", 0.0))
    if r.family == "Pareto IV":
        return lambda x, **_: F_pareto_IV(
            x, p["alpha"], p.get("k", PARETO_IV_K), p["sigma"], p.get("mu", 0.0)
        )
    if r.family == "Composite Lognormal--Pareto":
        if not (np.isfinite(p.get("sigma_p", np.nan)) and p.get("sigma_p", 0) > 0):
            return None
        return lambda x, **_: composite_ln_cdf(
            x, p["mu_ln"], p["sig_ln"], p["xi"], p["alpha"], p["sigma_p"]
        )
    return None


def _lomax_censored_lmom(alpha: float, sigma_d: float, censor_at: Optional[float]):
    """L-moments of a Lomax excess, optionally right-censored at ``censor_at``.

    Uncensored, λ1 = σ_d/(α-1) and τ = λ2/λ1 = α/(2α-1). A finite policy
    limit replaces those with the moments of min(Z, c).
    """
    a = float(alpha)
    s_d = float(sigma_d)
    if a <= 1.0 or s_d <= 0:
        return np.nan, np.nan
    if censor_at is None or not np.isfinite(censor_at):
        lam1 = s_d / (a - 1.0)
        lam2 = s_d * a / ((a - 1.0) * (2.0 * a - 1.0))
        return lam1, lam2
    c = float(censor_at)
    if c <= 0:
        return np.nan, np.nan
    surv = (1.0 + c / s_d) ** (-a)
    p_c = 1.0 - surv
    t1 = surv ** ((a - 1.0) / a)
    t2 = surv ** ((2.0 * a - 1.0) / a)
    lam1 = s_d * (a / (a - 1.0) * (1.0 - t1) - p_c) + c * surv
    moment_I = (
        a / (a - 1.0) * (1.0 - t1)
        - 2.0 * a / (2.0 * a - 1.0) * (1.0 - t2)
    )
    lam2 = s_d * (moment_I - (p_c ** 2 - p_c)) + c * (p_c - p_c ** 2)
    return float(lam1), float(lam2)


def _lmom_pareto_I(y, xmin: float, u: Optional[float] = None):
    """Pareto I shape from the L-moment ratio, with known conditional minimum."""
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y) & (y >= xmin)]
    if xmin <= 0 or len(y) < 8:
        return np.nan
    l1, l2, _ = lmoments_sample(y, 3)
    if not (np.isfinite(l1) and np.isfinite(l2) and l1 > 0 and l2 > 0):
        return np.nan
    tau = l2 / l1
    censored = u is not None and np.isfinite(u) and u > xmin and np.any(y >= u - 1e-8)
    if not censored:
        if not (0.0 < tau < 1.0):
            return np.nan
        alpha = (1.0 + tau) / (2.0 * tau)
        if not np.isfinite(alpha) or alpha <= 1.0:
            return np.nan
        return float(min(alpha, ALPHA_HI))

    def lam1_pop(alpha: float) -> float:
        a = float(alpha)
        surv = (xmin / u) ** a
        if not (0.0 < surv < 1.0):
            return np.nan
        t1 = surv ** ((a - 1.0) / a)
        return float(xmin * a / (a - 1.0) * (1.0 - t1) + u * surv)

    lo_a, hi_a = 1.001, ALPHA_HI
    lam_heavy, lam_light = lam1_pop(lo_a), lam1_pop(hi_a)
    if not (np.isfinite(lam_heavy) and np.isfinite(lam_light)):
        return np.nan
    if l1 >= lam_heavy:
        return float(lo_a)
    if l1 <= lam_light:
        return float(hi_a)
    try:
        return float(brentq(lambda a: lam1_pop(a) - l1, lo_a, hi_a))
    except ValueError:
        return np.nan


def _lmom_pareto_II_trunc(y, d, mu=0.0, u: Optional[float] = None):
    """Truncation-adjusted Lomax L-moments on excesses over d."""
    y = np.asarray(y, dtype=float)
    excess = y - d
    excess = excess[np.isfinite(excess) & (excess >= 0)]
    if len(excess) < 8:
        return np.nan, np.nan
    l1, l2, _ = lmoments_sample(excess, 3)
    if not (np.isfinite(l1) and np.isfinite(l2) and l1 > 0 and l2 > 0):
        return np.nan, np.nan

    censor_at = None
    if u is not None and np.isfinite(u) and u > d and np.any(y >= u - 1e-8):
        censor_at = float(u - d)

    def ground(alpha, sigma_d):
        if not (np.isfinite(alpha) and np.isfinite(sigma_d)) or sigma_d <= 0 or alpha <= 1.0:
            return np.nan, np.nan
        sigma = float(sigma_d - (d - mu))
        if not np.isfinite(sigma) or sigma <= 0:
            return np.nan, np.nan
        return float(alpha), sigma

    if censor_at is None:
        tau = l2 / l1
        if not (0.0 < tau < 1.0):
            return np.nan, np.nan
        if tau <= 0.5:
            alpha = ALPHA_HI
        else:
            alpha = tau / (2.0 * tau - 1.0)
            if alpha > ALPHA_HI:
                alpha = ALPHA_HI
        sigma_d = l1 * (alpha - 1.0)
        return ground(alpha, sigma_d)

    def objective(th):
        alpha, log_s = float(th[0]), float(th[1])
        lam1, lam2 = _lomax_censored_lmom(alpha, np.exp(log_s), censor_at)
        if not (np.isfinite(lam1) and np.isfinite(lam2)) or lam1 <= 0 or lam2 <= 0:
            return 1e6
        return ((lam1 - l1) / l1) ** 2 + ((lam2 - l2) / l2) ** 2

    tau0 = l2 / l1
    if 0.5 < tau0 < 1.0:
        a0 = min(tau0 / (2.0 * tau0 - 1.0), ALPHA_HI - 0.1)
        s0 = max(l1 * (a0 - 1.0), 1e-3)
    else:
        a0, s0 = 2.0, max(l1, 1e-3)
    starts = [(a0, s0), (1.2, max(l1, 1e-3)), (5.0, max(censor_at, l1))]
    best = None
    for a_s, s_s in starts:
        res = minimize(
            objective,
            [float(np.clip(a_s, 1.01, ALPHA_HI - 0.01)), np.log(max(s_s, 1e-4))],
            method="L-BFGS-B",
            bounds=[(1.001, ALPHA_HI), (np.log(1e-6), np.log(1e8))],
        )
        if best is None or res.fun < best.fun:
            best = res
    if best is None or not np.isfinite(best.fun) or best.fun > 0.5:
        return np.nan, np.nan
    return ground(float(best.x[0]), float(np.exp(best.x[1])))


def _lmom_from_gl(q_grid: np.ndarray):
    q_grid = np.asarray(q_grid, dtype=float)
    if not np.all(np.isfinite(q_grid)):
        return np.nan, np.nan
    lam1 = float(np.sum(_GL_W * q_grid))
    lam2 = float(np.sum(_GL_W * q_grid * (2.0 * _GL_P - 1.0)))
    return lam1, lam2


def _lmom_pareto_IV_trunc(y, d, k, mu=0.0, u: Optional[float] = None):
    if abs(float(k) - 1.0) < 1e-8:
        return _lmom_pareto_II_trunc(y, d, mu, u=u)
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y) & (y >= d)]
    if len(y) < 8:
        return np.nan, np.nan
    cap = u if (u is not None and np.isfinite(u) and u > d and np.any(y >= u - 1e-8)) else None
    l1, l2, _ = lmoments_sample(np.minimum(y, cap) if cap is not None else y, 3)
    if not (np.isfinite(l1) and np.isfinite(l2) and l1 > 0 and l2 > 0):
        return np.nan, np.nan
    a_lo = ALPHA_LO if cap is not None else float(k) + 0.02

    def objective(th):
        alpha, sigma = float(th[0]), float(np.exp(th[1]))
        q_grid = _Q_trunc_pareto_IV(_GL_P, alpha, sigma, k, mu, d, cap)
        lam1, lam2 = _lmom_from_gl(q_grid)
        if not (np.isfinite(lam1) and np.isfinite(lam2)) or lam1 <= 0 or lam2 <= 0:
            return 1e6
        return ((lam1 - l1) / l1) ** 2 + ((lam2 - l2) / l2) ** 2

    res = minimize(
        objective,
        [max(a_lo + 0.5, 2.0), np.log(max(float(np.mean(y - d)), 1e-3))],
        method="L-BFGS-B",
        bounds=[(a_lo, ALPHA_HI), (np.log(1e-6), np.log(1e8))],
    )
    if not np.isfinite(res.fun) or res.fun > 0.5:
        return np.nan, np.nan
    return float(res.x[0]), float(np.exp(res.x[1]))


# ---------------------------------------------------------------------------
# Monte Carlo (Section 5 of main_risk.tex)
# ---------------------------------------------------------------------------
def _family_cdf(family: str, x, alpha, sigma, mu=0.0, k=PARETO_IV_K):
    if family == "Pareto I":
        return F_pareto_I(x, alpha, sigma)
    if family == "Pareto II (GPD)":
        return F_pareto_II(x, alpha, sigma, mu)
    if family == "Pareto IV":
        return F_pareto_IV(x, alpha, k, sigma, mu)
    raise ValueError(family)


def _family_q995(family: str, alpha, sigma, mu=0.0, k=PARETO_IV_K):
    if family == "Pareto I":
        return float(Q_pareto_I(0.995, alpha, sigma))
    if family == "Pareto II (GPD)":
        return float(np.asarray(Q_pareto_II(0.995, alpha, sigma, mu)).reshape(-1)[0])
    if family == "Pareto IV":
        return float(np.asarray(Q_pareto_IV(0.995, alpha, k, sigma, mu)).reshape(-1)[0])
    raise ValueError(family)


def _bracket_root(fn, lo: float, hi: float, hi_max: float = 1e16) -> float:
    flo, fhi = fn(lo), fn(hi)
    expands = 0
    while (not np.isfinite(flo) or not np.isfinite(fhi) or flo * fhi > 0) and hi < hi_max and expands < 80:
        hi *= 2.0
        fhi = fn(hi)
        expands += 1
    if not (np.isfinite(flo) and np.isfinite(fhi)) or flo * fhi > 0:
        raise ValueError("calibration bracket failed")
    return float(brentq(fn, lo, hi))


def _calibrate_d(family, alpha, sigma, Fd_target, mu=0.0, k=PARETO_IV_K):
    if Fd_target <= 0:
        return sigma if family == "Pareto I" else float(mu)
    def f(dd):
        return float(np.asarray(_family_cdf(family, dd, alpha, sigma, mu, k)).reshape(-1)[0]) - Fd_target
    lo = sigma if family == "Pareto I" else max(float(mu), 0.0) + 1e-8
    return _bracket_root(f, lo, lo + 1.0)


def _calibrate_u(family, alpha, sigma, d, cens_target, mu=0.0, k=PARETO_IV_K):
    if cens_target <= 0:
        return None

    def tail_mass(ul):
        Fd = float(np.asarray(_family_cdf(family, d, alpha, sigma, mu, k)).reshape(-1)[0])
        Fu = float(np.asarray(_family_cdf(family, ul, alpha, sigma, mu, k)).reshape(-1)[0])
        return (1.0 - Fu) / max(1.0 - Fd, 1e-12) - cens_target

    return _bracket_root(tail_mass, float(d) + 1e-6, float(d) + 1.0)


def simulate_trunc_censored(
    rng,
    family: str,
    theta: dict,
    d: float,
    u: Optional[float],
    N: int = 5000,
):
    """Two-stage DGP: draw ground-up, truncate at d, censor at u.

    The returned sample size is random: it is the number of draws that exceed d.
    """
    if family == "Pareto I":
        X = stats.pareto.rvs(theta["alpha"], scale=theta["sigma"], size=N, random_state=rng)
    elif family == "Pareto II (GPD)":
        X = stats.lomax.rvs(
            theta["alpha"], scale=theta["sigma"], loc=theta.get("mu", 0.0), size=N, random_state=rng
        )
    elif family == "Pareto IV":
        uu = rng.uniform(0, 1, N)
        X = Q_pareto_IV(uu, theta["alpha"], theta.get("k", PARETO_IV_K), theta["sigma"], theta.get("mu", 0.0))
    else:
        raise ValueError(family)

    X = X[X > d]
    if u is not None:
        Y = np.minimum(X, u)
        delta = X <= u
    else:
        Y, delta = X, np.ones(len(X), dtype=bool)
    return Y, delta


def mc_cell(
    rng,
    family: str,
    true_alpha: float,
    Fd_target: float,
    cens_target: float,
    n_target: int,
    n_rep: int = 200,
    estimators: tuple[str, ...] = ESTIMATORS,
    k: float = PARETO_IV_K,
):
    """One Monte Carlo design cell.

    Ground-up draws use N = n_target / (1 - F(d)), so the truncated sample
    size is random with mean ``n_target``. Failed fits are counted in
    ``n_fail``. Fits with alpha on [0.05, 50] are kept and counted in
    ``n_boundary``. ``k`` is the Pareto IV inequality parameter.
    """
    sigma = 1.0
    mu = 0.0
    theta_true = {"alpha": true_alpha, "sigma": sigma, "mu": mu, "k": k}
    d = _calibrate_d(family, true_alpha, sigma, Fd_target, mu, k=k)
    u = _calibrate_u(family, true_alpha, sigma, d, cens_target, mu, k=k)
    q_true = _family_q995(family, true_alpha, sigma, mu, k=k)
    alpha_hats = {e: [] for e in estimators}
    q_hats = {e: [] for e in estimators}
    runtimes = {e: [] for e in estimators}
    n_fail = {e: 0 for e in estimators}
    n_boundary = {e: 0 for e in estimators}
    retain = max(1.0 - float(Fd_target), 1e-6)
    n_draw = int(np.ceil(n_target / retain))

    for _ in range(n_rep):
        Y, _delta = simulate_trunc_censored(rng, family, theta_true, d, u, N=n_draw)
        if len(Y) < 8:
            for est in estimators:
                n_fail[est] += 1
            continue
        d_fit = max(d, sigma) if family == "Pareto I" else d
        for est in estimators:
            try:
                if family == "Pareto I":
                    fit = fit_pareto_I(Y, d_fit, u, est, sigma=sigma)
                elif family == "Pareto II (GPD)":
                    fit = fit_pareto_II(Y, d, u, est)
                elif family == "Pareto IV":
                    fit = fit_pareto_IV(Y, d, u, est, k=k, with_tvar=False)
                else:
                    n_fail[est] += 1
                    continue
            except Exception:
                n_fail[est] += 1
                continue
            ah = fit.params.get("alpha", np.nan)
            if (not fit.converged) or (not np.isfinite(ah)):
                n_fail[est] += 1
                continue
            if fit.boundary:
                n_boundary[est] += 1
            if np.isfinite(fit.runtime_ms):
                runtimes[est].append(fit.runtime_ms)
            alpha_hats[est].append(ah)
            if np.isfinite(fit.var995):
                q_hats[est].append(fit.var995)

    rows_out = []
    for est in estimators:
        a = np.asarray(alpha_hats[est], dtype=float)
        q = np.asarray(q_hats[est], dtype=float)
        a = a[np.isfinite(a)]
        q = q[np.isfinite(q)]
        rows_out.append(
            {
                "estimator": est,
                "bias_alpha": float(np.mean(a) - true_alpha) if len(a) else np.nan,
                "median_bias_alpha": float(np.median(a) - true_alpha) if len(a) else np.nan,
                "rmse_alpha": float(np.sqrt(np.mean((a - true_alpha) ** 2))) if len(a) else np.nan,
                "bias_q995": float(np.mean(q) - q_true) if len(q) else np.nan,
                "rmse_q995": float(np.sqrt(np.mean((q - q_true) ** 2))) if len(q) else np.nan,
                "n_ok": int(len(a)),
                "n_fail": int(n_fail[est]),
                "n_boundary": int(n_boundary[est]),
                "n_rep": int(n_rep),
                "mean_runtime_ms": float(np.mean(runtimes[est])) if runtimes[est] else np.nan,
            }
        )
    return rows_out


MC_ALPHAS = (0.8, 1.2, 2.0, 5.0)
MC_PARETO_IV_KS = (0.5, 2.0)


def _mc_job(spec: dict) -> list[dict]:
    rng = np.random.default_rng(spec["seed"])
    cell_rows = mc_cell(
        rng,
        spec["family"],
        spec["alpha"],
        spec["Fd"],
        spec["cens"],
        spec["n"],
        n_rep=spec["n_rep"],
        k=spec["k"],
    )
    out = []
    for cr in cell_rows:
        out.append(
            {
                "family": spec["family"],
                "alpha": spec["alpha"],
                "k": spec["k"],
                "Fd": spec["Fd"],
                "cens": spec["cens"],
                "n": spec["n"],
                **cr,
            }
        )
    return out


def run_monte_carlo_grid(
    n_rep: int = 1000,
    seed: int = 42,
    families: tuple[str, ...] = ("Pareto I", "Pareto II (GPD)", "Pareto IV"),
    n_jobs: Optional[int] = None,
):
    """Factorial grid. Pareto IV is run at k in {0.5, 2}, not at k=1.

    Each cell's truncated sample size is random with mean n. Cells run in
    parallel; each cell has its own seed spawned from ``seed``.
    """
    import os
    from concurrent.futures import ProcessPoolExecutor

    import pandas as pd

    alphas = list(MC_ALPHAS)
    Fds = [0.0, 0.25, 0.50]
    censes = [0.0, 0.05]
    ns = [100, 250]
    specs = []
    for fam in families:
        ks = list(MC_PARETO_IV_KS) if fam == "Pareto IV" else [1.0]
        for k in ks:
            for a in alphas:
                for fd in Fds:
                    for cens in censes:
                        for n in ns:
                            specs.append(
                                {
                                    "family": fam,
                                    "alpha": a,
                                    "k": k,
                                    "Fd": fd,
                                    "cens": cens,
                                    "n": n,
                                    "n_rep": n_rep,
                                }
                            )
    child_seeds = np.random.SeedSequence(seed).spawn(len(specs))
    for spec, child in zip(specs, child_seeds):
        spec["seed"] = int(child.generate_state(1, dtype=np.uint32)[0])
    workers = n_jobs or max(1, (os.cpu_count() or 2) - 1)
    rows = []
    if workers == 1:
        for spec in specs:
            rows.extend(_mc_job(spec))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for batch in pool.map(_mc_job, specs, chunksize=1):
                rows.extend(batch)
    return pd.DataFrame(rows)
