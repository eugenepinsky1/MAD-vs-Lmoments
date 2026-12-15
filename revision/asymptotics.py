"""Asymptotic relative efficiency of MAD-Q components and blend, Pareto I.

Pareto I with known scale d = 1, right-censored with probability c at
u = c^(-1/alpha).  Influence functions (Proposition 1 of the revision):
  IF(y; q_p) = (p - 1{y <= q_p}) / f(q_p)
  IF(y; H_p) = |y - q_p| - H(p) + (2p - 1) IF(y; q_p)
Component influence functions follow from the linearised relative
least-squares equations; the blend's limit (Proposition 2) is simulated
from the joint Gaussian limit.  The censored MLE has variance alpha^2/(1-c).
Writes are_table.csv.
"""
import sys
import numpy as np
import pandas as pd
from scipy import integrate


def setup(alpha, c):
    u = np.inf if c == 0 else c ** (-1 / alpha)
    f = lambda y: alpha * y ** (-alpha - 1)
    Q = lambda p: min((1 - p) ** (-1 / alpha), u)
    return u, f, Q


def expect(fun, alpha, c, brk=()):
    u, f, _ = setup(alpha, c)
    edges = [1.0] + sorted(b for b in set(brk) if 1 < b < u) + [u]
    s = sum(integrate.quad(lambda y: fun(y) * f(y), a, b, limit=400, epsabs=1e-11, epsrel=1e-10)[0]
            for a, b in zip(edges[:-1], edges[1:]))
    return s + (c * fun(u) if c > 0 else 0.0)


def H_model(alpha, p, u):
    f = lambda y: alpha * y ** (-alpha - 1)
    q = min((1 - p) ** (-1 / alpha), u)
    parts = [(1, q), (q, u)] if q < u else [(1, u)]
    s = sum(integrate.quad(lambda y: abs(y - q) * f(y), a, b, limit=400)[0] for a, b in parts)
    return s + (u ** (-alpha) * abs(u - q) if np.isfinite(u) else 0.0)


def influence(alpha, c, nodes=(0.25, 0.75)):
    u, f, Q = setup(alpha, c)
    qs = [Q(p) for p in nodes]
    H = [H_model(alpha, p, u) for p in nodes]
    eps = 1e-5 * alpha
    g = [(H_model(alpha + eps, p, u) - H_model(alpha - eps, p, u)) / (2 * eps) for p in nodes]
    h = [(min((1 - p) ** (-1 / (alpha + eps)), u) - min((1 - p) ** (-1 / (alpha - eps)), u)) / (2 * eps) for p in nodes]

    def IFq(j):
        p, q = nodes[j], qs[j]
        return (lambda y: 0.0) if q >= u else (lambda y: (p - (1.0 if y <= q else 0.0)) / f(q))

    def IFH(j):
        p, q, iq = nodes[j], qs[j], IFq(j)
        slope = (2 * p - 1) if q < u else 0.0
        return lambda y: abs(y - q) - H[j] + slope * iq(y)

    iH = [IFH(j) for j in range(len(nodes))]; iq = [IFq(j) for j in range(len(nodes))]
    wM = [g[j] / H[j] ** 2 for j in range(len(nodes))]; dM = sum(g[j] ** 2 / H[j] ** 2 for j in range(len(nodes)))
    wQ = [h[j] / qs[j] ** 2 for j in range(len(nodes))]; dQ = sum(h[j] ** 2 / qs[j] ** 2 for j in range(len(nodes)))
    IF_mad = lambda y: sum(wM[j] * iH[j](y) for j in range(len(nodes))) / dM
    IF_q = lambda y: sum(wQ[j] * iq[j](y) for j in range(len(nodes))) / dQ
    return dict(qs=qs, h=h, IF_mad=IF_mad, IF_q=IF_q, iq=iq, u=u)


def are_row(alpha, c, nsim=400000, seed=0):
    I_inv = alpha ** 2 / (1 - c)
    S = influence(alpha, c); brk = S["qs"]
    vQ = expect(lambda y: S["IF_q"](y) ** 2, alpha, c, brk)
    if c == 0 and alpha <= 2:  # E Y^2 infinite: deviation component not sqrt(n)-normal
        return dict(alpha=alpha, cens=c, ARE_MAD=np.nan, ARE_quartile=I_inv / vQ, ARE_MADQ=np.nan, mean_W=np.nan)
    fns = [S["IF_mad"], S["IF_q"], S["iq"][0], S["iq"][1]]
    C = np.array([[expect(lambda y: fi(y) * fj(y), alpha, c, brk) for fj in fns] for fi in fns])
    Hmed = H_model(alpha, 0.5, S["u"])
    Z = np.random.default_rng(seed).multivariate_normal(np.zeros(4), C + 1e-14 * np.eye(4), size=nsim, method="eigh")
    h = np.array(S["h"])
    R = (np.abs(h[0] * Z[:, 0] - Z[:, 2]) + np.abs(h[1] * Z[:, 0] - Z[:, 3])) / Hmed
    W = R / (1 + R)
    Zb = (1 - W) * Z[:, 0] + W * Z[:, 1]
    return dict(alpha=alpha, cens=c, ARE_MAD=I_inv / C[0, 0], ARE_quartile=I_inv / vQ,
                ARE_MADQ=I_inv / np.mean(Zb ** 2), mean_W=float(np.mean(W)))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "are_table.csv"
    rows = [are_row(a, c) for a in (0.8, 1.2, 2.0, 3.0, 5.0) for c in (0.0, 0.05, 0.2, 0.4)]
    df = pd.DataFrame(rows); df.to_csv(out, index=False); print(df.round(3).to_string())
