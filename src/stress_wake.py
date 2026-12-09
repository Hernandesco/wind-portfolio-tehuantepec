"""Stress test: scale the wake-loss ratios by a factor to find when wake losses start to change the allocation.

With strongly scaled losses the plain damped iteration used in the base case (damping 0.5) can cycle, so the fixed point
is computed with a decaying step size w <- (1-a_k) w + a_k QP(mu(w), Sigma(w)), a_k = (k+2)^-0.7 (a_k = 0.5 for k <= 5),
and the residual ||QP(w) - w|| is stored to show that a true fixed point was reached.
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import portfolio2 as p

V = p.viable_sites(0.25)
base = p.tables(V)
CAP = 0.5
mu_g, cov_g = p.stats(p.CF[V].values)


def T(w, tgt, tabs):
    net = p.net_series(V, w, tabs)
    m, c = p.stats(net)
    return p.qp(c, m, tgt, CAP, x0=w)


def fixed_point(w0, tgt, tabs, n_iter=300):
    w = w0.copy()
    for k in range(n_iter):
        a = 0.5 if k <= 5 else 1.0 / (k + 2) ** 0.7
        w = (1 - a) * w + a * T(w, tgt, tabs)
    return w, float(np.linalg.norm(T(w, tgt, tabs) - w))


out = {}
for tgt in (0.35, 0.45):
    w0 = None
    for fac in (0.0, 1.0, 3.0, 5.0, 10.0):
        tabs = {s: {n: np.clip(fac * a, 0, 1) for n, a in base[s].items()} for s in V}
        wg = p.qp(cov_g, mu_g, tgt, CAP)
        w1 = T(wg, tgt, tabs)                       # one step = sequential solution
        w, res = fixed_point(wg, tgt, tabs)
        if fac == 0.0:
            w0 = w
        net = p.net_series(V, w, tabs)
        mu, cov = p.stats(net)
        g = p.CF[V].values @ w
        loss = g - net @ w
        out["t%.2f_x%g" % (tgt, fac)] = {
            "mean_loss_pp": float(loss.mean() * 100), "rel_loss_pct": float(loss.mean() / g.mean() * 100),
            "std_net": float(np.sqrt(w @ cov @ w)), "max_dw_vs_nowake_pp": float(np.abs(w - w0).max() * 100),
            "max_dw_sequential_pp": float(np.abs(w1 - w0).max() * 100), "fixed_point_residual": res,
            "var_loss_share_pct": float(loss.var(ddof=1) / (net @ w).var(ddof=1) * 100),
            "sharpe": float(w @ mu / np.sqrt(w @ cov @ w)),
            "weights": {s: round(float(x), 3) for s, x in zip(V, w) if x > 0.005}}
        print(tgt, fac, {k: (round(v, 3) if not isinstance(v, dict) else v) for k, v in out["t%.2f_x%g" % (tgt, fac)].items()})
json.dump(out, open(os.path.join(os.path.dirname(__file__), "..", "results", "re_stress.json"), "w"), indent=1)
