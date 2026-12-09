"""
Level 1 of the revised framework: mean-variance allocation of capacity shares over viable sites
using NET (wake-affected) hourly capacity-factor series, optional per-site capacity caps,
screening alternatives, integrated vs sequential coupling, wake-adjusted economics and
out-of-sample / bootstrap validation.

Net series:   CF_net_i(t) = CF_i(t) * (1 - r_i(t; n_i))
with r_i the wake-loss ratio of an n_i-turbine array at site i (Level 2) and n_i = w_i * N_TOT.
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(__file__))
import farm

ROOT = os.path.join(os.path.dirname(__file__), "..")
DATA = os.path.join(ROOT, "data", "processed")
N_TOT = 200.0 / 1.5            # turbines needed for the 200 MW reference plant
VIABLE_CF = 0.25               # minimum mean capacity factor for a candidate site

CF = pd.read_parquet(os.path.join(DATA, "capacity_factors.parquet"))
YEARS = CF.index.year.values
ALL_SITES = list(CF.columns)
MEAN_CF = CF.mean()
STD_CF = CF.std()


def viable_sites(thr=VIABLE_CF):
    return [s for s in ALL_SITES if MEAN_CF[s] >= thr]


# ---------------------------------------------------------------- QP
def qp(cov, mu, target, cap=1.0, x0=None):
    """min w'Sigma w  s.t. sum w = 1, w'mu >= target, 0 <= w <= cap (SLSQP, several restarts)."""
    n = len(mu)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0},
            {"type": "ineq", "fun": lambda w: w @ mu - target}]
    starts = [x0, np.ones(n) / n, mu / mu.sum()]
    rng = np.random.default_rng(0)
    starts += [rng.dirichlet(np.ones(n)) for _ in range(4)]
    for st in starts:
        if st is None:
            continue
        for ftol in (1e-13, 1e-10):
            res = minimize(lambda w: w @ cov @ w, st, method="SLSQP", jac=lambda w: 2 * cov @ w,
                           bounds=[(0.0, cap)] * n, constraints=cons, options={"maxiter": 800, "ftol": ftol})
            if res.success and res.x.min() > -1e-8 and res.x @ mu >= target - 1e-6:
                w = np.clip(res.x, 0, None)
                return w / w.sum()
    return None


def max_return(mu, cap):
    n = len(mu)
    from scipy.optimize import linprog
    r = linprog(-mu, A_eq=np.ones((1, n)), b_eq=[1.0], bounds=[(0, cap)] * n)
    return -r.fun


def sharpe(w, mu, cov):
    return float(w @ mu / np.sqrt(w @ cov @ w))


def max_sharpe(mu, cov, cap=1.0):
    n = len(mu)
    best = None
    for t in np.linspace(mu.min() + 1e-3, max_return(mu, cap) - 1e-4, 60):
        w = qp(cov, mu, t, cap)
        if w is not None:
            sh = sharpe(w, mu, cov)
            if best is None or sh > best[0]:
                best = (sh, w)
    return best[1]


# ---------------------------------------------------------------- net series
_table_cache = {}


def tables(sites, area=36.0, delta=0.005, ct=None, k=None, tag="base", kind="risk"):
    from wake_model import CT, K_WAKE
    ct = CT if ct is None else ct
    k = K_WAKE if k is None else k
    out = {}
    for s in sites:
        key = (s, area, delta, tag, kind)
        if key not in _table_cache:
            _table_cache[key] = farm.ratio_table(s, area, delta, ct, k, tag, kind)
        out[s] = _table_cache[key]
    return out


def net_series(sites, w, tabs):
    """Hourly net CF matrix (T x N) for capacity shares w."""
    out = np.empty((len(CF), len(sites)))
    for j, s in enumerate(sites):
        r = farm.hourly_ratio(s, tabs[s], w[j] * N_TOT)
        out[:, j] = CF[s].values * (1.0 - r)
    return out


def stats(series):
    return series.mean(axis=0), np.cov(series, rowvar=False)


# ---------------------------------------------------------------- coupling
def sequential(sites, target, cap, tabs):
    """Level 1 on gross series; wake losses applied ex post for the resulting farm sizes."""
    g = CF[sites].values
    mu_g, cov_g = stats(g)
    w = qp(cov_g, mu_g, target, cap)
    net = net_series(sites, w, tabs)
    return w, net


def integrated(sites, target, cap, tabs, tol=1e-4, max_iter=80, damp=0.5, verbose=False):
    """Fixed-point iteration: farm sizes n_i = w_i N_TOT -> wake losses -> net mu, Sigma -> QP."""
    g = CF[sites].values
    mu_g, cov_g = stats(g)
    w = qp(cov_g, mu_g, target, cap)
    hist = []
    for it in range(max_iter):
        net = net_series(sites, w, tabs)
        mu_n, cov_n = stats(net)
        w_new = qp(cov_n, mu_n, target, cap, x0=w)
        if w_new is None:
            raise RuntimeError("QP infeasible at iteration %d (target %.3f)" % (it, target))
        step = float(np.linalg.norm(w_new - w))
        hist.append(step)
        if verbose:
            print(it, step)
        w = damp * w + (1 - damp) * w_new if damp else w_new
        if step < tol:
            break
    net = net_series(sites, w, tabs)
    return w, net, hist


# ---------------------------------------------------------------- economics
CAPEX, OPEX, RATE, LIFE, PRICE, P_MW = 1968.0, 43.0, 0.08, 25, 45.0, 200.0


def economics(w, net_matrix, sites, capex=CAPEX, price=PRICE, fixed_per_site_musd=0.0, thresh=0.01):
    port = net_matrix @ w
    ser = pd.Series(port, index=CF.index)
    annual_cf = ser.groupby(ser.index.year).mean()
    energy = annual_cf * P_MW * 8760.0                      # MWh / yr
    active = int((w > thresh).sum())
    capex_total = capex * P_MW * 1000 + fixed_per_site_musd * 1e6 * active
    opex = OPEX * P_MW * 1000
    cash = energy * price - opex
    yrs = np.arange(1, LIFE + 1)
    disc = 1.0 / (1 + RATE) ** yrs
    cyc_c = np.resize(cash.values, LIFE)
    cyc_e = np.resize(energy.values, LIFE)
    npv = -capex_total + (cyc_c * disc).sum()
    lcoe = (capex_total + (opex * disc).sum()) / (cyc_e * disc).sum()
    srt = np.sort(cash.values)
    cvar = srt[:max(1, int(np.ceil(0.05 * len(srt))))].mean()
    return {"aep_gwh": float(energy.mean() / 1e3), "lcoe": float(lcoe), "npv_musd": float(npv / 1e6),
            "cvar95_musd": float(cvar / 1e6), "cvar_rel_pct": float((cvar - cash.mean()) / abs(cash.mean()) * 100),
            "mean_cf": float(port.mean()), "std_hourly": float(port.std(ddof=1)),
            "std_annual": float(annual_cf.std(ddof=1)), "active_sites": active}


# ---------------------------------------------------------------- screening / validation
def single_site_benchmark(sites, target):
    """Lowest-std single site whose mean CF is at least the target (same-or-higher output)."""
    cand = [(STD_CF[s], s) for s in sites if MEAN_CF[s] >= target]
    return min(cand) if cand else None


def exact_subset(sites, target, k=3, cap=1.0):
    best = None
    G = CF[sites]
    mu = G.mean().values
    cov = G.cov().values
    for combo in itertools.combinations(range(len(sites)), k):
        idx = list(combo)
        if max_return(mu[idx], cap) < target:
            continue
        w = qp(cov[np.ix_(idx, idx)], mu[idx], target, cap)
        if w is None:
            continue
        v = float(w @ cov[np.ix_(idx, idx)] @ w)
        if best is None or v < best[0]:
            best = (v, [sites[i] for i in idx], w)
    return best
