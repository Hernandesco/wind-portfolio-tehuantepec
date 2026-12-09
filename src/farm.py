"""
Array-size-aware Level 2: wake losses of square turbine arrays (1 ... 144 turbines of 1.5 MW),
layout search under a land-use budget, and hourly wake-loss ratios used to build net
(wake-affected) capacity-factor series for Level 1.

For every site and array size the layout library (along-wind spacing, cross-wind spacing, row
stagger; spacing product <= land budget) is evaluated with the Bastankhah-Gaussian wake model.
 * AEP-maximizing layout : argmax AEP
 * risk-adjusted layout  : argmin WR subject to AEP >= (1 - delta) * AEP_max
where WR = Var(sum_m dP_m) is the variance, over the (direction, speed) bin distribution, of the
total farm power deficit (MW^2).
"""
import os
import sys
import pickle
import itertools
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from wake_model import turbine_layout, effective_speeds, D, CT, K_WAKE
from power_curve import capacity_factor, RATED_POWER_MW
import level2_layout as l2

SIZES = [1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, 144]
HOURS = 8760.0
CACHE_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

_bins_cache = {}


def site_bins(site):
    if site not in _bins_cache:
        bins, inv = l2.build_wind_bins(site)
        free = np.array([float(capacity_factor(b["speed"])) for b in bins])
        _bins_cache[site] = (bins, inv, free)
    return _bins_cache[site]


def side(n):
    return int(round(np.sqrt(n)))


def library(area, n):
    out = []
    staggers = [0.0, 0.25, 0.5, 0.75] if n <= 16 else [0.0, 0.5]
    for a in range(5 if area >= 25 else 3, 13):
        for c in range(3, 11):
            if a * c <= area:
                out.extend((a, c, st) for st in staggers)
    return out


def evaluate(pos, bins, free, ct=CT, k=K_WAKE):
    n, nb = len(pos), len(bins)
    dP = np.zeros((nb, n))
    farm = np.zeros(nb)
    aep = 0.0
    for bi, b in enumerate(bins):
        eff, _, _ = effective_speeds(pos, b["dir"], b["speed"], ct=ct, k=k)
        cf = capacity_factor(eff)
        farm[bi] = cf.mean()
        aep += cf.sum() * RATED_POWER_MW * b["freq"] * HOURS
        dP[bi] = (free[bi] - cf) * RATED_POWER_MW
    w = np.array([b["freq"] for b in bins])
    w = w / w.sum()
    centered = dP - (w[:, None] * dP).sum(axis=0)
    # Var(total deficit) = sum_mn Cov(dP_m, dP_n) = Var of the row sums
    tot = dP.sum(axis=1)
    wr = float((w * (tot - (w * tot).sum()) ** 2).sum())
    if n > 1:
        std = np.sqrt((w[:, None] * centered ** 2).sum(axis=0))
        ok = std > 1e-9
        corr_sum, cnt = 0.0, 0
        if ok.sum() > 1:
            z = centered[:, ok] / std[ok]
            c = (w[:, None, None] * z[:, :, None] * z[:, None, :]).sum(axis=0) if n <= 36 else (z.T * w) @ z
            m = c.shape[0]
            corr = (c.sum() - np.trace(c)) / (m * (m - 1))
        else:
            corr = 0.0
    else:
        corr = 0.0
    return aep / 1000.0, float(corr), wr, farm


def solve_site(site, n, area=36.0, delta=0.005, ct=CT, k=K_WAKE, tag="base"):
    """Level 2 for one site and array size. Returns dict with metrics and per-bin wake-loss ratios."""
    key = (site, n, float(area), float(delta), tag, float(k))
    path = os.path.join(CACHE_DIR, "L2_%s_%d_%g_%g_%s_%g.pkl" % key)
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    bins, inv, free = site_bins(site)
    if n == 1:
        res = {"n": 1, "aep_max": {"aep": float(np.dot([b["freq"] for b in bins], free) * RATED_POWER_MW * HOURS / 1000), "wr": 0.0},
               "ratio_aep": np.zeros(len(bins)), "ratio_risk": np.zeros(len(bins)), "same": True,
               "mean_loss_aep": 0.0, "mean_loss_risk": 0.0}
        pickle.dump(res, open(path, "wb"))
        return res
    r = side(n)
    rows = []
    for (a, c, st) in library(area, n):
        pos = turbine_layout(r, r, along_D=a, cross_D=c, stagger_frac=st)
        aep, corr, wr, farm = evaluate(pos, bins, free, ct=ct, k=k)
        rows.append({"cfg": (a, c, st), "aep": aep, "corr": corr, "wr": wr, "farm": farm})
    i_max = int(np.argmax([x["aep"] for x in rows]))
    aep_max = rows[i_max]["aep"]
    ok = [i for i, x in enumerate(rows) if x["aep"] >= aep_max * (1 - delta)]
    i_risk = min(ok, key=lambda i: rows[i]["wr"])

    def ratio(i):
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = np.where(free > 0, 1 - rows[i]["farm"] / free, 0.0)
        return np.clip(rr, 0, 1)
    f = np.array([b["freq"] for b in bins])
    res = {"n": n, "n_cfg": len(rows),
           "aep_max": {k_: rows[i_max][k_] for k_ in ("cfg", "aep", "corr", "wr")},
           "risk_adj": {k_: rows[i_risk][k_] for k_ in ("cfg", "aep", "corr", "wr")},
           "ratio_aep": ratio(i_max), "ratio_risk": ratio(i_risk), "same": i_max == i_risk,
           "mean_loss_aep": float((f * ratio(i_max) * free).sum()), "mean_loss_risk": float((f * ratio(i_risk) * free).sum()),
           "free_mean_cf": float((f * free).sum())}
    pickle.dump(res, open(path, "wb"))
    return res


def ratio_table(site, area=36.0, delta=0.005, ct=CT, k=K_WAKE, tag="base", kind="risk"):
    """{n: per-bin wake-loss ratio} for all array sizes."""
    out = {}
    for n in SIZES:
        res = solve_site(site, n, area, delta, ct, k, tag)
        out[n] = res["ratio_risk" if kind == "risk" else "ratio_aep"]
    return out


def hourly_ratio(site, table, n_float):
    """Hourly wake-loss ratio for a (continuous) array size, interpolated between tabulated sizes."""
    bins, inv, free = site_bins(site)
    if n_float <= 1:
        return np.zeros(len(inv))
    n_float = min(n_float, SIZES[-1])
    hi = next(s for s in SIZES if s >= n_float)
    lo = max(s for s in SIZES if s <= n_float)
    a = 0.0 if hi == lo else (n_float - lo) / (hi - lo)
    rb = (1 - a) * table[lo] + a * table[hi]
    return rb[inv]


if __name__ == "__main__":
    import time
    t0 = time.time()
    r = solve_site("T03", 16)
    print("n=16", r["n_cfg"], r["aep_max"]["cfg"], r["risk_adj"]["cfg"], round(r["mean_loss_aep"] * 100, 3), time.time() - t0)
    t0 = time.time()
    r = solve_site("T03", 144)
    print("n=144", r["n_cfg"], r["aep_max"]["cfg"], r["risk_adj"]["cfg"], round(r["mean_loss_aep"] * 100, 3), round(r["mean_loss_risk"] * 100, 3),
          round(r["free_mean_cf"] * 100, 2), time.time() - t0)
