"""
Revised analysis (Renewable Energy submission): net-series two-level framework.

Run after precompute_l2.py and precompute_sens.py. Writes results/re_results.json and CSV tables.
"""
import os
import sys
import json
import itertools
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import portfolio2 as p
import farm
from wake_model import CT, K_WAKE, ct_curve

RES = os.path.join(os.path.dirname(__file__), "..", "results")
CAP = 0.5            # base-case cap on the share of any single site (interconnection-point limit)
THR = 0.25           # viability threshold on mean gross CF
OUT = {}

V = p.viable_sites(THR)
TABS = p.tables(V)
mu_g, cov_g = p.stats(p.CF[V].values)


def f(x, nd=4):
    return round(float(x), nd)


# ------------------------------------------------------------------ 1. site table
rows = []
for s in p.ALL_SITES:
    row = {"site": s, "mean_cf": f(p.MEAN_CF[s]), "std_cf": f(p.STD_CF[s]), "viable": bool(p.MEAN_CF[s] >= THR)}
    if s in V:
        r = farm.solve_site(s, 144)
        row["wake_loss_144_pp"] = f(r["mean_loss_aep"] * 100, 2)
    rows.append(row)
pd.DataFrame(rows).to_csv(os.path.join(RES, "re_site_table.csv"), index=False)
OUT["sites"] = rows
OUT["viable"] = V


# ------------------------------------------------------------------ integrated max-Sharpe
def integrated_sharpe(sites, cap, tabs, tol=1e-4, damp=0.5, it_max=60):
    w = p.max_sharpe(*p.stats(p.CF[sites].values), cap)
    for it in range(it_max):
        net = p.net_series(sites, w, tabs)
        wn = p.max_sharpe(*p.stats(net), cap)
        step = float(np.linalg.norm(wn - w))
        w = damp * w + (1 - damp) * wn
        if step < tol:
            break
    return w, p.net_series(sites, w, tabs), it + 1


def describe(w, net, sites, gross=None):
    mu, cov = p.stats(net)
    d = {"weights": {s: f(x) for s, x in zip(sites, w) if x > 0.005},
         "mean_cf_net": f(w @ mu), "std_hourly": f(np.sqrt(w @ cov @ w)),
         "sharpe": f(w @ mu / np.sqrt(w @ cov @ w))}
    port = net @ w
    ser = pd.Series(port, index=p.CF.index)
    d["std_annual"] = f(ser.groupby(ser.index.year).mean().std(ddof=1))
    if gross is not None:
        pg = gross @ w
        loss = pg - port
        d["mean_cf_gross"] = f(pg.mean())
        d["wake_loss_pp"] = f(loss.mean() * 100, 3)
        d["var_gross"] = f(pg.var(ddof=1), 6)
        d["var_loss"] = f(loss.var(ddof=1), 8)
        d["cov_gross_loss_x2"] = f(2 * np.cov(pg, loss)[0, 1], 8)
        d["var_net"] = f(port.var(ddof=1), 6)
    return d


G = p.CF[V].values
OUT["portfolios"] = {}
PF = {}
# global minimum variance, max-Sharpe, return floors (all on net series, integrated)
for name, tgt in [("floor_0.30", 0.30), ("floor_0.35", 0.35), ("floor_0.40", 0.40), ("floor_0.45", 0.45)]:
    w, net, h = p.integrated(V, tgt, CAP, TABS)
    PF[name] = (w, net)
    OUT["portfolios"][name] = describe(w, net, V, G)
    OUT["portfolios"][name]["iterations"] = len(h)
w, net, it = integrated_sharpe(V, CAP, TABS)
PF["max_sharpe"] = (w, net)
OUT["portfolios"]["max_sharpe"] = describe(w, net, V, G)
OUT["portfolios"]["max_sharpe"]["iterations"] = it
# single sites (net, 200 MW at one site)
OUT["single_sites"] = {}
for s in V:
    wv = np.zeros(len(V)); wv[V.index(s)] = 1.0
    net1 = p.net_series(V, wv, TABS)
    PF["single_" + s] = (wv, net1)
    OUT["single_sites"][s] = describe(wv, net1, V, G)

# ------------------------------------------------------------------ 2. equal-return comparison
cmp = {}
for name in ("floor_0.30", "floor_0.35", "floor_0.40", "floor_0.45", "max_sharpe"):
    w, net = PF[name]
    d = OUT["portfolios"][name]
    cand = [(OUT["single_sites"][s]["std_hourly"], s) for s in V if OUT["single_sites"][s]["mean_cf_net"] >= d["mean_cf_net"] - 1e-3]
    best = min(cand)
    cmp[name] = {"portfolio_mean": d["mean_cf_net"], "portfolio_std": d["std_hourly"], "benchmark_site": best[1],
                 "benchmark_mean": OUT["single_sites"][best[1]]["mean_cf_net"], "benchmark_std": best[0],
                 "risk_reduction_pct": f((1 - d["std_hourly"] / best[0]) * 100, 1),
                 "benchmark_std_annual": OUT["single_sites"][best[1]]["std_annual"], "portfolio_std_annual": d["std_annual"]}
OUT["equal_return"] = cmp

# frontier (net, integrated) for the figure
fr = []
mu_n_ref = None
for t in np.linspace(0.28, 0.52, 25):
    try:
        w, net, h = p.integrated(V, t, CAP, TABS)
    except Exception:
        continue
    mu, cov = p.stats(net)
    fr.append({"target": f(t, 3), "mean": f(w @ mu), "std": f(np.sqrt(w @ cov @ w)),
               **{s: f(x) for s, x in zip(V, w)}})
pd.DataFrame(fr).to_csv(os.path.join(RES, "re_frontier.csv"), index=False)

# ------------------------------------------------------------------ 3. caps and viability thresholds
caps = {}
for cap in (1.0, 0.5, 0.4, 0.3):
    for tgt in (0.35, 0.45):
        try:
            w, net, h = p.integrated(V, tgt, cap, TABS)
        except TypeError:
            caps["cap%.1f_t%.2f" % (cap, tgt)] = None   # infeasible: cap * N_sites cannot reach the return floor
            continue
        d = describe(w, net, V)
        caps["cap%.1f_t%.2f" % (cap, tgt)] = d
OUT["caps"] = caps
thr_res = {}
for thr in (0.0, 0.20, 0.25, 0.30):
    sites = [s for s in p.ALL_SITES if p.MEAN_CF[s] >= thr]
    mu, cov = p.stats(p.CF[sites].values)
    for tgt in (0.35, 0.45):
        w = p.qp(cov, mu, tgt, CAP)
        if w is None:
            thr_res["thr%.2f_t%.2f" % (thr, tgt)] = None
            continue
        sd = float(np.sqrt(w @ cov @ w))
        single = min((p.STD_CF[s], s) for s in sites if p.MEAN_CF[s] >= tgt)
        thr_res["thr%.2f_t%.2f" % (thr, tgt)] = {"n_sites": len(sites), "std": f(sd), "benchmark": single[1], "benchmark_std": f(single[0]),
                                                "reduction_pct": f((1 - sd / single[0]) * 100, 1),
                                                "weights": {s: f(x) for s, x in zip(sites, w) if x > 0.005}}
OUT["viability"] = thr_res

# ------------------------------------------------------------------ 4. screening: all sites vs pre-filter vs exact subset
scr = {}
for tgt in (0.35, 0.45):
    full = p.qp(cov_g, mu_g, tgt, CAP)
    v_all = float(full @ cov_g @ full)
    # greedy correlation pre-filter (rho_max = 0.85)
    corr = pd.DataFrame(p.CF[V].corr().values, index=V, columns=V)
    dropped = set()
    for i, si in enumerate(V):
        for sj in V[i + 1:]:
            if si in dropped or sj in dropped:
                continue
            if corr.loc[si, sj] >= 0.85:
                dropped.add(sj if p.MEAN_CF[si] >= p.MEAN_CF[sj] else si)
    kept = [s for s in V if s not in dropped]
    idx = [V.index(s) for s in kept]
    wk = p.qp(cov_g[np.ix_(idx, idx)], mu_g[idx], tgt, CAP)
    v_k = float(wk @ cov_g[np.ix_(idx, idx)] @ wk)
    ex = {}
    for k in (2, 3, 4):
        best = None
        for combo in itertools.combinations(range(len(V)), k):
            ix = list(combo)
            if p.max_return(mu_g[ix], CAP) < tgt:
                continue
            ww = p.qp(cov_g[np.ix_(ix, ix)], mu_g[ix], tgt, CAP)
            if ww is None:
                continue
            vv = float(ww @ cov_g[np.ix_(ix, ix)] @ ww)
            if best is None or vv < best[0]:
                best = (vv, [V[i] for i in ix])
        ex[k] = {"sites": best[1], "std": f(np.sqrt(best[0])), "std_ratio_vs_all": f(np.sqrt(best[0] / v_all), 4)} if best else None
    scr["t%.2f" % tgt] = {"all_sites_std": f(np.sqrt(v_all)), "n_all_active": int((full > 0.005).sum()),
                          "prefilter_kept": kept, "prefilter_std": f(np.sqrt(v_k)), "prefilter_std_ratio": f(np.sqrt(v_k / v_all), 4),
                          "exact_subsets": ex}
OUT["screening"] = scr

# k-means silhouette on the viable sites
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
X = p.CF[V].T.values
OUT["silhouette"] = {}
for k in (2, 3, 4, 5):
    lab = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).labels_
    OUT["silhouette"][k] = f(silhouette_score(X, lab))

# ------------------------------------------------------------------ 5. coupling: gross-only vs sequential vs integrated
coup = {}
for tgt in (0.35, 0.45):
    wg = p.qp(cov_g, mu_g, tgt, CAP)
    ws, netS = p.sequential(V, tgt, CAP, TABS)
    wi, netI, h = p.integrated(V, tgt, CAP, TABS)
    ds, di = describe(ws, netS, V, G), describe(wi, netI, V, G)
    coup["t%.2f" % tgt] = {"sequential": ds, "integrated": di, "iterations": len(h),
                           "max_abs_weight_change": f(np.abs(ws - wi).max()),
                           "net_mean_shortfall_seq_pp": f((tgt - ds["mean_cf_net"]) * 100, 2)}
OUT["coupling"] = coup

# ------------------------------------------------------------------ 6. Level 2 summaries
L2 = {}
for s in V:
    L2[s] = {}
    for n in (4, 16, 36, 64, 100, 144):
        r = farm.solve_site(s, n)
        e = {"n": n, "aep_max_cfg": list(r["aep_max"]["cfg"]) if n > 1 else None}
        if n > 1:
            e.update({"loss_aep_pp": f(r["mean_loss_aep"] * 100, 3), "loss_risk_pp": f(r["mean_loss_risk"] * 100, 3),
                      "wr_aepmax": f(r["aep_max"]["wr"], 5), "wr_risk": f(r["risk_adj"]["wr"], 5),
                      "wr_reduction_pct": f((1 - r["risk_adj"]["wr"] / r["aep_max"]["wr"]) * 100, 2) if r["aep_max"]["wr"] > 0 else 0.0,
                      "aep_cost_pct": f((1 - r["risk_adj"]["aep"] / r["aep_max"]["aep"]) * 100, 3), "same": bool(r["same"]),
                      "corr_aepmax": f(r["aep_max"]["corr"], 3), "corr_risk": f(r["risk_adj"]["corr"], 3)})
        L2[s][n] = e
OUT["level2"] = L2

sens = {}
_cases = {"base": (36.0, 0.005, CT, K_WAKE),
                                    "ctu": (36.0, 0.005, ct_curve, K_WAKE), "k04": (36.0, 0.005, CT, 0.04),
                                    "k10": (36.0, 0.005, CT, 0.10), "d0": (36.0, 0.0, CT, K_WAKE),
                                    "d2": (36.0, 0.02, CT, K_WAKE), "a25": (25.0, 0.005, CT, K_WAKE),
                                    "a50": (50.0, 0.005, CT, K_WAKE)}
if os.environ.get("SKIPSENS"):
    _cases = {"base": _cases["base"]}
for case, (area, delta, ct, k) in _cases.items():
    tag = "base" if case == "base" else case
    tabs = {s: farm.ratio_table(s, area, delta, ct, k, tag, "risk") for s in V}
    entry = {"sites": {}}
    for s in ("T03", "T18"):
        r = farm.solve_site(s, 144, area, delta, ct, k, tag)
        entry["sites"][s] = {"loss_aep_pp": f(r["mean_loss_aep"] * 100, 3), "loss_risk_pp": f(r["mean_loss_risk"] * 100, 3),
                              "wr_reduction_pct": f((1 - r["risk_adj"]["wr"] / r["aep_max"]["wr"]) * 100, 2),
                              "aep_cost_pct": f((1 - r["risk_adj"]["aep"] / r["aep_max"]["aep"]) * 100, 3), "same": bool(r["same"])}
    entry["portfolio"] = {}
    for tgt in (0.35, 0.45):
        w, net, h = p.integrated(V, tgt, CAP, tabs)
        d = describe(w, net, V, G)
        entry["portfolio"]["t%.2f" % tgt] = d
    sens[case] = entry
OUT["sensitivity_L2"] = sens

# ------------------------------------------------------------------ 7. out-of-sample validation
rng = np.random.default_rng(42)
w_ref, net_ref = PF["floor_0.40"]
net1 = {s: PF["single_" + s][1][:, V.index(s)] for s in V}
yrs = p.YEARS
uy = np.unique(yrs)
oos = {"reduction": [], "mean_gap_pp": [], "port_beats": []}
for rep in range(200):
    tr = rng.choice(uy, size=len(uy) // 2, replace=False)
    mtr = np.isin(yrs, tr)
    mu_tr, cov_tr = net_ref[mtr].mean(axis=0), np.cov(net_ref[mtr], rowvar=False)
    wt = p.qp(cov_tr, mu_tr, 0.40, CAP)
    if wt is None:
        continue
    cand = [(net1[s][mtr].std(ddof=1), s) for s in V if net1[s][mtr].mean() >= 0.40]
    if not cand:
        continue
    bs = min(cand)[1]
    te = ~mtr
    pt = net_ref[te] @ wt
    sd_p, sd_b = pt.std(ddof=1), net1[bs][te].std(ddof=1)
    oos["reduction"].append(1 - sd_p / sd_b)
    oos["mean_gap_pp"].append((pt.mean() - 0.40) * 100)
    oos["port_beats"].append(sd_p < sd_b)
red = np.array(oos["reduction"])
pd.DataFrame({"reduction": oos["reduction"], "mean_gap_pp": oos["mean_gap_pp"]}).to_csv(os.path.join(RES, "re_oos_splits.csv"), index=False)
OUT["oos"] = {"splits": int(len(red)), "reduction_median_pct": f(np.median(red) * 100, 1),
              "reduction_p05_pct": f(np.percentile(red, 5) * 100, 1), "reduction_p95_pct": f(np.percentile(red, 95) * 100, 1),
              "share_port_lower_risk": f(np.mean(oos["port_beats"]), 3),
              "mean_gap_median_pp": f(np.median(oos["mean_gap_pp"]), 2),
              "mean_gap_p05_pp": f(np.percentile(oos["mean_gap_pp"], 5), 2)}
# chronological split: fit 2000-2012, test 2013-2024
tr = yrs <= 2012
mu_tr, cov_tr = net_ref[tr].mean(axis=0), np.cov(net_ref[tr], rowvar=False)
wt = p.qp(cov_tr, mu_tr, 0.40, CAP)
cand = [(net1[s][tr].std(ddof=1), s) for s in V if net1[s][tr].mean() >= 0.40]
bs = min(cand)[1]
OUT["oos_chrono"] = {"weights": {s: f(x) for s, x in zip(V, wt) if x > 0.005}, "benchmark": bs,
                     "train_std_port": f(np.sqrt(wt @ cov_tr @ wt)), "train_std_bench": f(net1[bs][tr].std(ddof=1)),
                     "test_mean_port": f((net_ref[~tr] @ wt).mean()), "test_mean_bench": f(net1[bs][~tr].mean()),
                     "test_std_port": f((net_ref[~tr] @ wt).std(ddof=1)), "test_std_bench": f(net1[bs][~tr].std(ddof=1))}

# ------------------------------------------------------------------ 8. wake-adjusted economics
econ = {}
for name in ("floor_0.30", "floor_0.35", "floor_0.40", "floor_0.45", "max_sharpe", "single_T03", "single_T04", "single_T02"):
    w, net = PF[name]
    econ[name] = p.economics(w, net, V)
OUT["economics"] = econ
econ_s = {}
for name in ("floor_0.35", "max_sharpe", "floor_0.45", "single_T03"):
    w, net = PF[name]
    econ_s[name] = {}
    for price in (45.0, 55.0, 65.0, 80.0):
        econ_s[name]["price_%g" % price] = p.economics(w, net, V, price=price)
    for ch in (-0.2, 0.2):
        econ_s[name]["capex_%+.0f%%" % (ch * 100)] = p.economics(w, net, V, capex=p.CAPEX * (1 + ch))
    econ_s[name]["fixed_10musd_per_site"] = p.economics(w, net, V, fixed_per_site_musd=10.0)
OUT["economics_sens"] = econ_s
grid = []
for name in ("floor_0.35", "floor_0.45", "max_sharpe", "single_T03"):
    w, net = PF[name]
    for price in range(30, 101, 5):
        e = p.economics(w, net, V, price=float(price))
        grid.append({"strategy": name, "price": price, "npv_musd": e["npv_musd"], "lcoe": e["lcoe"]})
pd.DataFrame(grid).to_csv(os.path.join(RES, "re_npv_price_grid.csv"), index=False)

json.dump(OUT, open(os.path.join(RES, "re_results.json"), "w"), indent=1, default=str)
print("done")
