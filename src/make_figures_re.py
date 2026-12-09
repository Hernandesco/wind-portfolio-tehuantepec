"""Figures for the Renewable Energy version (white background, grey/black palette; colour only for emphasis)."""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(__file__))
import farm
import portfolio2 as p

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures_re")
os.makedirs(FIG, exist_ok=True)
O = json.load(open(os.path.join(RES, "re_results.json")))
V = O["viable"]
BLUE, ORANGE, GREEN, RED = "#1F5C99", "#C97A1C", "#2E7D32", "#B22222"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------- Figure 1: framework
def fig1():
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 8.2); ax.axis("off")
    BLOCK = "#E8E8E8"

    def box(x, y, w, h, ec, title, lines, size=9.6, ts=11.5, start=0.95, step=0.42):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=BLOCK, ec=ec, lw=2))
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=ts, fontweight="bold", linespacing=1.2)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, y + h - start - i * step, ln, ha="center", va="top", fontsize=size)

    def arrow(a, b, c="#333333", lw=2.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16, color=c, lw=lw, shrinkA=0, shrinkB=0))

    box(0.1, 6.75, 9.8, 1.35, "#666666", "Input data and screening",
        [r"ERA5 hourly wind, 20 sites, 2000$-$2024, AW-77/1500 at 80 m $\rightarrow$ gross series $CF_i(t)$",
         r"Viability screen: mean gross capacity factor $\geq 25\%$ (10 sites)"], start=0.62, step=0.38)
    box(0.1, 2.75, 3.9, 3.55, BLUE, "Level 1: portfolio",
        [r"min $\mathbf{w}^{\top}\Sigma^{\mathrm{net}}\mathbf{w}$  s.t.  $\mathbf{w}^{\top}\mu^{\mathrm{net}}\geq\bar{\mu}$",
         r"$\sum_i w_i=1,\; 0\leq w_i\leq w_{\max}$",
         r"$\mu^{\mathrm{net}},\Sigma^{\mathrm{net}}$ from net series",
         r"$\rightarrow$ shares $\mathbf{w}$, farm sizes $n_i=w_iN_{\mathrm{tot}}$"], size=9.4, start=1.0, step=0.52)
    box(6.0, 2.75, 3.9, 3.55, ORANGE, "Level 2: layout and wake",
        [r"Bastankhah-Gaussian wake, Katic sum",
         r"layout library under land budget",
         r"min WR s.t. AEP $\geq(1-\delta)$AEP$_{\max}$",
         r"$\rightarrow$ wake-loss ratio $r_i(t;n_i)$"], size=9.4, start=1.0, step=0.52)
    arrow((2.2, 6.73), (2.2, 6.32)); arrow((7.8, 6.73), (7.8, 6.32))
    arrow((4.05, 5.0), (5.95, 5.0)); ax.text(5.0, 5.12, r"$n_i$", ha="center", fontsize=10)
    arrow((5.95, 3.9), (4.05, 3.9), RED)
    ax.text(5.0, 3.75, r"$CF^{\mathrm{net}}_i$", ha="center", va="top", fontsize=9.2, color=RED)
    ax.text(5.0, 3.3, r"$=CF_i(1-r_i)$", ha="center", va="top", fontsize=9.2, color=RED)
    box(1.7, 0.2, 6.6, 1.9, "#666666", "Fixed point and decision metrics",
        [r"iterate until $\|\mathbf{w}^{(k+1)}-\mathbf{w}^{(k)}\|<10^{-4}$",
         "benchmarks: sequential, single site, out-of-sample; LCOE, NPV, CVaR"], size=9.4, start=0.78, step=0.4)
    arrow((2.2, 2.73), (3.3, 2.12)); arrow((7.8, 2.73), (6.7, 2.12))
    save(fig, "Figure_1_framework")


# ------------------------------------------------------------- Figure 2: frontier
def fig2():
    fr = pd.read_csv(os.path.join(RES, "re_frontier.csv"))
    st = pd.read_csv(os.path.join(RES, "re_site_table.csv"))
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    vi = st[~st.viable]
    ax.scatter(vi.std_cf * 100, vi.mean_cf * 100, marker="x", color="#B0B0B0", s=28, label="Sites below viability threshold")
    for s in V:
        ax.scatter(O["single_sites"][s]["std_hourly"] * 100, O["single_sites"][s]["mean_cf_net"] * 100, marker="o", s=34,
                   facecolor="white", edgecolor="#333333", zorder=4, label="Viable sites (200 MW, net)" if s == V[0] else None)
        off = {"T03": (5, 5), "T04": (-20, -11), "T13": (-20, -11), "T08": (5, -11), "T12": (5, 4), "T09": (-21, -10)}.get(s, (4, 3))
        ax.annotate(s, (O["single_sites"][s]["std_hourly"] * 100, O["single_sites"][s]["mean_cf_net"] * 100), xytext=off,
                    textcoords="offset points", fontsize=8, color="#444444")
    ax.plot(fr["std"] * 100, fr["mean"] * 100, "-", color=BLUE, lw=1.8, label=r"Net-series frontier ($w_{\max}=0.5$)")
    for name, mk, col, lab in [("floor_0.35", "s", GREEN, "Portfolio, $E[CF]\\geq 35\\%$"),
                               ("max_sharpe", "D", ORANGE, "Maximum Sharpe-style ratio"),
                               ("floor_0.45", "^", RED, "Portfolio, $E[CF]\\geq 45\\%$")]:
        d = O["portfolios"][name]
        ax.scatter(d["std_hourly"] * 100, d["mean_cf_net"] * 100, marker=mk, s=70, color=col, edgecolor="k", zorder=6, label=lab)
    ax.set_xlabel("Std. dev. of hourly net capacity factor (%)")
    ax.set_ylabel("Mean net capacity factor (%)")
    ax.legend(fontsize=7.6, loc="lower right", frameon=False)
    ax.grid(alpha=0.25, lw=0.5)
    save(fig, "Figure_3_frontier")


# ------------------------------------------------------------- Figure 3: Level 2 vs array size
def fig3():
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8))
    ns = [n for n in farm.SIZES if n > 1]
    loss = np.array([[farm.solve_site(s, n)["mean_loss_aep"] * 100 for n in ns] for s in V])
    ax = axs[0]
    ax.fill_between(ns, loss.min(0), loss.max(0), color="#D9D9D9", label="Range, 10 viable sites")
    for s, col in [("T03", BLUE), ("T12", GREEN), ("T18", RED)]:
        ax.plot(ns, [farm.solve_site(s, n)["mean_loss_aep"] * 100 for n in ns], "-o", ms=3.5, color=col, lw=1.4, label=s)
    ax.set_xlabel("Turbines in the array ($1.5$ MW each)"); ax.set_ylabel("Mean wake loss (pp of capacity factor)")
    ax.set_title("(a)", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.25, lw=0.5)
    ax = axs[1]
    for s, col in [("T03", BLUE), ("T12", GREEN), ("T18", RED)]:
        r = [farm.solve_site(s, n) for n in ns]
        ax.plot(ns, [x["aep_max"]["wr"] for x in r], "-", color=col, lw=1.4, label=s + " (AEP-max layout)")
        diff = [(n, x["risk_adj"]["wr"]) for n, x in zip(ns, r) if not x["same"]]
        if diff:
            ax.scatter(*zip(*diff), marker="v", s=36, facecolor="white", edgecolor=col, zorder=5,
                       label=s + ": risk-adjusted layout differs" if s == "T03" else None)
    ax.set_yscale("log"); ax.set_xlabel("Turbines in the array"); ax.set_ylabel(r"Wake risk WR (MW$^2$)")
    ax.set_title("(b)", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=7.5); ax.grid(alpha=0.25, lw=0.5, which="both")
    fig.tight_layout()
    save(fig, "Figure_2_level2")


# ------------------------------------------------------------- Figure 4: robustness
def fig4():
    cases = ["base", "ctu", "k04", "k10", "d0", "d2", "a25", "a50"]
    labels = ["Base", r"$C_T(u)$", "k=0.04", "k=0.10", r"$\delta$=0", r"$\delta$=2%", "25 $D^2$", "50 $D^2$"]
    sites = ["T03", "T04", "T12", "T18"]
    cols = {"T03": BLUE, "T04": "#7BA7D1", "T12": GREEN, "T18": "#999999"}
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.9))
    ax = axs[0]
    bottom = np.zeros(len(cases))
    for s in sites:
        vals = np.array([O["sensitivity_L2"][c]["portfolio"]["t0.35"]["weights"].get(s, 0.0) for c in cases])
        ax.bar(labels, vals * 100, bottom=bottom * 100, color=cols[s], edgecolor="white", label=s)
        bottom += vals
    ax.set_ylabel("Capacity share (%)"); ax.set_title(r"(a) Portfolio with $E[CF]^{\mathrm{net}}\geq35\%$", loc="left", fontsize=10)
    ax.tick_params(axis="x", rotation=40); ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    ax.set_ylim(0, 112)
    ax = axs[1]
    x = np.arange(len(cases)); wd = 0.38
    ax.bar(x - wd / 2, [O["sensitivity_L2"][c]["sites"]["T03"]["loss_aep_pp"] for c in cases], wd, color=BLUE, label="T03")
    ax.bar(x + wd / 2, [O["sensitivity_L2"][c]["sites"]["T18"]["loss_aep_pp"] for c in cases], wd, color="#999999", label="T18")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=40); ax.set_ylabel("Wake loss, 144-turbine array (pp)")
    ax.set_title("(b)", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "Figure_4_robustness")


# ------------------------------------------------------------- Figure 5: out-of-sample and economics
def fig5():
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8))
    sp = pd.read_csv(os.path.join(RES, "re_oos_splits.csv"))
    ax = axs[0]
    ax.hist(sp.reduction * 100, bins=np.arange(-5, 30, 1.5), color="#B8B8B8", edgecolor="white")
    ax.axvline(0, color="k", lw=0.8)
    ax.axvline(sp.reduction.median() * 100, color=BLUE, lw=1.6, label="Median %.1f%%" % (sp.reduction.median() * 100))
    ax.set_xlabel("Out-of-sample risk reduction vs. best single site (%)"); ax.set_ylabel("Random year splits")
    ax.set_title("(a)", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=8)
    ax = axs[1]
    g = pd.read_csv(os.path.join(RES, "re_npv_price_grid.csv"))
    st = {"floor_0.35": ("Portfolio $E[CF]\\geq35\\%$", GREEN, "-"), "max_sharpe": ("Maximum Sharpe-style", ORANGE, "-"),
          "floor_0.45": ("Portfolio $E[CF]\\geq45\\%$", RED, "--"), "single_T03": ("Single site T03", "#333333", ":")}
    for k, (lab, col, ls) in st.items():
        d = g[g.strategy == k]
        ax.plot(d.price, d.npv_musd, ls, color=col, lw=1.6, label=lab)
    ax.axhline(0, color="k", lw=0.8); ax.axvline(45, color="#999999", lw=0.8, ls="--")
    ax.text(45.8, ax.get_ylim()[0] * 0.92, "45", fontsize=8, color="#666666")
    ax.set_xlabel("Electricity price (USD/MWh)"); ax.set_ylabel("NPV, 200 MW plant (USD M)")
    ax.set_title("(b)", loc="left", fontsize=10); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, "Figure_5_validation_economics")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5):
        f()


def fig_s_map():
    st = pd.read_csv(os.path.join(ROOT, "data", "processed", "site_stats.csv"), index_col=0)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    sc = ax.scatter(st.lon, st.lat, c=st.mean_cf_pct, cmap="Greys", vmin=0, vmax=60, s=70, edgecolor="#555555", zorder=3)
    for s in V:
        ax.scatter(st.loc[s, "lon"], st.loc[s, "lat"], s=190, facecolor="none", edgecolor=BLUE, lw=2, zorder=4)
    for s in st.index:
        ax.annotate(s, (st.loc[s, "lon"], st.loc[s, "lat"]), xytext=(5, 5), textcoords="offset points", fontsize=7.5)
    cb = fig.colorbar(sc, ax=ax); cb.set_label("Mean gross capacity factor (%)")
    ax.scatter([], [], s=120, facecolor="none", edgecolor=BLUE, lw=2, label="Viable (mean CF $\geq$ 25%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=8)
    ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
    save(fig, "Figure_S2_site_map")


if __name__ == "__main__" and os.environ.get("MAPONLY"):
    fig_s_map()
