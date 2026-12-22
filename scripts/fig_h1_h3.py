#!/usr/bin/env python3
"""H1 and H3 figures (A, B, D of RESULTS_GUIDE.md) and the main comparison table, from results/wp8/deterministic.
Run scripts/aggregate.py first. Writes to results/wp8/h1_h3/.
  .venv/bin/python3 scripts/fig_h1_h3.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO = Path(__file__).resolve().parents[1]
SRC, OUT = REPO / "results/wp8/deterministic", REPO / "results/wp8/h1_h3"
BLUE, ORG, INK, GREY = "#2A66AD", "#C9541A", "#222222", "#666666"
COL = {"clean": BLUE, "combined": ORG}
NAME = {"clean": "Clean policy", "combined": "Degraded policy"}
FRICTION_TRAIN = (0.2, 1.0)  # checked against utils.envs.degradation.TRAIN_RANGES in main()
BIN = 125_000
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "font.size": 8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E6E6E6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.titlesize": 8, "axes.titlelocation": "left"})
ps = pd.read_csv(SRC / "per_seed.csv")


def vals(policy, ec, m):
    return ps[(ps.policy == policy) & (ps.eval_cond == ec)].sort_values("seed")[m].to_numpy()


def bars(ax, x, v, color, filled=True, w=0.38):
    """Mean across seeds as a bar, +-1 SD as the error bar (clipped at 0: every metric here is non-negative)."""
    m, sd = v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)
    ax.bar(x, m, w, color=color if filled else "white", edgecolor=color, lw=0.8, hatch=None if filled else "/////", zorder=2)
    ax.errorbar(x, m, yerr=[[min(sd, m)], [sd]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)


def band(ax, x, y, color, **k):
    """Mean across seeds (rows of y are x positions, columns seeds) as a line, +-1 SD as a shaded band."""
    m, sd = y.mean(1), y.std(1, ddof=1)
    ax.fill_between(x, np.clip(m - sd, 0, None), m + sd, color=color, alpha=0.18, lw=0, zorder=2)
    ax.plot(x, m, color=color, lw=1.8, zorder=3, **k)


def key(color, label, filled=True, **k):
    if k.get("ls"):
        return Line2D([], [], color=color, lw=1.8, ls=k["ls"], label=label)
    return Patch(facecolor=color if filled else "white", edgecolor=color, hatch=None if filled else "/////", label=label)


def letters(axs, start=0):
    """Bold lowercase panel letters (a, b, ...) at the top left of each axes, outside the plotting area."""
    for k, ax in enumerate(np.ravel(axs)):
        ax.annotate("abcdefgh"[start + k], xy=(0, 1), xycoords="axes fraction", xytext=(-30, 8), textcoords="offset points",
                    ha="left", va="bottom", fontsize=10, fontweight="bold", color=INK)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)


def fig_a():
    conds = [("E0_clean", "Clean\nhardware"), ("E1_hw", "Degraded\nhardware"), ("E3_combined", "Degraded hardware\n+ friction 0.4")]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7))
    for ax, m, t in [(axs[0], "forward_m", "Forward distance in 10 s (m)"), (axs[1], "track_err_mps", "Tracking error (m/s, lower is better)")]:
        for i, (ec, _) in enumerate(conds):
            for c, off in (("clean", -0.2), ("combined", 0.2)):
                bars(ax, i + off, vals(f"{c}_bc", ec, m), COL[c])
        ax.set_xticks(range(3), [l for _, l in conds]); ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, 2.5); ax.set_ylim(0); ax.set_ylabel(t)
    fig.legend(handles=[key(COL[c], NAME[c]) for c in COL], loc="upper center", ncol=2, frameon=False)
    letters(axs); fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "fig_a_h1")


def fig_b():
    fr = [("E0_clean", 0.8), ("E2_fric_0.6", 0.6), ("E2_fric_0.4", 0.4), ("E2_fric_0.2", 0.2), ("E2_fric_0.1", 0.1)]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.7))
    for ax, m, t in [(axs[0], "forward_m", "Forward distance in 10 s (m)"), (axs[1], "survival", "Episodes without a fall (%)")]:
        k = 100 if m == "survival" else 1
        ax.axvspan(*FRICTION_TRAIN, color="#EFEFEC", lw=0, zorder=0)
        for c in COL:
            y = np.array([vals(f"{c}_bc", ec, m) * k for ec, _ in fr]); x = [f for _, f in fr]
            band(ax, x, y, COL[c], marker="o", ms=3.5)
        ax.set_xlabel("Friction coefficient (hardware clean)"); ax.set_xticks([0.1, 0.2, 0.4, 0.6, 0.8]); ax.set_xlim(1.0, 0.05)
        ax.set_ylim(0, 105 if k == 100 else None); ax.set_ylabel(t)
    fig.legend(handles=[key(COL[c], NAME[c], ls="-") for c in COL]
               + [Patch(fc="#EFEFEC", label="Friction range in degraded training")], loc="upper center", ncol=3, frameon=False)
    letters(axs); fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, "fig_b_friction")


def curve(cond, init, seed):
    e = pd.read_csv(REPO / f"runs/{cond}_{init}_s{seed}_20261219/episode_metrics_{cond}.csv", usecols=["timestep", "forward_distance_m"])
    later = e.timestep[::-1].cummin()[::-1].shift(-1, fill_value=np.inf)
    e = e[e.timestep < later]                      # a resumed run repeats some steps: keep the resumed part
    g = e.groupby((e.timestep // BIN).clip(upper=2_500_000 // BIN - 1)).forward_distance_m.mean()
    return (g.index + 0.5) * BIN / 1e6, g.to_numpy()


def fig_d():
    fig, axs = plt.subplots(2, 2, figsize=(6.3, 3.7))
    rows = []
    for ax, c in zip(axs[0], COL):
        for init, ls in (("bc", "-"), ("scratch", (0, (3, 1.5)))):
            ys = []
            for s in (1, 2, 3):
                x, y = curve(c, init, s)
                ys.append(y)
                rows += [dict(train=c, init=init, seed=s, msteps=a, distance_m=b) for a, b in zip(x, y)]
            band(ax, x, np.array(ys).T, COL[c], ls=ls)
        ax.set_title(NAME[c], pad=6); ax.set_ylabel("Distance per training\nepisode (m)")
        ax.set_xlabel("Training steps (million)"); ax.set_xlim(0, 2.5); ax.set_ylim(0, 28)
        ax.legend(handles=[Line2D([], [], color=COL[c], lw=1.5, label="BC start"),
                           Line2D([], [], color=COL[c], lw=1.5, ls=(0, (3, 1.5)), label="From scratch")], frameon=False, loc="upper left", ncol=2)
    cells = [("clean", "E0_clean"), ("clean", "E3_combined"), ("combined", "E0_clean"), ("combined", "E3_combined")]
    lab = [r"$\pi_C$, clean" "\ntest", r"$\pi_C$, combined" "\ntest", r"$\pi_D$, clean" "\ntest", r"$\pi_D$, combined" "\ntest"]
    for ax, m, t in [(axs[1, 0], "forward_m", "Test distance\nin 10 s (m)"), (axs[1, 1], "survival", "Test episodes\nwith a fall (%)")]:
        for i, (c, ec) in enumerate(cells):
            for init, off in (("bc", -0.2), ("scratch", 0.2)):
                v = vals(f"{c}_{init}", ec, m)
                bars(ax, i + off, 100 * (1 - v) if m == "survival" else v, COL[c], init == "bc")
        ax.set_xticks(range(4), lab, fontsize=6); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.5, 3.5)
        ax.set_ylim(0, 105 if m == "survival" else None); ax.set_ylabel(t)
    fig.legend(handles=[key(GREY, "BC start"), key(GREY, "From scratch", False)], loc="lower center", ncol=2, frameon=False)
    letters(axs); fig.tight_layout(rect=(0, 0.07, 1, 1), h_pad=1.5); save(fig, "fig_d_h3")
    pd.DataFrame(rows).to_csv(OUT / "learning_curves.csv", index=False, float_format="%.4f")


def table():
    pol = [("bc_only", "BC only"), ("clean_bc", r"Clean, BC (\(\pi_{C}\))"), ("clean_scratch", "Clean, scratch"),
           ("combined_bc", r"Degraded, BC (\(\pi_{D}\))"), ("combined_scratch", "Degraded, scratch")]
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Main comparison under clean hardware, degraded hardware only, and combined degradation (degraded hardware with friction 0.4). "
         r"Values are the mean \(\pm\) SD across 3 training seeds, each the mean of 20 episodes of 10~s. Falls are the percentage of episodes that end in a fall. "
         r"Tracking error is measured only until a fall, so it flatters policies that fall early. All results are from simulation.}",
         r"\label{tab:main}", r"\footnotesize", r"\begin{tabular}{llccc}", r"\toprule",
         r"Test condition & Policy & Distance (m) & Tracking error (m/s) & Falls (\%) \\", r"\midrule"]
    for j, (ec, n) in enumerate([("E0_clean", "Clean"), ("E1_hw", "Hardware only"), ("E3_combined", "Combined")]):
        if j:
            L.append(r"\addlinespace")
        for i, (p, lab) in enumerate(pol):
            f = lambda v, d: f"{v.mean() + 0.0 if abs(v.mean()) >= 0.5 * 10 ** -d else 0.0:.{d}f} \\(\\pm\\) {v.std(ddof=1):.{d}f}"  # noqa: E731
            L.append(f"{n if i == 0 else ''} & {lab} & {f(vals(p, ec, 'forward_m'), 2)} & {f(vals(p, ec, 'track_err_mps'), 3)} & "
                     f"{f(100 * (1 - vals(p, ec, 'survival')), 0)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "table_main.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(REPO))
    from utils.envs.degradation import TRAIN_RANGES
    assert tuple(TRAIN_RANGES["friction"]) == FRICTION_TRAIN, TRAIN_RANGES["friction"]
    OUT.mkdir(parents=True, exist_ok=True)
    fig_a(); fig_b(); fig_d(); table()
    print((OUT / "table_main.tex").read_text())
