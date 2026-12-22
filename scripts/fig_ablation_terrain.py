#!/usr/bin/env python3
"""Terrain ablation: each fault policy on the three terrains with degraded hardware, from results/wp8/deterministic.
Run scripts/aggregate.py first. Writes to results/wp8/ablation/.
  .venv/bin/python3 scripts/fig_ablation_terrain.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_h1_h3 as h  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = h.REPO / "results/wp8/ablation"
TERR = [("T1_laterite_hw", "Laterite"), ("T2_debris_hw", "Debris"), ("T3_uneven_hw", "Uneven")]
POL = [("clean_bc", "Clean", h.BLUE), ("combined_bc", "All\nfaults", h.ORG), ("no_T_bc", "No\ntorque", h.ORG), ("no_L_bc", "No\nlatency", h.ORG),
       ("no_N_bc", "No\nnoise", h.ORG), ("no_B_bc", "No\nbias", h.ORG), ("T_bc", "Torque\nonly", h.GREY), ("L_bc", "Latency\nonly", h.GREY),
       ("N_bc", "Noise\nonly", h.GREY), ("B_bc", "Bias\nonly", h.GREY), ("hw_only_bc", "Hardware\nonly", h.GREY), ("fric_only_bc", "Friction\nonly", h.GREY)]
METRICS = [("forward_m", "Forward distance in 10 s (m)"), ("track_err_mps", "Tracking error (m/s)"), ("survival", "Episodes with a fall (%)")]


TCOL = ["#B5651D", "#7A7A7A", "#3F7F5F"]   # laterite, debris, uneven


def fig():
    """Horizontal grouped bars: one row per training condition, one bar per terrain (mean, +-1 SD across seeds), one column per metric."""
    import numpy as np
    from matplotlib.patches import Patch
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 5.4), sharey=True)
    w = 0.26
    for ax, (m, t) in zip(axs, METRICS):
        k = 100 if m == "survival" else 1
        for i, (p, _, _) in enumerate(POL):
            for j, (ec, _) in enumerate(TERR):
                v = h.vals(p, ec, m)
                if not len(v):
                    continue
                v = k * (1 - v) if m == "survival" else v
                mu, sd = v.mean(), v.std(ddof=1)
                y = i + (j - 1) * w
                ax.barh(y, mu, w * 0.95, color=TCOL[j], zorder=2)
                ax.errorbar(mu, y, xerr=[[min(sd, mu)], [sd]], fmt="none", ecolor=h.INK, elinewidth=0.6, capsize=1.5, zorder=3)
        for yb in (0.5, 5.5):
            ax.axhline(yb, color="#BBBBBB", lw=0.6, ls=(0, (3, 2)))
        ax.grid(True, axis="x"); ax.grid(False, axis="y")
        ax.set_xlabel(t + ("\n(lower is better)" if m != "forward_m" else "\n(higher is better)"))
        ax.set_xlim(0, 105 if m == "survival" else None); ax.tick_params(axis="y", length=0)
    axs[0].set_yticks(range(len(POL)), [l.replace("\n", " ") for _, l, _ in POL]); axs[0].invert_yaxis()
    axs[0].set_ylabel("Training condition of the policy")
    for y, txt in ((0, "Reference"), (3, "All faults and\nleave-one-out"), (8.5, "Single fault")):
        axs[-1].text(1.02, y, txt, transform=axs[-1].get_yaxis_transform(), va="center", fontsize=6.5, color=h.GREY)
    fig.legend(handles=[Patch(color=c, label=f"{n} (test terrain)") for c, (_, n) in zip(TCOL, TERR)], loc="upper center", ncol=3, frameon=False)
    fig.text(0.5, 0.005, "Bars: mean across 3 training seeds; whiskers: \u00b11 SD. Test with degraded hardware "
             "(torque 0.7, latency 27.5 ms, IMU noise and bias), terrain's own friction.", ha="center", fontsize=6, color=h.GREY)
    h.letters(axs)
    fig.tight_layout(rect=(0, 0.02, 0.93, 0.95), w_pad=1.0)
    fig.savefig(OUT / "fig_ablation_terrain.pdf"); fig.savefig(OUT / "fig_ablation_terrain.png", dpi=200); plt.close(fig)


def tables():
    p = pd.read_csv(h.SRC / "pairwise.csv")
    terr = [e for e, _ in TERR]
    p = p[p.eval_cond.isin(terr) & p.metric.isin(["forward_m", "track_err_mps", "survival"])]
    loo = p[p.a.str.startswith("no_") & (p.b == "combined_bc")]
    single = p[p.a.isin(["T_bc", "L_bc", "N_bc", "B_bc", "hw_only_bc", "fric_only_bc"]) & (p.b == "clean_bc")]
    cols = ["a", "b", "eval_cond", "metric", "better", "n_a", "n_b", "mean_a", "mean_b", "diff", "welch_lo", "welch_hi", "ci_excludes_0"]
    pd.concat([loo, single])[cols].to_csv(OUT / "terrain_ablation_differences.csv", index=False, float_format="%.4f")
    ps = h.ps[h.ps.eval_cond.isin(terr) & h.ps.policy.isin([q for q, _, _ in POL])]
    ps[["policy", "seed", "eval_cond", "forward_m", "track_err_mps", "survival", "completed", "episodes"]].sort_values(
        ["eval_cond", "policy", "seed"]).to_csv(OUT / "terrain_ablation_per_seed.csv", index=False, float_format="%.4f")


def fig_e(ec="E3_combined", name="fig_e_faults"):
    """Figure E: benefit of each fault, trained alone (vs clean) and left out (all faults minus no_X); 95% Welch intervals."""
    p = pd.read_csv(h.SRC / "pairwise.csv")
    p = p[p.eval_cond == ec]
    items = [("T", "Torque"), ("L", "Latency"), ("N", "IMU noise"), ("B", "IMU bias"), ("hw_only", "Hardware\n(all four)"), ("fric_only", "Friction")]
    fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.8))
    rows = []
    for ax, (m, t, sg) in zip(axs, [("forward_m", "Distance gained (m)", 1), ("track_err_mps", "Tracking error reduced (m/s)", -1)]):
        q = p[p.metric == m]
        for i, (f, _) in enumerate(items):
            for kind, off, filled in (("alone", -0.19, True), ("left out", 0.19, False)):
                if kind == "alone":
                    r = q[(q.a == f"{f}_bc") & (q.b == "clean_bc")]
                    k = sg
                else:
                    r = q[(q.a == f"no_{f}_bc") & (q.b == "combined_bc")]
                    k = -sg
                if r.empty:
                    continue
                r = r.iloc[0]
                v, lo, hi = k * r["diff"], *sorted((k * r.welch_lo, k * r.welch_hi))
                rows.append(dict(eval_cond=ec, metric=m, fault=f, kind=kind, benefit=v, lo=lo, hi=hi))
                ax.bar(i + off, v, 0.36, color=h.ORG if filled else "white", edgecolor=h.ORG, lw=0.8, hatch=None if filled else "/////", zorder=2)
                ax.errorbar(i + off, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=h.INK, elinewidth=0.8, capsize=2, zorder=3)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xticks(range(len(items)), [l for _, l in items], fontsize=6.5); ax.tick_params(axis="x", length=0)
        ax.set_ylabel(t); ax.set_xlim(-0.6, len(items) - 0.4)
    fig.legend(handles=[h.key(h.ORG, "Trained alone (vs clean policy)"), h.key(h.ORG, "Left out (loss vs all faults)", False)],
               loc="upper center", ncol=2, frameon=False)
    h.letters(axs)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=200); plt.close(fig)
    return rows


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig(); tables()
    rows = []
    for ec, n in [("E3_combined", "fig_e_faults"), ("E1_hw", "fig_e_faults_hw"), ("T2_debris_hw", "fig_e_faults_debris_hw"), ("T3_uneven_hw", "fig_e_faults_uneven_hw")]:
        rows += fig_e(ec, n)
    pd.DataFrame(rows).to_csv(OUT / "fault_effects.csv", index=False, float_format="%.4f")
