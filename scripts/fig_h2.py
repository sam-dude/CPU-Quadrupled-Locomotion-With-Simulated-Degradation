#!/usr/bin/env python3
"""H2 (RESULTS_GUIDE.md item 4): terrain table and Figure C, from results/wp8/deterministic.
Run scripts/aggregate.py first. Writes to results/wp8/h2/.
  .venv/bin/python3 scripts/fig_h2.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_h1_h3 as h  # noqa: E402  (shared style, colors, per-seed data and helpers)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = h.REPO / "results/wp8/h2"
TERR = [("T1_laterite", "Laterite"), ("T2_debris", "Debris"), ("T3_uneven", "Uneven")]
HW = [("", "nominal"), ("_hw", "degraded")]
METRICS = [("forward_m", "Forward distance in 10 s (m)", 1), ("track_err_mps", "Tracking error (m/s, lower is better)", 1),
           ("survival", "Episodes with a fall (%)", 100)]


def fig_c():
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.8))
    groups = [(t + s, "Nom." if s == "" else "Deg.") for t, _ in TERR for s, _ in HW]
    for ax, (m, title, k) in zip(axs, METRICS):
        for i, (ec, _) in enumerate(groups):
            for c, off in (("clean", -0.2), ("combined", 0.2)):
                v = h.vals(f"{c}_bc", ec, m)
                h.bars(ax, i + off, k * (1 - v) if m == "survival" else v, h.COL[c])
        for x in (1.5, 3.5):
            ax.axvline(x, color="#DDDDDD", lw=0.6, zorder=0)
        ax.set_xticks(range(len(groups)), [l for _, l in groups], fontsize=6); ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(groups) - 0.5); ax.set_ylim(0, 105 if m == "survival" else None)
        ax.set_ylabel(title)
        for j, (_, n) in enumerate(TERR):
            ax.text(2 * j + 0.5, -0.17, n, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, fontweight="bold")
    fig.text(0.5, 0.01, "Terrain and hardware at test (Nom. = nominal hardware; Deg. = degraded hardware: torque 0.7, latency 27.5 ms, IMU noise and bias)", ha="center", fontsize=6.5, color=h.GREY)
    fig.legend(handles=[h.key(h.COL[c], h.NAME[c]) for c in h.COL], loc="upper center", ncol=2, frameon=False)
    h.letters(axs); fig.tight_layout(rect=(0, 0.05, 1, 0.92)); fig.savefig(OUT / "fig_c_terrain.pdf"); fig.savefig(OUT / "fig_c_terrain.png", dpi=200)
    plt.close(fig)


def table():
    pol = [("bc_only", "BC only"), ("clean_bc", r"\(\pi_{C}\)"), ("combined_bc", r"\(\pi_{D}\)")]
    f = lambda v, d: f"{v.mean() + 0.0:.{d}f} \\(\\pm\\) {v.std(ddof=1):.{d}f}"  # noqa: E731
    L = [r"\begin{table}[htbp]", r"\centering",
         r"\caption{Terrains with nominal and degraded hardware (torque 0.7, latency 27.5~ms, IMU noise 0.05 and bias; each terrain keeps its own friction). "
         r"Values are the mean \(\pm\) SD across 3 training seeds, each the mean of 20 episodes of 10~s. Falls are the percentage of episodes that end in a fall. "
         r"Tracking error is measured only until a fall, so it flatters policies that fall early. Laterite (friction 0.3) lies inside the friction range used in "
         r"degraded training. All results are from simulation.}",
         r"\label{tab:terrain}", r"\footnotesize", r"\begin{tabular}{lllccc}", r"\toprule",
         r"Terrain & Hardware & Policy & Distance (m) & Tracking error (m/s) & Falls (\%) \\", r"\midrule"]
    for j, ((t, tn), (s, hw)) in enumerate((a, b) for a in TERR for b in HW):
        if j:
            L.append(r"\addlinespace")
        for i, (p, lab) in enumerate(pol):
            ec = t + s
            L.append(f"{tn if i == 0 and s == '' else ''} & {hw.capitalize() if i == 0 else ''} & {lab} & {f(h.vals(p, ec, 'forward_m'), 2)} & "
                     f"{f(h.vals(p, ec, 'track_err_mps'), 3)} & {f(100 * (1 - h.vals(p, ec, 'survival')), 0)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "table_terrain.tex").write_text("\n".join(L) + "\n")


def differences():
    p = pd.read_csv(h.SRC / "pairwise.csv")
    conds = [t + s for t, _ in TERR for s, _ in HW]
    q = p[p.eval_cond.isin(conds) & p.metric.isin(["forward_m", "track_err_mps", "survival"])
          & (((p.a == "combined_bc") & (p.b == "clean_bc")) | ((p.a == "combined_scratch") & (p.b == "clean_scratch")))]
    q = q[["a", "b", "eval_cond", "metric", "better", "n_a", "n_b", "mean_a", "mean_b", "diff", "welch_lo", "welch_hi", "ci_excludes_0"]]
    q.to_csv(OUT / "h2_differences.csv", index=False, float_format="%.4f")
    ps = h.ps[h.ps.eval_cond.isin(conds) & h.ps.policy.isin(["bc_only", "clean_bc", "clean_scratch", "combined_bc", "combined_scratch"])]
    ps[["policy", "seed", "eval_cond", "forward_m", "track_err_mps", "survival", "completed", "episodes"]].sort_values(
        ["eval_cond", "policy", "seed"]).to_csv(OUT / "h2_per_seed.csv", index=False, float_format="%.4f")
    return q


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_c(); table()
    print(differences().to_string())
