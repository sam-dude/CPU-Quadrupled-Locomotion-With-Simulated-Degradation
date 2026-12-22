#!/usr/bin/env python3
"""Reviewer items B5, B6, C6: metrics that were logged per episode but not reported.
Push recovery, 30 s / 60 s endurance, trajectory deviation, contact transitions, full contact ratio,
stride length as defined in Table 8 (forward distance / touchdowns per foot), and a foot-trajectory figure.
All numbers come from runs/*/eval/deterministic/<cond>/episodes.csv and steps.csv.gz (no new simulation).
Per-seed means first, then mean +- SD over the 3 seeds and Welch 95% CI of pi_D - pi_C (aggregate.welch).
Writes results/wp8/reviewer_extras/.
  .venv/bin/python3 scripts/tables_reviewer_extras.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate as ag  # noqa: E402

REPO = ag.REPO
OUT = REPO / "results/wp8/reviewer_extras"
OUT.mkdir(parents=True, exist_ok=True)
POLS = ["clean_bc", "combined_bc", "clean_scratch", "combined_scratch"]
EXTRA_CONDS = ["push_lateral", "long_30s", "long_60s"]


def load_all():
    rows = []
    for p in POLS + ["bc_only"]:
        dirs = sorted((REPO / "runs").glob(f"{p}_s[0-9]_*")) if p != "bc_only" else sorted((REPO / "runs/bc").glob("bc_s[0-9]"))
        for d in dirs:
            seed = int(d.name.split("_s")[-1].split("_")[0]) if p != "bc_only" else int(d.name.split("_s")[1])
            for ec in ["E0_clean", "E1_hw", "E3_combined", *EXTRA_CONDS]:
                f = d / "eval/deterministic" / ec / "episodes.csv"
                if not f.exists():
                    continue
                e = pd.read_csv(f).head(ag.N_EPISODES)
                e["policy"], e["seed"], e["eval_cond"], e["run_dir"] = p, seed, ec, str(d)
                rows.append(e)
    ep = pd.concat(rows, ignore_index=True)
    ep["abs_cross_final"] = ep.cross_track_final_m.abs()
    ep["abs_heading_final"] = ep.heading_err_final_rad.abs()
    ep["fall_pct"] = 100 * ep.fell
    ep["surv_pct"] = 100 * ep.survival
    if "push_recovered" in ep:
        ep["push_rec_pct"] = 100 * ep.push_recovered
        ep["reached_push_pct"] = 100 * (ep.steps * 0.032 > 3.0)
    return ep


def summarise(ep, conds, cols):
    ps = ep[ep.eval_cond.isin(conds)].groupby(["policy", "seed", "eval_cond"])[cols].mean().reset_index()
    out = []
    for (p, ec), g in ps.groupby(["policy", "eval_cond"]):
        for c in cols:
            v = g[c].dropna().to_numpy()
            out.append(dict(policy=p, eval_cond=ec, metric=c, n=len(v), mean=v.mean() if len(v) else np.nan,
                            sd=v.std(ddof=1) if len(v) > 1 else np.nan, per_seed=" ".join(f"{x:.4g}" for x in v)))
    diffs = []
    for ec in conds:
        for c in cols:
            a = ps[(ps.policy == "combined_bc") & (ps.eval_cond == ec)][c].dropna().to_numpy()
            b = ps[(ps.policy == "clean_bc") & (ps.eval_cond == ec)][c].dropna().to_numpy()
            if len(a) and len(b):
                d, lo, hi, df = ag.welch(a, b)
                diffs.append(dict(eval_cond=ec, metric=c, pi_D=a.mean(), pi_C=b.mean(), diff=d, lo=lo, hi=hi, n_D=len(a), n_C=len(b)))
    return ps, pd.DataFrame(out), pd.DataFrame(diffs)


def foot_figure(ep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seed = 1
    pick = {}
    for p in ["clean_bc", "combined_bc"]:
        d = Path(ep[(ep.policy == p) & (ep.seed == seed)].run_dir.iloc[0])
        st = pd.read_csv(d / "eval/deterministic/E3_combined/steps.csv.gz")
        pick[p] = st
    first = sorted(set(pick["clean_bc"].episode_seed) & set(pick["combined_bc"].episode_seed))[0]
    fig, ax = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    lab = {"clean_bc": r"$\pi_C$", "combined_bc": r"$\pi_D$"}
    rows = []
    for j, p in enumerate(["clean_bc", "combined_bc"]):
        s = pick[p][pick[p].episode_seed == first]
        s = s[(s.t >= 4.0) & (s.t <= 6.0)]  # two seconds of steady walking
        yaw = s.yaw.to_numpy()
        for leg, c in [("FL", "#257de0"), ("RR", "#f47230")]:
            ax[0, j].plot(s.t, s[f"{leg}_foot_z"], color=c, label=leg)
            on = s[f"{leg}_contact"].to_numpy() > 0.5
            ax[0, j].fill_between(s.t, 0, 0.005, where=on, color=c, alpha=0.35, step="mid")
            dx, dy = s[f"{leg}_foot_x"] - s.x, s[f"{leg}_foot_y"] - s.y
            fx = dx * np.cos(yaw) + dy * np.sin(yaw)  # foot position along the trunk heading, relative to the trunk
            ax[1, j].plot(fx, s[f"{leg}_foot_z"], color=c, label=leg)
            rows.append(dict(policy=p, leg=leg, episode_seed=first, z_max=s[f"{leg}_foot_z"].max(),
                             x_range=float(fx.max() - fx.min()), contact_share=on.mean()))
        ax[0, j].set(title=f"{lab[p]}, combined test, seed {seed}", xlabel="Time (s)", ylabel="Foot height (m)")
        ax[1, j].set(xlabel="Foot position along heading, relative to trunk (m)", ylabel="Foot height (m)")
        ax[0, j].legend(frameon=False, fontsize=8)
    for k, a in enumerate(ax.flat):
        a.text(-0.1, 1.05, "abcd"[k], transform=a.transAxes, fontweight="bold")
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig_foot_trajectories.pdf"); fig.savefig(OUT / "fig_foot_trajectories.png", dpi=200)
    pd.DataFrame(rows).to_csv(OUT / "foot_trajectory_summary.csv", index=False)


def main():
    ep = load_all()
    groups = {
        "push": (["push_lateral"], ["reached_push_pct", "push_rec_pct", "push_lat_disp_m", "push_peak_lat_vel_mps",
                                    "push_heading_change_rad", "fall_pct", "forward_m"]),
        "endurance": (["E0_clean", "long_30s", "long_60s"], ["surv_pct", "fall_pct", "forward_m", "time_to_fall_s",
                                                             "track_err_mps", "abs_cross_final"]),
        "deviation": (["E0_clean", "E1_hw", "E3_combined"], ["abs_cross_final", "cross_track_rms_m", "cross_track_max_m",
                                                             "abs_heading_final", "heading_err_mean_rad"]),
        "contacts": (["E0_clean", "E1_hw", "E3_combined"], ["contact_transitions_per_s", "full_contact_ratio",
                                                            "no_contact_ratio", "stride_m", "gait_freq_hz",
                                                            "slip_share_sliding", "stance_slip_m_per_m"]),
    }
    for name, (conds, cols) in groups.items():
        ps, sm, df = summarise(ep, conds, cols)
        ps.to_csv(OUT / f"{name}_per_seed.csv", index=False)
        sm.to_csv(OUT / f"{name}_summary.csv", index=False)
        df.to_csv(OUT / f"{name}_differences.csv", index=False)
    foot_figure(ep)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
