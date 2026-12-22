#!/usr/bin/env python3
"""WP8 aggregation and figures over every evaluated training run.

Reads runs/<cond>_<init>_s<seed>_<date>/eval/<actions>/<eval_cond>/episodes.csv (and runs/bc/bc_s<seed>/... as bc_only) and writes results/wp8/<actions>/:
  per_seed.csv        episode -> per-seed mean (one row per run x eval condition)
  summary.csv         across seeds: n, mean, SD, 95% t-CI (n-1 df), per-seed values
  pairwise.csv        Welch 95% CI for differences; bootstrap-over-seeds 95% CI for % gain (no p-values, so no Holm)
  attribution.csv     gain over clean, single-factor share, marginal (leave-one-out) contribution, sum-of-singles check
  representative.csv  median-distance episode per policy x condition, plus one matched episode seed per condition
  fig_*.png           tier-1 policies across conditions, friction sweep, attribution
Policies with fewer seeds than the most-seeded policy are flagged (n column); n = 1 gives no CI.

  .venv/bin/python3 scripts/aggregate.py [--actions deterministic]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SUITE = json.loads((REPO / "configs" / "eval_suite.json").read_text())
TERRAIN_HW = json.loads((REPO / "configs" / "eval_suite_terrain_hw.json").read_text())  # supplement, OI-43
EVAL_CONDS = [*SUITE["conditions"], *TERRAIN_HW["conditions"]]
METRICS = ["survival", "completed", "forward_m", "mean_speed_mps", "cross_track_rms_m", "track_err_mps",
           "cot", "power_w", "stance_slip_m_per_m", "duty_factor", "gait_freq_hz", "roll_var", "pitch_var", "time_to_fall_s"]
HEADLINE = ["forward_m", "track_err_mps", "survival", "completed", "cot", "stance_slip_m_per_m"]
LOWER_IS_BETTER = {"track_err_mps", "cot", "stance_slip_m_per_m"}  # a negative difference/gain is an improvement
PCT_MIN_BASE = {"forward_m": 0.5}  # no % gain on a near-zero baseline
N_EPISODES = int(SUITE["episodes"])  # BC-only was run with 50; the first 20 seeds are the suite's
CORE = ["clean_bc", "clean_scratch", "combined_bc", "combined_scratch"]
FACTORS = ["T", "L", "N", "B"]
SINGLES = FACTORS + ["fric_only"]
COLORS = {"clean_bc": "#257de0", "clean_scratch": "#f47230", "combined_bc": "#00b894", "combined_scratch": "#f2a600", "bc_only": "#777777"}
MARKERS = {"clean_bc": "o", "clean_scratch": "s", "combined_bc": "^", "combined_scratch": "D", "bc_only": "v"}
N_BOOT = 10000

# two-sided 95% t quantiles, df 1..30; fractional (Welch) df interpolated linearly; df > 30 -> 1.96-ish
_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t975(df: float) -> float:
    if not np.isfinite(df) or df < 1:
        return float("nan")
    if df >= 30:
        return 2.042 if df < 40 else 1.96 + 2.4 / df
    lo = int(math.floor(df)); hi = min(lo + 1, 30); w = df - lo
    return _T975[lo - 1] * (1 - w) + _T975[hi - 1] * w


def load(actions: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    eps, found = [], []
    for d in sorted((REPO / "runs").iterdir()):
        parts = d.name.rsplit("_", 3)
        if len(parts) == 4 and parts[2].startswith("s"):
            found.append((d, parts[0], parts[1], parts[2], f"{parts[0]}_{parts[1]}"))
    for d in sorted((REPO / "runs" / "bc").glob("bc_s[0-9]*")):  # BC before any PPO
        found.append((d, "bc_only", "bc", d.name.split("_")[1], "bc_only"))
    for d, cond, init, seed, policy in found:
        for ec in EVAL_CONDS:
            f = d / "eval" / actions / ec / "episodes.csv"
            if not f.exists():
                continue
            e = pd.read_csv(f).head(N_EPISODES)
            e.insert(0, "eval_cond", ec); e.insert(0, "seed", int(seed[1:])); e.insert(0, "init", init)
            e.insert(0, "train_cond", cond); e.insert(0, "policy", policy); e.insert(0, "run_id", d.name)
            eps.append(e)
    if not eps:
        raise SystemExit("no evaluation results found")
    ep = pd.concat(eps, ignore_index=True)
    keys = ["run_id", "policy", "train_cond", "init", "seed", "eval_cond"]
    ps = ep.groupby(keys)[METRICS].mean().reset_index()  # NaN-skipping mean (cot, time_to_fall)
    ps["episodes"] = ep.groupby(keys).size().values
    return ep, ps


def summarise(ps: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (pol, ec), g in ps.groupby(["policy", "eval_cond"]):
        for m in METRICS:
            v = g.sort_values("seed")[m].dropna().to_numpy()
            n = len(v); mu = v.mean() if n else np.nan
            sd = v.std(ddof=1) if n > 1 else np.nan
            h = t975(n - 1) * sd / math.sqrt(n) if n > 1 else np.nan
            rows.append(dict(policy=pol, eval_cond=ec, metric=m, n=n, mean=mu, sd=sd, ci_lo=mu - h, ci_hi=mu + h,
                             seeds=" ".join(str(s) for s in g.sort_values("seed").seed),
                             per_seed=" ".join(f"{x:.4g}" for x in v)))
    return pd.DataFrame(rows)


def welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    d = a.mean() - b.mean()
    if len(a) < 2 or len(b) < 2:
        return d, np.nan, np.nan, np.nan
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    if se == 0:
        return d, d, d, np.inf
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = t975(df) * se
    return d, d - h, d + h, df


def boot_pct(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[float, float, float]:
    if b.mean() == 0:
        return np.nan, np.nan, np.nan
    pct = 100 * (a.mean() - b.mean()) / abs(b.mean())
    if len(a) < 2 or len(b) < 2:
        return pct, np.nan, np.nan
    ra = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1)
    rb = b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
    ok = rb != 0
    bp = 100 * (ra[ok] - rb[ok]) / np.abs(rb[ok])
    return pct, *np.percentile(bp, [2.5, 97.5])


def pairs(policies: set[str]) -> list[tuple[str, str]]:
    want = [("combined_bc", "clean_bc"), ("combined_scratch", "clean_scratch"),
            ("clean_bc", "clean_scratch"), ("combined_bc", "combined_scratch"),
            ("clean_bc", "bc_only"), ("combined_bc", "bc_only")]
    want += [(f"{c}_bc", "clean_bc") for c in ["hw_only", "fric_only", *FACTORS, *(f"no_{f}" for f in FACTORS)]]
    want += [(f"{c}_bc", "combined_bc") for c in ["hw_only", "fric_only", *(f"no_{f}" for f in FACTORS)]]
    return [(a, b) for a, b in want if a in policies and b in policies]


def pairwise(ps: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for a, b in pairs(set(ps.policy)):
        for ec in EVAL_CONDS:
            ga = ps[(ps.policy == a) & (ps.eval_cond == ec)]; gb = ps[(ps.policy == b) & (ps.eval_cond == ec)]
            if ga.empty or gb.empty:
                continue
            for m in HEADLINE:
                va, vb = ga[m].dropna().to_numpy(), gb[m].dropna().to_numpy()
                if not len(va) or not len(vb):
                    continue
                d, lo, hi, df = welch(va, vb)
                pct, plo, phi = boot_pct(va, vb, rng) if abs(vb.mean()) >= PCT_MIN_BASE.get(m, 0) else (np.nan,) * 3
                rows.append(dict(a=a, b=b, eval_cond=ec, metric=m, better="lower" if m in LOWER_IS_BETTER else "higher", n_a=len(va), n_b=len(vb), mean_a=va.mean(),
                                 mean_b=vb.mean(), diff=d, welch_lo=lo, welch_hi=hi, welch_df=df,
                                 pct_gain=pct, boot_pct_lo=plo, boot_pct_hi=phi,
                                 ci_excludes_0=bool(np.isfinite(lo) and (lo > 0 or hi < 0))))
    return pd.DataFrame(rows)


def attribution(sm: pd.DataFrame) -> pd.DataFrame:
    """Gains are on seed means, BC init. gain(X) = M(X_bc) - M(clean_bc)."""
    mean = sm.set_index(["policy", "eval_cond", "metric"])["mean"]
    nn = sm.set_index(["policy", "eval_cond", "metric"])["n"]
    rows = []
    for ec in EVAL_CONDS:
        for m in HEADLINE:
            def g(c):
                k0, k = ("clean_bc", ec, m), (f"{c}_bc", ec, m)
                return mean[k] - mean[k0] if k in mean.index and k0 in mean.index else np.nan
            def n(c):
                k = (f"{c}_bc", ec, m)
                return int(nn[k]) if k in nn.index else 0
            gc, gh = g("combined"), g("hw_only")
            for c in ["combined", "hw_only", "fric_only", *FACTORS, *(f"no_{f}" for f in FACTORS)]:
                gx = g(c)
                if not np.isfinite(gx):
                    continue
                r = dict(eval_cond=ec, metric=m, better="lower" if m in LOWER_IS_BETTER else "higher", train_cond=c, n=n(c), gain_over_clean=gx,
                         share_of_combined=gx / gc if c in SINGLES and gc else np.nan)
                if c.startswith("no_"):
                    r["marginal_contribution"] = gc - gx  # what removing the factor costs
                rows.append(r)
            s_all = sum(g(c) for c in SINGLES); s_hw = sum(g(c) for c in FACTORS)
            rows.append(dict(eval_cond=ec, metric=m, train_cond="SUM(T,L,N,B,fric_only) vs combined",
                             gain_over_clean=s_all, combined_gain=gc, sum_minus_combined=s_all - gc))
            rows.append(dict(eval_cond=ec, metric=m, train_cond="SUM(T,L,N,B) vs hw_only",
                             gain_over_clean=s_hw, combined_gain=gh, sum_minus_combined=s_hw - gh))
    return pd.DataFrame(rows)


def representative(ep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ec, ge in ep.groupby("eval_cond"):
        ref = ge[ge.policy == "clean_bc"] if (ge.policy == "clean_bc").any() else ge
        by_seed = ref.groupby("episode_seed").forward_m.mean()
        matched = int((by_seed - by_seed.median()).abs().idxmin())
        for pol, gp in ge.groupby("policy"):
            med = gp.forward_m.median()
            i = (gp.forward_m - med).abs().idxmin()
            rows.append(dict(eval_cond=ec, policy=pol, median_run=gp.at[i, "run_id"], median_episode_seed=int(gp.at[i, "episode_seed"]),
                             median_forward_m=gp.at[i, "forward_m"], matched_episode_seed=matched,
                             matched_forward_m_by_run=" ".join(f"{r}:{v:.2f}" for r, v in
                                                               gp[gp.episode_seed == matched][["run_id", "forward_m"]].itertuples(index=False))))
    return pd.DataFrame(rows)


def figures(sm: pd.DataFrame, at: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})
    core = [p for p in ["bc_only", *CORE] if p in set(sm.policy)]
    conds = [c for c in EVAL_CONDS if c in set(sm.eval_cond)]

    def errbar(ax, pol, xs, conds_, m, off):
        s = sm[(sm.policy == pol) & (sm.metric == m)].set_index("eval_cond")
        y = [s["mean"].get(c, np.nan) for c in conds_]
        lo = [s["ci_lo"].get(c, np.nan) for c in conds_]; hi = [s["ci_hi"].get(c, np.nan) for c in conds_]
        yerr = np.array([[yy - l if np.isfinite(l) else 0 for yy, l in zip(y, lo)],
                         [h - yy if np.isfinite(h) else 0 for yy, h in zip(y, hi)]])
        n = int(s["n"].min()) if len(s) else 0
        ax.errorbar(np.asarray(xs) + off, y, yerr=yerr, fmt=MARKERS[pol], ms=5, lw=1.2, capsize=2,
                    color=COLORS[pol], label=f"{pol} (n={n})")

    for m, lab in [("forward_m", "Forward distance (m)"), ("track_err_mps", "Velocity tracking error (m/s)"), ("survival", "Survival (fraction of episodes)"),
                   ("completed", "Completion rate")]:
        fig, ax = plt.subplots(figsize=(9, 3.2))
        x = np.arange(len(conds))
        for i, p in enumerate(core):
            errbar(ax, p, x, conds, m, (i - (len(core) - 1) / 2) * 0.15)
        ax.set_xticks(x, conds, rotation=35, ha="right"); ax.set_ylabel(lab)
        ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
        ax.set_title(f"Mean over training seeds, 95% t-CI; {SUITE['episodes']} episodes per seed", fontsize=8, color="#666666", loc="left", y=1.12)
        fig.tight_layout(); fig.savefig(out / f"fig_core_{m}.png", dpi=200); plt.close(fig)

    fr = [c for c in ["E0_clean", "E2_fric_0.6", "E2_fric_0.4", "E2_fric_0.2", "E2_fric_0.1"] if c in conds]
    if len(fr) > 1:
        mu = [0.8 if c == "E0_clean" else float(c.split("_")[-1]) for c in fr]
        fig, axs = plt.subplots(1, 2, figsize=(8, 3))
        for ax, m, lab in [(axs[0], "forward_m", "Forward distance (m)"), (axs[1], "survival", "Survival")]:
            for p in core + (["fric_only_bc"] if "fric_only_bc" in set(sm.policy) else []):
                s = sm[(sm.policy == p) & (sm.metric == m)].set_index("eval_cond")
                y = np.array([s["mean"].get(c, np.nan) for c in fr])
                lo = np.array([s["ci_lo"].get(c, np.nan) for c in fr]); hi = np.array([s["ci_hi"].get(c, np.nan) for c in fr])
                col = COLORS.get(p, "#6a4ce2")
                ax.plot(mu, y, marker=MARKERS.get(p, "v"), ms=5, lw=2, color=col, label=p)
                if np.isfinite(lo).all():
                    ax.fill_between(mu, lo, hi, color=col, alpha=0.12, lw=0)
            ax.set_xlabel("Ground friction coefficient μ"); ax.set_ylabel(lab); ax.invert_xaxis()
        axs[0].legend(frameon=False, fontsize=7)
        fig.tight_layout(); fig.savefig(out / "fig_friction_sweep.png", dpi=200); plt.close(fig)

    for ec in ["E3_combined", "E1_hw", "E0_clean"]:
        a = at[(at.eval_cond == ec) & (at.metric == "forward_m") & at.n.notna() & (at.n > 0)]
        if a.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 3))
        y = np.arange(len(a))
        ax.barh(y, a.gain_over_clean, color="#257de0", height=0.6)
        ax.axvline(0, color="#666666", lw=0.8)
        ax.set_yticks(y, [f"{c} (n={int(n)})" for c, n in zip(a.train_cond, a.n)]); ax.invert_yaxis()
        ax.set_xlabel(f"Gain in forward distance over clean BC policy on {ec} (m)")
        fig.tight_layout(); fig.savefig(out / f"fig_attribution_{ec}.png", dpi=200); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--actions", default="deterministic")
    ap.add_argument("--out", type=Path, help="output folder (default results/wp8/<actions>)")
    a = ap.parse_args()
    out = a.out or REPO / "results" / "wp8" / a.actions
    out.mkdir(parents=True, exist_ok=True)
    ep, ps = load(a.actions)
    sm = summarise(ps)
    pw = pairwise(ps)
    at = attribution(sm)
    rep = representative(ep)
    for name, df in [("per_seed", ps), ("summary", sm), ("pairwise", pw), ("attribution", at), ("representative", rep)]:
        df.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    figures(sm, at, out)
    cov = ps.groupby("policy").agg(seeds=("seed", lambda s: " ".join(map(str, sorted(set(s))))), eval_conds=("eval_cond", "nunique"))
    print(cov.to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
