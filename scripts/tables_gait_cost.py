#!/usr/bin/env python3
"""Gait-and-efficiency table and training-cost table (RESULTS_GUIDE.md items 7 and 8).
Gait: per-episode metrics from runs/*/eval/deterministic (via aggregate.load), per-seed means, Welch 95% CI of pi_D - pi_C.
Cost: RUN_MANIFEST.csv (completed runs), hardware.json per run, BC timing from runs/bc/bc_s*/bc_record.json.
Writes results/wp8/gait_cost/: table_gait.tex, table_cost.tex, gait_per_seed.csv, gait_differences.csv, cost_runs.csv.
  .venv/bin/python3 scripts/tables_gait_cost.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate as ag  # noqa: E402

REPO = ag.REPO
OUT = REPO / "results/wp8/gait_cost"
CONDS = [("E0_clean", "Clean"), ("E1_hw", "Hardware only"), ("E3_combined", "Combined")]
POLS = [("clean_bc", r"\(\pi_{C}\)"), ("combined_bc", r"\(\pi_{D}\)")]
# (column, label, format, scale); stride_m is derived per episode
ROWS = [("stride_m", "Stride length (m)", "{:.3f}", 1), ("gait_freq_hz", "Gait frequency (Hz)", "{:.2f}", 1),
        ("duty_factor", "Duty factor", "{:.2f}", 1), ("stance_slip_m_per_m", "Foot slip (m per m)", "{:.2f}", 1),
        ("power_w", "Mechanical power (W)", "{:.0f}", 1), ("cot", "Cost of transport", "{:.2f}", 1),
        ("roll_var", r"Roll variance (\(10^{-3}\)~rad\(^2\))", "{:.2f}", 1e3),
        ("pitch_var", r"Pitch variance (\(10^{-3}\)~rad\(^2\))", "{:.2f}", 1e3)]


def fmt_ci(d, lo, hi, f):
    s = lambda x: f.format(x).replace("-", r"\(-\)")  # noqa: E731
    txt = f"{'+' if d > 0 else ''}{s(d)} ({s(lo)} to {s(hi)})"
    return rf"\textbf{{{txt}}}" if (lo > 0 or hi < 0) else txt


def gait():
    ep, _ = ag.load("deterministic")
    ep = ep[ep.policy.isin([p for p, _ in POLS]) & ep.eval_cond.isin([c for c, _ in CONDS])].copy()
    ep["stride_m"] = ep.mean_speed_mps / ep.gait_freq_hz.replace(0, np.nan)
    keys = ["policy", "seed", "eval_cond"]
    cols = [r for r, *_ in ROWS]
    ps = ep.groupby(keys)[cols].mean().reset_index()
    nan_cot = ep.groupby(["policy", "eval_cond"]).cot.apply(lambda s: int(s.isna().sum())).to_dict()
    n_ep = ep.groupby(["policy", "eval_cond"]).size().to_dict()
    ps.to_csv(OUT / "gait_per_seed.csv", index=False)

    diffs, lines = [], []
    head = " & ".join(f"{n}" for _, n in CONDS)
    lines += [r"\begin{table}[htbp]", r"\centering",
              r"\caption{Gait and efficiency of the clean policy \(\pi_{C}\) and the degraded policy \(\pi_{D}\), both started from BC, on flat ground. "
              r"Values are the mean \(\pm\) SD across 3 training seeds, each the mean of 20 episodes of 10~s. The last column is \(\pi_{D}-\pi_{C}\) in the combined condition with its 95\% Welch interval; bold marks an interval that excludes zero. "
              r"Stride length is forward speed divided by gait frequency. Foot slip is the sliding distance of the feet in contact per meter walked. "
              r"Cost of transport and foot slip are left blank for episodes under 0.5~m (COTNOTE). All results are from simulation.}",
              r"\label{tab:gait}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\linewidth}{!}{%",
              r"\begin{tabular}{l" + "cc" * len(CONDS) + "c}", r"\toprule",
              " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for _, n in CONDS) + r" & Difference, combined \\",
              "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(CONDS))),
              "Measure & " + " & ".join(p for _ in CONDS for _, p in POLS) + r" & \(\pi_{D}-\pi_{C}\) \\", r"\midrule"]
    for col, label, f, k in ROWS:
        cells = []
        for ec, _ in CONDS:
            for p, _ in POLS:
                v = k * ps[(ps.policy == p) & (ps.eval_cond == ec)][col].dropna().to_numpy()
                cells.append(f"{f.format(v.mean())} \\(\\pm\\) {f.format(v.std(ddof=1))}" if len(v) else "--")
        for ec, en in CONDS:
            a = k * ps[(ps.policy == "combined_bc") & (ps.eval_cond == ec)][col].dropna().to_numpy()
            b = k * ps[(ps.policy == "clean_bc") & (ps.eval_cond == ec)][col].dropna().to_numpy()
            d, lo, hi, _ = ag.welch(a, b)
            diffs.append(dict(metric=col, eval_cond=ec, pi_D=a.mean(), pi_C=b.mean(), diff=d, lo=lo, hi=hi, n_D=len(a), n_C=len(b)))
        d = diffs[-1]
        lines.append(f"{label} & " + " & ".join(cells) + f" & {fmt_ci(d['diff'], d['lo'], d['hi'], f)} \\\\")
    note = "; ".join(f"{n}: {nan_cot.get(('clean_bc', ec), 0)} of {n_ep.get(('clean_bc', ec), 0)} \\(\\pi_{{C}}\\) and "
                     f"{nan_cot.get(('combined_bc', ec), 0)} of {n_ep.get(('combined_bc', ec), 0)} \\(\\pi_{{D}}\\) episodes"
                     for ec, n in CONDS)
    lines[2] = lines[2].replace("COTNOTE", "left out: " + note)
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    (OUT / "table_gait.tex").write_text("\n".join(lines) + "\n")
    pd.DataFrame(diffs).to_csv(OUT / "gait_differences.csv", index=False)


def cost():
    m = pd.read_csv(REPO / "RUN_MANIFEST.csv")
    m = m[m.status == "completed"].copy()
    cpu = {}
    for _, r in m.iterrows():
        hw = REPO / "runs" / r.run_id / "hardware.json"
        if hw.exists():
            h = json.loads(hw.read_text())
            cpu[r.machine_id] = f"{h['cpu'].replace('13th Gen Intel(R) Core(TM)', 'Intel Core')}, {h['physical_cores']} cores, {h['ram_gb']:.0f} GB" + (", WSL2" if "WSL" in h.get("os", "") else "")
    m["machine"] = m.machine_id.map(cpu)
    m["hours"] = m.wall_s / 3600
    m["tier1"] = m.run_id.str.match(r"^(clean|combined)_(bc|scratch)_s\d")
    m[["run_id", "machine", "steps", "wall_s", "hours", "steps_per_s", "segments", "interruptions", "tier1"]].to_csv(OUT / "cost_runs.csv", index=False)
    bc = []
    for s in (1, 2, 3):
        r = json.loads((REPO / f"runs/bc/bc_s{s}/bc_record.json").read_text())
        bc.append((r["collection"]["wall_s"], r["training"].get("wall_s") or r["training"].get("elapsed_s")))
    bt = [b for b in m.bc_stage_s.dropna()]
    rows = []
    for (mach, grp) in m.groupby("machine"):
        g = grp
        rows.append(f"{mach} & {len(g)} & {g.steps.iloc[0] / 1e6:.1f}M & {g.hours.mean():.1f} ({g.hours.min():.1f}--{g.hours.max():.1f}) & "
                    f"{g.steps_per_s.mean():.0f} ({g.steps_per_s.min():.0f}--{g.steps_per_s.max():.0f}) \\\\")
    coll = [c for c, _ in bc]
    lines = [r"\begin{table}[htbp]", r"\centering",
             r"\caption{Training cost on consumer CPUs, no GPU. Each run trains one simulated robot in one Webots instance for 2.5 million steps; "
             r"several runs shared a machine at the same time (up to four on the Mac and up to six on the Intel PC), so wall time depends on load and is an upper bound for a run on its own. "
             rf"Hours and steps per second are the mean (range) across runs. Behavior cloning is listed separately: collecting the 10{{,}}000 demonstration steps took {min(coll):.0f}--{max(coll):.0f}~s and training the BC network {min(bt):.1f}--{max(bt):.1f}~s on the Mac per seed. "
             rf"{len(m)} completed runs. For the six seed-3 runs of the single-fault, hardware-only and friction-only policies, the first training segment ended without a clean exit and was resumed from its last checkpoint; their time is the logged training time of both segments, excluding the pause between them.}}",
             r"\label{tab:cost}", r"\footnotesize",
             r"\begin{tabular}{p{5.2cm}cccc}", r"\toprule",
             r"Machine & Runs & Steps & Hours per run & Steps per second \\", r"\midrule", *rows,
             r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "table_cost.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    gait()
    cost()
    print("wrote", OUT)
