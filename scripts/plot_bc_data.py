"""Plot a window of a WP5 BC dataset: reference vs executed action, pushes, body attitude,
gyro and foot contacts. Usage: .venv/bin/python scripts/plot_bc_data.py [seed] [start] [length]
Writes runs/bc/bc_s<seed>/bc_data_overview.png."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
S = [  # default categorical slots, fixed order (dataviz palette)
    "#257de0", "#f47230", "#00b894", "#f2a600"]
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
start = int(sys.argv[2]) if len(sys.argv) > 2 else 0
length = int(sys.argv[3]) if len(sys.argv) > 3 else 300
out_dir = REPO / f"runs/bc/bc_s{seed}"
d = np.load(out_dir / "trajectory_data.npz")
labels = [str(x) for x in d["obs_labels"]]
sl = slice(start, start + length)
obs, ref, exe = d["observations"][sl], d["actions"][sl], d["executed_actions"][sl]
push, ep = d["push_magnitude_n"][sl], d["episode_id"][sl]
t = np.arange(len(obs)) * 0.032
col = {n: i for i, n in enumerate(labels)}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TXT2, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(6, 1, figsize=(11, 12.5), sharex=True,
                       gridspec_kw={"height_ratios": [1.2, 1.2, 0.6, 1, 1, 0.9]})


def shade(a):
    for i in np.nonzero(push > 0)[0]:
        a.axvspan(t[i] - 0.016, t[i] + 0.016, color="#d9d9d9", lw=0, zorder=0)
    a.grid(axis="y", color=GRID, lw=0.8)


for k, (j, name) in enumerate([(5, "FR calf"), (4, "FR thigh")]):
    a = ax[k]
    a.plot(t, ref[:, j], color=S[0], lw=2, label="reference (cloning target)")
    a.plot(t, exe[:, j], color=S[1], lw=2, ls="--", label="executed (after clip)")
    a.set_ylabel(f"{name}\naction (normalised)")
    a.legend(loc="lower right", bbox_to_anchor=(1, 0.98), frameon=False, ncol=2)
    shade(a)
ax[0].set_title(f"BC dataset, seed {seed}: recorded steps {start}–{start + length - 1} "
                f"(episode {', '.join(map(str, np.unique(ep)))}); grey bands = push steps",
                loc="left", color=TXT, fontsize=10)

a = ax[2]
a.vlines(t, 0, push, color=S[0], lw=2)
a.set_ylabel("push force\n(N, forward)")
a.set_ylim(0, 14)
shade(a)

for a, names, unit in ((ax[3], ["roll", "pitch"], "rad"), (ax[4], ["gyro_x", "gyro_y", "gyro_z"], "rad/s")):
    for i, n in enumerate(names):
        a.plot(t, obs[:, col[n]], color=S[i], lw=2, label=n)
    a.set_ylabel(unit)
    a.legend(loc="lower right", bbox_to_anchor=(1, 0.98), frameon=False, ncol=3)
    shade(a)

a = ax[5]
feet = ["FL_contact", "FR_contact", "RL_contact", "RR_contact"]
for i, n in enumerate(feet):
    on = obs[:, col[n]] > 0.5
    a.fill_between(t, i + 0.1, i + 0.9, where=on, step="mid", color=S[0], lw=0)
a.set_yticks(np.arange(4) + 0.5, [f[:2] for f in feet])
a.set_ylabel("foot contact\n(blue = down)")
a.set_xlabel("time (s), 32 ms per step")
for a in ax:
    a.margins(x=0)
fig.tight_layout()
path = out_dir / "bc_data_overview.png"
fig.savefig(path, dpi=130, facecolor="white")
print(path)
