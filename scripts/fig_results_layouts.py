#!/usr/bin/env python3
"""Layout sketches for RESULTS_GUIDE.md. All values are INVENTED to show the chart types; never use as results.
  .venv/bin/python3 scripts/fig_results_layouts.py <out.png>"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left"})
B, O, G = "#2A66AD", "#C9541A", "#777777"
rng = np.random.default_rng(1)
fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))


def seeds(ax, x, m, sd, c, filled=True):
    v = m + sd * np.array([-1, 0.1, 0.9])
    ax.plot(x + np.array([-.05, 0, .05]), v, "o", ms=4, mfc=c if filled else "white", mec=c, alpha=.8, ls="")
    ax.plot([x - .13, x + .13], [v.mean()] * 2, color=c, lw=2)
    return v.mean()


a = axs[0, 0]; a.set_title("A  Main result (H1)")
for c, lab, ms in ((B, "clean policy", (8, 6.5, 4)), (O, "degraded policy", (7, 6.7, 6))):
    y = [seeds(a, i, m, .4, c) for i, m in enumerate(ms)]; a.plot(range(3), y, color=c, lw=1, label=lab)
a.set_xticks(range(3), ["clean", "hardware\nonly", "combined"]); a.set_ylabel("forward distance (m)"); a.set_ylim(0, 10); a.legend(frameon=False, loc="lower left")

a = axs[0, 1]; a.set_title("B  Friction sweep")
mu = np.array([.8, .6, .4, .2, .1])
for c, y in ((B, np.array([8, 7.6, 6, 3, 1])), (O, np.array([7, 7, 6.8, 5.5, 3]))):
    a.plot(mu, y, "o-", color=c, ms=4); a.fill_between(mu, y - .6, y + .6, color=c, alpha=.15, lw=0)
a.axvspan(.2, .82, color=O, alpha=.07, lw=0); a.text(.5, 9.2, "range used to train\ndegraded policy", ha="center", va="center", color=O, fontsize=7)
a.invert_xaxis(); a.set_ylim(0, 10); a.set_xlabel("ground friction (slippery to the right)"); a.set_ylabel("forward distance (m)")

a = axs[0, 2]; a.set_title("C  Terrains, degraded hardware (H2)")
for i, (x, y) in enumerate(((5, 6), (4, 5.2), (3, 4.5))):
    seeds(a, i - .17, x, .4, B); seeds(a, i + .17, y, .4, O)
a.set_xticks(range(3), ["laterite\n(friction in range)", "debris\n(new shape)", "uneven\n(new shape)"]); a.set_ylim(0, 10); a.set_ylabel("forward distance (m)")

a = axs[1, 0]; a.set_title("D  Does copying a walk help? (H3)")
t = np.linspace(0, 2.5, 60)
for c, k, ls, lab in ((B, 2.2, "-", "BC then PPO"), (B, 1.0, "--", "PPO from scratch")):
    m = 9 * (1 - np.exp(-k * t - (.4 if ls == "-" else 0)))
    for s in range(3):
        a.plot(t, m + rng.normal(0, .5) + .25 * np.convolve(rng.normal(size=60), np.ones(6) / 3, "same"), color=c, lw=.6, alpha=.45, ls=ls)
    a.plot(t, m, color=c, lw=2, ls=ls, label=lab)
a.set_xlabel("PPO steps (millions)"); a.set_ylabel("distance per training\nepisode (m)"); a.legend(frameon=False, loc="lower right")

a = axs[1, 1]; a.set_title("E  Contribution of each fault")
n = ["torque", "latency", "noise", "bias", "friction"]
for i, (u, w) in enumerate(((.9, .7), (.5, .6), (.2, .1), (-.1, .2), (1.0, .8))):
    a.plot([u - .5, u + .5], [i - .14] * 2, color=G, lw=1); a.plot(u, i - .14, "o", color=O, ms=5, label="trained alone" if i == 0 else None)
    a.plot([w - .5, w + .5], [i + .14] * 2, color=G, lw=1); a.plot(w, i + .14, "D", mfc="white", mec=O, ms=5, label="lost when left out" if i == 0 else None)
a.axvline(0, color="k", lw=.8); a.set_yticks(range(5), n); a.invert_yaxis(); a.set_xlabel("change in forward distance (m), 95% interval"); a.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(.5, .98), ncol=2); a.set_title("E  Contribution of each fault", pad=20)

a = axs[1, 2]; a.set_title("F  Footfall pattern (same episode)")
for j, (c, p, off) in enumerate(((B, .5, 5), (O, .42, 0))):
    for k, leg in enumerate(("front left", "front right", "rear left", "rear right")):
        ph = 0 if k in (0, 3) else p / 2
        a.broken_barh([(x + ph, p * .58) for x in np.arange(0, 2, p)], (off + 3 - k, .7), color=c)
a.set_yticks([off + 3 - k + .35 for off in (5, 0) for k in range(4)], ["FL", "FR", "RL", "RR"] * 2); a.set_xlim(0, 2); a.set_xlabel("time (s); bar = foot on the ground")
fig.suptitle("LAYOUT SKETCHES ONLY: every value is invented", color="#B00020", fontweight="bold", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(sys.argv[1], dpi=150)
