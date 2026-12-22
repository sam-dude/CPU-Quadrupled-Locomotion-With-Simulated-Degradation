#!/usr/bin/env python3
"""Overview figure of the paper (idea, training, testing). Vector PDF at true print size (160 mm wide).
Robot poses come from the BC expert's own trot (bc_pipeline.get_unitree_trot_reference).
  .venv/bin/python3 scripts/fig_overview.py <out.pdf>      (also writes a .png preview)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.pipelines.bc_pipeline import get_unitree_trot_reference  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "pdf.fonttype": 42,
                     "mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial"})
W, H, Y0 = 160, 111.5, 9.5
INK, GREY, PANEL, LINE = "#222222", "#666666", "#F1F1F0", "#B5B5B2"
BLUE, BLUE_T, ORG, ORG_T = "#2A66AD", "#E3ECF7", "#C9541A", "#FBE9DE"
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(Y0, Y0 + H); ax.axis("off")


def text(x, y, s, size=7, color=INK, ha="center", va="center", **k):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, linespacing=1.15, zorder=k.pop("zorder", 9), **k)


def box(x, y, w, h, fc="white", ec=LINE, r=1.5, lw=0.7, z=1, ls="-"):
    ax.add_patch(FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r}", fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def arrow(a, b, color=INK, lw=1.1, ls="-", rad=0.0, z=6):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, ls=ls, shrinkA=0,
                                 shrinkB=0, connectionstyle=f"arc3,rad={rad}", zorder=z))


def robot(x, y, s, t, color, slope=0.0):
    """Side view, feet on y. s = mm per metre, t = time in the trot (s)."""
    q = get_unitree_trot_reference(t).reshape(4, 3)          # FL FR RL RR
    l1 = l2 = 0.213
    hip_x = (0.188, 0.188, -0.188, -0.188)
    feet, legs = [], []
    for k in range(4):
        th, ca = q[k, 1], q[k, 2]
        knee = np.array([hip_x[k] - l1 * np.sin(th), -l1 * np.cos(th)])
        foot = knee + [-l2 * np.sin(th + ca), -l2 * np.cos(th + ca)]
        legs.append(((hip_x[k], 0.0), knee, foot)); feet.append(foot[1])
    c, sn = np.cos(slope), np.sin(slope)
    base = -min(feet)
    P = lambda p: (x + s * (p[0] * c - (p[1] + base) * sn), y + s * (p[0] * sn + (p[1] + base) * c))  # noqa: E731
    for k in (1, 3, 0, 2):                                   # far legs first
        near = k in (0, 2)
        pts = np.array([P(p) for p in legs[k]])
        ax.plot(pts[:, 0], pts[:, 1], color=color if near else "#A9A9A6", lw=s * 0.085, solid_capstyle="round",
                solid_joinstyle="round", zorder=5 if near else 3)
    body = [(-0.25, -0.045), (0.25, -0.045), (0.27, 0.03), (0.22, 0.075), (-0.23, 0.075), (-0.27, 0.03)]
    ax.add_patch(Polygon([P(p) for p in body], fc=color, ec=color, lw=1.0, joinstyle="round", zorder=4))
    head = [(0.25, 0.0), (0.36, 0.005), (0.38, 0.05), (0.34, 0.10), (0.24, 0.10)]
    ax.add_patch(Polygon([P(p) for p in head], fc=color, ec=color, lw=1.0, joinstyle="round", zorder=4))
    ax.add_patch(Circle(P((0.335, 0.06)), s * 0.016, fc="white", ec="none", zorder=6))


def network(x, y, w, h, color):
    cols = [(3, 0.0), (4, 0.5), (4, 1.0)]
    nodes = [[(x - w / 2 + f * w, y + (i - (n - 1) / 2) * h / 3.4) for i in range(n)] for n, f in cols]
    for a, b in zip(nodes, nodes[1:]):
        for p in a:
            for q in b:
                ax.plot(*zip(p, q), color=color, lw=0.35, alpha=0.6, zorder=4)
    for c in nodes:
        for p in c:
            ax.add_patch(Circle(p, 0.85, fc="white", ec=color, lw=0.9, zorder=5))


def step(n, x, y, s):
    ax.add_patch(Circle((x, y), 2.3, fc=INK, ec="none", zorder=8)); text(x, y - 0.1, str(n), 7.5, "white", weight="bold")
    text(x + 3.8, y, s, 8, ha="left", weight="bold")


def ground(x0, x1, y, color="#8A7A6A"):
    ax.plot([x0, x1], [y, y], color=color, lw=1.2, zorder=2, solid_capstyle="round")


def toggle(x, y, on=True):
    ax.add_patch(FancyBboxPatch((x - 1.2, y), 2.4, 0.01, boxstyle="round,pad=1.05", fc=ORG if on else "#C9C9C6", ec="none", zorder=6))
    ax.add_patch(Circle((x + (1.2 if on else -1.2), y), 0.8, fc="white", ec="none", zorder=7))


# ---------------------------------------------------------------- A: training
box(1, 50, 158, 70, PANEL, "none")
text(4, 116, "a   Training", 9.5, ha="left", weight="bold")

box(4, 53, 43, 57)
step(1, 8, 106, "Copy a scripted walk")
ground(6.5, 44.5, 87.5)
for i, t in enumerate((0.03, 0.14, 0.25)):
    robot(12.5 + i * 13, 87.5, 15.5, t, ["#9A9A97", "#6F6F6C", INK][i])
text(25.5, 100.3, "scripted trot (demonstrations)", 7, GREY)
arrow((25.5, 85.5), (25.5, 79.8))
network(25.5, 72.5, 15, 11, INK)
text(25.5, 63.7, "behavior cloning", 7.5, weight="bold")
text(25.5, 57.4, "Also trained without this step,\nto test whether it helps", 7, GREY)

arrow((47.4, 81.5), (52.6, 81.5), lw=1.8)
box(53, 53, 103, 57)
step(2, 57, 106, "Improve by trial and error (PPO)")


def lane(y, h, color, tint, name, label, tr):
    box(55, y, 99, h, tint, "none", r=1.2, z=2)
    yc = y + h / 2
    network(64, yc + 2.7, 10, 8.5, color)
    text(64, yc - 5.3, name, 7.5, color, weight="bold")
    robot(93, yc - 4.0, 18, tr, color); ground(84, 102, yc - 4.4)
    arrow((71, yc + 5.0), (84, yc + 5.0), color)
    text(77.5, yc + 7.0, "joint targets", 6.5, color)
    arrow((83, yc - 1.0), (71, yc - 1.0), color, ls=(0, (3, 1.6)))
    text(77, yc - 4.0, "sensors,\nreward", 6.5, color)
    text(106, y + h - 2.8, label, 7.5, color, ha="left", weight="bold")
    return yc


yc = lane(84.5, 18, BLUE, BLUE_T, "clean\npolicy " r"$\pi_C$", "Normal hardware", 0.14)
text(106, yc - 0.5, "full motor strength, no delay,\nexact sensors, normal friction", 7, ha="left")
yd = lane(55, 28, ORG, ORG_T, "degraded\npolicy " r"$\pi_D$", "Low-cost hardware faults", 0.14)

xs = 109 + np.arange(5) * 9.7
yi = 73.2
# weak motor: battery-like gauge at 70 %
ax.add_patch(Circle((xs[0], yi), 2.9, fc="white", ec=ORG, lw=1, zorder=5))
ax.add_patch(Polygon([(xs[0], yi)] + [(xs[0] + 2.9 * np.sin(a), yi + 2.9 * np.cos(a)) for a in np.linspace(0, 2 * np.pi * 0.7, 40)], fc=ORG, ec="none", alpha=0.55, zorder=6))
text(xs[0], yi, "M", 7, weight="bold")
# delay: clock
ax.add_patch(Circle((xs[1], yi), 2.9, fc="white", ec=ORG, lw=1, zorder=5))
ax.plot([xs[1], xs[1], xs[1] + 1.5], [yi + 2.0, yi, yi - 0.8], color=ORG, lw=1.1, zorder=6, solid_capstyle="round")
# noise: jagged trace
rng = np.random.default_rng(4); u = np.linspace(-3.4, 3.4, 26)
ax.plot(xs[2] + u, yi + 1.3 * np.sin(u * 0.95), color=GREY, lw=0.7, ls=(0, (2, 1)), zorder=5)
ax.plot(xs[2] + u, yi + 1.3 * np.sin(u * 0.95) + rng.normal(0, 0.75, u.size), color=ORG, lw=0.9, zorder=6)
# bias: constant offset between true and measured line
ax.plot(xs[3] + u, yi - 1.3 + 0.7 * np.sin(u * 0.95), color=GREY, lw=0.7, ls=(0, (2, 1)), zorder=5)
ax.plot(xs[3] + u, yi + 1.5 + 0.7 * np.sin(u * 0.95), color=ORG, lw=1.0, zorder=6)
arrow((xs[3], yi - 1.1), (xs[3], yi + 1.3), ORG, lw=0.6)
# friction: foot sliding
ground(xs[4] - 3.4, xs[4] + 3.4, yi - 2.4)
ax.plot([xs[4] - 0.4, xs[4] + 1.4], [yi + 2.8, yi - 1.3], color=ORG, lw=2.0, solid_capstyle="round", zorder=6)
ax.add_patch(Circle((xs[4] + 1.4, yi - 1.5), 0.8, fc=ORG, ec="none", zorder=6))
for d in (0.2, 1.4):
    ax.plot([xs[4] - 2.9 + d * 0.4, xs[4] - 0.5], [yi - 1.6 + d] * 2, color=GREY, lw=0.7, zorder=5)
for x, s in zip(xs, ("weak\nmotors", "delay", "sensor\nnoise", "sensor\nbias", "slippery\nfloor")):
    text(x, 68.9, s, 6.5, va="top"); toggle(x, 61.4)
text(128.4, 57.3, "each fault can be switched on or off on its own", 6.8, ORG, style="italic")

# ---------------------------------------------------------------- B: testing
box(1, 10.5, 158, 36.5, PANEL, "none")
text(4, 43, "b   Testing", 9.5, ha="left", weight="bold")
for y, c, tint, s in ((26.5, BLUE, BLUE_T, r"$\pi_C$"), (13.5, ORG, ORG_T, r"$\pi_D$")):
    box(4, y, 17, 11, tint, c); network(9.6, y + 5.5, 5.5, 6, c); text(17, y + 5.5, s, 9, c)
arrow((21.8, 25.5), (27, 25.5), lw=1.8)
box(28, 13.5, 24, 24); text(40, 34.2, "hardware", 7.5, weight="bold")
for y, on, s in ((28.2, False, "normal"), (19.3, True, "degraded")):
    toggle(33, y, on); text(37, y, s, 7, ha="left")
arrow((52.8, 25.5), (58, 25.5), lw=1.8)
box(59, 13.5, 66, 24); text(92, 34.2, "simulated ground", 7.5, weight="bold")
for i, (s, t) in enumerate((("flat", 0.03), ("low friction", 0.14), ("debris", 0.03), ("uneven", 0.14))):
    x0 = 61 + i * 15.8; xm = x0 + 7.2; yg = 20.3
    if i == 3:
        u = np.linspace(0, 14.4, 60); g = 0.8 * np.sin(u * 0.75 + 0.5) + 0.35 * np.sin(u * 1.9)
        ax.fill_between(x0 + u, yg - 2.2, yg - 0.5 + g, color="#C9A98B", lw=0, zorder=2)
        ax.plot(x0 + u, yg - 0.5 + g, color="#8A5A3A", lw=0.9, zorder=3); robot(xm, yg + 0.2, 15.5, t, INK, 0.07)
    else:
        ax.add_patch(Rectangle((x0, yg - 2.2), 14.4, 2.2, fc=["#D5D5D2", "#C0694A", "#C9A98B"][i], ec="none", zorder=2))
        robot(xm, yg, 15.5, t, INK)
    if i == 1:
        for k in range(3):
            ax.plot([x0 + 1.2 + k * 4.6, x0 + 4.0 + k * 4.6], [yg - 1.1] * 2, color="white", lw=0.8, zorder=3)
    if i == 2:
        for dx, w, h in ((0.5, 1.5, 0.9), (6.4, 1.7, 1.1), (12.6, 1.5, 0.8)):
            ax.add_patch(Rectangle((x0 + dx, yg), w, h, fc="#6B655D", ec="white", lw=0.3, zorder=6))
    text(xm, 15.9, s, 7)
arrow((125.8, 25.5), (131, 25.5), lw=1.8)
box(132, 13.5, 24, 24); text(144, 34.2, "measures", 7.5, weight="bold")
for i, s in enumerate(("distance", "speed error", "falls", "foot slip", "energy")):
    ax.add_patch(Circle((135.6, 30.4 - i * 3.5), 0.6, fc=INK, ec="none", zorder=5)); text(137.4, 30.4 - i * 3.5, s, 7, ha="left")

out = Path(sys.argv[1]).expanduser()
fig.savefig(out); fig.savefig(out.with_suffix(".png"), dpi=600)
print(out)
