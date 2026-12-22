#!/usr/bin/env python3
"""Figure: the degraded policy on the three terrains, 5 frames each (rows a, b, c), from results/wp8/frames/.
Frames: scripts/snapshot_terrains.sh (one episode per terrain, degraded hardware). Writes results/wp8/frames/fig_terrain_frames.{pdf,png}.
  .venv/bin/python3 scripts/fig_terrain_frames.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

D = Path(__file__).resolve().parents[1] / "results/wp8/frames"
ROWS = [("a", "T1_laterite_hw"), ("b", "T2_debris_hw"), ("c", "T3_uneven_hw")]
TIMES = ["00.00", "02.50", "05.00", "07.50", "10.00"]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "font.size": 8, "pdf.fonttype": 42})


def crop(im, aspect=4 / 3):
    w, h = im.size
    cw = min(w, int(h * aspect))
    x0 = (w - cw) // 2
    return im.crop((x0, 0, x0 + cw, h))


fig, axs = plt.subplots(len(ROWS), len(TIMES), figsize=(7.0, 3.5), gridspec_kw={"wspace": 0.03, "hspace": 0.06})
for r, (lab, cond) in enumerate(ROWS):
    for c, t in enumerate(TIMES):
        ax = axs[r, c]
        f = D / f"{cond}_t{t}.png"
        if f.exists():
            ax.imshow(crop(Image.open(f).convert("RGB")))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title(f"{float(t):g} s", fontsize=8, pad=3)
    axs[r, 0].text(-0.06, 0.5, lab, transform=axs[r, 0].transAxes, ha="right", va="center", fontsize=10, fontweight="bold")
fig.subplots_adjust(left=0.035, right=0.995, top=0.94, bottom=0.005)
fig.savefig(D / "fig_terrain_frames.pdf", dpi=300); fig.savefig(D / "fig_terrain_frames.png", dpi=200)
print("wrote", D / "fig_terrain_frames.pdf")
