#!/usr/bin/env python3
"""Figure: the author's photographs of unpaved residential ground (panels a, b), from img2.png and img1.png in the repo root.
Writes results/wp8/frames/fig_photos.{pdf,png}.
  .venv/bin/python3 scripts/fig_photos.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "results/wp8/frames"
PANELS = [("a", REPO / "img2.png"), ("b", REPO / "img1.png")]   # a: uneven ground (heightfield); b: laterite with stones
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica"], "pdf.fonttype": 42})

ims = [Image.open(p).convert("RGB") for _, p in PANELS]
h = min(i.height for i in ims)
ims = [i.resize((round(i.width * h / i.height), h), Image.LANCZOS) for i in ims]
ar = [i.width / i.height for i in ims]
W = 7.0; gap = 0.06; lm = 0.22
ph = (W - lm - gap * (len(ims) - 1)) / sum(ar)
fig = plt.figure(figsize=(W, ph + 0.02))
x = lm
for (lab, _), im, a in zip(PANELS, ims, ar):
    ax = fig.add_axes([x / W, 0.01, a * ph / W, ph / (ph + 0.02)])
    ax.imshow(im); ax.set_axis_off()
    fig.text((x - 0.05) / W, 0.98, lab, ha="right", va="top", fontsize=10, fontweight="bold")
    x += a * ph + gap
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "fig_photos.pdf", dpi=300); fig.savefig(OUT / "fig_photos.png", dpi=150)
print("wrote", OUT / "fig_photos.pdf")
