"""Extend the T3 heightfield in worlds/eval_uneven.wbt from 250 to 1000 columns (25 m -> 100 m) for
1000-step evaluation episodes. Columns are mirrored (h, reversed h, h, ...) so heights stay continuous
at each seam and the height statistics are unchanged. The texture scale grows with the length.
Idempotent. Source world (worlds/world_uneven.wbt) is not touched."""
import re
import sys
from pathlib import Path

import numpy as np

path = Path(sys.argv[1] if len(sys.argv) > 1 else "worlds/eval_uneven.wbt")
NEW_X = 1000
s = path.read_text()
nx, ny = int(re.search(r"xDimension (\d+)", s).group(1)), int(re.search(r"yDimension (\d+)", s).group(1))
if nx == NEW_X:
    sys.exit(f"{path}: already {NEW_X} columns")
i = s.index("height [") + len("height [")
j = s.index("]", i)
h = np.array([float(v) for v in s[i:j].replace(",", " ").split()]).reshape(ny, nx)  # x varies fastest
parts, fwd = [h], False
while sum(p.shape[1] for p in parts) < NEW_X:
    parts.append(h[:, -2::-1][:, :] if not fwd else h[:, 1:])
    fwd = not fwd
H = np.concatenate(parts, axis=1)[:, :NEW_X]
assert np.allclose(H[:, :nx], h)
body = "\n              " + ",\n              ".join(", ".join(f"{v:.6f}" for v in row) for row in H) + "\n            "
s = s[:i] + body + s[j:]
s = s.replace(f"xDimension {nx}", f"xDimension {NEW_X}", 1)
s = s.replace("scale 24 6", f"scale {24 * NEW_X // nx} 6", 1)
path.write_text(s)
print(f"{path}: heightfield {nx} -> {NEW_X} columns, height range {H.min():.3f}..{H.max():.3f} m (was {h.min():.3f}..{h.max():.3f})")
