"""OI-34: replace the 25 m x 5 m "rectangle arena" floor with 100 m x 10 m (x from -5 to 95 m),
same material and friction. Idempotent. Usage: .venv/bin/python scripts/lengthen_floor.py worlds/train.wbt ..."""
import sys
from pathlib import Path

MAP = {"translation 8.18 0 0": "translation 45 0 0", "-12.5 -2.5 0": "-50 -5 0", "12.5 -2.5 0": "50 -5 0",
       "-12.5 2.5 0": "-50 5 0", "12.5 2.5 0": "50 5 0", "50 0": "200 0", "0 10": "0 20", "50 10": "200 20",
       "size 25 5": "size 100 10"}

for path in map(Path, sys.argv[1:]):
    s = path.read_text()
    if "\nSolid {\n  translation 45 0 0" in s:
        print(f"{path}: already 100 m"); continue
    i = s.index("\nSolid {\n  translation 8.18 0 0")
    j = s.index('name "rectangle arena"', i)
    lines = s[i:j].split("\n")
    hit = set()
    for k, line in enumerate(lines):
        t = line.strip()
        if t in MAP:
            lines[k] = line.replace(t, MAP[t]); hit.add(t)
    if hit != set(MAP):
        sys.exit(f"{path}: floor block not as expected, missing {set(MAP) - hit}")
    path.write_text(s[:i] + "\n".join(lines) + s[j:])
    print(f"{path}: floor now 100 m x 10 m")
