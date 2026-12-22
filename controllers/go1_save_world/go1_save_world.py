"""Save the loaded world with the running Webots version, then quit (WP2).

Used by scripts/upgrade_worlds.sh on a temporary copy of each world, so the
committed worlds are written by Webots R2027a itself. Saves before the first
simulation step, so no node has moved.
"""

import os
import sys

from controller import Supervisor

target = os.environ.get("GO1_SAVE_WORLD_TARGET", "")
supervisor = Supervisor()
if not target:
    print("[save_world] GO1_SAVE_WORLD_TARGET not set", file=sys.stderr)
    supervisor.simulationQuit(1)
else:
    ok = supervisor.worldSave(target)
    print(f"[save_world] saved={ok} target={target} webots_timestep_ms={supervisor.getBasicTimeStep()}")
    supervisor.simulationQuit(0 if ok else 1)
