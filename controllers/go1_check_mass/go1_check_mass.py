"""OI-27 check: the robot's total mass as Webots actually simulates it.

Two independent measurements:
  1. Static: walk every Solid under the robot at runtime and sum physics.mass
     (lists each body, flags any body whose mass comes from density instead).
  2. Dynamic: lift the robot 3 m, hold the joints, push the trunk sideways with a
     known force F for T seconds in free fall, and use m = F*T / delta_v.
Writes training_logs/mass_check_<time>.json. Run with worlds/check_mass.wbt.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from controller import Supervisor  # pyright: ignore[reportMissingImports]

GO1_SPEC_KG = 12.0  # Unitree Go1 published mass, approximate
FORCE_N = 50.0
PUSH_S = 0.5

sup = Supervisor()
dt = int(sup.getBasicTimeStep())
robot = sup.getSelf()
bodies = []


def field(node, name):
    try:
        return node.getField(name)
    except Exception:
        return None


def visit(node, path):
    if node is None:
        return
    name_f = field(node, "name")
    name = name_f.getSFString() if name_f is not None and name_f.getTypeName() == "SFString" else node.getTypeName()
    here = f"{path}/{name}" if path else name
    phys_f = field(node, "physics")
    phys = phys_f.getSFNode() if phys_f is not None else None
    if phys is not None:
        mass = phys.getField("mass").getSFFloat()
        density = phys.getField("density").getSFFloat()
        bodies.append({"body": here, "mass_kg": mass, "density": density, "mass_from_density": mass <= 0})
    for child_name in ("children",):
        f = field(node, child_name)
        if f is not None and f.getTypeName() == "MFNode":
            for i in range(f.getCount()):
                visit(f.getMFNode(i), here)
    for sf_name in ("endPoint",):
        f = field(node, sf_name)
        if f is not None and f.getTypeName() == "SFNode":
            visit(f.getSFNode(), here)


sup.step(dt)
visit(robot, "")
static_total = float(sum(b["mass_kg"] for b in bodies if b["mass_kg"] > 0))

# Dynamic measurement: hold every motor at its current position, lift, push sideways in free fall.
for i in range(sup.getNumberOfDevices()):
    dev = sup.getDeviceByIndex(i)
    if hasattr(dev, "setPosition") and hasattr(dev, "getMaxTorque"):
        sensor = dev.getPositionSensor()
        if sensor is not None:
            sensor.enable(dt)
sup.step(dt)
for i in range(sup.getNumberOfDevices()):
    dev = sup.getDeviceByIndex(i)
    if hasattr(dev, "setPosition") and hasattr(dev, "getMaxTorque"):
        sensor = dev.getPositionSensor()
        if sensor is not None:
            dev.setPosition(sensor.getValue())

trunk = None
for b in bodies:
    if b["body"].endswith("/trunk"):
        trunk = b
trunk_node = None


def find(node, target, depth=0):
    if node is None or depth > 12:
        return None
    nf = field(node, "name")
    if nf is not None and nf.getTypeName() == "SFString" and nf.getSFString() == target:
        return node
    for fname in ("children",):
        f = field(node, fname)
        if f is not None and f.getTypeName() == "MFNode":
            for i in range(f.getCount()):
                r = find(f.getMFNode(i), target, depth + 1)
                if r is not None:
                    return r
    f = field(node, "endPoint")
    if f is not None and f.getTypeName() == "SFNode":
        return find(f.getSFNode(), target, depth + 1)
    return None


trunk_node = find(robot, "trunk")
pos = list(robot.getField("translation").getSFVec3f())
robot.getField("translation").setSFVec3f([pos[0], pos[1], pos[2] + 3.0])
robot.resetPhysics()
sup.step(dt)
v0 = np.array(trunk_node.getVelocity()[:2])
steps = int(round(PUSH_S * 1000 / dt))
for _ in range(steps):
    trunk_node.addForce([0.0, FORCE_N, 0.0], False)
    sup.step(dt)
v1 = np.array(trunk_node.getVelocity()[:2])
dv = float(np.linalg.norm(v1 - v0))
dynamic_total = FORCE_N * steps * dt / 1000.0 / dv if dv > 0 else float("nan")

summary = {
    "static_sum_kg": static_total,
    "dynamic_estimate_kg": dynamic_total,
    "go1_spec_kg": GO1_SPEC_KG,
    "n_bodies": len(bodies),
    "bodies_with_mass_from_density": [b["body"] for b in bodies if b["mass_from_density"]],
    "push": {"force_n": FORCE_N, "seconds": steps * dt / 1000.0, "delta_v_m_s": dv},
    "bodies": bodies,
}
out_dir = Path(__file__).resolve().parents[2] / "training_logs"
out_dir.mkdir(exist_ok=True)
out = out_dir / f"mass_check_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
out.write_text(json.dumps(summary, indent=2))
for b in bodies:
    print(f"[MASS CHECK] {b['mass_kg']:8.4f} kg  {b['body']}")
print(f"[MASS CHECK] static sum {static_total:.3f} kg, dynamic {dynamic_total:.3f} kg, "
      f"spec ~{GO1_SPEC_KG} kg, density-based bodies {summary['bodies_with_mass_from_density']} -> {out}", flush=True)
sup.simulationSetMode(sup.SIMULATION_MODE_PAUSE)
sup.step(dt)
