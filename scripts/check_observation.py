"""WP2 unit check: observation shape, order and source; timestep and version in every world.

Runs without Webots:  python scripts/check_observation.py [--write-doc]
--write-doc regenerates docs/OBSERVATION_MAPPING.md from utils/envs/observation.py.
Exits non-zero if any check fails (including a stale mapping doc).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.envs.observation import (  # noqa: E402
    EXPECTED_TIMESTEP_MS,
    JOINT_NAMES,
    OBS_DIM,
    OBS_LABELS,
    OBS_LAYOUT,
    assert_observation,
    assert_timestep,
    check_layout,
    obs_slices,
)

DOC = ROOT / "docs" / "OBSERVATION_MAPPING.md"
FAILURES: list[str] = []


def check(ok: bool, msg: str) -> None:
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        FAILURES.append(msg)


def raises(fn, *args) -> bool:
    try:
        fn(*args)
    except AssertionError:
        return True
    return False


def render_doc() -> str:
    lines = [
        "# Observation-to-sensor mapping",
        "",
        "Generated from `utils/envs/observation.py` by `scripts/check_observation.py --write-doc`; do not edit by hand.",
        "",
        f"Policy observation: {OBS_DIM}-D, float64 in the env (float32 in BC datasets), built by "
        "`Go1Env.get_observations` (`utils/envs/go1_env.py`). Control step = `basicTimeStep` = "
        f"{EXPECTED_TIMESTEP_MS} ms, set in every world file and asserted at env start-up.",
        "",
        "The policy sees the observation through the latency buffer: with latency on, it is a linear "
        "interpolation of the two buffered observations around the sampled delay (OI-02).",
        "",
        "| Index | Block | Entries | Source (Webots) | Units | Degradation applied |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for block in OBS_LAYOUT:
        sl = obs_slices()[block.name]
        entries = ", ".join(f"`{x}`" for x in block.labels)
        lines.append(
            f"| {sl.start}–{sl.stop - 1} | {block.name} | {entries} | {block.source} | {block.units} | {block.degradation} |"
        )
    lines += [
        "",
        "Not in the observation: base linear velocity, command, previous action, projected gravity "
        "(the 52-D variant was not chosen, decision 1). Joint order everywhere: "
        + ", ".join(JOINT_NAMES) + ".",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-doc", action="store_true")
    args = ap.parse_args()

    # Layout
    check(not raises(check_layout), "layout is self-consistent and 34-D")
    sl = obs_slices()
    check([b.name for b in OBS_LAYOUT] == ["joint_pos", "joint_vel", "base_rpy", "base_ang_vel", "foot_contact"],
          "block order: joint_pos, joint_vel, base_rpy, base_ang_vel, foot_contact")
    check((sl["joint_pos"], sl["joint_vel"], sl["base_rpy"], sl["base_ang_vel"], sl["foot_contact"])
          == (slice(0, 12), slice(12, 24), slice(24, 27), slice(27, 30), slice(30, 34)), "block indices")
    check(OBS_LABELS[0] == "FL_hip_joint_pos" and OBS_LABELS[23] == "RR_calf_joint_vel"
          and OBS_LABELS[24:27] == ("roll", "pitch", "yaw"), "label order")

    # Env builds the observation in this order (source check: one append/extend per block, in order).
    env_src = (ROOT / "utils/envs/go1_env.py").read_text()
    body = env_src.split("def get_observations", 1)[1].split("\n    def ", 1)[0]
    order = [m.group(1) for m in re.finditer(
        r"(current_joint_positions:|joint_velocities:|\[roll, pitch, yaw\]|\[wx, wy, wz\]|touch_contacts\.tolist)", body)]
    check(order == ["current_joint_positions:", "joint_velocities:", "[roll, pitch, yaw]", "[wx, wy, wz]",
                    "touch_contacts.tolist"], f"Go1Env.get_observations builds blocks in layout order ({order})")
    check("assert_observation(obs" in body, "Go1Env.get_observations asserts its output")
    check("shape=(OBS_DIM,)" in env_src and "list(JOINT_NAMES)" in env_src
          and "assert_timestep(" in env_src, "env uses OBS_DIM, JOINT_NAMES and the timestep check")
    bc_src = (ROOT / "utils/pipelines/bc_pipeline.py").read_text()
    check(bc_src.count("assert_observation(") >= 2 and "obs_labels" in bc_src,
          "BC collection and BC training check the observation")

    # assert_observation / assert_timestep behaviour
    check(not raises(assert_observation, np.zeros(OBS_DIM)), "accepts (34,)")
    check(not raises(assert_observation, np.zeros((5, OBS_DIM), np.float32)), "accepts (N, 34)")
    check(raises(assert_observation, np.zeros(52)), "rejects (52,)")
    check(raises(assert_observation, np.zeros((2, 3, OBS_DIM))), "rejects 3-D batch")
    bad = np.zeros(OBS_DIM); bad[5] = np.nan
    check(raises(assert_observation, bad), "rejects NaN")
    check(not raises(assert_timestep, 32.0) and raises(assert_timestep, 16.0), "timestep check accepts 32, rejects 16")

    # Worlds: R2027a header and explicit basicTimeStep in WorldInfo
    for world in sorted((ROOT / "worlds").glob("*.wbt")):
        text = world.read_text()
        info = text.split("WorldInfo {", 1)[1].split("\n}", 1)[0] if "WorldInfo {" in text else ""
        check(text.startswith("#VRML_SIM R2027a"), f"{world.name}: saved by R2027a")
        check(re.search(rf"^\s*basicTimeStep {EXPECTED_TIMESTEP_MS}\s*$", info, re.M) is not None,
              f"{world.name}: basicTimeStep {EXPECTED_TIMESTEP_MS} in WorldInfo")

    # Mapping doc
    doc = render_doc()
    if args.write_doc:
        DOC.write_text(doc)
        print(f"wrote {DOC.relative_to(ROOT)}")
    check(DOC.exists() and DOC.read_text() == doc, "docs/OBSERVATION_MAPPING.md matches the code")

    print(f"\n{'PASS' if not FAILURES else 'FAIL'}: {len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
