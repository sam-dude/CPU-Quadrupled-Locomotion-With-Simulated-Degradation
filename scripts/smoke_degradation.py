"""Smoke test 4 (WP1): per-factor degradation values for all 12 attribution conditions.

Runs without Webots:  python scripts/smoke_degradation.py [--episodes N] [--seed S]
Exits non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.envs.degradation import (  # noqa: E402
    CONDITIONS,
    EVAL_VALUES,
    FACTORS,
    TRAIN_RANGES,
    DegradationSpec,
    LatencyBuffer,
    apply_imu_degradation,
    sample_episode,
)

FAILURES: list[str] = []


def check(ok: bool, msg: str) -> None:
    if not ok:
        FAILURES.append(msg)


def values(ep) -> dict[str, object]:
    return {
        "torque": ep.torque_scale,
        "latency": ep.latency_ms,
        "imu_noise": ep.imu_noise_std,
        "imu_bias": ep.imu_bias_rpy,
        "friction": ep.friction,
    }


def is_nominal(factor: str, v) -> bool:
    if factor == "torque":
        return v == 1.0
    if factor == "imu_bias":
        return bool(np.all(np.asarray(v) == 0.0))
    if factor == "friction":
        return v is None
    return v == 0.0


def in_train_range(factor: str, v) -> bool:
    lo, hi = TRAIN_RANGES[factor]
    arr = np.atleast_1d(np.asarray(v, dtype=float))
    return bool(np.all((arr >= lo - 1e-12) & (arr <= hi + 1e-12)))


def matches_eval(factor: str, v) -> bool:
    if factor == "imu_bias":
        return bool(np.allclose(np.abs(v), EVAL_VALUES["imu_bias"]))
    return abs(float(v) - EVAL_VALUES[factor]) < 1e-12


def fmt(v) -> str:
    if v is None:
        return "nominal"
    if isinstance(v, np.ndarray):
        return "[" + ",".join(f"{x:+.3f}" for x in v) + "]"
    return f"{v:.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    check(len(CONDITIONS) == 12, f"expected 12 conditions, got {len(CONDITIONS)}")

    header = f"{'condition':<10} {'mode':<6} " + " ".join(f"{f:<22}" for f in FACTORS)
    print(header)
    print("-" * len(header))
    for name, enabled in CONDITIONS.items():
        for mode in ("sample", "fixed"):
            spec = DegradationSpec.for_condition(name, mode=mode)
            rng = np.random.default_rng(args.seed)
            eps = [sample_episode(spec, rng) for _ in range(args.episodes)]
            for ep in eps:
                for f, v in values(ep).items():
                    if f not in enabled:
                        check(is_nominal(f, v), f"{name}/{mode}: {f} off but value {v}")
                    elif mode == "sample":
                        check(in_train_range(f, v), f"{name}/{mode}: {f}={v} outside {TRAIN_RANGES[f]}")
                    else:
                        check(matches_eval(f, v), f"{name}/{mode}: {f}={v} != eval {EVAL_VALUES[f]}")
            first = values(eps[0])
            print(f"{name:<10} {mode:<6} " + " ".join(
                f"{(('ON  ' + fmt(first[f])) if f in enabled else 'off'):<22}" for f in FACTORS))

    # Same seed, same draws (reproducibility).
    a = sample_episode(DegradationSpec.for_condition("combined"), np.random.default_rng(7))
    b = sample_episode(DegradationSpec.for_condition("combined"), np.random.default_rng(7))
    check(values(a)["latency"] == values(b)["latency"] and np.array_equal(a.imu_bias_rpy, b.imu_bias_rpy),
          "same seed gave different draws")

    # IMU: gyro is never passed in, and with noise/bias off rpy is returned unchanged.
    rpy = np.array([0.1, -0.2, 0.3])
    clean_ep = sample_episode(DegradationSpec.for_condition("clean"), np.random.default_rng(0))
    check(np.array_equal(apply_imu_degradation(rpy, clean_ep, np.random.default_rng(0)), rpy),
          "clean IMU changed")

    # Latency interpolation: 27.5 ms at 32 ms step -> k=0, alpha=0.859.
    buf = LatencyBuffer(27.5, 32.0)
    buf.reset(np.array([0.0]))
    buf.push(np.array([1.0]))
    got = float(buf.get()[0])
    check(abs(got - (1 - 27.5 / 32)) < 1e-9, f"latency interp 27.5ms/32ms gave {got}")
    buf = LatencyBuffer(40.0, 32.0)  # k=1, alpha=0.25
    buf.reset(np.array([0.0]))
    for x in (1.0, 2.0, 3.0):
        buf.push(np.array([x]))
    got = float(buf.get()[0])
    check(abs(got - (0.75 * 2.0 + 0.25 * 1.0)) < 1e-9, f"latency interp 40ms/32ms gave {got}")
    buf = LatencyBuffer(0.0, 32.0)
    buf.reset(np.array([0.0]))
    buf.push(np.array([5.0]))
    check(float(buf.get()[0]) == 5.0, "zero latency is not pass-through")

    # Legacy env path still turns all five on.
    legacy = DegradationSpec.from_env({"GO1_DEGRADATION_MODEL_ACTIVE": "1"})
    check(legacy.enabled == frozenset(FACTORS), "legacy flag did not enable all factors")
    check(DegradationSpec.from_env({}).enabled == frozenset(), "empty env not clean")
    check(DegradationSpec.from_env({"GO1_DEGRADATION_FACTORS": "T,F"}).enabled == {"torque", "friction"},
          "factor codes not parsed")

    print()
    if FAILURES:
        print(f"FAIL ({len(FAILURES)} problems); first 10:")
        for msg in FAILURES[:10]:
            print("  " + msg)
        return 1
    print(f"PASS: 12 conditions x 2 modes x {args.episodes} episodes, latency, IMU, legacy checks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
