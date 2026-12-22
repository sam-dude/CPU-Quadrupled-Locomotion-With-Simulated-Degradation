"""Per-factor degradation model M_D (WP1).

Five independent factors, each switched on or off by itself:

    torque     T  available joint torque = max torque x scale        (DG-01)
    latency    L  observation delay, interpolated between buffered steps (DG-02, OI-02)
    imu_noise  N  Gaussian noise per step on roll, pitch, yaw         (DG-03, OI-22)
    imu_bias   B  constant offset per episode on roll, pitch, yaw     (DG-04, OI-22)
    friction   F  Coulomb mu of the go1_foot/floor_mat contact        (DG-05, OI-11)

Two modes:
    sample  training: each enabled factor drawn uniformly per episode from its train range
    fixed   evaluation: each enabled factor set to its fixed eval value (EV-02..EV-04)

A factor that is off takes its nominal value (no degradation; friction = world value).
No value here is calibrated to real hardware (see PARAMETER_REGISTER.md).
"""
from __future__ import annotations

import os
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Iterable

import numpy as np

FACTORS: tuple[str, ...] = ("torque", "latency", "imu_noise", "imu_bias", "friction")
FACTOR_CODES: dict[str, str] = {
    "T": "torque",
    "L": "latency",
    "N": "imu_noise",
    "B": "imu_bias",
    "F": "friction",
}
MODES: tuple[str, ...] = ("sample", "fixed")

# Training ranges (PARAMETER_REGISTER.md section 4).
TRAIN_RANGES: dict[str, tuple[float, float]] = {
    "torque": (0.6, 0.8),       # DG-01, fraction of max torque
    "latency": (15.0, 40.0),    # DG-02, ms
    "imu_noise": (0.05, 0.05),  # DG-03, std in rad (fixed std, noise drawn per step)
    "imu_bias": (-0.05, 0.05),  # DG-04, rad, per axis
    "friction": (0.2, 1.0),     # DG-05, Coulomb mu
}

# Fixed evaluation values for E1/E3 (PARAMETER_REGISTER.md section 5).
# imu_bias is a magnitude; the sign per axis comes from the evaluation RNG.
# friction differs between E2 (0.6/0.4/0.2/0.1) and E3 (0.4): the eval suite overrides it.
EVAL_VALUES: dict[str, float] = {
    "torque": 0.7,       # EV-02
    "latency": 27.5,     # EV-02, ms
    "imu_noise": 0.05,   # EV-02, rad
    "imu_bias": 0.05,    # EV-02, rad magnitude
    "friction": 0.4,     # EV-04
}

# Training/attribution conditions (IMPLEMENTATION_PLAN.md section 5, tiers 1-4).
CONDITIONS: dict[str, frozenset[str]] = {
    "clean": frozenset(),
    "combined": frozenset(FACTORS),
    "hw_only": frozenset({"torque", "latency", "imu_noise", "imu_bias"}),
    "fric_only": frozenset({"friction"}),
    "T": frozenset({"torque"}),
    "L": frozenset({"latency"}),
    "N": frozenset({"imu_noise"}),
    "B": frozenset({"imu_bias"}),
    "no_T": frozenset(FACTORS) - {"torque"},
    "no_L": frozenset(FACTORS) - {"latency"},
    "no_N": frozenset(FACTORS) - {"imu_noise"},
    "no_B": frozenset(FACTORS) - {"imu_bias"},
}


@dataclass(frozen=True)
class DegradationSpec:
    """Which factors are on, how they are drawn, and from what values."""

    enabled: frozenset[str] = frozenset()
    mode: str = "sample"
    train_ranges: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(TRAIN_RANGES))
    eval_values: dict[str, float] = field(default_factory=lambda: dict(EVAL_VALUES))
    condition: str = "custom"

    def __post_init__(self) -> None:
        unknown = set(self.enabled) - set(FACTORS)
        if unknown:
            raise ValueError(f"Unknown degradation factors: {sorted(unknown)}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        object.__setattr__(self, "enabled", frozenset(self.enabled))

    def is_on(self, factor: str) -> bool:
        return factor in self.enabled

    @property
    def any_enabled(self) -> bool:
        return bool(self.enabled)

    def with_eval_values(self, **values: float) -> "DegradationSpec":
        merged = dict(self.eval_values)
        for key, value in values.items():
            if key not in FACTORS:
                raise ValueError(f"Unknown degradation factor: {key}")
            merged[key] = float(value)
        return replace(self, eval_values=merged)

    def to_dict(self) -> dict:
        return {
            "condition": self.condition,
            "mode": self.mode,
            "enabled": {f: (f in self.enabled) for f in FACTORS},
            "train_ranges": {f: list(self.train_ranges[f]) for f in FACTORS},
            "eval_values": {f: float(self.eval_values[f]) for f in FACTORS},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DegradationSpec":
        enabled_raw = data.get("enabled", {})
        if isinstance(enabled_raw, dict):
            enabled = frozenset(f for f, on in enabled_raw.items() if on)
        else:
            enabled = frozenset(enabled_raw)
        train = dict(TRAIN_RANGES)
        for f, rng in (data.get("train_ranges") or {}).items():
            train[f] = (float(rng[0]), float(rng[1]))
        evals = dict(EVAL_VALUES)
        for f, value in (data.get("eval_values") or {}).items():
            evals[f] = float(value)
        return cls(
            enabled=enabled,
            mode=str(data.get("mode", "sample")),
            train_ranges=train,
            eval_values=evals,
            condition=str(data.get("condition", "custom")),
        )

    @classmethod
    def for_condition(cls, condition: str, mode: str = "sample", **eval_overrides: float) -> "DegradationSpec":
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown condition {condition!r}; known: {sorted(CONDITIONS)}")
        spec = cls(enabled=CONDITIONS[condition], mode=mode, condition=condition)
        return spec.with_eval_values(**eval_overrides) if eval_overrides else spec

    @classmethod
    def from_env(cls, environ: dict | None = None) -> "DegradationSpec":
        """Build a spec from environment variables.

        New path (preferred):
            GO1_DEGRADATION_CONDITION  one of CONDITIONS, or
            GO1_DEGRADATION_FACTORS    comma list of factor names or codes (e.g. "T,L" or "torque,latency")
            GO1_DEGRADATION_MODE       sample | fixed (default sample)
        Legacy path (old controllers and stage configs): GO1_DEGRADATION_MODEL_ACTIVE=1 turns
        on all five factors with ranges from GO1_MOTOR_STRENGTH_*, GO1_LATENCY_MS_*,
        GO1_IMU_NOISE_STD, GO1_IMU_BIAS_RANGE, GO1_FRICTION_*.
        """
        env = os.environ if environ is None else environ
        mode = env.get("GO1_DEGRADATION_MODE", "sample").strip().lower() or "sample"

        condition = env.get("GO1_DEGRADATION_CONDITION", "").strip()
        if condition:
            return cls.for_condition(condition, mode=mode)

        factors_raw = env.get("GO1_DEGRADATION_FACTORS", "").strip()
        if factors_raw:
            return cls(enabled=parse_factors(factors_raw.split(",")), mode=mode)

        if env.get("GO1_DEGRADATION_MODEL_ACTIVE", "0") != "1":
            return cls(enabled=frozenset(), mode=mode, condition="clean")

        def _range(lo_key: str, hi_key: str, default: tuple[float, float]) -> tuple[float, float]:
            lo = float(env.get(lo_key, default[0]))
            hi = float(env.get(hi_key, default[1]))
            return (min(lo, hi), max(lo, hi))

        # Defaults match the pre-WP1 code defaults, so a missing key still means "no effect".
        noise = float(env.get("GO1_IMU_NOISE_STD", 0.0))
        bias = abs(float(env.get("GO1_IMU_BIAS_RANGE", 0.0)))
        train = {
            "torque": _range("GO1_MOTOR_STRENGTH_MIN", "GO1_MOTOR_STRENGTH_MAX", (1.0, 1.0)),
            "latency": _range("GO1_LATENCY_MS_MIN", "GO1_LATENCY_MS_MAX", (0.0, 0.0)),
            "imu_noise": (noise, noise),
            "imu_bias": (-bias, bias),
            "friction": _range("GO1_FRICTION_MIN", "GO1_FRICTION_MAX", (1.0, 1.0)),
        }
        return cls(enabled=frozenset(FACTORS), mode=mode, train_ranges=train, condition="legacy_all")


def parse_factors(items: Iterable[str]) -> frozenset[str]:
    out = set()
    for raw in items:
        item = raw.strip()
        if not item:
            continue
        name = FACTOR_CODES.get(item, item.lower())
        if name not in FACTORS:
            raise ValueError(f"Unknown degradation factor {raw!r}")
        out.add(name)
    return frozenset(out)


@dataclass
class EpisodeDegradation:
    """Values in force for one episode. friction None means the world's nominal value."""

    torque_scale: float = 1.0
    latency_ms: float = 0.0
    imu_noise_std: float = 0.0
    imu_bias_rpy: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    friction: float | None = None

    def as_log_dict(self, nominal_friction: float | None = None) -> dict[str, float]:
        friction = self.friction if self.friction is not None else nominal_friction
        return {
            "deg_torque_scale": float(self.torque_scale),
            "deg_latency_ms": float(self.latency_ms),
            "deg_imu_noise_std": float(self.imu_noise_std),
            "deg_imu_bias_roll": float(self.imu_bias_rpy[0]),
            "deg_imu_bias_pitch": float(self.imu_bias_rpy[1]),
            "deg_imu_bias_yaw": float(self.imu_bias_rpy[2]),
            "deg_friction": float("nan") if friction is None else float(friction),
        }


def _uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    lo, hi = float(min(bounds)), float(max(bounds))
    if hi - lo <= 1e-12:
        return lo
    return float(rng.uniform(lo, hi))


def sample_episode(spec: DegradationSpec, rng: np.random.Generator) -> EpisodeDegradation:
    """Draw (sample mode) or set (fixed mode) the values for one episode.

    RNG draws happen only for enabled factors, in FACTORS order, so a condition's
    stream does not depend on which other factors exist.
    """
    ep = EpisodeDegradation()
    fixed = spec.mode == "fixed"
    tr, ev = spec.train_ranges, spec.eval_values

    if spec.is_on("torque"):
        ep.torque_scale = float(ev["torque"]) if fixed else _uniform(rng, tr["torque"])
    if spec.is_on("latency"):
        ep.latency_ms = float(ev["latency"]) if fixed else _uniform(rng, tr["latency"])
    if spec.is_on("imu_noise"):
        ep.imu_noise_std = float(ev["imu_noise"]) if fixed else _uniform(rng, tr["imu_noise"])
    if spec.is_on("imu_bias"):
        if fixed:
            signs = rng.choice(np.array([-1.0, 1.0]), size=3)
            ep.imu_bias_rpy = signs * abs(float(ev["imu_bias"]))
        else:
            lo, hi = tr["imu_bias"]
            ep.imu_bias_rpy = rng.uniform(lo, hi, size=3).astype(np.float64)
    if spec.is_on("friction"):
        ep.friction = float(ev["friction"]) if fixed else _uniform(rng, tr["friction"])
    return ep


def apply_imu_degradation(
    rpy: np.ndarray, ep: EpisodeDegradation, rng: np.random.Generator
) -> np.ndarray:
    """Noise and bias on roll, pitch, yaw only (OI-22). Gyro is not perturbed."""
    out = np.asarray(rpy, dtype=np.float64).copy()
    if ep.imu_noise_std > 0.0:
        out = out + rng.normal(0.0, ep.imu_noise_std, size=3)
    return out + ep.imu_bias_rpy


class LatencyBuffer:
    """Observation delay with linear interpolation between buffered control steps (OI-02).

    With control period dt and latency L: k = floor(L/dt), a = L/dt - k, and the
    delayed observation is (1 - a) * obs[t - k] + a * obs[t - k - 1].
    Before enough history exists the oldest observation is used.
    """

    def __init__(self, latency_ms: float, dt_ms: float):
        if dt_ms <= 0:
            raise ValueError("dt_ms must be positive")
        self.latency_ms = max(0.0, float(latency_ms))
        self.dt_ms = float(dt_ms)
        ratio = self.latency_ms / self.dt_ms
        self.k = int(np.floor(ratio))
        self.alpha = float(ratio - self.k)
        self._history: deque[np.ndarray] = deque(maxlen=self.k + 2)

    @property
    def max_delay_steps(self) -> int:
        return self.k + (1 if self.alpha > 0 else 0)

    def reset(self, obs: np.ndarray) -> None:
        self._history.clear()
        for _ in range(self._history.maxlen or 1):
            self._history.append(np.asarray(obs, dtype=np.float64).copy())

    def push(self, obs: np.ndarray) -> None:
        self._history.append(np.asarray(obs, dtype=np.float64).copy())

    def get(self) -> np.ndarray:
        if not self._history:
            raise RuntimeError("LatencyBuffer.get() before reset()")
        n = len(self._history)
        newer = self._history[max(0, n - 1 - self.k)]
        if self.alpha <= 0.0:
            return newer.copy()
        older = self._history[max(0, n - 2 - self.k)]
        return (1.0 - self.alpha) * newer + self.alpha * older
