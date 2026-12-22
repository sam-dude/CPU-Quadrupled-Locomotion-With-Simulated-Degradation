"""Resolved run config: configs/base.json + configs/conditions/<condition>.json + seed (WP4).

The run id `<condition>_<init>_s<seed>_<YYYYMMDD>` carries everything a run needs, so the
trainer only reads GO1_RUN_ID. The resolved config (and its hash) is written to
runs/<run_id>/config.json by RunRecord; a resume with a different resolved config is refused.
"""
from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path

from utils.envs.degradation import CONDITIONS, FACTOR_CODES, DegradationSpec, parse_factors

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"
INITS = ("bc", "scratch")
RUN_ID_RE = re.compile(r"^(?P<condition>.+)_(?P<init>bc|scratch)_s(?P<seed>\d+)_(?P<date>\d{8})$")


def parse_run_id(run_id: str) -> dict:
    m = RUN_ID_RE.match(run_id)
    if not m:
        raise ValueError(f"run id {run_id!r} does not match <condition>_<bc|scratch>_s<seed>_<YYYYMMDD>")
    return {"condition": m["condition"], "init": m["init"], "seed": int(m["seed"]), "date": m["date"]}


def _load(path: Path) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def _strip_notes(d):
    if isinstance(d, dict):
        return {k: _strip_notes(v) for k, v in d.items() if not k.startswith("_")}
    return d


def load_condition(condition: str, config_dir: Path = CONFIG_DIR) -> dict:
    path = Path(config_dir) / "conditions" / f"{condition}.json"
    if not path.exists():
        raise FileNotFoundError(f"no condition file {path}")
    cond = _load(path)
    if cond.get("condition") != condition:
        raise ValueError(f"{path}: condition field {cond.get('condition')!r} != {condition!r}")
    factors = parse_factors(cond.get("degradation_factors", []))
    if condition in CONDITIONS and factors != CONDITIONS[condition]:
        raise ValueError(f"{path}: factors {sorted(factors)} differ from degradation.CONDITIONS[{condition!r}]")
    return cond


def resolve_config(run_id: str, config_dir: Path = CONFIG_DIR, environ: dict | None = None) -> dict:
    environ = os.environ if environ is None else environ
    ids = parse_run_id(run_id)
    base = _strip_notes(_load(Path(config_dir) / "base.json"))
    cond = load_condition(ids["condition"], config_dir)
    factors = parse_factors(cond.get("degradation_factors", []))
    spec = DegradationSpec(enabled=factors, mode="sample", condition=ids["condition"])

    k_c = base["k_c"]
    env = dict(base["env"])
    # A condition file may also set env values (tier 5 reward weights) and training values
    # (tier 5 duration); everything else is shared. Both end up in config.json and its hash.
    env.update(cond.get("env_overrides", {}))
    for key in ("PENALTY_CURRICULUM_START", "PENALTY_CURRICULUM_END", "PENALTY_CURRICULUM_EPISODES"):
        if key in env:
            raise ValueError(f"base.json: set {key} through the k_c section, not env")
    env.update(PENALTY_CURRICULUM_START=k_c["start"], PENALTY_CURRICULUM_END=k_c["end"],
               PENALTY_CURRICULUM_EPISODES=k_c["episodes"])

    init = {"source": ids["init"]}
    if ids["init"] == "bc":
        override = (environ.get("GO1_BC_CHECKPOINT") or "").strip()
        init["checkpoint"] = override or base["bc_init"]["checkpoint"].format(seed=ids["seed"])
        init["checkpoint_overridden"] = bool(override)

    return {
        "run_id": run_id,
        "condition": ids["condition"],
        "tier": cond.get("tier"),
        "init": ids["init"],
        "seed": ids["seed"],
        "recipe_version": base.get("recipe_version"),
        "env": env,
        "k_c": deepcopy(k_c),
        "degradation": spec.to_dict(),
        "degradation_codes": sorted(c for c, f in FACTOR_CODES.items() if f in factors),
        "ppo": deepcopy(base["ppo"]),
        "training": {**deepcopy(base["training"]), **cond.get("training_overrides", {})},
        "init_model": init,
        **({"config_dir": str(config_dir)} if Path(config_dir).resolve() != CONFIG_DIR.resolve() else {}),
    }


def env_vars(config: dict) -> dict[str, str]:
    """GO1_* environment variables for Go1Env from the resolved config."""
    out = {}
    for key, value in config["env"].items():
        name = key if key.startswith("GO1_") else f"GO1_{key}"
        out[name] = ("1" if value else "0") if isinstance(value, bool) else str(value)
    return out


def ppo_kwargs(config: dict) -> dict:
    """Keyword arguments for stable_baselines3.PPO from the resolved config (seed stays None)."""
    import torch.nn as nn

    kw = deepcopy(config["ppo"])
    pk = kw.pop("policy_kwargs")
    acts = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU}
    pk["activation_fn"] = acts[pk["activation_fn"].lower()]
    pk["net_arch"] = dict(pk["net_arch"])
    kw["policy_kwargs"] = pk
    return kw
