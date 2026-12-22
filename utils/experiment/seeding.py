"""One base seed -> independent, named RNG streams (WP3, OI-05).

Each stream comes from np.random.SeedSequence(base_seed, spawn_key=(crc32(name),)), so a
stream depends only on the base seed and its name: adding a stream never shifts the others,
and two conditions trained with the same base seed share network init, BC data and env draws
(paired comparison).

Streams
    network_init       torch/python/numpy globals before the policy is built
    ppo_sampling       torch/python/numpy globals before learn(): action sampling, minibatch shuffles
    env_randomisation  Go1Env.degradation_rng (own Generator, never the global one)
    bc_data            BC data collection
    bc_training        BC minibatch order
    evaluation         stochastic-action evaluation pass

Evaluation *episode* seeds are not derived from the training seed: they are the fixed list in
configs/seeds.json, identical for every policy (SD-04).

PPO is built with seed=None: SB3's own seeding would reseed the env from the PPO seed and mix
the streams. Use seed_globals() instead.
"""
from __future__ import annotations

import json
import random
import zlib
from pathlib import Path

import numpy as np

STREAMS = ("network_init", "ppo_sampling", "env_randomisation", "bc_data", "bc_training", "evaluation")
SEEDS_PATH = Path(__file__).resolve().parents[2] / "configs" / "seeds.json"


class SeedStreams:
    def __init__(self, base_seed: int):
        self.base_seed = int(base_seed)

    def sequence(self, stream: str) -> np.random.SeedSequence:
        if stream not in STREAMS:
            raise KeyError(f"unknown RNG stream {stream!r}; known: {STREAMS}")
        return np.random.SeedSequence(self.base_seed, spawn_key=(zlib.crc32(stream.encode()),))

    def int_seed(self, stream: str) -> int:
        """32-bit seed for APIs that take an int (torch.manual_seed, random.seed)."""
        return int(self.sequence(stream).generate_state(1, dtype=np.uint32)[0])

    def generator(self, stream: str) -> np.random.Generator:
        return np.random.default_rng(self.sequence(stream))

    def as_dict(self) -> dict:
        return {"base_seed": self.base_seed, "streams": {s: self.int_seed(s) for s in STREAMS}}


def seed_globals(seed: int) -> None:
    """Seed python `random`, numpy's global RNG and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def load_seeds(path: Path = SEEDS_PATH) -> dict:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def evaluation_episode_seeds(path: Path = SEEDS_PATH) -> list[int]:
    seeds = [int(s) for s in load_seeds(path)["evaluation_episode_seeds"]]
    if len(seeds) != len(set(seeds)):
        raise ValueError("duplicate evaluation episode seeds")
    return seeds


# ---- RNG state for resumable training ----------------------------------------------------
def capture_global_rng_state() -> dict:
    state = {"python": random.getstate(), "numpy": np.random.get_state()}
    try:
        import torch

        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["torch_cuda"] = torch.cuda.get_rng_state_all()
    except ImportError:
        pass
    return state


def restore_global_rng_state(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if "torch" in state:
        import torch

        torch.set_rng_state(state["torch"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["torch_cuda"])
