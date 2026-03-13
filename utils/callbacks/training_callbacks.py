import csv
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class EpisodeDataCallback(BaseCallback):
    def __init__(self, csv_path: Path, verbose=0):
        super().__init__(verbose)
        self.csv_path = csv_path
        self.csv_file = None
        self.writer = None

    def _on_training_start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow([
            "timestep",
            "episode_reward",
            "episode_length",
            "episode_time_seconds",
            "final_roll",
            "final_pitch",
            "final_yaw",
        ])

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            episode = info.get("episode")
            if episode is not None:
                self.writer.writerow([
                    self.num_timesteps,
                    episode["r"],
                    episode["l"],
                    episode["t"],
                    info.get("roll", np.nan),
                    info.get("pitch", np.nan),
                    info.get("yaw", np.nan),
                ])
        return True

    def _on_training_end(self) -> None:
        if self.csv_file is not None:
            self.csv_file.close()
