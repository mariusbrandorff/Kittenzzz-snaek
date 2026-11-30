import numpy as np
from collections import Counter
from stable_baselines3.common.callbacks import BaseCallback

class SnakeStatsCallback(BaseCallback):
    def __init__(self, log_every: int = 20_000):
        super().__init__()
        self.turns, self.causes = [], Counter()
        self.log_every, self.last = log_every, 0

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "turns" in info:
                self.turns.append(info["turns"])
            if "death_cause" in info:
                self.causes[info["death_cause"]] += 1

        if self.num_timesteps - self.last >= self.log_every and self.turns:
            self.last = self.num_timesteps
            self.logger.record("snake/turns_mean", float(np.mean(self.turns)))
            self.logger.record("snake/turns_max", float(np.max(self.turns)))
            total = sum(self.causes.values())
            for cause, n in self.causes.items():
                self.logger.record(f"deaths/{cause}", n / total)
            self.turns.clear(); self.causes.clear()
        return True