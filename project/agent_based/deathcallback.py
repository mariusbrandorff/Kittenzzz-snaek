from collections import Counter
from stable_baselines3.common.callbacks import BaseCallback

class DeathCauseCallback(BaseCallback):
    def __init__(self, log_every: int = 20_000):
        super().__init__()
        self.counts = Counter()
        self.log_every = log_every
        self.last = 0

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            cause = info.get("death_cause")
            if cause:
                self.counts[cause] += 1

        if self.num_timesteps - self.last >= self.log_every and self.counts:
            self.last = self.num_timesteps
            total = sum(self.counts.values())
            for cause, n in self.counts.items():
                self.logger.record(f"deaths/{cause}", n / total)
            print({c: f"{n/total:.0%}" for c, n in self.counts.items()})
            self.counts.clear()
        return True