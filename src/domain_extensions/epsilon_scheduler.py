import math


class CosineEpsilonScheduler:
    """Smooth cosine-annealing epsilon-greedy exploration scheduler."""

    def __init__(self, start: float = 1.0, end: float = 0.05, decay_steps: int = 1000) -> None:
        self.start = start
        self.end = end
        self.decay_steps = max(1, decay_steps)

    def value(self, step: int) -> float:
        progress = min(max(step / self.decay_steps, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return round(self.end + (self.start - self.end) * cosine, 6)
