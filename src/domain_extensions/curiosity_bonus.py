import math
from collections import defaultdict
from typing import Dict, Hashable


class CountBasedCuriosity:
    """Provides intrinsic exploration reward inversely proportional to sqrt(state_visit_count)."""

    def __init__(self, beta: float = 0.5) -> None:
        self.beta = beta
        self.visits: Dict[Hashable, int] = defaultdict(int)

    def intrinsic_reward(self, state_key: Hashable) -> float:
        self.visits[state_key] += 1
        return round(self.beta / math.sqrt(self.visits[state_key]), 6)
