import random
from typing import Any, List, Tuple


class SumTree:
    """Binary segment tree enabling O(log N) priority updates and proportional sampling."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.tree: List[float] = [0.0] * (2 * capacity - 1)
        self.data: List[Any] = [None] * capacity
        self.write: int = 0
        self.size: int = 0

    def _propagate(self, idx: int, change: float) -> None:
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def update(self, idx: int, priority: float) -> None:
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def add(self, priority: float, item: Any) -> None:
        idx = self.write + self.capacity - 1
        self.data[self.write] = item
        self.update(idx, priority)
        self.write = (self.write + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    @property
    def total(self) -> float:
        return self.tree[0]

    def get(self, s: float) -> Tuple[int, float, Any]:
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]


class PrioritizedReplayBuffer:
    """Proportional Prioritized Experience Replay with importance-sampling weights."""

    def __init__(self, capacity: int, alpha: float = 0.6, seed: int = 42) -> None:
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.eps = 1e-4
        self._rng = random.Random(seed)

    def push(self, transition: Any, td_error: float = 1.0) -> None:
        p = (abs(td_error) + self.eps) ** self.alpha
        self.tree.add(p, transition)

    def sample(self, batch_size: int, beta: float = 0.4) -> Tuple[List[int], List[Any], List[float]]:
        idxs: List[int] = []
        batch: List[Any] = []
        priorities: List[float] = []
        segment = self.tree.total / max(1, batch_size)
        for i in range(batch_size):
            s = self._rng.uniform(segment * i, segment * (i + 1))
            idx, p, item = self.tree.get(s)
            idxs.append(idx)
            batch.append(item)
            priorities.append(max(p, 1e-8))
        probs = [p / max(self.tree.total, 1e-8) for p in priorities]
        weights = [(self.tree.size * pr) ** (-beta) for pr in probs]
        max_w = max(weights) if weights else 1.0
        norm_weights = [round(w / max_w, 6) for w in weights]
        return idxs, batch, norm_weights
