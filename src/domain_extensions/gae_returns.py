from typing import List, Sequence, Tuple


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    dones: Sequence[bool],
    gamma: float = 0.99,
    lam: float = 0.95,
    next_value: float = 0.0,
) -> Tuple[List[float], List[float]]:
    """Computes Generalized Advantage Estimation (GAE-lambda) and discounted returns."""
    n = len(rewards)
    advantages = [0.0] * n
    last_gae = 0.0
    for t in reversed(range(n)):
        non_terminal = 0.0 if dones[t] else 1.0
        nv = next_value if t == n - 1 else values[t + 1]
        delta = rewards[t] + gamma * nv * non_terminal - values[t]
        last_gae = delta + gamma * lam * non_terminal * last_gae
        advantages[t] = round(last_gae, 6)
    returns = [round(a + v, 6) for a, v in zip(advantages, values)]
    return advantages, returns
