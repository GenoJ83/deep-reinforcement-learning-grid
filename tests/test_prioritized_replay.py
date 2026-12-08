from src.domain_extensions.prioritized_replay import PrioritizedReplayBuffer


def test_prioritized_replay_sampling():
    buf = PrioritizedReplayBuffer(capacity=16, alpha=0.6, seed=7)
    for i in range(10):
        buf.push(("s", i, 1.0), td_error=float(i + 1))
    idxs, batch, weights = buf.sample(batch_size=4, beta=0.5)
    assert len(idxs) == len(batch) == len(weights) == 4
    assert all(0.0 < w <= 1.0 for w in weights)
