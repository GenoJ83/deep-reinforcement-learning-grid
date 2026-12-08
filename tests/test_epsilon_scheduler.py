from src.domain_extensions.epsilon_scheduler import CosineEpsilonScheduler


def test_cosine_epsilon_schedule():
    sched = CosineEpsilonScheduler(1.0, 0.1, decay_steps=100)
    assert sched.value(0) == 1.0
    assert abs(sched.value(50) - 0.55) < 1e-4
    assert sched.value(100) == 0.1
