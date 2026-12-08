from src.domain_extensions.curiosity_bonus import CountBasedCuriosity
from src.domain_extensions.gae_returns import compute_gae


def test_gae_terminal_reset():
    adv, ret = compute_gae([1.0, 1.0, 1.0], [0.5, 0.5, 0.5], [False, True, False], gamma=0.9, lam=0.95)
    assert len(adv) == len(ret) == 3
    assert adv[1] == 0.5  # terminal step: r - v = 1.0 - 0.5


def test_curiosity_decays_with_visits():
    cur = CountBasedCuriosity(beta=1.0)
    r1 = cur.intrinsic_reward((0, 0))
    r2 = cur.intrinsic_reward((0, 0))
    r3 = cur.intrinsic_reward((0, 1))
    assert r1 == 1.0 and r2 < r1 and r3 == 1.0
