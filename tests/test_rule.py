"""Checks of the safe step: no harm for any rate inside the interval, and agreement with simple cases."""

import numpy as np
import pytest

from safeadjust.rule import (
    break_even_share,
    log_loss_limit,
    mean_log_partition,
    rate_interval,
    safe_step,
    shift_to_rate,
    sigmoid,
)


def random_case(rng):
    z = rng.normal(rng.normal(0, 1.5), rng.uniform(0.2, 2), 60)
    n = int(rng.integers(10, 80))
    positive = int(rng.integers(0, n + 1))
    return z, positive, int(rng.integers(0, n - positive + 1)), n


def test_no_rate_in_the_interval_gives_a_larger_error_or_log_loss():
    rng, moved = np.random.default_rng(0), 0
    for _ in range(1000):
        z, positive, unknown, n = random_case(rng)
        d = safe_step(z, positive, unknown, n)
        if d == 0:
            continue
        moved += 1
        rates = np.linspace(*rate_interval(positive, unknown, n), 41)
        before, after = sigmoid(z).mean(), sigmoid(z + d).mean()
        assert (abs(after - rates) - abs(before - rates)).max() < 1e-9
        assert (mean_log_partition(z + d) - mean_log_partition(z) - d * rates).max() < 1e-9
    assert moved > 100


def test_log_loss_change_follows_the_identity():
    rng = np.random.default_rng(1)
    z, d = rng.normal(size=50), 0.7
    y = (rng.random(50) < 0.3).astype(float)

    def loss(score):
        return (np.logaddexp(0, score) - y * score).mean()

    assert loss(z + d) - loss(z) == pytest.approx(mean_log_partition(z + d) - mean_log_partition(z) - d * y.mean())


def test_a_step_beyond_the_limit_increases_the_log_loss():
    z = np.random.default_rng(2).normal(1, 1, 60)
    d = log_loss_limit(z, 0.3)
    assert mean_log_partition(z + 1.02 * d) - mean_log_partition(z) - 1.02 * d * 0.3 > 0


def test_no_change_when_the_prediction_is_inside_the_interval():
    z = np.zeros(40)
    assert safe_step(z, 10, 0, 20) == 0
    assert safe_step(z, 2, 15, 20) == 0


def test_direction_of_the_step():
    assert safe_step(np.full(40, 2.0), 1, 0, 40) < 0
    assert safe_step(np.full(40, -3.0), 30, 0, 40) > 0


def test_shift_gives_the_wanted_rate():
    z = np.random.default_rng(3).normal(size=100)
    assert sigmoid(z + shift_to_rate(z, 0.2)).mean() == pytest.approx(0.2)


def test_interval_limits():
    low, high = rate_interval(0, 20, 20)
    assert (low, high) == (0.0, 1.0)
    low, high = rate_interval(5, 0, 20)
    assert low < 0.25 < high


def test_break_even_share_equals_the_error_without_adjustment():
    average, rate, q1, q0 = 0.42, 0.134, 3 / 169, 191 / 268
    share = break_even_share(average, rate, q1, q0)
    tested = rate * (1 - share * q1) / (rate * (1 - share * q1) + (1 - rate) * (1 - share * q0))
    assert abs(tested - rate) == pytest.approx(abs(average - rate))
