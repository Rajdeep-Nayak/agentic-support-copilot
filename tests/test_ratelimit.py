import pytest

from app.ratelimit import Limited, RateLimiter, Rule


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_sliding_window_refuses_then_recovers():
    clock = Clock()
    rl = RateLimiter(clock)
    rules = [Rule("minute", 2, 60)]
    rl.check("ip", rules)
    rl.check("ip", rules)
    with pytest.raises(Limited) as err:
        rl.check("ip", rules)
    assert err.value.retry_after_s == 61
    rl.check("other-ip", rules)  # keys are independent
    clock.t = 61
    rl.check("ip", rules)


def test_refused_requests_do_not_count():
    clock = Clock()
    rl = RateLimiter(clock)
    rules = [Rule("minute", 1, 60), Rule("day", 5, 86400)]
    rl.check("ip", rules)
    for _ in range(10):
        with pytest.raises(Limited):
            rl.check("ip", rules)
    clock.t = 61
    rl.check("ip", rules)  # the day rule saw only 2 requests


def test_zero_disables_a_rule_and_budget():
    rl = RateLimiter()
    for _ in range(100):
        rl.check("ip", [Rule("off", 0, 60)])
        rl.spend_budget(0)


def test_daily_budget():
    rl = RateLimiter()
    rl.spend_budget(2)
    rl.spend_budget(2)
    with pytest.raises(Limited) as err:
        rl.spend_budget(2)
    assert err.value.scope == "daily_budget"
