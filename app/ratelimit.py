"""In-process rate limits: sliding windows per client, plus a daily budget for model calls.

One process serves the demo, so memory is the right store; several replicas would move these
counters to Postgres or Redis behind the same interface."""

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import UTC, datetime


@dataclass(frozen=True)
class Rule:
    scope: str
    limit: int
    window_s: float


class Limited(Exception):
    def __init__(self, scope: str, retry_after_s: int, message: str):
        super().__init__(message)
        self.scope, self.retry_after_s, self.message = scope, retry_after_s, message


class RateLimiter:
    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._budget_day = ""
        self._budget_used = 0

    def check(self, key: str, rules: list[Rule]) -> None:
        """Record one request for `key`, or raise Limited if any rule is already exhausted.
        A refused request isn't counted, so waiting out the window always works."""
        now = self._clock()
        for rule in rules:
            if rule.limit <= 0:
                continue
            hits = self._hits[(rule.scope, key)]
            while hits and hits[0] <= now - rule.window_s:
                hits.popleft()
            if len(hits) >= rule.limit:
                retry = int(hits[0] + rule.window_s - now) + 1
                raise Limited(rule.scope, retry, _message(rule))
        for rule in rules:
            if rule.limit > 0:
                self._hits[(rule.scope, key)].append(now)
        if len(self._hits) > 50_000:  # forget idle clients
            self._hits = defaultdict(
                deque, {k: v for k, v in self._hits.items() if v and v[-1] > now - 86400}
            )

    def spend_budget(self, daily_limit: int) -> None:
        """Count one model-backed request against today's (UTC) site-wide budget."""
        if daily_limit <= 0:
            return
        today = datetime.now(UTC).date().isoformat()
        if today != self._budget_day:
            self._budget_day, self._budget_used = today, 0
        if self._budget_used >= daily_limit:
            midnight = datetime.now(UTC).replace(hour=23, minute=59, second=59)
            retry = int((midnight - datetime.now(UTC)).total_seconds()) + 1
            raise Limited(
                "daily_budget",
                retry,
                "The demo has used today's model budget. Please come back tomorrow.",
            )
        self._budget_used += 1


def _message(rule: Rule) -> str:
    if rule.window_s >= 86400:
        return "You've reached today's limit for this demo. Please come back tomorrow."
    if rule.window_s >= 3600:
        return "Too many requests this hour. Please try again a little later."
    return "You're sending messages quickly. Please wait a few seconds and try again."
