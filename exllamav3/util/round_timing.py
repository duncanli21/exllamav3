"""
EXL3_ROUND_TIMING=N: host-clock breakdown of DFlash speculative rounds, averaged and printed every N rounds.

No synchronization is added: each phase is the host time between two marks, so a phase that ends in a blocking
copy or a stream sync also holds the GPU time it waited for (the drafter's state readback in the head phase, the
drafted ids readback, the verify pass in the sampling phase), and the rest is Python and launch overhead.
"""
from __future__ import annotations
import os
import time

N = int(os.environ.get("EXL3_ROUND_TIMING", "0"))


class RoundTimer:

    def __init__(self, every: int):
        self.every = every
        self.t = None
        self.cur = {}
        self.acc = {}
        self.rounds = 0

    def start(self):
        self.t = time.perf_counter()
        self.cur = {}

    def mark(self, name: str):
        if self.t is None:
            return
        now = time.perf_counter()
        self.cur[name] = self.cur.get(name, 0.0) + now - self.t
        self.t = now

    def discard(self):
        # A round that drafted nothing is not counted
        self.t = None

    def end(self):
        if self.t is None:
            return
        self.mark("rest")
        self.t = None
        for k, v in self.cur.items():
            self.acc[k] = self.acc.get(k, 0.0) + v
        self.rounds += 1
        if self.rounds < self.every:
            return
        n = self.rounds
        parts = " ".join(f"{k} {1000 * v / n:.2f}" for k, v in self.acc.items())
        print(f" -- round timing, ms per round over {n}: {parts} | total {1000 * sum(self.acc.values()) / n:.2f}",
              flush = True)
        self.acc = {}
        self.rounds = 0


timer = RoundTimer(N) if N > 0 else None
