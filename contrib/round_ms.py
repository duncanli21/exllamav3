#!/usr/bin/env python3
"""
Per-request speculative-round cost from TabbyAPI engine logs ("N tokens generated ... first token F s, total T s ·
draft A/Y accepted"): rounds = Y / draft_num_tokens (a DFlash drafter always proposes the full window), and
tokens = rounds + A, which the 'chk' column verifies (0 when the draft size is right). ms/round is the decode time
after the first token over rounds - 1: it does not depend on acceptance, so placements and builds compare on it
even when sampled text (temperature 0.7) moves acceptance by ±10 points between runs.

usage: round_ms.py [-n draft_num_tokens] engine.log [...]
"""
import re
import sys

args = sys.argv[1:]
n_draft = 7
if args[:1] == ["-n"]:
    n_draft, args = int(args[1]), args[2:]
pat = re.compile(
    r"(\d[\d,]*) tokens generated at\s+[\d.,]+\s+T/s.*?prompt ([\d,]+) tokens.*?"
    r"first token ([\d.]+) s, total ([\d.]+) s\s+·\s+draft (\d+)/(\d+)", re.S
)
num = lambda s: int(s.replace(",", ""))
for path in args:
    text = re.sub(r"\n\s+", " ", open(path).read())
    print(path)
    for m in pat.finditer(text):
        n, prompt, first, total, acc, drafted = num(m[1]), num(m[2]), float(m[3]), float(m[4]), int(m[5]), int(m[6])
        rounds = drafted / n_draft
        if n < 50 or rounds < 2:
            continue
        gen = total - first
        print(f"  prompt {prompt:>7}  gen {n:>5}  acc {acc / drafted:4.0%}  tok/round {n / rounds:4.2f}  "
              f"ms/round {1000 * gen / (rounds - 1):6.1f}  tok/s {n / gen:5.1f}  chk {rounds + acc - n:+.0f}")
