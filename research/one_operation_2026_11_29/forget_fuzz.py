# -*- coding: utf-8 -*-
"""Exact forgetting on random lives: a random life, then 1 to 10 entries more, which are forgotten again, the last
first and in a random order; everything Cevahir holds (``state_digest``) compared with what it held before them.

    python forget_fuzz.py [--lives 60] [--full 8] [--note TEXT]

A life mixes every kind of entry: sentences told, dialogues watched, short texts and long ones read, source code
read by lines, and conversation turns left unjudged, judged right and judged wrong (silent ones too), over a small
vocabulary, so that keys come to hold more than seven values and ties give way even in tables with room. ``--full``
lives are lived in tables that are full (1 MB for both). A row is appended to ``results/forget_fuzz.jsonl``.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
from cevher import Cevahir  # noqa: E402
from cevher.cevahir import OVERHEAD_MB  # noqa: E402

W = "ali veli ece can kedi köpek kuş masa defter kapı mavi sarı yeşil kırmızı ev okul park uçar yüzer koşar bir iki üç".split()


def sentence(r) -> str:
    return " ".join(r.choice(W) for _ in range(r.randint(1, 5))) + r.choice([" .", " .", " ?", ""])


def entry(c, r) -> None:
    k = r.random()
    if k < 0.25:
        c.tell(sentence(r))
    elif k < 0.50:
        c.watch(sentence(r), sentence(r))
    elif k < 0.58:
        c.read(" ".join(sentence(r) for _ in range(r.randint(2, 4))))
    elif k < 0.62:
        c.read(" ".join(sentence(r) for _ in range(900)))                    # a long text: many ties at once
    elif k < 0.65:
        c.read("\n".join("x%d = f ( %d )" % (r.randint(0, 9), r.randint(0, 9)) for _ in range(700)), code=True)
    else:
        c.converse(sentence(r))
        g = r.random()
        if g < 0.3:
            c.feedback(True)
        elif g < 0.5:
            c.feedback(False)


def one(seed: int, budget: int, fill: int, last_first: bool):
    r = random.Random(seed)
    c = Cevahir(budget_mb=budget, ledger=True)
    if fill:
        c.read(" ".join(sentence(r) for _ in range(fill)))
    for _ in range(r.randint(5, 25)):
        entry(c, r)
    c.flush()
    before, n = c.state_digest(), len(c.entries)
    gone = c.store.let_go + c.letters.T.let_go
    for _ in range(r.randint(1, 10)):
        entry(c, r)
    c.flush()
    gave = c.store.let_go + c.letters.T.let_go > gone
    order = list(range(n, len(c.entries)))
    r.shuffle(order)
    if last_first:
        order.sort(reverse=True)
    for k in order:
        c.forget(k)
    return c.state_digest() == before, gave


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lives", type=int, default=60)
    ap.add_argument("--full", type=int, default=8)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    code = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    if subprocess.run(["git", "-C", REPO, "diff", "--quiet", "HEAD", "--", ":(glob)cevher/**/*.py"]).returncode:
        code += " and changes not committed"
    row, t0 = {"code": code, "what": "exact forgetting on random lives", "note": a.note}, time.time()
    for last_first in (True, False):
        room = [one(s, 512, 0, last_first) for s in range(a.lives)]
        full = [one(1000 + s, OVERHEAD_MB + 1, 60000, last_first) for s in range(a.full)]
        name = "last first" if last_first else "random order"
        row[name] = {"with_room_not_equal": sum(not e for e, _ in room), "with_room": a.lives,
                     "with_room_ties_gave_way": sum(g for _, g in room),
                     "every_one_not_equal_had_ties_give_way": all(g for e, g in room if not e),
                     "full_not_equal": sum(not e for e, _ in full), "full": a.full}
    row["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(row, ensure_ascii=False))
    if "not committed" not in code or a.note:
        with open(os.path.join(HERE, "results", "forget_fuzz.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
