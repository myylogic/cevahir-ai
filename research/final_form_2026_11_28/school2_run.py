# -*- coding: utf-8 -*-
"""The school course on new subject tables (school2.json, written by school2_make.py), lived and examined.

    python school2_run.py [--seeds 0 1 2] [--out results/before_school2.jsonl]

For each seed a fresh ``cevher.Cevahir()`` lives the course of school2.json in its order (a sentence is told, a
dialogue is watched) and is then asked the examination; nothing of the answers is lived. These are the calls the
yardstick's school battery makes on the final form (``yardstick.school`` with ``--who new``).

Every answer is graded as that battery grades, by the yardstick's own rule (``yardstick.verdict``: the words of what
was said, lower-cased by the Turkish rule, closing marks apart, against the words of the key): right, silent or
wrong. The verdicts are counted by the kind of question (the kind's name up to its colon: recall, deduction,
composition, relation, control) and by subject and kind. The counts by kind are printed, and a row a seed is
appended to ``--out`` with the commit of the code (``yardstick.CODE``, as the yardstick labels its rows) and the
digest of the set. A row holds what a school row of the yardstick holds: the lessons lived, their characters, the
questions asked, the seconds of the life and of the answers, the counts, the mind's size, and up to forty of the
questions that were not answered rightly, with what was said.

school2.json is checked against the digest written here before every run. The default ``--out`` is the file of the
rows taken before the next study changes the mind; rows taken later belong in another file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import yardstick as Y  # noqa: E402

SCHOOL2_SHA256 = "94bfc5f18b46aa67a948ad6e232d4de6a6d438b06e070dd52a3377de9cce0700"
VERDICTS = ("right", "silent", "wrong")


def the_set() -> list:
    """The courses and examinations of school2.json, one for each seed, after its digest is checked."""
    with open(os.path.join(HERE, "school2.json"), "rb") as f:
        blob = f.read()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != SCHOOL2_SHA256:
        raise SystemExit("school2.json is not the frozen set: %s" % digest)
    return json.loads(blob.decode("utf-8"))["seeds"]


def examine(course: list, examination: list) -> dict:
    """A fresh mind lives ``course`` and is asked ``examination``: the row of ``yardstick.school`` without the
    labels of the run."""
    from cevher import Cevahir
    c = Cevahir()
    t0 = time.time()
    for lesson in course:
        if lesson[0] == "tell":
            c.tell(lesson[1])
        else:
            c.watch(lesson[1], lesson[2])
    life_s = time.time() - t0
    t0 = time.time()
    said = c.answers([e["q"] for e in examination], limit=20)
    answers_s = time.time() - t0
    kinds, subjects, bad = {}, {}, []
    for e, got in zip(examination, said):
        v = Y.verdict(got, e["key"])
        kinds.setdefault(e["kind"].split(":")[0], Counter())[v] += 1
        subjects.setdefault(e["subject"], {}).setdefault(e["kind"], Counter())[v] += 1
        if v != "right" and len(bad) < 40:
            bad.append({"subject": e["subject"], "kind": e["kind"], "q": e["q"], "key": e["key"], "said": got,
                        "verdict": v})
    chars = sum(len(" ".join(x[1:])) + 2 for x in course)
    return {"lessons": len(course), "life_chars": chars, "asked": len(examination), "life_s": round(life_s, 2),
            "answers_s": round(answers_s, 2), "kinds": {k: dict(v) for k, v in sorted(kinds.items())},
            "subjects": {n: {k: dict(v) for k, v in ks.items()} for n, ks in subjects.items()},
            "stats": c.size(), "not_right": bad}


def counts(kinds: dict) -> str:
    return "; ".join("%s %s" % (k, " / ".join(str(v.get(x, 0)) for x in VERDICTS)) for k, v in sorted(kinds.items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="the seeds to run (default: every seed)")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "before_school2.jsonl"))
    a = ap.parse_args()
    a.who = "new"
    parts = the_set()
    if a.seeds is not None and set(a.seeds) - {part["seed"] for part in parts}:
        ap.error("school2.json holds the seeds %s" % [part["seed"] for part in parts])
    total = {}
    print("== school2.json %s, code %s (right / silent / wrong) ==" % (SCHOOL2_SHA256[:16], Y.CODE), flush=True)
    for part in parts:
        if a.seeds is not None and part["seed"] not in a.seeds:
            continue
        row = examine(part["course"], part["examination"])
        Y.put(a, {"battery": "school2", "set_sha256": SCHOOL2_SHA256, "seed": part["seed"], **row})
        print("  seed %d: %s" % (part["seed"], counts(row["kinds"])), flush=True)
        for kind, got in row["kinds"].items():
            total.setdefault(kind, Counter()).update(got)
    print("  all seeds run: %s" % counts(total), flush=True)


if __name__ == "__main__":
    main()
