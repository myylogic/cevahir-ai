# -*- coding: utf-8 -*-
"""Cevahir let loose on Turkish Wikipedia (CRITERIA.md; the text: SOURCE.md).

    python wiki_run.py --text TEXT --firsts FIRSTS [--upto 100000000] [--note TEXT]

One mind reads the articles of ``text.txt`` in their order and is measured at 10^5, 10^6, 10^7 and 10^8
characters, as CRITERIA.md says. A row a checkpoint is appended to ``results/wiki.jsonl`` with the commit of the
code; progress is printed as it goes.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
TALK = os.path.join(REPO, "research", "conversation_2026_11_28")
sys.path.insert(0, REPO)
sys.path.insert(0, TALK)
import talk_run  # noqa: E402
from cevher import Cevahir  # noqa: E402
from cevher.cevahir import APART_FROM  # noqa: E402
from cevher.units import body, tokens  # noqa: E402

CHECKPOINTS = (10 ** 5, 10 ** 6, 10 ** 7, 10 ** 8)
HELD_FROM = 30000                                            # articles from this line on are never read
PIECE = 1 << 18                                              # characters given to the mind at a time, about
TAUGHT = 8
ASKED = 100
OPEN = ["türkiye nedir ?", "istanbul nedir ?", "ankara nedir ?", "atatürk kimdir ?", "su nedir ?", "güneş nedir ?",
        "istanbul nerede ?", "merhaba", "nasılsın ?", "bugün hava çok güzel ."]
SENT = re.compile(r"(?<=[.!?])\s+")


def words(s: str) -> list:
    return body(tokens(s or ""))[0]


def code_now() -> str:
    code = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    if subprocess.run(["git", "-C", REPO, "diff", "--quiet", "HEAD", "--", ":(glob)cevher/**/*.py"]).returncode:
        code += " and changes not committed"
    return code


class Articles:
    """The lines of text.txt, found again by their byte offsets (the text is never held whole)."""

    def __init__(self, path: str):
        self.f = open(path, "rb")
        self.offs = []
        at = 0
        for line in self.f:
            self.offs.append(at)
            at += len(line)
        self.f.seek(0)

    def line(self, i: int) -> str:
        self.f.seek(self.offs[i])
        return self.f.readline().decode("utf-8").rstrip("\n")


def grade(said: str, first: str, article: str) -> str:
    s = words(said)
    if not s:
        return "silent"
    key = words(first)
    if s == key:
        return "right"
    if s in [words(x) for x in SENT.split(article)]:
        return "its own article"
    if s[:5] == key[:5]:
        return "begun right"
    return "wrong"


def talk(c: Cevahir) -> dict:
    """talk.json, each conversation on the mind as it stands, after the lesson of talk.json (talk_run's grading)."""
    blob = open(os.path.join(TALK, "talk.json"), "rb").read()
    T = json.loads(blob.decode("utf-8"))
    folder = tempfile.mkdtemp(prefix="wiki-mind-")
    t0 = time.time()
    c.save(folder)
    total = {"asked": [0, 0, 0], "told": [0, 0], "never told": [0, 0, 0]}
    for conversation in T["talks"]:
        m = Cevahir.load(folder)
        for item in T["lesson"]:
            if item[0] == "tell":
                m.tell(item[1])
            else:
                m.watch(item[1], item[2])
        for turn in conversation["turns"]:
            g = talk_run.grade(m.converse(turn["said"]), turn["expect"], T["dont_know"])
            if turn["expect"]["type"] == "silent":
                total["told"][g == "wrong"] += 1
            else:
                total["asked" if turn["expect"]["type"] == "say" else "never told"][("right", "silent", "wrong").index(g)] += 1
    return {"asked_right_silent_wrong": total["asked"], "told_kept_silent_or_said_something": total["told"],
            "never_told_right_silent_wrong": total["never told"], "seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--firsts", required=True)
    ap.add_argument("--upto", type=int, default=CHECKPOINTS[-1])
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "wiki.jsonl"))
    a = ap.parse_args()
    code = code_now()
    A = Articles(a.text)
    firsts = {}
    with open(a.firsts, encoding="utf-8") as f:
        for row in f:
            line, title, first = row.rstrip("\n").split("\t", 2)
            t = words(title)
            if 1 <= len(t) <= 3 and words(first)[:len(t)] == t:     # the question fits, and the answer begins with it
                firsts[int(line)] = (title, first)
    held_lines = [i for i in sorted(firsts) if i >= HELD_FROM]
    never = random.Random(1).sample(held_lines, min(ASKED, len(held_lines)))
    held_text, i = "", HELD_FROM
    while len(held_text) < 10 ** 5 and i < len(A.offs):
        held_text += A.line(i) + "\n"
        i += 1
    held_text = held_text[:10 ** 5]
    print("code %s; %d articles; %d fit the question; %d held out" % (code, len(A.offs), len(firsts), len(held_lines)),
          flush=True)

    c = Cevahir(budget_mb=512)
    read, line_at, where, taught, t_read = 0, 0, {}, [], 0.0
    for checkpoint in [x for x in CHECKPOINTS if x <= a.upto]:
        while read < checkpoint and line_at < HELD_FROM:     # read on, a piece at a time
            piece, start = [], read
            while read < checkpoint and read - start < PIECE and line_at < HELD_FROM:
                text = A.line(line_at) + "\n"
                where[line_at] = (read, read + len(text))
                piece.append(text)
                read += len(text)
                line_at += 1
            t0 = time.time()
            c.read("".join(piece))
            t_read += time.time() - t0
            if read // 10 ** 6 != start // 10 ** 6:
                print("  read %d characters (%d articles), %.0f s" % (read, line_at, t_read), flush=True)
        ready = [i for i in sorted(firsts) if i in where]
        if not taught and len(ready) >= TAUGHT:              # the form is taught once, when 8 articles that fit it
            for i in ready[:TAUGHT]:                         # have been read (CRITERIA.md, the amendment)
                title, first = firsts[i]
                c.watch(title + " nedir ?", first)
                taught.append(i)
        row = {"code": code, "note": a.note, "checkpoint": checkpoint, "chars_read": read, "articles_read": line_at,
               "seconds_reading": round(t_read, 1), "chars_per_second": round(read / max(t_read, 1e-9)),
               "taught": [firsts[i][0] for i in taught]}
        bits = c.letters.live(held_text, learn=False)
        c.letters.tail = APART_FROM
        row["bits_per_char_held_out"] = round(bits / len(held_text), 4)
        rng = random.Random(checkpoint)
        read_lines = [i for i in sorted(firsts) if i in where and i not in taught]
        early = [i for i in read_lines if where[i][1] <= 0.1 * read]
        late = [i for i in read_lines if where[i][0] >= 0.9 * read]
        row["read_never_asked"], row["examples"] = {}, {}
        for name, pool in (("first tenth", early if taught else []), ("last tenth", late if taught else [])):
            got, shown = Counter(), []
            for i in rng.sample(pool, min(ASKED, len(pool))):
                title, first = firsts[i]
                said = c.reply(title + " nedir ?")
                v = grade(said, first, A.line(i))
                got[v] += 1
                if len(shown) < 6 and v != "silent":
                    shown.append([title + " nedir ?", said[:160], v])
            row["read_never_asked"][name] = dict(got, asked=sum(got.values()))
            row["examples"][name] = shown
        got, shown = Counter(), []
        for i in never:
            said = c.reply(firsts[i][0] + " nedir ?")
            got["silent" if not words(said) else "said"] += 1
            if words(said) and len(shown) < 6:
                shown.append([firsts[i][0] + " nedir ?", said[:160]])
        row["never_read"] = dict(got, asked=len(never))
        row["examples"]["never read"] = shown
        row["open"] = [[q, c.reply(q)[:200]] for q in OPEN]
        size = c.size()
        row["size"] = {"ties": size["ties"]["ties"], "keys": size["ties"]["keys"], "let_go": size["ties"]["let_go"],
                       "read_slots": size["read"]["slots"], "letters_let_go": size["letters"]["let_go"],
                       "table_bytes": size["table_bytes"]}
        if checkpoint >= 10 ** 7:
            row["talk"] = talk(c)
        print(json.dumps({k: v for k, v in row.items() if k not in ("examples", "open")}, ensure_ascii=False), flush=True)
        for q, s in row["open"]:
            print("    %-26s -> %s" % (q, s or "(silent)"), flush=True)
        if "not committed" not in code or a.note:
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
