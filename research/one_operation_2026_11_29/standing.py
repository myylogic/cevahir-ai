# -*- coding: utf-8 -*-
"""The standing rows: every battery the package answers today, run on one commit (CRITERIA.md).

    python standing.py run --scan SCAN [--logs FOLDER] [--only NAME ...]   # every battery, three at a time
    python standing.py own [--note TEXT]                                   # the rows only this study takes
    python standing.py table [--code COMMIT]                               # the rows of one commit, side by side

``run`` starts each battery's own runner (they append to their own results files, each row with the commit) and
then ``own``. Nothing is run on code that is not committed, except with ``--note`` (a row "tried and not taken").

The rows only this study takes (``results/standing.jsonl``):

- ``lessons twice``: the 36 lessons and ``cevher/dersler/konusma.txt`` lived in two rounds, then every lesson
  dialogue and every examination line asked once; the lesson dialogues not answered rightly are listed.
- ``lessons before shown``: every lesson dialogue asked once BEFORE it is watched, in the order of the lessons
  (what the mind says to a question it has not been shown, after everything before it).
- ``greetings``: the lesson of ``talk.json`` with two greetings added, each answered with itself; then the
  conversations of ``talk.json``. A mind that takes a greeting's echo for a rule answers every statement.
- ``a scan life``: the seconds and the ties and keys of the SCAN life of seed 0, for each split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FINAL = os.path.join(REPO, "research", "final_form_2026_11_28")
SPEAK = os.path.join(REPO, "research", "speaking_at_length_2026_11_28")
TALK = os.path.join(REPO, "research", "conversation_2026_11_28")
OUT = os.path.join(HERE, "results", "standing.jsonl")
GREETINGS = [("günaydın", "günaydın"), ("iyi geceler", "iyi geceler")]


def code_now() -> str:
    code = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    if subprocess.run(["git", "-C", REPO, "diff", "--quiet", "HEAD", "--", ":(glob)cevher/**/*.py"]).returncode:
        code += " and changes not committed"
    return code


def jobs(scan: str) -> list:
    py = sys.executable
    out = [("scan seed %d" % seed, FINAL, [py, "yardstick.py", "scan", "--who", "new", "--scan", scan, "--test", "50",
                                           "--seed", str(seed)]) for seed in (0, 3, 4)]
    out += [("school", FINAL, [py, "yardstick.py", "school", "--who", "new"]),
            ("change", FINAL, [py, "yardstick.py", "change", "--who", "new"]),
            ("dialogues", FINAL, [py, "yardstick.py", "dialogues", "--who", "new"]),
            ("scan in a small table", FINAL, [py, "kill.py", "scan", "--scan", scan, "--stores", "slots",
                                              "--fractions", "79", "90"]),
            ("exact", FINAL, [py, "gates.py", "exact"]),
            ("curve", SPEAK, [py, "curve_run.py"]), ("inherit", SPEAK, [py, "inherit_run.py"]),
            ("talk", TALK, [py, "talk_run.py"])]
    out += [("speak set %d" % n, SPEAK, [py, "speak_run.py", "--set", str(n)]) for n in (1, 2, 3, 4)]
    for name in ("school2_run.py",):                         # the fresh sets, once they exist
        if os.path.exists(os.path.join(FINAL, name)):
            out.append((name[:-7], FINAL, [py, name]))
    if os.path.exists(os.path.join(TALK, "talk2_run.py")):
        out.append(("talk2 dev", TALK, [py, "talk2_run.py", "--file", "talk2_dev.json", "--condition", "all"]))
        out.append(("talk2 frozen", TALK, [py, "talk2_run.py", "--file", "talk2.json", "--condition", "all"]))
    return out


def run(a) -> None:
    logs = a.logs or tempfile.mkdtemp(prefix="standing-")
    os.makedirs(logs, exist_ok=True)
    todo = [j for j in jobs(a.scan) if not a.only or any(o in j[0] for o in a.only)]
    if not a.only or "own" in a.only:
        todo.append(("own", HERE, [sys.executable, "standing.py", "own"] + (["--scan", a.scan] if a.scan else [])))
    print("commit %s; %d batteries; logs in %s" % (code_now(), len(todo), logs), flush=True)
    running, t00 = [], time.time()
    while todo or running:
        while todo and len(running) < a.at_once:
            name, cwd, cmd = todo.pop(0)
            f = open(os.path.join(logs, name.replace(" ", "_") + ".log"), "w", encoding="utf-8")
            running.append((name, subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT), time.time(), f))
        time.sleep(1.0)
        for item in list(running):
            name, p, t0, f = item
            if p.poll() is not None:
                f.close()
                running.remove(item)
                print("  %-24s rc %d  %6.0f s" % (name, p.returncode, time.time() - t0), flush=True)
    print("all done in %.0f s" % (time.time() - t00), flush=True)


# ------------------------------------------------------------------------------------- the rows of this study ----
def put(a, row: dict) -> None:
    row = {"code": code_now(), "note": a.note, **row}
    print(json.dumps({k: v for k, v in row.items() if k not in ("not_right", "wrong_lines")}, ensure_ascii=False), flush=True)
    if "not committed" not in row["code"] or a.note:
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def lessons_twice(a, Y, Cevahir) -> None:
    folder = tempfile.mkdtemp(prefix="standing-lessons-")
    paths = Y.lesson_files(folder) + [os.path.join(REPO, "cevher", "dersler", "konusma.txt")]
    c, asked, exam, t0 = Cevahir(), [], [], time.time()
    for rnd in range(2):
        for p in paths:
            taught, q, e = Y.lesson_lines(p)
            if rnd == 0:
                asked += q
                exam += e
            for line in taught:
                if "\t" in line:
                    said, answer = line.split("\t", 1)
                    c.watch(said.strip(), answer.strip())
                else:
                    c.tell(line)
    counts, lines = {}, []
    for kind, items in (("lesson", asked), ("examination", exam)):
        got = Counter()
        for q, key in items:
            s = c.reply(q)
            v = "silent" if Y.is_silent(s) else ("right" if Y.judge(s, key)[0] else "wrong")
            got[v] += 1
            if v != "right":
                lines.append({"kind": kind, "q": q, "said": s[:90], "key": key[:90], "verdict": v})
        counts[kind] = dict(got)
    put(a, {"row": "lessons twice", "lesson_dialogues": counts["lesson"], "examination_lines": counts["examination"],
            "seconds": round(time.time() - t0, 1), "not_right": lines})


def lessons_before_shown(a, Y, Cevahir) -> None:
    folder = tempfile.mkdtemp(prefix="standing-lessons-")
    paths = Y.lesson_files(folder) + [os.path.join(REPO, "cevher", "dersler", "konusma.txt")]
    c, got, wrong, t0 = Cevahir(), Counter(), [], time.time()
    for p in paths:
        taught, _, _ = Y.lesson_lines(p)
        for line in taught:
            if "\t" in line:
                said, answer = [x.strip() for x in line.split("\t", 1)]
                s = c.reply(said)
                v = "silent" if Y.is_silent(s) else ("right" if Y.judge(s, answer)[0] else "wrong")
                got[v] += 1
                if v == "wrong":
                    wrong.append({"q": said, "said": s[:90], "key": answer[:90]})
                c.watch(said, answer)
            else:
                c.tell(line)
    put(a, {"row": "lessons before shown", "asked": sum(got.values()), "right": got["right"], "silent": got["silent"],
            "wrong": got["wrong"], "seconds": round(time.time() - t0, 1), "wrong_lines": wrong})


def greetings(a, Cevahir) -> None:
    sys.path.insert(0, TALK)
    import talk_run
    blob = open(os.path.join(TALK, "talk.json"), "rb").read()
    assert hashlib.sha256(blob).hexdigest() == open(os.path.join(TALK, "talk.sha256")).read().split()[0]
    T = json.loads(blob.decode("utf-8"))
    total, t0 = {"asked": [0, 0, 0], "told": [0, 0], "never told": [0, 0, 0]}, time.time()
    for talk in T["talks"]:
        c = Cevahir(ledger=False)
        for item in T["lesson"]:
            if item[0] == "tell":
                c.tell(item[1])
            else:
                c.watch(item[1], item[2])
        for said, answer in GREETINGS:
            c.watch(said, answer)
        for turn in talk["turns"]:
            g = talk_run.grade(c.converse(turn["said"]), turn["expect"], T["dont_know"])
            if turn["expect"]["type"] == "silent":
                total["told"][g == "wrong"] += 1
            else:
                total["asked" if turn["expect"]["type"] == "say" else "never told"][("right", "silent", "wrong").index(g)] += 1
    put(a, {"row": "greetings", "asked_right_silent_wrong": total["asked"],
            "told_kept_silent_or_said_something": total["told"], "never_told_right_silent_wrong": total["never told"],
            "seconds": round(time.time() - t0, 1)})


def scan_life(a, Y, Cevahir) -> None:
    if not a.scan:
        return
    for split in Y.SCAN_FILES:
        _, lived, life, test = Y.scan_life(a.scan, split, 0, 1000, 50)
        c, t0 = Cevahir(), time.time()
        for command, answer in life:
            c.watch(" ".join(command), " ".join(answer) + " .")
        seconds = time.time() - t0
        size = c.size()["ties"]
        said = c.answers([" ".join(q) for q, _ in test])
        got = Counter(Y.verdict(s, " ".join(key)) for s, (_, key) in zip(said, test))
        put(a, {"row": "a scan life", "split": split, "seed": 0, "watched": len(life), "life_s": round(seconds, 1),
                "ties": size["ties"], "keys": size["keys"], "ties_and_keys": size["ties"] + size["keys"],
                "let_go": size["let_go"], "not_kept": size["not_kept"], "right": got["right"], "silent": got["silent"],
                "wrong": got["wrong"]})


def own(a) -> None:
    sys.path.insert(0, REPO)
    sys.path.insert(0, FINAL)
    import yardstick as Y
    from cevher import Cevahir
    which = a.only or ["lessons twice", "lessons before shown", "greetings", "a scan life"]
    if "lessons twice" in which:
        lessons_twice(a, Y, Cevahir)
    if "lessons before shown" in which:
        lessons_before_shown(a, Y, Cevahir)
    if "greetings" in which:
        greetings(a, Cevahir)
    if "a scan life" in which:
        scan_life(a, Y, Cevahir)


# ------------------------------------------------------------------------------------------------ the table ------
def rows_of(path: str, code: str) -> list:
    out = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if str(row.get("code", "")).startswith(code) and not row.get("note"):
                    out.append(row)
    return out


def table(a) -> None:
    code = a.code or code_now()
    print("the standing rows of %s" % code)
    y = rows_of(os.path.join(FINAL, "results", "yardstick.jsonl"), code)
    for seed in (0, 3, 4):
        rs = [r for r in y if r.get("battery") == "scan" and r.get("seed") == seed and r.get("who") == "new"]
        last = {r["split"]: r for r in rs}
        if last:
            print("  scan seed %d: right %d silent %d wrong %d of %d; life %.0f s" % (
                seed, sum(r["right"] for r in last.values()), sum(r["silent"] for r in last.values()),
                sum(r["wrong"] for r in last.values()), sum(r["asked"] for r in last.values()),
                sum(r["life_s"] for r in last.values())))
    for battery in ("school", "change", "dialogues"):
        for r in [r for r in y if r.get("battery") == battery and r.get("who") == "new"][-3:]:
            keep = {k: v for k, v in r.items() if k in ("seed", "kinds", "right", "silent", "wrong", "old", "asked",
                                                        "after", "examination", "rounds", "exam")}
            print("  %-9s %s" % (battery, json.dumps(keep, ensure_ascii=False)[:230]))
    for r in rows_of(os.path.join(FINAL, "results", "kill.jsonl"), code)[-6:]:
        print("  kill      %s" % json.dumps({k: v for k, v in r.items() if k in ("split", "store", "fraction", "right",
                                                                                "silent", "wrong", "store_bytes",
                                                                                "fraction_of_today")})[:200])
    g = [r for r in rows_of(os.path.join(FINAL, "results", "gates.jsonl"), code) if r.get("gate") == "G4"]
    if g:
        print("  exact     %d cases; equal in all: %s; everything equal in all that say: %s" % (
            len(g), all(r.get("equal", True) for r in g), all(r.get("everything_equal", True) for r in g)))
    for r in rows_of(os.path.join(SPEAK, "results", "speak.jsonl"), code)[-4:]:
        print("  speak     %s" % json.dumps({k: v for k, v in r.items() if k not in ("rows", "code", "by_kind")},
                                            ensure_ascii=False)[:260])
    for name in ("curve", "inherit"):
        for r in rows_of(os.path.join(SPEAK, "results", name + ".jsonl"), code)[-3:]:
            print("  %-9s %s" % (name, json.dumps({k: v for k, v in r.items() if k not in ("rows", "code")},
                                                 ensure_ascii=False)[:260]))
    for r in rows_of(os.path.join(TALK, "results", "talk.jsonl"), code)[-1:]:
        print("  talk      asked %s told %s never told %s" % (r["asked_right_silent_wrong"],
                                                              r["told_kept_silent_or_said_something"],
                                                              r["never_told_right_silent_wrong"]))
    for r in rows_of(OUT, code):
        print("  %-9s %s" % ("own", json.dumps({k: v for k, v in r.items() if k not in ("not_right", "wrong_lines", "code",
                                                                                         "note")}, ensure_ascii=False)[:260]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run", "own", "table"])
    ap.add_argument("--scan", default="")
    ap.add_argument("--logs", default="")
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--at-once", type=int, default=3)
    ap.add_argument("--note", default="")
    ap.add_argument("--code", default="")
    a = ap.parse_args()
    {"run": run, "own": own, "table": table}[a.what](a)


if __name__ == "__main__":
    main()
