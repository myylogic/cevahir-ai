# -*- coding: utf-8 -*-
"""A school course on new subject tables, written on 29 November 2026 and frozen before any mind lived it.

    python school2_make.py            # checks the tables, writes school2.json and school2.sha256 beside this file
    python school2_make.py --check    # the checks only; nothing is written

The school of the earlier studies (research/living_mind_2026_11_22/t_school.py) draws its seven subjects from fixed
tables. A new seed of it changes which numbers and pairs are asked and the order of the lessons, but the words stay,
so most of its questions are those of the seeds already run. This file builds the same course from other tables.

What is the same as in t_school.py: the seven kinds of lesson, the kinds of examination question, the sizes of the
tables, and the way lessons and questions are built from them. ``built`` below is ``t_school.subjects`` with the
tables passed in, and ``ordered`` is ``t_school.course``; the fifth check gives them t_school.py's own tables and
finds t_school.py's lessons and examinations, item for item. A course is every lesson three times, each time in one
shuffled order: 199 lessons a time, 597 in all, and 135 questions.

- deduction (``biyoloji``, ``fen``): a member is told to be of a class, the class is told to do something, and the
  question is asked of two members of each class; the three others are asked in the examination only.
- composition (``kimya``, ``kodlama``, ``yapı``): parts answered alone and in some combinations; asked of
  combinations never shown, and of a part shown only alone.
- relation (``matematik``, ``müzik``): a told sequence and a question answered with what follows in it; asked of the
  places never asked. ``control``: the sum of two numbers that were never added, which nothing lived says.
- ``recall``: what was asked during the lessons, asked again.

What is new: every word of the tables and every word of the questions.

- ``biyoloji``: four kinds of animal by how they feed (t_school.py: mammals, birds, fish, reptiles by what they do).
- ``fen``: legumes, fabrics and papers by what getting wet does to them (t_school.py: solids, liquids and gases by
  what heating does to them).
- ``kimya``: ten other elements with their symbols, and the pairs of them.
- ``matematik``: counting by hundreds, 100 to 2000 (t_school.py: 1 to 20). "One more" is one step of that sequence
  (100 more), and the sums are of hundreds.
- ``kodlama``: looking a name up in a table (``price [ x ]``, ``count [ x ]``) and a difference (``a - b``), in
  Python (t_school.py: ``print ( x )``, ``len ( x )``, ``a + b``).
- ``müzik``: the scale of the rast makam of Turkish music, by the names of its pitches (t_school.py: do re mi). Its
  eighth pitch has a name of its own (gerdaniye), so the told scale does not end with the word it begins with, as
  "do re mi fa sol la si do" does. No answer holds the eighth pitch, there or here.
- ``yapı``: structures built of three kinds of piece, a structure built twice, and one built on another
  (t_school.py: shapes drawn with three moves, a shape drawn twice, and one drawn after another).

As in t_school.py, one question word is shared by the two subjects of deduction ("nasıl"; there "ne") and one by
chemistry and mathematics ("hangisi"; there "nedir").

The draws are new too. t_school.py seeds its generator with the seed alone; here it is seeded with a phrase that
names this course (``draws``), so that which items are held back and the order of the lessons are not those of any
course the earlier batteries ran. The three seeds are 0, 1 and 2.

The checks (``check``; run before anything is written, and by ``--check``):

1. No word of t_school.py's tables occurs here: no member, class word, property word, element or symbol, command
   word, or token of an answer (numbers, notes, moves, code). The words are read from t_school.py's tables and from
   the lessons and examinations it builds (seeds 0 to 5), not from a list copied here. The only tokens the two
   courses share are the two closing marks and the article "bir" of "x bir y-dir .".
2. No name of the tables here is a word of the held-out generator's pools (heldout_make.py: every string of its
   source is read, its docstring and ``main`` apart). The tokens the course shares with those pools are printed:
   the closing marks, "bir", and the two question words "nasıl" and "hangisi".
3. Every name of the tables is one token, in lower case, and stands in one table only; no word of a question or of
   the code is a name.
4. Every question has one answer; a question of the examination was a question of the lessons exactly when its
   kind is recall; the counts of lessons and of questions by kind are those of t_school.py.
5. With t_school.py's tables in the place of these, ``built`` and ``ordered`` give t_school.py's lessons,
   examinations and courses (seeds 0 to 5).

school2.json holds, for each of the three seeds, the course in the order it is lived and the examination with its
keys. Once written it is not written again: if the file exists and differs from what the tables give, this stops.

The checks import t_school.py, and t_school.py imports torch. school2_run.py, which lives the course, reads
school2.json and needs neither.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from types import SimpleNamespace
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import yardstick as Y  # noqa: E402  (the grader's tokens; it also puts t_school.py's folder on the path)

SEEDS = (0, 1, 2)

# ------------------------------------------------------------------------------------------------ the teacher's tables
# class: (what a member is told to be, the class as told, what the class does, its members)
FEEDERS = {"kemirgen": ("kemirgendir", "kemirgenler", "kemirir", ["sincap", "fare", "kunduz", "hamster", "kobay"]),
           "yırtıcı": ("yırtıcıdır", "yırtıcılar", "avlanır", ["aslan", "kaplan", "leopar", "çakal", "vaşak"]),
           "otçul": ("otçuldur", "otçullar", "otlar", ["geyik", "koyun", "keçi", "zebra", "zürafa"]),
           "asalak": ("asalaktır", "asalaklar", "emer", ["kene", "pire", "bit", "sülük", "tenya"])}
WETTED = {"baklagil": ("baklagildir", "baklagiller", "şişer", ["nohut", "fasulye", "mercimek", "bezelye", "börülce"]),
          "kumaş": ("kumaştır", "kumaşlar", "çeker", ["keten", "kadife", "yün", "ipek", "saten"]),
          "kağıt": ("kağıttır", "kağıtlar", "buruşur", ["karton", "mukavva", "peçete", "parşömen", "aydınger"])}
ELEMENTS = {"li": "lityum", "mg": "magnezyum", "al": "alüminyum", "p": "fosfor", "f": "flor", "br": "brom",
            "i": "iyot", "ag": "gümüş", "au": "altın", "hg": "cıva"}
VARIABLES = ["ekmek", "peynir", "bal", "tuz", "un", "yumurta", "sirke", "simit", "ayran", "lokum"]
PITCHES = ["rast", "dügah", "segah", "çargah", "neva", "hüseyni", "eviç"]
STRUCTURES = {"sütun": ["dik", "dik"], "dirsek": ["dik", "yatık"], "kiriş": ["yatık", "yatık"],
              "kademe": ["dik", "eğik", "dik"], "çengel": ["dik", "eğik"]}

NEW = SimpleNamespace(
    deduction=(("biyoloji", FEEDERS, "{x} nasıl beslenir ?"), ("fen", WETTED, "{x} ıslanınca nasıl değişir ?")),
    chemistry="kimya", elements=ELEMENTS,
    only_alone=["ag", "au", "hg"],                           # elements shown only alone (as SCAN's "jump")
    held_pairs=[("li", "f"), ("mg", "br"), ("al", "i"), ("p", "f"), ("br", "li"), ("i", "mg")],
    which="%s hangisi ?", holds="%s %s neleri içerir ?",
    mathematics="matematik", step=100,                       # the counted sequence: 100 200 ... 2000
    follows="%d ardılı hangisi ?", add="%d ve %d topla", plus_one="relation: plus one step",
    coding="kodlama", variables=VARIABLES,
    new_variables=["simit", "ayran", "lokum"],               # never used in a lesson
    code={"%s fiyatı": "price [ %s ]", "%s adedi": "count [ %s ]"},      # the first is asked again (recall)
    code2=("%s eksi %s hesapla", "%s - %s"),
    music="müzik", pitches=PITCHES, eighth="gerdaniye", three_up="%s perdesinden üçlü çal",
    shown_from=(0, 2, 4),                                    # the pitches (of the first five) the three are shown from
    building="yapı", structures=STRUCTURES,
    new_structure="çengel",                                  # shown only alone
    build={"{x} kur": lambda x: x, "ikiz {x} kur": lambda x: x + x},     # the first is the plain command
    build2={"{x} üstüne {y} kur": lambda x, y: x + y},
    held_builds={("ikiz {x} kur", "dirsek"), ("{x} üstüne {y} kur", ("kademe", "kiriş"))})

SHARED = {".", "?", "bir"}                                   # all the two courses may share: closing marks, an article
KINDS = {"recall": 43, "deduction": 21, "composition": 41, "relation": 22, "control": 8}     # t_school.py's counts


def draws(what: str, seed: int) -> random.Random:
    """The generator of one seed's draws: seeded with a phrase, not with the seed alone as t_school.py's is."""
    return random.Random("school2 %s %d" % (what, seed))


def built(t, rng: random.Random) -> Dict[str, Tuple[list, list]]:
    """{subject: (lessons, examination)} from the tables ``t``: a lesson is ("tell", sentence) or ("watch", question,
    answer); a question of the examination is (kind, question, the right answer). ``t_school.subjects``, statement
    for statement, with the tables and the words of the questions passed in."""
    out = {}
    for name, table, frame in t.deduction:
        lessons, exam = [], []
        for copula, plural, prop, members in table.values():
            for m in members:
                lessons.append(("tell", "%s bir %s ." % (m, copula)))
            lessons += [("tell", "%s %s ." % (plural, prop))] * 2
            for m in members[:2]:                            # asked of two; the three others never
                lessons.append(("watch", frame.format(x=m), "%s %s ." % (m, prop)))
                exam.append(("recall", frame.format(x=m), "%s %s" % (m, prop)))
            for m in members[2:]:
                exam.append(("deduction", frame.format(x=m), "%s %s" % (m, prop)))
        out[name] = (lessons, exam)

    lessons, exam = [], []                                   # chemistry: what a compound holds
    for sym, el in t.elements.items():
        lessons.append(("watch", t.which % sym, "%s ." % el))
        exam.append(("recall", t.which % sym, el))
    taught = [s for s in t.elements if s not in t.only_alone]
    for a in taught:
        for b in taught:
            if a == b:
                continue
            q, ans = t.holds % (a, b), "%s %s" % (t.elements[a], t.elements[b])
            if (a, b) in t.held_pairs:
                exam.append(("composition: a new pair", q, ans))
            else:
                lessons.append(("watch", q, ans + " ."))
    for new in t.only_alone:
        for other in rng.sample(taught, 3):
            for a, b in ((new, other), (other, new)):
                exam.append(("composition: an element seen only alone", t.holds % (a, b),
                             "%s %s" % (t.elements[a], t.elements[b])))
    out[t.chemistry] = (lessons, exam)

    lessons, exam = [], []                                   # mathematics: counting, one step more, any sum
    numbers = [str(t.step * i) for i in range(1, 21)]
    lessons += [("tell", " ".join(numbers) + " .")] * 3
    asked = set(rng.sample(range(1, 19), 9))
    for i in range(1, 20):
        q, ans = t.follows % (t.step * i), str(t.step * (i + 1))
        if i in asked:
            lessons.append(("watch", q, ans + " ."))
            exam.append(("recall", q, ans))
        else:
            exam.append(("relation: what follows", q, ans))
    plus = set(rng.sample(range(1, 19), 9))
    for i in range(1, 20):
        q, ans = t.add % (t.step * i, t.step), str(t.step * (i + 1))
        if i in plus:
            lessons.append(("watch", q, ans + " ."))
        else:
            exam.append((t.plus_one, q, ans))
    pairs = [(a, b) for a in range(2, 8) for b in range(2, 8)]
    rng.shuffle(pairs)
    for a, b in pairs[:18]:
        lessons.append(("watch", t.add % (t.step * a, t.step * b), "%d ." % (t.step * (a + b))))
    for a, b in pairs[18:26]:
        exam.append(("control: a sum never added", t.add % (t.step * a, t.step * b), str(t.step * (a + b))))
    out[t.mathematics] = (lessons, exam)

    lessons, exam = [], []                                   # coding (Python)
    old = [v for v in t.variables if v not in t.new_variables]
    again = next(iter(t.code))
    for v in old:
        for command, code in t.code.items():
            lessons.append(("watch", command % v, code % v + " ."))
        exam.append(("recall", again % v, t.code[again] % v))
    for v in t.new_variables:
        for command, code in t.code.items():
            exam.append(("composition: a new name", command % v, code % v))
    pair_list = [(a, b) for a in old for b in old if a != b]
    rng.shuffle(pair_list)
    for a, b in pair_list[:12]:
        lessons.append(("watch", t.code2[0] % (a, b), t.code2[1] % (a, b) + " ."))
    for a, b in pair_list[12:18]:
        exam.append(("composition: a new pair", t.code2[0] % (a, b), t.code2[1] % (a, b)))
    out[t.coding] = (lessons, exam)

    lessons, exam = [], []                                   # music: the scale and three pitches up from a pitch
    lessons += [("tell", " ".join(t.pitches + [t.eighth]) + " .")] * 3
    for i, n in enumerate(t.pitches[:5]):
        q, ans = t.three_up % n, " ".join(t.pitches[i:i + 3])
        if i in t.shown_from:
            lessons.append(("watch", q, ans + " ."))
            exam.append(("recall", q, ans))
        else:
            exam.append(("relation: three notes up", q, ans))
    out[t.music] = (lessons, exam)

    lessons, exam = [], []                                   # building: structures and two ways to combine them
    old_shapes = [s for s in t.structures if s != t.new_structure]
    plain = next(iter(t.build))
    lessons.append(("watch", plain.format(x=t.new_structure), " ".join(t.structures[t.new_structure]) + " ."))
    for form, make in t.build.items():
        for sh in old_shapes:
            q, ans = form.format(x=sh), " ".join(make(t.structures[sh]))
            if (form, sh) in t.held_builds:
                exam.append(("composition: a new combination", q, ans))
            else:
                lessons.append(("watch", q, ans + " ."))
        if form != plain:
            exam.append(("composition: a shape seen only alone", form.format(x=t.new_structure),
                         " ".join(make(t.structures[t.new_structure]))))
    for form, make in t.build2.items():
        for a in old_shapes:
            for b in old_shapes:
                if a == b:
                    continue
                q, ans = form.format(x=a, y=b), " ".join(make(t.structures[a], t.structures[b]))
                if (form, (a, b)) in t.held_builds:
                    exam.append(("composition: a new combination", q, ans))
                else:
                    lessons.append(("watch", q, ans + " ."))
        for b in old_shapes[:2]:
            exam.append(("composition: a shape seen only alone", form.format(x=t.new_structure, y=b),
                         " ".join(make(t.structures[t.new_structure], t.structures[b]))))
    out[t.building] = (lessons, exam)
    return out


def ordered(subs: dict, rng: random.Random) -> List[tuple]:
    """Every lesson of every subject, three times, each time in one shuffled order (the subjects interleaved).
    ``t_school.course``."""
    taught = [lesson for lessons, _ in subs.values() for lesson in lessons]
    out = []
    for _ in range(3):
        block = list(taught)
        rng.shuffle(block)
        out += block
    return out


def subjects(seed: int) -> Dict[str, Tuple[list, list]]:
    """The lessons and the examination of each subject of this course."""
    return built(NEW, draws("subjects", seed))


def course(seed: int) -> List[tuple]:
    """This course in the order it is lived."""
    return ordered(subjects(seed), draws("course", seed))


# ------------------------------------------------------------------------------------------------------- checks -----
def tokens_of(subs: dict, part: str = "all", only=None) -> set:
    """The tokens of the lessons and examinations of some subjects (the grader's tokens). ``part``: "all", or
    "answers" (the answers of the dialogues and the keys), or "questions"; ``only``: these subjects."""
    out = set()
    for name, (lessons, exam) in subs.items():
        if only is not None and name not in only:
            continue
        for lesson in lessons:
            if lesson[0] == "tell":
                texts = lesson[1:] if part == "all" else ()
            else:
                texts = {"all": lesson[1:], "answers": lesson[2:], "questions": lesson[1:2]}[part]
            for text in texts:
                out |= set(Y.words(text))
        for _, q, ans in exam:
            for text in {"all": (q, ans), "answers": (ans,), "questions": (q,)}[part]:
                out |= set(Y.words(text))
    return out


def names_of(t) -> Dict[str, set]:
    """The names of the tables ``t``, by subject."""
    out = {}
    for name, table, _ in t.deduction:
        words = set()
        for cls, (copula, plural, prop, members) in table.items():
            words |= {cls, copula, plural, prop} | set(members)
        out[name] = words
    out[t.chemistry] = set(t.elements) | set(t.elements.values())
    out[t.mathematics] = {str(t.step * i) for i in range(1, 21)}
    out[t.coding] = set(t.variables)
    out[t.music] = set(t.pitches) | {t.eighth}
    out[t.building] = set(t.structures) | {piece for pieces in t.structures.values() for piece in pieces}
    return out


def said_around(t) -> set:
    """The words of the questions and of the code of the tables ``t``: what stands around the names."""
    forms = [frame for _, _, frame in t.deduction] + [t.which, t.holds, t.follows, t.add, t.three_up]
    forms += list(t.code) + list(t.code.values()) + list(t.code2) + list(t.build) + list(t.build2)
    out = set()
    for form in forms:
        out |= set(Y.words(re.sub(r"%[sd]|\{\w\}", " ", form)))
    return out


def old_tables():
    """t_school.py's tables in the shape of ``NEW``. The words of its questions stand in its code, not in a table,
    and are written out here; the fifth check fails if one of them is not as t_school.py has it."""
    import t_school as T
    return T, SimpleNamespace(
        deduction=(("biyoloji", T.ANIMALS, "{x} ne yapar ?"), ("fizik", T.MATTER, "{x} ısınınca ne olur ?")),
        chemistry="kimya", elements=T.ELEMENTS, only_alone=T.ONLY_ALONE, held_pairs=T.HELD_PAIRS,
        which="%s nedir ?", holds="%s %s neyden oluşur ?",
        mathematics="matematik", step=1, follows="%d sonrası nedir ?", add="%d artı %d kaç ?",
        plus_one="relation: plus one",
        coding="kodlama", variables=T.VARIABLES, new_variables=T.NEW_VARIABLES,
        code={"%s yazdır": "print ( %s )", "%s uzunluğu": "len ( %s )"}, code2=("%s ile %s toplamı", "%s + %s"),
        music="müzik", pitches=T.NOTES, eighth=T.NOTES[0], three_up="%s den üç nota", shown_from=(0, 2, 4),
        building="çizim", structures=T.SHAPES, new_structure=T.NEW_SHAPE, build=T.DRAW, build2=T.DRAW2,
        held_builds={("iki kez {x} çiz", "basamak"), ("{x} sonra {y} çiz", ("dönüş", "çizgi"))})


def heldout_words() -> set:
    """Every word of every string in the source of heldout_make.py, its docstring and what ``main`` prints and names
    apart: the pools its worlds are drawn from, whatever a seed draws."""
    with open(os.path.join(HERE, "heldout_make.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    out = set()
    for part in tree.body[1:]:                               # the first statement is the docstring
        if isinstance(part, ast.FunctionDef) and part.name == "main":
            continue
        for node in ast.walk(part):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                out |= set(Y.words(re.sub(r"%[sd]|\{\w*\}", " ", node.value)))
    return out


def check() -> dict:
    """The five checks of the docstring. Stops at the first that fails; returns what is to be printed."""
    # 3. every name is one token in lower case and stands in one table only; no word around the names is a name
    by_subject = names_of(NEW)
    for name, words in by_subject.items():
        for w in words:
            assert Y.words(w) == [w], "%s: %r is not one token in lower case" % (name, w)
    seen = Counter(w for words in by_subject.values() for w in words)
    assert not [w for w, n in seen.items() if n > 1], [w for w, n in seen.items() if n > 1]
    names, around = set(seen), said_around(NEW)
    assert not names & around, sorted(names & around)
    # 4. one answer a question; recall is what the lessons asked; the counts are t_school.py's
    mine = set()
    for seed in SEEDS:
        subs = subjects(seed)
        mine |= tokens_of(subs)
        lived = {}
        for lessons, _ in subs.values():
            for lesson in lessons:
                assert all(part == Y.lower_tr(part) for part in lesson[1:]), lesson
                if lesson[0] == "watch":
                    assert lived.setdefault(lesson[1], lesson[2]) == lesson[2], lesson
        keys, kinds = {}, Counter()
        for _, exam in subs.values():
            for kind, q, ans in exam:
                assert keys.setdefault(q, ans) == ans, q
                assert (q in lived) == (kind == "recall"), (kind, q)
                assert kind != "recall" or Y.body(lived[q]) == Y.body(ans), q
                kinds[kind.split(":")[0]] += 1
        assert dict(kinds) == KINDS, dict(kinds)
        assert sum(len(lessons) for lessons, _ in subs.values()) == 199 and len(course(seed)) == 597
    assert mine <= names | around | SHARED, sorted(mine - names - around - SHARED)
    # 5. the same code, given t_school.py's tables, builds t_school.py's course
    T, old = old_tables()
    for seed in range(6):
        subs = built(old, random.Random(seed))
        assert subs == T.subjects(seed), "seed %d: not t_school.py's lessons and examinations" % seed
        assert list(subs) == list(T.subjects(seed)), "seed %d: not t_school.py's order of subjects" % seed
        assert ordered(subs, random.Random(1000 + seed)) == T.course(seed), "seed %d: not its course" % seed
    # 1. nothing of t_school.py's tables: by what the word is, and then any token at all
    theirs = {"member": set(), "class word": set(), "property word": set()}
    for _, table, _ in old.deduction:
        for cls, (copula, plural, prop, members) in table.items():
            theirs["class word"] |= {cls, copula, plural}
            theirs["property word"].add(prop)
            theirs["member"] |= set(members)
    theirs["element or symbol"] = set(old.elements) | set(old.elements.values())
    theirs["command word"] = set(old.variables) | set(old.structures)
    theirs["answer token"], every = set(old.pitches), set()
    for seed in range(6):
        subs = T.subjects(seed)
        theirs["command word"] |= tokens_of(subs, "questions", only=(old.coding, old.building))
        theirs["answer token"] |= tokens_of(subs, "answers") - {"."}     # the closing mark is not of an answer's body
        every |= tokens_of(subs)
    for what, words in theirs.items():
        assert not mine & words, "a %s of t_school.py's tables occurs here: %s" % (what, sorted(mine & words))
    assert mine & every <= SHARED, "tokens of t_school.py's course found here: %s" % sorted(mine & every - SHARED)
    # 2. no name of the tables is a word of the held-out generator
    held = heldout_words()
    assert not names & held, "names of the tables that the held-out generator uses: %s" % sorted(names & held)
    return {"names of the tables": len(names), "tokens of the course": len(mine),
            "words of the questions and of the code": sorted(around),
            "t_school.py's words looked for": dict({what: len(words) for what, words in theirs.items()},
                                                   **{"any token of its course": len(every)}),
            "tokens shared with t_school.py's course": sorted(mine & every),
            "tokens shared with heldout_make.py's pools": sorted(mine & held)}


def build() -> bytes:
    out = {"what": "a school course on new subject tables (research/final_form_2026_11_28/school2_make.py)",
           "seeds": [{"seed": seed, "course": [list(lesson) for lesson in course(seed)],
                      "examination": [{"subject": name, "kind": kind, "q": q, "key": ans}
                                      for name, (_, exam) in subjects(seed).items() for kind, q, ans in exam]}
                     for seed in SEEDS]}
    return json.dumps(out, ensure_ascii=False, indent=0, sort_keys=True).encode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="the checks only; nothing is written")
    args = ap.parse_args()
    for what, value in check().items():
        print("%s: %s" % (what, json.dumps(value, ensure_ascii=False)))
    blob = build()
    digest = hashlib.sha256(blob).hexdigest()
    for part in json.loads(blob.decode("utf-8"))["seeds"]:
        kinds = Counter(q["kind"].split(":")[0] for q in part["examination"])
        print("  seed %d: %d lessons, %d questions (%s)" % (
            part["seed"], len(part["course"]), len(part["examination"]),
            ", ".join("%s %d" % (k, kinds[k]) for k in KINDS)))
    print("sha256", digest)
    if args.check:
        return
    path = os.path.join(HERE, "school2.json")
    if os.path.exists(path):
        with open(path, "rb") as f:
            if f.read() != blob:
                raise SystemExit("school2.json exists and is not what these tables give: it is frozen, and this "
                                 "file does not write it again")
        print("school2.json is already written, and is what these tables give")
    else:
        with open(path, "wb") as f:
            f.write(blob)
    with open(os.path.join(HERE, "school2.sha256"), "w", encoding="utf-8") as f:
        f.write("%s  school2.json\n" % digest)


if __name__ == "__main__":
    main()
