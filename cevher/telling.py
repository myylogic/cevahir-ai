# -*- coding: utf-8 -*-
"""The telling grain: speaking at length (docs/architecture/FINAL_FORM.md, section 18).

To speak at length is to walk in what was told. The mind keeps the sentences it was told, as they were told (the
library), and ties in the substance from every word to the sentences that hold it. A request names a thing; the
mind gathers told sentences about it and says them. How much it says is not given by a rule: a request is read in
several ways (the first sentence of the text that begins with the thing; the first that names it; its whole text;
all that name it; of those, the sentences that hold what answers to such a request held before), every way of
every form of request keeps its record in the substance over the dialogues watched, and the way that was right and
covered most of what was answered speaks. A form of request says nothing until it has been shown of two things.

Nothing but told sentences can be said. What the mind was never shown how to answer, it does not answer.

The forms of a word are found from the vocabulary alone: a told word and what follows it in longer told words; an
ending counts once two different words take it. (A language that marks its words at their beginning is not served.)

This first form keeps what was told a sentence at a time and texts shorter than the bulk threshold (they are lived
a sentence at a time); long texts are lived as before and are not told from yet.
"""
from __future__ import annotations

import hashlib
import re
from array import array
from typing import Dict, List, Tuple

import numpy as np

from cevher.units import LINE, body, code_of, fold, mix, rule, tokens

R_SAME, R_HOLDS, R_FORM, R_WAY, R_COVER, R_MARK, R_FREE, R_SEEN, PLACE = (
    code_of("\0telling " + name) for name in ("the sentence", "holds", "form of request", "way", "covered", "mark",
                                              "through its own words", "shown of", "place"))
R_LINK, BEGINS, ENDS = (code_of("\0telling " + name) for name in ("the place of what it is", "begins", "ends"))
R_ECHO, R_NEW, R_HEARD, R_STOOD = (code_of("\0telling " + name) for name in (
    "a word of the request it holds", "a word never met in a request", "a request heard", "where the thing stood"))
WAYS = ("first of its text", "first", "its text", "named", "marked in its text", "marked among named",
        "what is told of what it is")
FIXED = 4                                                    # the first four are not made from what was answered
PAGE = 4                                                     # sentences a page of a word's ties
CLOSE = re.compile(r"(?<=[.!?…])\s+")


def _words(toks) -> List[str]:
    return [t for t in toks if t[:1].isalnum()]


class Telling:
    def __init__(self, mind, most_bytes: int = 32 << 20, most_words: int = 200000):
        self.mind = mind
        self.most_bytes, self.most_words = most_bytes, most_words
        self.blob = bytearray()                              # the sentences as they were told, one after another
        self.offs = array("Q", [0])
        self.text = array("I")                               # the text a sentence was read in (0: told on its own)
        self.texts = 0
        self.dead = set()                                    # sentences forgotten
        self.not_kept = 0
        self.words: Dict[str, int] = {}                      # the words told, each with the told sentences that
        #                                                      hold it (their forms are found among them)
        self.heard: Dict[str, int] = {}                      # the words of requests watched (they attest endings
        #                                                      too), each with the requests that held it
        self._memo = None                                    # while one request is read: the sentences that name a word
        self._like: Dict[tuple, bool] = {}                   # ... and the pairs of words heard as forms of one word
        self._said: Dict[int, list] = {}                     # the words of a told sentence
        self._stem = None

    def __len__(self) -> int:
        return len(self.text)

    @property
    def lived(self):
        S = self.mind.S
        return getattr(S, "lived", S)

    # -------------------------------------------------------------------------------------------- living --------
    def new_text(self) -> int:
        self.texts += 1
        return self.texts

    def tell(self, raw: str, toks: List[str], text: int = 0) -> None:
        """A sentence told: kept as it was told, and tied to every word it holds."""
        words = _words(toks)
        data = raw.encode("utf-8", "surrogatepass")
        if not words:
            return
        if len(self.blob) + len(data) > self.most_bytes:
            self.not_kept += 1
            return
        n = len(self.text)
        self.blob += data
        self.offs.append(len(self.blob))
        self.text.append(text)
        m = self.mind
        codes = [m.code(w) for w in words]
        m._add(fold(tuple(codes), R_SAME), n + 1)
        for c in dict.fromkeys(codes):
            base = mix(R_HOLDS, c)
            m._add(mix(base, self.lived.tot(base) // PAGE + 1), n + 1)
            m._bump(base)
        self._count(self.words, words, 1)

    def _count(self, held: Dict[str, int], words: List[str], sign: int) -> None:
        """A sentence told, or a request watched, counts each of its words once (taken back with ``sign=-1``). A
        word new to the mind, or one that leaves it, changes what the forms of words are found among."""
        for w in dict.fromkeys(words):
            n = held.get(w)
            if sign > 0:
                if n is None:
                    if len(held) >= self.most_words:
                        continue
                    if held is self.words or w not in self.words:
                        self._stem = None
                held[w] = (n or 0) + 1
            elif n is not None:
                if n > 1:
                    held[w] = n - 1
                else:
                    del held[w]
                    self._stem = None

    def kill(self, a: int, b: int) -> None:
        """Sentences a to b are forgotten: their text is destroyed here (their ties are taken back by the ledger).
        Where they are the last told, the library is as if they had never been told; a sentence told before others
        keeps its number, holds nothing, and is never said again."""
        for n in range(a, min(b, len(self.text))):
            if n in self.dead:
                continue
            self._count(self.words, self.said_in(n), -1)
            self.blob[self.offs[n]:self.offs[n + 1]] = bytes(self.offs[n + 1] - self.offs[n])
            self.dead.add(n)
        while len(self.text) and len(self.text) - 1 in self.dead:
            n = len(self.text) - 1
            self.dead.discard(n)
            del self.blob[self.offs[n]:]
            self.offs.pop()
            self.text.pop()
        self._said, self._like, self._memo = {}, {}, None
        if self._stem is None:                               # (a word left: the forms found among the words go too)
            self._forms = {}

    def unhear(self, q: List[str]) -> None:
        """A watched request is forgotten: its words are no longer among the words heard."""
        self._count(self.heard, _words(q), -1)
        self._like = {}

    def sentence(self, n: int) -> str:
        return bytes(self.blob[self.offs[n]:self.offs[n + 1]]).decode("utf-8", "surrogatepass")

    # ---------------------------------------------------------------------------------- the forms of a word -----
    def _learn_forms(self) -> None:
        V = self.words
        met = set(V) | set(self.heard)
        takes: Dict[str, set] = {}
        for w in met:
            for k in range(3, len(w)):
                if w[:k] in met:
                    takes.setdefault(w[k:], set()).add(w[:k])
        known = {e for e, ws in takes.items() if len(ws) >= 2}
        memo = {"": True}

        def chain(r: str) -> bool:                           # what remains is made of known endings
            if r not in memo:
                memo[r] = any(r.startswith(e) and chain(r[len(e):]) for e in known)
            return memo[r]
        self._chain = chain
        self._stem = {w: next((w[:k] for k in range(3, len(w)) if w[:k] in V and chain(w[k:])), w) for w in V}
        self._forms: Dict[str, list] = {}
        for w, s in self._stem.items():
            self._forms.setdefault(s, []).append(w)

    def stem(self, w: str) -> str:
        if self._stem is None:
            self._learn_forms()
        s = self._stem.get(w)
        if s is not None:
            return s
        for k in range(len(w) - 1, max(2, len(w) - 3), -1):  # a form never told of a told word: two letters at most
            if w[:k] in self._stem:
                return self._stem[w[:k]]
        return w

    def _alike(self, a: str, b: str) -> bool:
        """Two words heard as forms of one word, where a word of a request is held against the words of a thing's
        own sentences: they have one stem, or they begin alike (three letters or more) and what remains of each is
        made of known endings."""
        if a == b:
            return True
        got = self._like.get((a, b))
        if got is None:
            got = self.stem(a) == self.stem(b)
            if not got and a[:3] == b[:3]:
                k = 3
                while k < min(len(a), len(b)) and a[k] == b[k]:
                    k += 1
                got = any(self._chain(a[j:]) and self._chain(b[j:]) for j in range(k, 2, -1))
            self._like[(a, b)] = got
        return got

    def named(self, w: str) -> List[int]:
        """The told sentences that name a word, in any of its forms, in the order they were told."""
        s = self.stem(w)
        if self._memo is not None and s in self._memo:
            return self._memo[s]
        S, out = self.lived, set()
        for form in self._forms.get(s, ()):
            base = mix(R_HOLDS, code_of(form))
            for page in range(S.tot(base) // PAGE + 1):
                out.update(v - 1 for v, _, _ in S.vals(mix(base, page + 1)))
        out = sorted(n for n in out if n < len(self.text) and n not in self.dead)
        if self._memo is not None:
            self._memo[s] = out
        return out

    def said_in(self, n: int) -> list:
        """The words of a told sentence."""
        ws = self._said.get(n)
        if ws is None:
            ws = self._said[n] = _words(body(tokens(self.sentence(n)))[0])
        return ws

    # ------------------------------------------------------------------- what a thing is said to be -------------
    def _steps(self, thing: str, seen: set = frozenset()) -> list:
        """From a thing to what is told of what it is said to be. A sentence that names the thing holds other
        words; of some of them told sentences begin (in any of their forms). Each such word is a step: the place
        it stands in (the word before it and the word after), the word, and the sentences that begin with it."""
        out, own = [], self.stem(thing)
        for n in self.named(thing):
            ws = self.said_in(n)
            for i, k in enumerate(ws):
                ks = self.stem(k)
                if ks == own or ks in seen:
                    continue
                begun = [g for g in self.named(k) if g != n and self.stem(self.said_in(g)[0]) == ks
                         and own not in {self.stem(x) for x in self.said_in(g)}]
                if begun:
                    place = mix(code_of(ws[i - 1]) if i else BEGINS, code_of(ws[i + 1]) if i + 1 < len(ws) else ENDS)
                    out.append((place, ks, k, begun))
        return out

    def _inherit(self, frame: int, thing: str, depth: int = 0, seen: set = frozenset()) -> List[int]:
        """The sentences told of what a thing is said to be, and of what that is said to be: through the places
        this form of request has found to hold what a thing is."""
        out: List[int] = []
        for place, ks, k, begun in self._steps(thing, seen):
            a, t = self._record(mix(mix(R_LINK, frame), place))
            if t and rule(a, t) >= LINE:
                out += begun
                if depth < 2:
                    out += self._inherit(frame, k, depth + 1, seen | {self.stem(thing), ks})
        return out

    def _own(self, thing: str, begun: List[int]) -> list:
        """Sentences of the mind's own: each told sentence with the thing in the place of its first word, once."""
        out, had = [], set()
        for g in begun:
            words = self.words_of((g, thing))
            if words not in had:
                had.add(words)
                out.append((g, thing))
        return out

    def words_of(self, item) -> tuple:
        """The words of what would be said: a told sentence, or one with the thing in the place of its first word."""
        if isinstance(item, tuple):
            return (item[1],) + tuple(self.said_in(item[0])[1:])
        return tuple(self.said_in(item))

    def stems_of(self, n: int) -> set:
        return {self.stem(w) for w in self.said_in(n)}

    def its_text(self, numbers: List[int]) -> List[int]:
        """The texts that begin with one of these sentences, whole."""
        out = []
        for n in numbers:
            t = self.text[n]
            if t and (n == 0 or self.text[n - 1] != t):
                b = n
                while b < len(self.text) and self.text[b] == t:
                    b += 1
                out += [i for i in range(n, b) if i not in self.dead]
        return out

    # ---------------------------------------------------------------------------------- reading a request -------
    def _record(self, key: int) -> Tuple[int, int]:
        S = self.mind.S
        return S.get(key, 1), S.tot(key)

    def _judge(self, key: int, right: bool) -> None:
        if right:
            self.mind._tie(key, 1)
        else:
            self.mind._bump(key)

    def _believed(self, key: int) -> bool:
        a, t = self._record(key)
        return bool(t) and rule(a, t) >= LINE

    def _marks(self, frame: int, n: int) -> bool:
        """A sentence is marked for a form of request by a word it holds."""
        return any(self._believed(mix(mix(R_MARK, frame), code_of(s))) for s in self.stems_of(n))

    def _admits(self, frame: int, n: int) -> bool:
        """A sentence that holds something the answers to this form held is admitted; so is one that holds
        nothing the form has seen. One that holds only what stood beside the answers is not: a way that takes a
        sentence for where it stands (the first, any that names the thing) does not say it."""
        against = False
        for s in self.stems_of(n):
            a, t = self._record(mix(mix(R_MARK, frame), code_of(s)))
            if t:
                e = rule(a, t)
                if e >= LINE:
                    return True
                against = against or e <= 1.0 - LINE
        return not against

    def ways(self, frame: int, filler: str) -> List[List[int]]:
        named = self.named(filler)
        text = self.its_text(named)
        return [[n for n in text[:1] if self._admits(frame, n)], [n for n in named[:1] if self._admits(frame, n)],
                [n for n in text if self._admits(frame, n)], [n for n in named if self._admits(frame, n)],
                [n for n in text if self._marks(frame, n)], [n for n in named if self._marks(frame, n)],
                self._own(filler, self._inherit(frame, filler))]

    def forms_of(self, q: List[str]):
        """The forms a request may have: the request with one word that names something left open."""
        codes = [self.mind.code(t) for t in q]
        for k, w in enumerate(q):
            if w[:1].isalnum() and self.named(w):
                yield fold(tuple(codes[:k]) + (PLACE,) + tuple(codes[k + 1:]), R_FORM), w

    def _cue(self, u: str, before: str) -> Tuple[int, int]:
        """The records of a word of a request: with the word that stood before it, and alone."""
        alone = mix(R_ECHO, code_of(self.stem(u)))
        return mix(alone, code_of(before) if before else BEGINS), alone

    def _trusts(self, u: str, before: str, rare: int) -> bool:
        """Is a sentence that holds this word of the request asked for? By the narrowest record there is: the
        word after the word that stands before it here, else the word alone. A word never met in a request is
        trusted as such words have deserved, and only if it names fewer told sentences than the thing does: what
        is said of more than the thing is tells nothing of it."""
        for key in self._cue(u, before):
            a, t = self._record(key)
            if t:
                return rule(a, t) >= LINE
        return len(self.named(u)) < rare and self._believed(R_NEW)

    def _pool(self, w: str) -> List[int]:
        named = self.named(w)
        return self.its_text(named) or named

    def _about(self, q: List[str], want: set):
        """The word of a watched request whose own sentences hold most of the answer (the fewest sentences, where
        two hold as much)."""
        best = None
        for w in dict.fromkeys(_words(q)):
            pool = self._pool(w)
            rank = (len(want.intersection(pool)), -len(pool))
            if rank[0] and (best is None or rank > best[0]):
                best = (rank, w)
        return best and best[1]

    def _stands(self, q: List[str]):
        """The word that stands where the thing has stood in the requests watched; none where no place has held."""
        best = None
        for i, w in enumerate(_words(q)):
            a, t = self._record(mix(R_STOOD, i + 1))
            if t and rule(a, t) >= LINE and (best is None or rule(a, t) > best[0]):
                best = (rule(a, t), w)
        return best and best[1]

    def echo(self, q: List[str], thing: str = None):
        """A request in no known form, read through its own words. The thing is the word that stands where the
        thing stood in the requests watched; if that word names nothing told, nothing is said. Of the thing's own
        text (of the sentences that name it, where it has no text) a sentence is called for when it holds a form
        of a word of the request that is trusted. Gives the thing, the sentences, and for every word of the
        request (with the word before it) the sentences that hold it."""
        thing = thing or self._stands(q)
        named = self.named(thing) if thing else []
        if not named:
            return None, [], {}
        seq = _words(q)
        pool, shares = self._pool(thing), {}
        for u, before in dict.fromkeys(zip(seq, [""] + seq[:-1])):
            if not self._alike(u, thing):
                got = [n for n in pool if any(self._alike(u, x) for x in self.said_in(n))]
                if got:
                    shares[(u, before)] = got
        held = {n for cue, got in shares.items() if self._trusts(*cue, len(named)) for n in got}
        return thing, [n for n in pool if n in held], shares

    def watch(self, q: List[str], answer: str) -> None:
        """A dialogue watched. If its answer is made of told sentences, or of what is told of what the thing is
        said to be, every way of reading the request is judged by what it would have said, before anything of the
        dialogue is written."""
        self._memo, self._like = {}, {}
        try:
            self._watch(q, answer)
        finally:
            self._memo = None

    def _watch(self, q: List[str], answer: str) -> None:
        S, m, want, answered = self.mind.S, self.mind, set(), set()
        self._count(self.heard, _words(q), 1)
        for piece in CLOSE.split(answer.strip()):
            words = _words(body(tokens(piece))[0])
            if words:
                answered.add(tuple(words))
                want.update(v - 1 for v, _, _ in S.vals(fold(tuple(m.code(w) for w in words), R_SAME)))
        want = {n for n in want if n < len(self.text) and n not in self.dead}
        forms = list(self.forms_of(q))
        steps = {filler: self._steps(filler) for _, filler in forms}
        if not want and not any(self.words_of((g, filler)) in answered
                                for filler, found in steps.items() for _, _, _, begun in found for g in begun):
            return
        out = self.echo(q)[1]                                # as the request would have been read before this dialogue
        thing = self._about(q, want)
        heard = mix(R_HEARD, fold(tuple(m.code(t) for t in q), R_FORM))
        if thing is not None and not S.tot(heard):           # the same request watched again shows nothing new
            m._bump(heard)
            if out:
                self._judge(R_FREE, rule(len(want & set(out)), len(out)) >= LINE)
            for i, w in enumerate(_words(q)):                # where did the thing stand?
                self._judge(mix(R_STOOD, i + 1), w == thing)
            shares, first = self.echo(q, thing)[2], set()
            for cue, got in shares.items():                  # was a sentence that holds this word of the request asked for?
                after, alone = self._cue(*cue)
                if not S.tot(alone) and alone not in first and len(self.named(cue[0])) < len(self.named(thing)):
                    first.add(alone)
                    self._judge(R_NEW, rule(sum(n in want for n in got), len(got)) >= LINE)
                for n in got:
                    self._judge(after, n in want)
                    self._judge(alone, n in want)
        for frame, filler in forms:
            seen = mix(mix(R_SEEN, frame), code_of(self.stem(filler)))
            if S.tot(seen):                                  # the same thing asked again shows nothing new
                continue
            m._bump(seen)
            said = self.ways(frame, filler)
            born = S.tot(frame) == 0
            m._bump(frame)
            for j, out in enumerate(said):
                if out and not (born and j >= FIXED):
                    hit = sum(self.words_of(x) in answered for x in out)
                    self._judge(mix(mix(R_WAY, frame), j + 1), rule(hit, len(out)) >= LINE)
                    cover = mix(mix(R_COVER, frame), j + 1)
                    if hit:
                        m._add(cover, 1, hit)
                    m._bump(cover, len(answered))
            for place, _, _, begun in steps[filler]:         # was what stands in this place what the thing is?
                hit = sum(self.words_of((g, filler)) in answered for g in begun)
                self._judge(mix(mix(R_LINK, frame), place), rule(hit, len(begun)) >= LINE)
            own = self.stem(filler)
            named = self.named(filler)
            for n in sorted(set(self.its_text(named)) | set(named)):     # what the answer's sentences hold, and the others
                for s in sorted(self.stems_of(n) - {own}):
                    self._judge(mix(mix(R_MARK, frame), code_of(s)), n in want)

    def answer(self, q: List[str]) -> Tuple[str, List[int]]:
        """The told sentences a request asks for, and the way that found them; nothing where no way is believed.
        Of the believed ways of a form, the one that covered most of what was answered speaks. Where a way that
        takes sentences for where they stand and a way that takes them for what they hold covered the answers
        alike, nothing in the life tells them apart: only what both would say is said."""
        self._memo, self._like = {}, {}
        try:
            return self._answer(q)
        finally:
            self._memo = None

    def _answer(self, q: List[str]) -> Tuple[str, list]:
        S, best = self.mind.S, None
        for frame, filler in self.forms_of(q):
            if S.tot(frame) < 2:
                continue
            said, believed = self.ways(frame, filler), []
            for j, out in enumerate(said):
                right, tried = self._record(mix(mix(R_WAY, frame), j + 1))
                if tried and rule(right, tried) >= LINE:
                    covered, of = self._record(mix(mix(R_COVER, frame), j + 1))
                    believed.append((covered / max(1, of), rule(right, tried), -len(out), -j, j, out))
            if not believed:
                continue
            most = max(b[0] for b in believed)
            top = [b for b in believed if b[0] == most]
            fixed = [b for b in top if b[4] < FIXED and b[5]]
            marked = [b for b in top if b[4] >= FIXED]
            pick = max(fixed or [b for b in top if b[5]], default=None)
            if pick is None:
                continue
            out = pick[5]
            if fixed and marked:                             # the two kinds of way agree, or nothing is said
                held = {n for b in marked for n in b[5]}
                out = [n for n in out if n in held]
            if out and (best is None or pick[:4] > best[0]):
                best = (pick[:4], WAYS[pick[4]], out)
        if best is None:
            right, tried = self._record(R_FREE)
            if tried >= 2 and rule(right, tried) >= LINE:
                out = self.echo(q)[1]
                if out:
                    return "through its own words", out
            return "", []
        return best[1], best[2]

    def say(self, items: list) -> str:
        """What is said: told sentences as they were told; a sentence of the mind's own is a told sentence with
        the thing in the place of its first word."""
        out = []
        for x in items:
            if isinstance(x, tuple):
                rest = self.sentence(x[0]).split(None, 1)
                out.append(x[1] + (" " + rest[1] if len(rest) > 1 else ""))
            else:
                out.append(self.sentence(x))
        return " ".join(out)

    # ------------------------------------------------------------------------------------------- keeping --------
    def size(self) -> dict:
        return {"sentences": len(self.text) - len(self.dead), "bytes": len(self.blob), "texts": self.texts,
                "not_kept": self.not_kept}

    def digest(self) -> bytes:
        """A digest of everything the library holds: the sentences as told, the texts they stood in, which were
        forgotten, and the words told and heard with their counts."""
        h = hashlib.sha256()
        h.update(bytes(self.blob))
        for part in (self.offs.tobytes(), self.text.tobytes(), repr(sorted(self.dead)), repr((self.texts, self.not_kept)),
                     repr(sorted(self.words.items())), repr(sorted(self.heard.items()))):
            h.update(part if isinstance(part, bytes) else part.encode("utf-8", "surrogatepass"))
        return h.digest()

    def state(self) -> dict:
        heard = "\n".join("%s\t%d" % wn for wn in sorted(self.heard.items())).encode("utf-8", "surrogatepass")
        return {"blob": np.frombuffer(bytes(self.blob), dtype=np.uint8), "offs": np.array(self.offs, dtype=np.uint64),
                "heard": np.frombuffer(heard, dtype=np.uint8),
                "text": np.array(self.text, dtype=np.uint32), "dead": np.array(sorted(self.dead), dtype=np.int64),
                "misc": np.array([self.texts, self.not_kept], dtype=np.int64)}

    @classmethod
    def from_state(cls, mind, st: dict, **how) -> "Telling":
        self = cls(mind, **how)
        self.blob = bytearray(st["blob"].tobytes())
        self.offs = array("Q", st["offs"].tolist())
        self.text = array("I", st["text"].tolist())
        self.dead = set(st["dead"].tolist())
        self.texts, self.not_kept = (int(x) for x in st["misc"])
        for line in st["heard"].tobytes().decode("utf-8", "surrogatepass").split("\n"):
            if line:                                         # (a mind kept before the counts: each word once)
                w, _, n = line.partition("\t")
                self.heard[w] = int(n or 1)
        for n in range(len(self.text)):
            if n not in self.dead:
                self._count(self.words, _words(body(tokens(self.sentence(n)))[0]), 1)
        self._stem = None
        return self
