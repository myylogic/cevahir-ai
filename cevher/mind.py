# -*- coding: utf-8 -*-
"""The word grain of the one substance: what living writes and what reading does
(docs/architecture/FINAL_FORM.md, sections 4 to 6).

Everything here reads and writes one table of ties through four calls (``cevher.store``). Nothing is kept per
experience: a sentence told adds counts to what its contexts were followed by; a dialogue adds counts to what the
question's words brought, to the answer as it was said, to the answer as it was understood (every derivation that
gives it, read on the question's own words), and to the frames that explain the answer from the question; and
every way of reading keeps the record of its own claims in the same table.

One operation (docs/architecture/FINAL_FORM.md, section 21): what followed a scene is explained by the cheapest
derivation from the scene and from what the store holds; the derivation is kept; it is evidence only when an
experience that did not make it confirms it; the closest reading speaks first, each by its own record.

No word, language, mark or format is named in this file.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from cevher.units import LINE, Spellings, code_of, fold, mix, mix_np, rule

# roles and origins: units like any other, with codes of their own
R_SEQ, R_SKIP, R_REL, R_RELR = code_of("\0role seq"), code_of("\0role skip"), code_of("\0role rel"), code_of("\0role relr")
R_FRAME, R_WAY, R_WAYT = code_of("\0role frame"), code_of("\0role way"), code_of("\0role way total")
R_KNOWN, R_BIRTH = code_of("\0role way known"), code_of("\0role way born of")
R_CONST, R_CONSTF, R_TONE, R_FEAT = (code_of("\0role const"), code_of("\0role const by feature"),
                                     code_of("\0role tone"), code_of("\0role feature"))
O_TOLD, O_ASKED, O_ANSWER = code_of("\0origin told"), code_of("\0origin asked"), code_of("\0origin answer")
BOS, END, HOLE = code_of("\0begin"), code_of("\0end"), code_of("\0place")
R_PRE = code_of("\0role beginning")
R_SIT, S_TOLD, S_OTHER = code_of("\0role situation"), code_of("\0place told of"), code_of("\0place neither")
PREFIX = 12                                                  # how long a beginning of a sentence is kept as a context
R_SEG, F0, F1, F2 = code_of("\0role run"), code_of("\0frame 0"), code_of("\0frame 1"), code_of("\0frame 2")
NGRAM = 3                                                    # the longest context of words (a bound of a search)
PAIRS_UP_TO = 24                                             # questions up to this long are read with two places open
SKELETON = "\0sk "


class Mind:
    """The word grain. ``store`` is the substance; ``spell`` gives a code its spelling back so that it can be said."""

    def __init__(self, store, ledger: bool = False):
        self.S = store
        self.spell = Spellings()
        self._codes: Dict[str, int] = {}
        self._parsed: Dict[int, list] = {}
        self.clock = 0
        self.entry: Optional[list] = None                    # the writes of the experience being lived (a ledger)
        self.keep = ledger
        self.frames_tried = 0
        self.widen = True                                    # a constant the store can explain is opened
        self.understood = True                               # a dialogue is also kept as it was understood
        self.reading = False                                 # while something is only read, nothing is written
        self.rewound: Optional[dict] = None                  # with a ledger: (key, value, the moment of a forgotten
        #                                                      write) -> the moment the tie had before that write
        self._spelt: set = set()                             # the codes known to be spelled (a cache)
        self._lent: Dict[int, str] = {}                      # the words of what is being read: said back, not kept

    # ------------------------------------------------------------------------------------------------ units -----
    def code(self, token: str) -> int:
        """The code of a token. What is lived is spelled (so that a code the store brings back can be said); what
        is only read is not: its words are lent for the answer and kept nowhere."""
        c = self._codes.get(token)
        if c is None:
            if len(self._codes) > 50000:                     # a cache of codes, not a store: emptied when large
                self._codes.clear()
                self._spelt.clear()
            c = self._codes[token] = code_of(token)
        if self.reading:
            self._lent[c] = token
        elif c not in self._spelt:
            self.spell.setdefault(c, token)
            self._spelt.add(c)
        return c

    def codes(self, toks) -> tuple:
        return tuple(self.code(t) for t in toks)

    def words(self, cs) -> list:
        """The spellings of codes (None for a word the mind can no longer spell)."""
        return [self.spell.get(c) or self._lent.get(c) for c in cs]

    # ----------------------------------------------------------------------------------------------- writing ----
    def _add(self, key: int, value: int, w: int = 1) -> None:
        last = self.S.moment(key, value) if self.entry is not None else 0
        gone = self.S.add(key, value, w, self.clock) if value else self.S.bump(key, w, self.clock)
        if self.entry is not None:
            if gone:
                self.entry.extend(gone)                      # before the write: taken back after it
            self.entry.append((key, value, w, last, self.clock))

    def _bump(self, key: int, w: int = 1) -> None:
        self._add(key, 0, w)

    def _tie(self, key: int, value: int, w: int = 1) -> None:
        self._add(key, value, w)
        self._bump(key, w)

    def take_back(self, entry: list) -> None:
        """Forget: the same writes with the opposite sign, the last first; a tie that gave way to one of them is
        put back as it was; and a tie this write was the last to touch has again the moment it had before."""
        S = self.S
        for record in reversed(entry):
            if len(record) == 4:                             # a tie that gave way: (key, value, W, its moment)
                S.put_back(record)
                continue
            key, value, w, last, moment = record             # a write, the moment before it, and its own
            mine = S.moment(key, value) == moment
            if self.rewound is not None:
                # an entry forgotten before the ones lived after it: a later write of the same tie remembers this
                # write's moment as the one before its own. It is led on to the moment before this write, so that
                # forgetting in any order brings back the moment of a write that is still lived.
                while (key, value, last) in self.rewound:
                    last = self.rewound[(key, value, last)]
                if not mine and last != moment:
                    self.rewound[(key, value, moment)] = last
            if value:
                S.add(key, value, -w, 0)
            else:
                S.bump(key, -w)
            if mine and last:
                S.set_moment(key, value, last)

    def sequence(self, cs: tuple, origin: int) -> None:
        """An utterance as a sequence: what each of its contexts was followed by, and what stood two places on."""
        padded = (BOS,) + tuple(cs) + (END,)
        begun = mix(R_PRE, origin)
        for i in range(1, len(padded)):
            for n in range(1, min(NGRAM, i) + 1):
                self._tie(fold((origin, n) + padded[i - n:i], R_SEQ), padded[i])
            if i >= 2:
                self._tie(mix(mix(R_SKIP, origin), padded[i - 2]), padded[i])
                if origin == O_TOLD and i - 1 <= PREFIX:     # what followed the sentence as it began
                    begun = mix(begun, padded[i - 1])
                    self._tie(begun, padded[i])

    def sequences(self, sentences: List[List[str]], origin: int = O_TOLD, sign: int = 1, before=None,
                  moment: int = 0):
        """Many sentences at once (a text read): the same ties as ``sequence`` writes for each, added in one pass.
        What they write is a function of the sentences alone, so ``sign=-1`` takes exactly them back. Returns the
        ties that gave way, or None. ``before``: a list that takes the moments the ties had before (writing), or
        those moments, to be given back to the ties this breath, lived at ``moment``, was the last to touch
        (taking back)."""
        seq, where = [], []
        for toks in sentences:
            seq.append(BOS)
            where.append(0)
            for i, t in enumerate(toks):
                seq.append(self.code(t))
                where.append(i + 1)
            seq.append(END)
            where.append(len(toks) + 1)
        if not seq:
            return None
        seq, where = np.array(seq, dtype=np.uint64), np.array(where, dtype=np.int64)
        keys, vals = [], []
        for n in range(1, NGRAM + 1):
            at = np.flatnonzero(where >= n)
            h = np.full(len(at), fold((origin, n), R_SEQ), dtype=np.uint64)
            for j in range(n, 0, -1):
                h = mix_np(h, seq[at - j])
            keys.append(h)
            vals.append(seq[at])
        at = np.flatnonzero(where >= 2)
        keys.append(mix_np(np.full(len(at), mix(R_SKIP, origin), dtype=np.uint64), seq[at - 2]))
        vals.append(seq[at])
        if origin == O_TOLD:                                 # what followed each sentence as it began
            begun = np.full(len(seq), mix(R_PRE, origin), dtype=np.uint64)
            for j in range(2, min(PREFIX + 1, int(where.max())) + 1):
                at = np.flatnonzero(where == j)
                begun[at] = mix_np(begun[at - 1], seq[at - 1])
                keys.append(begun[at])
                vals.append(seq[at])
        keys, vals = np.concatenate(keys), np.concatenate(vals)
        pairs, counts = np.unique(np.stack([keys, vals], axis=1), axis=0, return_counts=True)
        tk, tc = np.unique(keys, return_counts=True)
        k = np.concatenate([pairs[:, 0], tk])
        v = np.concatenate([pairs[:, 1], np.zeros(len(tk), dtype=np.uint64)])
        w = np.concatenate([counts, tc]).astype(np.int64)
        if sign < 0:
            self.S.sub_many(k, v, w, before=before, moment=moment)
            return None
        self.clock += 1
        return self.S.add_many(k, v, w, self.clock, before=before)

    def tell(self, toks: List[str]) -> None:
        """A sentence told (its body, the closing mark apart)."""
        self.clock += 1
        self.sequence(self.codes(toks), O_TOLD)

    def heard(self, q: List[str], a: List[str]) -> None:
        """A turn nobody judged: what was asked and what the mind said, lived as sequences and as nothing more (an
        answer that was not judged is no evidence that it was right)."""
        self.clock += 1
        self.sequence(self.codes(q), O_ASKED)
        if a:
            self.sequence(self.codes(a), O_ANSWER)

    # ----------------------------------------------------------------------------------------- reading a tie ----
    def next(self, ctx: tuple, newest: bool = False, chain: bool = False) -> Optional[Tuple[int, float]]:
        """What followed a context in what was told. The context must be all of what is asked about: a told
        sentence that began so, or else the exact run of words where it is no longer than the contexts kept
        (a run going on, ``chain``, may be longer: its last words are read). Nothing is read from a shorter
        context that leaves part of what is asked about out: there the mind does not know. Read in one of two
        ways: what followed most (believed by the rule on its count), or, with ``newest``, what followed last
        (believed as one confirmation since, (1 + 1/2) / (1 + 1), or by its count where that is more)."""
        keys = []
        if 0 < len(ctx) <= PREFIX:
            keys.append(fold(ctx, mix(R_PRE, O_TOLD)))
        if 0 < len(ctx) <= NGRAM or (chain and ctx):
            n = min(NGRAM, len(ctx))
            keys.append(fold((O_TOLD, n) + tuple(ctx[-n:]), R_SEQ))
        for key in keys:
            vs = self.S.vals(key)
            if vs:
                total = self.S.tot(key)
                if newest:
                    last = max(vs, key=lambda x: (x[2], x[1]))
                    return last[0], max(0.75, rule(last[1], total))
                return vs[0][0], rule(vs[0][1], total)
        return None

    def brings(self, x: int) -> Optional[Tuple[int, float]]:
        """What a word of a question brings to the answer: the token that comes with it and not without it. Over
        the dialogues lived, each of the four readings of "the two go together" is believed by the rule: the
        token where the word is, no token where the word is not, the word where the token is, no word where the
        token is not. The word itself before any other token."""
        key = mix(R_REL, x)
        n_x, n_all = self.S.tot(key), self.S.tot(R_REL)
        best = None
        for v, c, _ in self.S.vals(key):
            n_t = self.S.tot(mix(R_RELR, v))
            if not (c <= n_x <= n_all and c <= n_t <= n_all and n_t - c <= n_all - n_x):
                continue                                     # part of this evidence gave way: the mind does not know
            e = min(rule(c, n_x), rule(c, n_t),
                    rule((n_all - n_x) - (n_t - c), n_all - n_x), rule((n_all - n_t) - (n_x - c), n_all - n_t))
            if e < LINE:
                continue
            rank = (v == x, e, c, -v)
            if best is None or rank > best[0]:
                best = (rank, v)
        return (best[1], best[0][1]) if best else None

    def features(self, x: int) -> list:
        """What a filler is like: what it was followed by, and what stood two places on, in what was told (each
        where believed)."""
        out = []
        for kind, key in ((1, fold((O_TOLD, 1, x), R_SEQ)), (2, mix(mix(R_SKIP, O_TOLD), x))):
            vs = self.S.vals(key)
            if vs and vs[0][0] != END and rule(vs[0][1], self.S.tot(key)) >= LINE:
                out.append(fold((kind, vs[0][0]), R_FEAT))
        return out

    # ------------------------------------------------------------------------------------------------ frames ----
    @staticmethod
    def _runs(qc: tuple) -> list:
        """The code of every run of the question's tokens, run[a][b] for qc[a:b]."""
        n = len(qc)
        run = [[0] * (n + 1) for _ in range(n + 1)]
        for a in range(n + 1):
            h = R_SEG
            run[a][a] = h
            for b in range(a + 1, n + 1):
                h = mix(h, qc[b - 1])
                run[a][b] = h
        return run

    @staticmethod
    def frame_code(run: list, n: int, holes: tuple) -> int:
        """The code of a frame: the question with the given places open (the runs between them, in order)."""
        if not holes:
            return mix(F0, run[0][n])
        if len(holes) == 1:
            return mix(mix(F1, run[0][holes[0][0]]), run[holes[0][1]][n])
        (i, j), (k, m) = holes
        return mix(mix(mix(F2, run[0][i]), run[j][k]), run[m][n])

    @staticmethod
    def elements_of(qc: tuple, holes: tuple) -> tuple:
        out, at = (), 0
        for i, j in holes:
            out += qc[at:i] + (HOLE,)
            at = j
        return out + qc[at:]

    def _frames(self, qc: tuple, memo: dict):
        """The question with no place open, with one, and with two: (the frame's code, the open places as spans)."""
        n = len(qc)
        run = memo.get(("runs", qc))
        if run is None:
            run = memo[("runs", qc)] = self._runs(qc)
        yield mix(F0, run[0][n]), ()
        tail = [run[j][n] for j in range(n + 1)]
        for i in range(n):
            a1 = mix(F1, run[0][i])
            for j in range(i + 1, n + 1):
                yield mix(a1, tail[j]), ((i, j),)
        if n <= PAIRS_UP_TO:
            for i in range(n):
                a1 = mix(F2, run[0][i])
                for j in range(i + 1, n):
                    rj = run[j]
                    for k in range(j, n):
                        a2 = mix(a1, rj[k])
                        for m in range(k + 1, n + 1):
                            yield mix(a2, tail[m]), ((i, j), (k, m))

    def _items(self, sk: int) -> list:
        items = self._parsed.get(sk)
        if items is None:
            items = self._parsed[sk] = self.spell[sk][len(SKELETON):].split(" ")
        return items

    def _as_said(self, sk: int) -> bool:
        """A skeleton every unit of which is its own: the answer as it was said, derived from nothing."""
        return all(item == "*" for item in self._items(sk))

    def _rule(self, c: tuple) -> bool:
        """A claim made by a derivation (of a frame, or of the question itself), not by the answer as said."""
        return bool(c[7]) or not self._as_said(c[5])

    def _situation(self, qc: tuple, holes: tuple, memo: dict, depth: int) -> int:
        """What the open places of a frame hold in this question: each a unit (one word, or a stretch the mind
        answers on its own), a stretch something was told of, or neither. A way of reading keeps its record by
        this situation: confirmed with units in its places, it is not thereby believed with an arbitrary stretch
        of words in one. 0 where every place holds a unit."""
        sit = 0
        for h, (i, j) in enumerate(holes):
            if j - i > 1 and self._answer(qc[i:j], memo, depth + 1) is None:
                sit = mix(sit or R_SIT, mix(h + 1, S_TOLD if self.next(qc[i:j]) is not None else S_OTHER))
        return sit

    def _record(self, fcode: int, sk: int, sit: int = 0) -> float:
        """The belief in a way of reading, in a situation: the rule on its record there."""
        right, tried = self._way(fcode, sit)
        return rule(self.S.get(right, sk), self.S.get(tried, sk))

    @staticmethod
    def _way(fcode: int, sit: int = 0) -> Tuple[int, int]:
        """The keys of a way's record in a situation: (right, tried)."""
        if not sit:
            return mix(R_WAY, fcode), mix(R_WAYT, fcode)
        return mix(mix(R_WAY, fcode), sit), mix(mix(R_WAYT, fcode), sit)

    def _as_lived(self, sk: int, elements: tuple, holes: tuple) -> Optional[list]:
        """A frame's skeleton written as a reading of the question itself: every reference to an open place
        becomes references to the words that stood in it."""
        place_of, at, h = {}, 0, 0
        for e, el in enumerate(elements):
            if el == HOLE:
                i, j = holes[h]
                place_of["h%d" % h] = list(range(i, j))
                at, h = j, h + 1
            else:
                place_of["k%d" % e] = [at]
                at += 1

        def again(refs: str, sep: str) -> str:
            return sep.join("k%d" % q for r in refs.split(sep) for q in place_of[r])
        out = []
        for item in self._items(sk):
            kind = item[0]
            if kind == "c":
                out += ["c:k%d" % q for q in place_of[item[2:]]]
            elif kind == "r":
                if len(place_of[item[2:]]) != 1:
                    return None
                out.append("r:k%d" % place_of[item[2:]][0])
            elif kind == "a":
                out.append("a:" + again(item[2:], ","))
            elif kind == "x":
                refs, variant = item[2:].split(":")
                out.append("x:" + again(refs, "+") + ":" + variant)
            else:
                out.append(item)
        return out

    @staticmethod
    def _ref(ref: str, elements: tuple, holes: tuple, qc: tuple) -> tuple:
        if ref[0] == "h":
            i, j = holes[int(ref[1:])]
            return qc[i:j]
        return (elements[int(ref[1:])],)

    def _whole(self, refs: str, elements: tuple, holes: tuple, qc: tuple, memo: dict, depth: int) -> tuple:
        """The part of the question an item asks for, put together from its pieces. Where it is put together from
        several pieces, each open place among them holds one word or a whole: something that is answered on its
        own. (A frame is not read with an arbitrary stretch of words in a place.) Empty where that does not hold."""
        pieces = [self._ref(r, elements, holes, qc) for r in refs.split(",")]
        if len(pieces) > 1:
            for r, piece in zip(refs.split(","), pieces):
                if r[0] == "h" and len(piece) > 1 and self._answer(piece, memo, depth + 1) is None:
                    return ()
        sub: tuple = ()
        for piece in pieces:
            sub += piece
        return sub

    def _const(self, fcode: int, sk: int, p: int, holes: tuple, qc: tuple) -> Optional[Tuple[int, float]]:
        """The token of a skeleton's own at place p. Where it depends on the filler: what was told of the filler
        itself, then what its kind brought here, then what stood here whatever the filler (own, kind, all)."""
        key = fold((fcode, sk, p), R_CONST)
        vs = self.S.vals(key)
        if not vs:
            return None
        if not holes and len(vs) > 1:
            # the question as lived, answered differently at different times: with no place open there is no
            # filler the token could depend on, so the answer has changed, and what was answered last holds
            # (believed as one confirmation since, or by its count where that is more; where the answer was
            # judged wrong since, by its count against those judgements)
            last = max(vs, key=lambda x: (x[2], x[1]))
            total = self.S.tot(key)
            against = total - sum(c for _, c, _ in vs)
            if against > 0:
                return last[0], rule(last[1], last[1] + against)
            return last[0], max(0.75, rule(last[1], total))
        single = [(h, qc[i]) for h, (i, j) in enumerate(holes) if j - i == 1]
        if single and len(vs) > 1:
            lived = {v for v, _, _ in vs}
            for h, x in single:                              # what was told of the filler itself
                own = [(v, c) for v, c, _ in self.S.vals(fold((O_TOLD, 1, x), R_SEQ)) if v in lived]
                if own:
                    e = rule(own[0][1], sum(c for _, c in own))
                    if e >= LINE:
                        return own[0][0], e
            best = None
            for h, x in single:                              # what its kind brought here
                for f in self.features(x):
                    k = fold((fcode, sk, p, h, f), R_CONSTF)
                    v2 = self.S.vals(k)
                    if v2:
                        e = rule(v2[0][1], self.S.tot(k))
                        if e >= LINE and (best is None or e > best[1]):
                            best = (v2[0][0], e)
            if best is not None:
                return best
        total = self.S.tot(key)
        if len(vs) == 1:
            e = rule(vs[0][1], total)
        else:
            # the place holds different tokens for different fillers, and nothing lived says which this filler
            # brings: what stood here most is believed only as far as "what stands here is one already met" is
            # (the novelty event, MODEL.md 2.2: nu = (t + 1/2) / (n + 1), the rest shared by the counts)
            e = (1.0 - rule(len(vs), total)) * vs[0][1] / total
        return (vs[0][0], e) if e >= LINE else None

    def _fill(self, elements: tuple, holes: tuple, fcode: int, sk: int, qc: tuple, memo: dict,
              depth: int) -> Optional[Tuple[tuple, float]]:
        """What a way of reading (a frame with a skeleton) claims for the asked question; None where a step is not
        believed at the speaking line."""
        out: list = []
        run: tuple = ()                                      # the told sequence being followed, if any
        belief = 1.0
        for p, item in enumerate(self._items(sk)):
            kind = item[0]
            e = 1.0
            if kind not in ("c", "x", "n", "e"):
                run = ()
            if kind == "*":
                got = self._const(fcode, sk, p, holes, qc)
                if got is None:
                    return None
                out.append(got[0])
                e = got[1]
            elif kind == "c":
                toks = self._ref(item[2:], elements, holes, qc)
                out.extend(toks)
                run += tuple(toks)
            elif kind == "r":
                toks = self._ref(item[2:], elements, holes, qc)
                got = self.brings(toks[0]) if len(toks) == 1 else None
                if got is None:
                    return None
                out.append(got[0])
                e = got[1]
            elif kind == "a":
                sub = self._whole(item[2:], elements, holes, qc, memo, depth)
                got = self._answer(sub, memo, depth + 1) if sub else None
                if got is None:
                    return None
                out.extend(got[0])
                e = got[1]
            elif kind == "x":
                refs, variant = item[2:].split(":")
                ctx: tuple = ()
                for ref in refs.split("+"):
                    ctx += self._ref(ref, elements, holes, qc)
                got = self.next(ctx, variant == "n")
                if got is None or got[0] == END:
                    return None
                out.append(got[0])
                run = ctx + (got[0],)
                e = got[1]
            elif kind == "n":
                got = self.next(run, item[2:] == "n", chain=True) if run else None
                if got is None or got[0] == END:
                    return None
                out.append(got[0])
                run += (got[0],)
                e = got[1]
            elif kind == "e":
                for _ in range(64):
                    got = self.next(run, item[2:] == "n", chain=True) if run else None
                    if got is None or got[1] < LINE:
                        return None
                    if got[0] == END:
                        break
                    out.append(got[0])
                    run += (got[0],)
                    e = min(e, got[1])
                else:
                    return None
            belief = min(belief, e)
            if belief < LINE:
                return None
        return tuple(out), belief

    def _fit(self, elements: tuple, holes: tuple, sk: int, qc: tuple, ac: tuple, memo: dict) -> Optional[list]:
        """Whether a skeleton's structure gives the answer lived, its own tokens left free; returns those tokens
        with their places."""
        pos, consts, n = 0, [], len(ac)
        told: tuple = ()                                     # the told sequence being followed, if any
        for p, item in enumerate(self._items(sk)):
            kind = item[0]
            if kind not in ("c", "x", "n", "e"):
                told = ()
            if kind == "*":
                if pos >= n:
                    return None
                consts.append((p, ac[pos]))
                pos += 1
                continue
            if kind == "e":
                while True:
                    got = self.next(told, item[2:] == "n", chain=True) if told else None
                    if got is None:
                        return None
                    if got[0] == END:
                        break
                    if pos >= n or got[0] != ac[pos]:
                        return None
                    told += (got[0],)
                    pos += 1
                continue
            if kind == "c":
                run = self._ref(item[2:], elements, holes, qc)
                told += tuple(run)
            elif kind == "r":
                toks = self._ref(item[2:], elements, holes, qc)
                got = self.brings(toks[0]) if len(toks) == 1 else None
                run = (got[0],) if got else None
            elif kind == "a":
                sub = self._whole(item[2:], elements, holes, qc, memo, 0)
                got = self._answer(sub, memo, 1) if sub else None
                run = got[0] if got else None
            elif kind == "x":
                refs, variant = item[2:].split(":")
                ctx: tuple = ()
                for ref in refs.split("+"):
                    ctx += self._ref(ref, elements, holes, qc)
                got = self.next(ctx, variant == "n")
                run = (got[0],) if got and got[0] != END else None
                told = ctx + (run or ())
            else:                                            # "n"
                got = self.next(told, item[2:] == "n", chain=True) if told else None
                run = (got[0],) if got and got[0] != END else None
                told += run or ()
            if run is None or ac[pos:pos + len(run)] != tuple(run):
                return None
            pos += len(run)
        return consts if pos == n else None

    def claims(self, qc: tuple, memo: dict, depth: int = 0, silent: bool = False) -> list:
        """Every claim the store makes for a question: (places kept, the way's belief, the claim's belief, the
        answer, frame, skeleton, elements, open places, the situation). The question with no place open has the
        answer as it was said and every derivation that gave it (the question as understood); a frame is believed
        by its record in the situation its places are in here. With ``silent``, also the claims of ways not
        believed at the line (to keep their record)."""
        out = []
        for fcode, holes in self._frames(qc, memo):
            ways = self.S.vals(mix(R_KNOWN, fcode))
            self.frames_tried += 1
            if not ways:
                continue
            elements = self.elements_of(qc, holes)
            spec = len(qc) - sum(j - i for i, j in holes)
            sit = self._situation(qc, holes, memo, depth)
            for sk, _, _ in ways:
                e_way = self._record(fcode, sk, sit)
                if e_way < LINE and not silent:
                    continue
                got = self._fill(elements, holes, fcode, sk, qc, memo, depth)
                if got is not None:
                    out.append((spec, e_way, min(e_way, got[1]), got[0], fcode, sk, elements, holes, sit))
        return out

    @staticmethod
    def _places(c: tuple) -> frozenset:
        return frozenset(i for a, b in c[7] for i in range(a, b))

    def chosen(self, claims: list):
        """The claim that is said, of those believed at the speaking line. A claim gives way to one that says
        otherwise and reads the question more closely (whose open places lie within its own: the question as lived
        before a frame of it, a frame before a wider one). Of the claims left: the one whose way has the better
        record; then the one whose weakest step is believed most; then the one that keeps more of the question."""
        live = [c for c in claims if c[2] >= LINE]
        if len(live) > 1:
            places = [self._places(c) for c in live]
            keep = [c for x, c in enumerate(live)
                    if not any(places[y] < places[x] and live[y][3] != c[3] for y in range(len(live)))]
            live = keep or live
        return max(live, key=lambda c: (c[1], c[2], c[0]), default=None)

    def _answer(self, qc: tuple, memo: dict, depth: int = 0) -> Optional[tuple]:
        """The claim that is said: the one that keeps the most of the question as it was asked, then the one
        believed most; (the answer, its belief, frame, skeleton) or None below the speaking line."""
        if qc in memo:
            return memo[qc]
        memo[qc] = None                                      # a question is not answered through itself
        if depth > 12 or not qc:
            return None
        best = self.chosen(self.claims(qc, memo, depth))
        if best is not None:
            memo[qc] = (best[3], best[2], best[4], best[5])
        return memo[qc]

    def asks(self, q: List[str]) -> bool:
        """Whether an utterance is, to this mind, a question: one it knows how to read (the utterance with places
        open is a frame whose way is believed with what those places hold here), whether or not it has anything
        to answer it with."""
        qc, memo = self.codes(q), {}
        for fcode, holes in self._frames(qc, memo):
            if holes:
                ways = self.S.vals(mix(R_KNOWN, fcode))
                if ways:
                    sit = self._situation(qc, holes, memo, 0)
                    if any(self._record(fcode, sk, sit) >= LINE for sk, _, _ in ways):
                        return True
        return False

    def wrong(self, q: List[str]) -> None:
        """What the mind said to a question was judged wrong: the way that spoke is believed less; where it spoke
        from memory (the question as lived), the memory is spoken against."""
        self.clock += 1
        qc = self.codes(q)
        said = self.chosen(self.claims(qc, {}))
        if said is None:
            return
        if self._rule(said):                                 # a derivation: one more claim that was not right
            self._add(self._way(said[4], said[8])[1], said[5])
        else:                                                # the answer as said: each of its tokens is spoken against
            for p in range(len(self._items(said[5]))):
                self._bump(fold((said[4], said[5], p), R_CONST))

    def tone(self, fcode: int, sk: int) -> int:
        vs = self.S.vals(fold((fcode, sk), R_TONE))
        if not vs and not self._as_said(sk):                 # the question as understood: the tone it was said in
            for other, _, _ in self.S.vals(mix(R_KNOWN, fcode)):
                if self._as_said(other):
                    vs = self.S.vals(fold((fcode, other), R_TONE))
                    if vs:
                        break
        return vs[0][0] if vs else 0

    def answer(self, toks: List[str]) -> Optional[Tuple[List[str], float, str]]:
        """What the mind says to a question (its body): (the answer's words, its belief, the closing mark)."""
        got = self._answer(self.codes(toks), {})
        self.quoted = False                                  # did the answer read what followed in what was told?
        if got is None:
            return None
        items = (self.spell.get(got[3]) or "")[len(SKELETON):].split()
        self.quoted = any(item[:2] in ("x:", "n:", "e:") for item in items)
        mark = self.tone(got[2], got[3])
        return self.words(got[0]), got[1], (self.spell.get(mark, "") if mark else "")

    # ------------------------------------------------------------------------------------- living a dialogue ----
    def _skeleton(self, items: list) -> int:
        text = SKELETON + " ".join(items)
        sk = code_of(text)
        self.spell.setdefault(sk, text)
        return sk

    def _write_consts(self, fcode: int, sk: int, consts: list, holes: tuple, qc: tuple, mark: int) -> None:
        single = [(h, qc[i]) for h, (i, j) in enumerate(holes) if j - i == 1]
        feats = [(h, f) for h, x in single for f in self.features(x)]
        for p, tok in consts:
            self._tie(fold((fcode, sk, p), R_CONST), tok)
            for h, f in feats:
                self._tie(fold((fcode, sk, p, h, f), R_CONSTF), tok)
        if mark:
            self._tie(fold((fcode, sk), R_TONE), mark)

    def explain(self, qc: tuple, ac: tuple, memo: dict):
        """The answer lived, explained from the question and from what the store holds: each token a copy of a word
        of the question, what a word brings, the lived answer of a part, what followed in what was told, or a token
        of its own. The fewest tokens of its own, then the fewest pieces. Returns (elements, open places, items) or
        None where nothing of the answer is explained."""
        n, m = len(qc), len(ac)
        runs: Dict[int, list] = {a: [] for a in range(m)}     # answer place -> (length, kind, positions, payload)
        if n > 1:                                             # the lived answers of the question's parts
            parts = [tuple(range(i, j)) for i in range(n) for j in range(i + 1, n + 1) if j - i < n]
            parts += [tuple(range(0, i)) + tuple(range(j, n)) for i in range(1, n) for j in range(i + 1, n)]
            for pos in parts:
                got = self._answer(tuple(qc[i] for i in pos), memo, 1)
                if got is None or not got[0]:
                    continue
                run = got[0]
                for a in range(m - len(run) + 1):
                    if ac[a:a + len(run)] == run:
                        runs[a].append((len(run), "a", pos, None))
        brought = {i: self.brings(qc[i]) for i in range(n)}
        for a in range(m):
            for i in range(n):
                if qc[i] == ac[a]:
                    runs[a].append((1, "c", (i,), None))
                elif brought[i] is not None and brought[i][0] == ac[a]:
                    runs[a].append((1, "r", (i,), None))
            for i in range(n):
                for j in range(i + 1, min(n, i + PREFIX) + 1):
                    both = [v for v in ("s", "n") if (self.next(qc[i:j], v == "n") or (0,))[0] == ac[a]]
                    if both:
                        runs[a].append((1, "x", tuple(range(i, j)), "".join(both)))
        order = {"a": 0, "c": 1, "n": 2, "x": 3, "r": 4, "*": 5}
        INF = (10 ** 9,)
        # a state: (the place in the answer, the told sequence being followed so far or ())
        best: Dict[tuple, tuple] = {(0, ()): ((0, 0, 0, 0), None)}
        for a in range(m):
            for state in [st for st in best if st[0] == a]:
                cost, told = best[state][0], state[1]
                options = [(1, "*", (), None)] + runs[a]
                if told:                                     # the told sequence goes on from what was just said
                    both = [v for v in ("s", "n") if (self.next(told, v == "n", chain=True) or (0,))[0] == ac[a]]
                    if both:
                        options.append((1, "n", (), "".join(both)))
                for length, kind, pos, payload in options:
                    # a part answered takes as little of the question as gives the answer; a context read is the
                    # longest that was followed so
                    apart = bool(pos) and pos[-1] - pos[0] + 1 != len(pos)
                    took = -len(pos) if kind == "x" else len(pos) + apart
                    new = (cost[0] + (kind == "*"), cost[1] + 1, cost[2] + took, cost[3] + order[kind])
                    if kind == "c":
                        going = told + (ac[a],)
                    elif kind == "x":
                        going = tuple(qc[i] for i in pos) + (ac[a],)
                    elif kind == "n":
                        going = told + (ac[a],)
                    else:
                        going = ()
                    to = (a + length, going[-PREFIX:])
                    if new < best.get(to, (INF,))[0]:
                        best[to] = (new, (state, kind, pos, payload, length))
        ends = [st for st in best if st[0] == m]
        if not ends:
            return None
        state = min(ends, key=lambda st: best[st][0])
        chain = []
        while best[state][1] is not None:
            prev, kind, pos, payload, length = best[state][1]
            chain.append([kind, pos, payload, prev[0], length])
            state = prev
        chain.reverse()
        if all(c[0] == "*" for c in chain):
            return None
        merged: list = []                                    # copies of words that stand together are one copy
        for c in chain:
            if c[0] == "c" and merged and merged[-1][0] == "c" and merged[-1][1][-1] + 1 == c[1][0]:
                merged[-1][1] = merged[-1][1] + c[1]
            else:
                merged.append(c)
        k = len(merged)                                      # a told sequence followed to its end
        while k and merged[k - 1][0] == "n":
            k -= 1
        if k < len(merged) and k:
            told: tuple = ()                                 # the sequence the run followed, from where it began
            for c in merged[:k][::-1]:
                if c[0] == "c":
                    told = tuple(qc[i] for i in c[1]) + told
                elif c[0] == "x":
                    told = tuple(qc[i] for i in c[1]) + (ac[c[3]],) + told
                    break
                else:
                    break
            told += tuple(ac[c[3]] for c in merged[k:])
            both = [v for v in ("s", "n") if all(v in c[2] for c in merged[k:])
                    and (self.next(told, v == "n", chain=True) or (0,))[0] == END]
            if both:
                merged[k:] = [["e", (), "".join(both), 0, 0]]
        sets: Dict[int, set] = {}
        for c in merged:
            for i in c[1]:
                sets.setdefault(i, set()).add(c[1])

        def lay(open_at):
            elements, holes, where = [], [], {}              # where: position -> its reference in the frame
            i = 0
            while i < n:
                if i in open_at:
                    j = i
                    while j + 1 < n and open_at.get(j + 1) == open_at[i]:
                        j += 1
                    for q in range(i, j + 1):
                        where[q] = "h%d" % len(holes)
                    holes.append((i, j + 1))
                    elements.append(HOLE)
                    i = j + 1
                else:
                    where[i] = "k%d" % len(elements)
                    elements.append(qc[i])
                    i += 1
            return elements, holes, where
        # every word the explanation uses is an open place; where that opens more than two places, the words that
        # two pieces share stay as they are (the frame keeps them)
        elements, holes, where = lay({i: frozenset(s) for i, s in sets.items()})
        if len(holes) > 2:
            elements, holes, where = lay({i: frozenset(s) for i, s in sets.items() if len(s) == 1})
        if not holes:
            return None

        def refs(pos):
            out = []
            for i in pos:
                if not out or out[-1] != where[i]:
                    out.append(where[i])
            return out
        out = []
        for variant in ("s", "n"):                           # what followed most, and what followed last
            items = []
            for kind, pos, payload, _, _ in merged:
                if kind == "*":
                    items.append("*")
                elif kind == "c":
                    items += ["c:" + r for r in refs(pos)]
                elif kind == "r":
                    items.append("r:" + where[pos[0]])
                elif kind == "a":
                    items.append("a:" + ",".join(refs(pos)))
                elif kind == "x":
                    items.append("x:" + "+".join(refs(pos)) + ":" + (variant if variant in payload else payload[0]))
                else:
                    items.append(kind + ":" + (variant if variant in payload else payload[0]))
            if items not in out:
                out.append(items)
        return tuple(elements), tuple(holes), out

    def _born(self, fcode, sk, elements, holes, qc, ac, mk, memo, told) -> bool:
        """A way of reading is written, unless the store holds it. The answer as it was said (no place open, every
        unit its own) is a fact lived once. A derivation is a rule read from one dialogue, whether it is a frame
        (places open) or a reading of the question itself (no place open): it has no confirmation until a dialogue
        that did not make it confirms it, and says nothing until then."""
        if self.S.get(mix(R_KNOWN, fcode), sk):
            return False
        said = not holes and self._as_said(sk)
        consts = [(p, ac[p]) for p in range(len(ac))] if said else self._fit(elements, holes, sk, qc, ac, memo)
        if consts is None:
            return False                                     # it does not give the answer it was read from
        told["new"] = told.get("new", 0) + 1
        self._add(mix(R_KNOWN, fcode), sk)
        if said:
            self._add(mix(R_WAY, fcode), sk)
            self._add(mix(R_WAYT, fcode), sk)
        elif holes:
            self._add(mix(R_BIRTH, mix(fcode, sk)), mix(F0, memo[("runs", qc)][0][len(qc)]))
        self._write_consts(fcode, sk, consts, holes, qc, mk if said or holes else 0)
        return True

    def _open_constant(self, said, qc, ac, mk, memo, told):
        """A token of a skeleton's own that the store can now explain is no longer its own: where the way that
        foresaw the answer keeps a token which is a word of the frame itself, or what such a word brings, the
        frame with that word open and the token read from it is written (a wider frame, read from one that was
        just confirmed)."""
        fcode, sk, elements, holes = said[4:8]
        items = self._items(sk)
        if "*" not in items or len(holes) >= 2:
            return None
        consts = self._fit(elements, holes, sk, qc, ac, memo)
        if not consts:
            return None
        inside = {i for a, b in holes for i in range(a, b)}
        for i in range(len(qc)):
            if i in inside:
                continue
            got = self.brings(qc[i])
            kinds = {p: ("c" if tok == qc[i] else "r") for p, tok in consts
                     if tok == qc[i] or (got is not None and got[0] == tok)}
            if not kinds:
                continue
            # the old frame's references as places of the question, then as references of the wider frame
            place_of, at = {}, 0
            for e, el in enumerate(elements):
                if el == HOLE:
                    h = sum(1 for x in elements[:e] if x == HOLE)
                    place_of["h%d" % h] = list(range(*holes[h]))
                    at = holes[h][1]
                else:
                    place_of["k%d" % e] = [at]
                    at += 1
            wider = tuple(sorted(holes + ((i, i + 1),)))
            where, els, k = {}, [], 0
            at = 0
            for h, (a, b) in enumerate(wider):
                for q in range(at, a):
                    where[q] = "k%d" % len(els)
                    els.append(qc[q])
                for q in range(a, b):
                    where[q] = "h%d" % h
                els.append(HOLE)
                at = b
            for q in range(at, len(qc)):
                where[q] = "k%d" % len(els)
                els.append(qc[q])

            def again(refs, sep):
                out = []
                for r in refs.split(sep):
                    for q in place_of[r]:
                        if not out or out[-1] != where[q]:
                            out.append(where[q])
                return sep.join(out)
            new_items = []
            for p, item in enumerate(items):
                if p in kinds:
                    new_items.append(kinds[p] + ":" + where[i])
                elif item[0] in ("c", "r"):
                    new_items.append(item[0] + ":" + again(item[2:], ","))
                elif item[0] == "a":
                    new_items.append("a:" + again(item[2:], ","))
                elif item[0] == "x":
                    refs, variant = item[2:].split(":")
                    new_items.append("x:" + again(refs, "+") + ":" + variant)
                else:
                    new_items.append(item)
            run = memo[("runs", qc)]
            fwide, swide = self.frame_code(run, len(qc), wider), self._skeleton(new_items)
            if self._born(fwide, swide, tuple(els), wider, qc, ac, mk, memo, told):
                return fwide, swide, tuple(els), wider
            return None
        return None

    def watch(self, q: List[str], a: List[str], mark: str = "") -> dict:
        """A dialogue lived: the question's body, the answer's body, the answer's closing mark."""
        self.clock += 1
        qc, ac = self.codes(q), self.codes(a)
        mk = self.code(mark) if mark else 0
        memo: dict = {}
        fitted = set()
        told = {"claims": 0, "right": 0}
        if qc and ac:
            # 1. the answer is foreseen by every way the store knows, believed or not
            made, fits = [], []
            for fcode, holes in list(self._frames(qc, memo)):
                ways = self.S.vals(mix(R_KNOWN, fcode))
                if not ways:
                    continue
                elements = self.elements_of(qc, holes)
                spec = len(qc) - sum(j - i for i, j in holes)
                sit = self._situation(qc, holes, memo, 0)    # (a way's record is the record of this situation)
                for sk, _, _ in ways:
                    claim = self._fill(elements, holes, fcode, sk, qc, memo, 0)
                    if claim is not None:
                        e_way = self._record(fcode, sk, sit)
                        made.append((spec, e_way, min(e_way, claim[1]), claim[0], fcode, sk, elements, holes, sit))
                    consts = self._fit(elements, holes, sk, qc, ac, memo)
                    if consts is not None:
                        fits.append((fcode, sk, consts, holes, claim is not None and claim[0] == ac, elements))
            said = self.chosen(made)
            right = [c for c in made if c[3] == ac]
            told["claims"] = len(made)
            told["said"] = None if said is None else said[3] == ac
            # 2. the records. Every way that would have been right is believed more, unless this dialogue is no
            # test of it (a rule is tested on what did not make it): a frame, in the very dialogue it was read
            # from; a reading of the question itself, where the answer is the one that was said before (it was
            # read from that answer). The way that would have spoken, and wrongly, is believed less; so is the
            # answer as said, where it was believed, said otherwise, and another reading of the same question
            # foresaw what came (where none did, the change is news, and the answer as said is corrected below).
            here = mix(F0, memo[("runs", qc)][0][len(qc)])
            as_before = any(c[3] == ac for c in made if not self._rule(c))
            for c in right:
                if c[7] and self.S.get(mix(R_BIRTH, mix(c[4], c[5])), here):
                    continue
                if not c[7] and as_before and self._rule(c):
                    continue
                right_key, tried_key = self._way(c[4], c[8])
                self._add(tried_key, c[5])
                self._add(right_key, c[5])
            if said is not None and said[3] != ac and self._rule(said):
                self._add(self._way(said[4], said[8])[1], said[5])
            if any(not c[7] for c in right):
                for c in made:
                    if not self._rule(c) and c[3] != ac and c[2] >= LINE:
                        self._add(mix(R_WAYT, c[4]), c[5])
            # 3. a way whose structure gives the answer, but which did not say it, learns the tokens of its own
            # (each way learns from what it did not foresee, whoever else did)
            for fcode, sk, consts, holes, foresaw, _ in fits:
                if not foresaw:
                    self._write_consts(fcode, sk, consts, holes, qc, mk if holes or self._as_said(sk) else 0)
            run = memo[("runs", qc)]
            derived = [(f[0], f[1], f[5], f[3]) for f in fits if f[3]]       # the frames that give the answer
            if said is not None and said[3] == ac:
                told["right"] = 1
                if self.widen:
                    wider = self._open_constant(said, qc, ac, mk, memo, told)
                    if wider:
                        derived.append(wider)
            if not any(not f[3] and self._as_said(f[1]) for f in fits):
                # 4. the answer as it was said is written, where the store holds no memory of the question (one it
                # holds was confirmed or corrected above): a dialogue lived leaves its own trace, whoever foresaw it
                self._born(here, self._skeleton(["*"] * len(ac)), qc, (), qc, ac, mk, memo, told)
            if not any(c[7] for c in right):
                # 5. no frame would have given the answer (the mind may remember it, but that is not to have read
                # it from the question): the frame that explains the answer from the question and from what the
                # store holds now is written
                got = self.explain(qc, ac, memo)
                if got is not None and len(got[1]) <= 2:         # a frame is read with at most two places open
                    fnew = self.frame_code(run, len(qc), got[1])
                    for items in got[2]:
                        snew = self._skeleton(items)
                        if self._born(fnew, snew, got[0], got[1], qc, ac, mk, memo, told):
                            derived.append((fnew, snew, got[0], got[1]))
                elif got is not None:
                    told["wider"] = 1
            # 5b. the question as understood: every derivation that gives the answer is also kept as a reading
            # of this very question, on its own words. What was lived is remembered as it was understood, not
            # only as it sounded: asked again after what it was derived from has changed, it is derived again.
            if self.understood:
                for fcode, sk, elements, holes in derived:
                    items = self._as_lived(sk, elements, holes)
                    if items is not None:
                        self._born(here, self._skeleton(items), qc, (), qc, ac, mk, memo, told)
            # 6. what each word of the question brings
            qs, as_ = sorted(set(qc)), sorted(set(ac))
            self._bump(R_REL)
            for x in qs:
                self._bump(mix(R_REL, x))
                for t in as_:
                    self._add(mix(R_REL, x), t)
            for t in as_:
                self._bump(mix(R_RELR, t))                   # in how many answers the token stood
        # 7. both as sequences
        self.sequence(qc, O_ASKED)
        self.sequence(ac, O_ANSWER)
        return told
