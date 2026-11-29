# -*- coding: utf-8 -*-
"""Wall 1, experiment 1 (CRITERIA.md): which words are alike, from the counts of what is read.

    python similarity.py --text TEXT [--upto 100000000] [--note TEXT]

The text is read from its first line. At 10^6, 10^7 and 10^8 characters the three ways of CRITERIA.md (A counted
neighbours, A' counted followers, B the kind Cevahir uses today) rank the words of categories.json, and a row a
size and way is appended to ../results/wall1.jsonl with the commit of the code.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from array import array

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, REPO)
from cevher.units import LINE, rule, tokens  # noqa: E402

SIZES = (10 ** 6, 10 ** 7, 10 ** 8)
NEIGHBOURS = 5000                                            # the most frequent tokens count as neighbours
ALPHA = 0.75                                                 # the neighbours' frequencies raised to this power
TARGETS = 20000                                              # words whose rows are kept (and the test words)
RARE = 20                                                    # a test word met fewer times scores 0
CLOSING = {".", "?", "!", "…"}
SHOW = ["kedi", "mavi", "ankara", "doktor", "ocak", "piyano", "futbol", "türkçe", "demir", "anne"]


def code_now() -> str:
    code = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    if subprocess.run(["git", "-C", REPO, "diff", "--quiet", "HEAD", "--", os.path.relpath(__file__, REPO),
                       "cevher/units.py"]).returncode:
        code += " and changes not committed"
    return code


def ranked_p5(sim: np.ndarray, cats: list, ok: np.ndarray, rng_keys: np.ndarray) -> np.ndarray:
    """P@5 of each test word: the share of its five most alike (ties broken by one fixed random order) that are of
    its own category; 0 for a word met too rarely."""
    n = len(cats)
    out = np.zeros(n)
    for i in range(n):
        if not ok[i]:
            continue
        others = np.array([j for j in range(n) if j != i])
        order = others[np.lexsort((rng_keys[others], -sim[i, others]))]
        out[i] = sum(cats[j] == cats[i] for j in order[:5]) / 5.0
    return out


def ppmi_rows(M: np.ndarray) -> np.ndarray:
    """Positive pointwise mutual information of a count matrix (rows: words, columns: neighbours), the neighbours'
    frequencies raised to ALPHA; each row normed to length one."""
    M = M.astype(np.float64)
    nt, nc = M.sum(axis=1), M.sum(axis=0)
    pc = nc ** ALPHA
    pc /= max(pc.sum(), 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(M / (np.maximum(nt, 1.0)[:, None] * np.maximum(pc, 1e-300)[None, :]))
    R = np.where(M > 0, np.maximum(pmi, 0.0), 0.0).astype(np.float32)
    norms = np.linalg.norm(R, axis=1)
    R /= np.maximum(norms, 1e-12)[:, None]
    return R


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--upto", type=int, default=SIZES[-1])
    ap.add_argument("--note", default="")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "results", "wall1.jsonl"))
    a = ap.parse_args()
    code = code_now()
    spec = json.load(open(os.path.join(HERE, "categories.json"), encoding="utf-8"))["categories"]
    words = [w for c in spec for w in spec[c]]
    cats = [c for c in spec for _ in spec[c]]
    rng_keys = np.random.default_rng(0).random(len(words))
    vocab, spelled = {"\0boundary": 0}, ["\0boundary"]
    ids, read, t0 = array("i"), 0, time.time()
    sizes = [s for s in SIZES if s <= a.upto]
    with open(a.text, encoding="utf-8") as f:
        for size in sizes:
            for line in f:
                for tok in tokens(line):
                    i = vocab.get(tok)
                    if i is None:
                        i = vocab[tok] = len(spelled)
                        spelled.append(tok)
                    ids.append(i)
                ids.append(0)                                # no neighbour reaches across two articles
                read += len(line)
                if read >= size:
                    break
            x = np.frombuffer(ids, dtype=np.int32).copy()
            V = len(spelled)
            counts = np.bincount(x, minlength=V)
            counts[0] = 0
            word = np.array([s[:1].isalnum() for s in spelled])
            order = np.argsort(-counts, kind="stable")
            neigh = order[:NEIGHBOURS]
            cidx = np.full(V, -1, dtype=np.int64)
            cidx[neigh] = np.arange(len(neigh))
            test_ids = [vocab.get(w, -1) for w in words]
            target = [i for i in order if word[i] and counts[i] > 0][:TARGETS]
            target += [i for i in test_ids if i >= 0 and i not in set(target)]
            tidx = np.full(V, -1, dtype=np.int64)
            tidx[np.array(target, dtype=np.int64)] = np.arange(len(target))
            T, C = len(target), len(neigh)
            ok = np.array([i >= 0 and counts[i] >= RARE for i in test_ids])
            rows = {}

            def pairs(offsets):
                M = np.zeros(T * C, dtype=np.int64)
                for o in offsets:
                    t, c = (x[:-o], x[o:]) if o > 0 else (x[-o:], x[:o])
                    m = (tidx[t] >= 0) & (cidx[c] >= 0)
                    M += np.bincount(tidx[t[m]] * C + cidx[c[m]], minlength=T * C)
                return M.reshape(T, C)
            follow = pairs((1, 2))
            for way, M in (("A' counted followers", follow), ("A counted neighbours", follow + pairs((-1, -2)))):
                R = ppmi_rows(M)
                tr = np.array([tidx[i] if i >= 0 else -1 for i in test_ids])
                Rt = np.where((tr >= 0)[:, None], R[np.maximum(tr, 0)], 0.0)
                rows[way] = (ranked_p5(Rt @ Rt.T, cats, ok, rng_keys), R if way.startswith("A ") else None)
            # B: the kind Cevahir uses today: the believed follower and the believed token two places on
            feats = []
            for i in test_ids:
                fs = []
                for o in (1, 2):
                    if i < 0:
                        fs.append(None)
                        continue
                    nxt = x[o:][x[:-o] == i]
                    if not len(nxt):
                        fs.append(None)
                        continue
                    vals, cnt = np.unique(nxt, return_counts=True)
                    top = vals[np.argmax(cnt)]
                    end = top == 0 or spelled[top] in CLOSING
                    fs.append(None if end or rule(cnt.max(), len(nxt)) < LINE else int(top))
                feats.append(fs)
            simB = np.array([[sum(1 for k in (0, 1) if feats[i][k] is not None and feats[i][k] == feats[j][k])
                              for j in range(len(words))] for i in range(len(words))], dtype=float)
            rows["B the kind Cevahir uses today"] = (ranked_p5(simB, cats, ok, rng_keys), None)
            chance = float(np.mean([(cats.count(c) - 1) / (len(words) - 1) for c in cats]))
            for way, (p5, R) in rows.items():
                by_cat = {c: round(float(np.mean([p for p, cc in zip(p5, cats) if cc == c])), 3) for c in spec}
                row = {"code": code, "note": a.note, "chars_read": read, "tokens": int(len(x)), "types": V,
                       "way": way, "mean_p5": round(float(p5.mean()), 4), "chance": round(chance, 4),
                       "by_category": by_cat, "rare_test_words": int((~ok).sum()),
                       "seconds": round(time.time() - t0, 1)}
                if way.startswith("A ") and size == SIZES[-1]:
                    row["criteria"] = {"mean_p5_at_least_0.50": row["mean_p5"] >= 0.50,
                                       "categories_at_least_0.40": sum(v >= 0.40 for v in by_cat.values())}
                    near = {}
                    for w in SHOW:
                        i = vocab.get(w, -1)
                        if i >= 0 and tidx[i] >= 0:
                            s = R @ R[tidx[i]]
                            top = [target[j] for j in np.argsort(-s)[:11] if target[j] != i][:10]
                            near[w] = [spelled[j] for j in top]
                    row["most_alike"] = near
                if way.startswith("B"):
                    row["test_words_with_a_feature"] = int(sum(1 for fs in feats if any(v is not None for v in fs)))
                print(json.dumps(row, ensure_ascii=False), flush=True)
                if "not committed" not in code or a.note:
                    with open(a.out, "a", encoding="utf-8") as fo:
                        fo.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
