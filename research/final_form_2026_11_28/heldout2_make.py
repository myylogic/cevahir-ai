# -*- coding: utf-8 -*-
"""A second held-out set: the generator of heldout_make.py called with another seed. Written once, on 29 November
2026; no mind was run on it when it was written.

    python heldout2_make.py           # writes heldout2.json and heldout2.sha256 beside this file; prints counts only

heldout.json was frozen before the design and has been run many times since: it is no longer blind. This file
imports heldout_make, which is not edited, and calls its world generators in the order ``heldout_make.main`` calls
them, on one ``random.Random(SEED)``; it adds the text world as ``main`` adds it and writes the whole as ``main``
writes it. ``main`` itself is not called: it takes no seed, and it writes heldout.json.

That these are ``main``'s steps is checked before anything is written: run with heldout_make's own seed they must
give the bytes of heldout.json as it was frozen (the digest the yardstick checks).

No mind is run here and no question is printed. What is printed: the digest, the items lived and asked in each
world, and how many of the questions also stand in heldout.json (with the same words, and with the same words and
the same key).

What another seed changes, and what it does not. The worlds are drawn from the pools written in heldout_make.py, so
a new seed draws other words from them, other pairs, other orders and other values, and decides anew which items
are shown and which only asked. It cannot bring a word or a frame that is not in those pools: where a pool is used
whole (the days and the months, the forty things with a colour, the eight people with a code, what is said in
conversation) the questions are those of heldout.json, with other keys where the key is a drawn value and the same
keys where the question fixes it. The counts printed say how much that is. The text world does not depend on the
seed at all: it is the same file, 384 characters of a notice, which measures nothing (FINAL_FORM.md, "What failed,
first", point 11).

Once written, heldout2.json is not written again: if the file exists and differs from what the generator gives,
this stops.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import heldout_make as H  # noqa: E402
import yardstick as Y  # noqa: E402  (the digest of heldout.json that the runner checks)

SEED = 20261129                                              # the day this set was written (heldout_make: 20261128)
WHAT = "held-out set of research/final_form_2026_11_28 (gate G6)"                    # heldout_make.main's own label
WHAT2 = "second held-out set of research/final_form_2026_11_28 (heldout_make's generator, another seed)"


def generated(seed: int, what: str) -> bytes:
    """What ``heldout_make.main`` writes, for a seed: its nine worlds in its order from one generator, the text
    world, and its serialisation."""
    rng = random.Random(seed)
    worlds = [H.compose(rng), H.deduce(rng), H.change(rng), H.substitute(rng), H.sequence(rng), H.recall(rng),
              H.conversation(rng, "fresh"), H.conversation(rng, "raised"), H.forget(rng)]
    with open(os.path.join(H.REPO, H.TEXT), "rb") as f:
        raw = f.read()
    worlds.append({"name": "text", "mind": "fresh", "variant": "full", "path": H.TEXT,
                   "sha256": hashlib.sha256(raw).hexdigest(), "chars": len(raw.decode("utf-8")), "life": [],
                   "ask": []})
    out = {"what": what, "seed": seed, "worlds": worlds}
    return json.dumps(out, ensure_ascii=False, indent=0, sort_keys=True).encode("utf-8")


def asked(world: dict) -> list:
    """The questions of a world: those asked while it is lived, then those asked at its end."""
    return [item[1] for item in world["life"] if item[0] == "ask"] + list(world["ask"])


def main() -> None:
    with open(os.path.join(HERE, "heldout.json"), "rb") as f:
        frozen = f.read()
    if hashlib.sha256(frozen).hexdigest() != Y.HELDOUT_SHA256:
        raise SystemExit("heldout.json is not the frozen set")
    if generated(H.SEED, WHAT) != frozen:
        raise SystemExit("with heldout_make's own seed these steps do not give heldout.json: they are not the steps "
                         "of heldout_make.main, or the generator or the text has changed; nothing is written")
    print("with heldout_make's seed %d these steps give the bytes of heldout.json (%s)" % (H.SEED, Y.HELDOUT_SHA256))
    blob = generated(SEED, WHAT2)
    digest = hashlib.sha256(blob).hexdigest()
    path = os.path.join(HERE, "heldout2.json")
    if os.path.exists(path):
        with open(path, "rb") as f:
            if f.read() != blob:
                raise SystemExit("heldout2.json exists and is not what the generator gives for seed %d: it is "
                                 "frozen, and this file does not write it again" % SEED)
        print("heldout2.json is already written, and is what the generator gives")
    else:
        with open(path, "wb") as f:
            f.write(blob)
    with open(os.path.join(HERE, "heldout2.sha256"), "w", encoding="utf-8") as f:
        f.write("%s  heldout2.json\n" % digest)
    print("seed %d, sha256 %s" % (SEED, digest))
    old = [s for w in json.loads(frozen.decode("utf-8"))["worlds"] for s in asked(w)]
    old_q = {s["q"] for s in old}
    old_qk = {(s["q"], tuple(s["keys"])) for s in old}
    total = Counter()
    for w in json.loads(blob.decode("utf-8"))["worlds"]:
        specs = asked(w)
        same_q = sum(s["q"] in old_q for s in specs)
        same_qk = sum((s["q"], tuple(s["keys"])) in old_qk for s in specs)
        keyed = sum(s["mode"] != "none" for s in specs)
        total.update(asked=len(specs), keyed=keyed, same_q=same_q, same_qk=same_qk)
        print("  %-28s life %4d items, asked %3d (with a key %3d); in heldout.json: the same question %3d, with the "
              "same key %3d" % (w["name"], len(w["life"]), len(specs), keyed, same_q, same_qk))
    print("  %-28s asked %d (with a key %d); in heldout.json: the same question %d, with the same key %d" % (
        "all", total["asked"], total["keyed"], total["same_q"], total["same_qk"]))


if __name__ == "__main__":
    main()
