# One operation: what happened on 29 November 2026

## What failed, first

1. **Stage 1 was killed by two criteria fixed in advance** (`CRITERIA.md`, criteria b and c). Its code was
   committed before it was measured (76304c9), then taken back (309b50f); its rows are in 3b4d0a7.
   - b. With the lesson of `talk.json` and two greetings shown, each answered with itself, every one of the 74
     statements is said back and 48 of 60 asked turns are wrong, as with the package before it. One of the two
     greetings is of two words ("iyi geceler"). The frame "anything is answered with itself" is confirmed by that
     two-word stretch, and the record kept by what a place holds then believes it for every stretch nothing was
     told of. The test written with stage 1 showed two one-word greetings only and did not see this.
   - c. A SCAN life took 1.51 times the package's seconds in the standing run, and 1.53 times measured alone (two
     splits, each code twice, alternating, nothing else running). 1.5 was allowed.
   - What it would have given: `talk.json` 50 right, 10 silent, 0 wrong of 60 asked turns (the package: 20, 10,
     30); examination lines 20 right, 15 wrong, 6 silent (18, 21, 2); every other standing row equal; ties and keys
     of a SCAN life 1.04 times.
   - Criterion e was never measured: `talk2` does not exist (point 4).
2. **The rule stage 1 rested on cannot be had both ways with the mind's present units.** As a fixed rule ("an open
   place holds one word or a whole") it silences a fact told of a two-word subject: a test of the package fails
   ("halının rengi ne ?"). As a record kept by what the places hold, one two-word greeting opens the echo for every
   statement. This is a finding to report, not a reason to add a mechanism.
3. **Exact forgetting was claimed beyond what holds** (1600723), and corrected in 129f914.
   - A turn the mind kept silent on and that was judged wrong wrote without moving the clock. A tie could then have
     moment 0, which forgetting reads as "no moment before", and two entries could share one moment. Forgetting the
     entries lived last, the last first, did not always bring the moments back (1 of 60 random lives). Corrected:
     every entry writes at a moment of its own.
   - The claim that entries lived last can be forgotten in any order was wrong. Where ties gave way while they were
     lived (a key that held more than seven values, or a full table), a tie put back where another has since taken
     its place does not always find its place again. In a random order: 12 of 60 lives with room and 5 of 8 in full
     tables are not as they were (`forget_fuzz.py`, `results/forget_fuzz.jsonl`). The docstring of `forget` says so.
4. **Not done: the model the agents ran on reached its usage limit** (it resets on 5 December, 08:00 UTC).
   - `talk2`, the blind yardstick of conversation, was not written. Its author stopped after part of a generator.
     The builder has not read that part, and it is not in the repository.
   - The adversarial review of exact forgetting (four reviewers, each with its own lens) did not run. It was
     replaced by the builder's own review on random lives. That is not a second hand.
   - The second hand that was to check the fresh sets did not run.
   - Stage 2 (the letters) was not built: its builder stopped at the start.
5. **`heldout2.json` is less fresh than a new seed suggests.** 125 of its 200 questions have the words of a question
   of `heldout.json`, and 70 of those also have the same key (its author's count). It has not been run.

## What stands

- **Forgetting the entries lived last, the last first, leaves Cevahir as it was in everything it holds**
  (`state_digest`: the ties and their moments, the letters, the library, the spellings, the clock).
  - Random lives: 60 of 60 with room and 8 of 8 in full tables.
  - `gates.py exact`: 7 cases.
  - The text of a forgotten entry is destroyed in the library, the ledger, the history and the spellings.
  - What is only asked writes nothing.
  - A slot of the table of ties is 24 bytes, as allocated.
- **The package's rows on 391bec8**, which say less than was claimed before:
  - SCAN on a seed never run before (3): 299 right, 1 wrong.
  - With a slot counted at its true 24 bytes, SCAN is 300 of 300 at one seventy-ninth of the earlier memory. At one
    ninetieth it is 299 right and 1 wrong.
  - With two greetings shown, the package answers every statement.
- **Fresh sets** (2272056), written by another hand:
  - `school2`, a school course on new tables: the package answers 381 of 381, with the 24 controls silent.
  - SCAN seeds 3 and 4.
  - `heldout2`, not run.
- **The criteria of stages 1 and 2** (`CRITERIA.md`, frozen with its SHA-256) and the runner of the standing rows
  (`standing.py`).

## What is open

- `talk2` must be written by a hand other than the builder before any stage is judged on it.
- **Stage 1 in another form** needs criteria of its own, written before its code. Point 2 is what it must answer.
- **Stage 2 (the letters)** is independent of stage 1. Its criteria stand.
- **Forgetting in any order.** One way to make it exact: forget an earlier entry by taking back the entries lived
  after it (the last first, which is exact), then taking it back, then living the later entries again from the
  ledger. Forgetting an earlier entry would then mean "as if it had never been lived". It would cost a living again
  of everything after it. Not built.
