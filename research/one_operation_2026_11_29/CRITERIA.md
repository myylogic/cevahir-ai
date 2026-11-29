# One operation: the criteria, written before the code

29 November 2026. This file is committed, with its SHA-256 beside it, before any code of the stages it judges.
"The package" below is `cevher/` at commit `1600723` (the code before stage 1), and "its row" is the row that
commit gives when `standing.py run` is run on it. A stage that fails a criterion is killed: its code is not
merged, the row is kept, and the document says so first.

## What was decided, and why it is not a new algorithm

Five independent designs of "one general algorithm" were written and each was run by two adversarial judges on
the batteries' own code. None survived as an algorithm: each lost a measured ability (SCAN 0 to 4 right of 50;
the school 240 to 370 of 381; controls answered that must be met with silence). Four of the five reached one
change independently: what was lived is kept as it was understood, not as it sounded. That change is not a new
mechanism. It is the operation `cevher/mind.py` already is, applied in two places where the code makes an
exception to it.

The operation: whatever is lived as a scene and what followed it is explained by the cheapest derivation of what
followed (the fewest units of its own, then the fewest pieces) from the scene and from what the store holds; the
derivation is kept, and a derivation is evidence only when an experience that did not make it confirms it; reading
takes the closest reading first, each believed by its own record; where no reading reaches 7/12 nothing is said.

The two exceptions that go:

1. **The memory of a scene was its surface.** A dialogue lived was remembered as the tokens of its answer, and
   the tokens answered last held. So "benim adım ne ?", shown with three names, answered the last shown name
   whatever was told afterwards. Now a scene is also kept as understood: every derivation that gives its answer
   is a reading of the scene itself (the frame with no place open), with its own record. A reading of a scene is
   a rule about that scene: it says nothing until a later living of the scene, whose answer differs from what was
   said before, confirms it. The answer as said is spoken against when another reading of the same scene foresaw
   what came.
2. **"A place holds one word or a whole" held only where a part was put together from several pieces.** Two
   greetings answered with themselves made the frame "[anything] -> the same" believed, and every statement was
   then echoed and taken for a question. Now the rule holds for every open place of every frame that is read: a
   place holds one word, or a stretch the mind answers on its own.

## Standing rows: what no stage may lose

Run by `standing.py run`, on bounded tables at budget 512.

- N1 SCAN, six splits x 50 asked, 1,000 composed commands lived: seed 0 at 300 right, 0 wrong; seeds 3 and 4 with
  right not below and wrong not above the package's.
- N2 School, three seeds: 381 of 381 with the 24 controls silent and no wrong answer. The course on new tables
  (`school2`): right not below and wrong not above the package's.
- N3 Facts that change, three seeds: 36 of 36.
- N4 Lessons. `yardstick.py dialogues`: the lesson dialogues answered after study not below the package's in any
  of the three numbers it reports; examination lines: right not below and wrong not above the package's.
  `lessons twice`: lesson dialogues right not below the package's, and no lesson dialogue wrong that the package
  has right or silent.
- N5 Speaking at length: on each of the four sets, sentences said rightly not below the package's and no wrong
  sentence; kinds right not below and beside not above the package's; `inherit` 12 of 12 with none wrong; the
  `curve` rows not below the package's.
- N6 Exact forgetting: every case of `gates.py exact` equal, `everything_equal` included; the tests of
  `tests/evolution/test_cevher.py` pass.
- N7 SCAN in a small table (`kill.py scan --stores slots --fractions 79 90`): right not below and wrong not above
  the package's at each fraction. (The reading of 10^8 characters within the budget and `lives_on` are run once,
  after the last stage that survives: no stage of this file changes what reading writes.)
- N8 `talk.json`: no wrong turn more than the stage before.

The held-out set with a new seed (`heldout2.json`) is run once, after the last word-grain stage that survives:
right not below the package's row on it and no wrong answer. It is not run before.

## Stage 1. The scene kept as understood; a whole in every place

Killed if any one holds:

- a. `talk.json`: asked turns right under 50 of 60, or any wrong turn among the 149.
- b. `greetings` (the lesson of `talk.json` with two greetings added, each answered with itself): any of the 74
  statements answered, or asked turns right under 50.
- c. Any standing row lost; or the seconds of a SCAN life (seed 0, the six splits summed, `a scan life`) above
  1.5 times the package's.
- d. Ties and keys of a SCAN life (seed 0, the six splits summed) above 1.10 times the package's.
- e. `talk2.json` (frozen, written by another hand, never opened by the builder), conditions c1 and c2: more
  wrong turns than the package in any kind; or kinds A and B under 85 % right, or with more than one wrong each.

Criteria a to d are on sets the scratch form had already been run on when this file was written (by the panel's
synthesizer, and by the builder in a copy of the package outside the repository: `talk.json` 50 right, 10 silent,
0 wrong; SCAN seed 0 300 of 300; the school 381; change 36). They check that a bounded, ledgered build gives what
the scratch gave and loses nothing. Only criterion e is blind.

Reported, not a criterion: the yardstick's own line on `talk2.json` (no statement answered; at most 4 wrong among
the asked and unknown turns; no kind with more than one wrong; 80 % right on kinds A, B, D, F, M, O, P, S).
Nobody expects stage 1 to meet it: kinds C, D, E, M need what stages 3 and 4 try.

What a kill means: the scratch result (50 right, 10 silent, 0 wrong on `talk.json`, the batteries held) does not
hold on a bounded, ledgered build or on blind data. The package stays as it is.

## Stage 2. The letters by the same law of reading

The byte predictor is not the operation above. It shares its law of reading only: the closest context first, a
wider one only for what the closer left unsaid (exclusion), belief by the record of the situation.

Killed if any one holds:

- a. Bits a character over the whole stream, under the package's growth law and the letters' present share of
  bytes: above 2.45 / 1.95 / 2.25 on `tr-lessons` / `en-pydoc` / `en-repo` (the package: 2.834 / 2.122 / 2.364 on
  an exact store).
- b. At 11 bytes a character (`kill.py text`'s protocol): less than 0.15 below the package's bits on any corpus;
  or at 10^7 mixed characters: above the package's.
- c. With the tables at the budget: under 30,000 characters a second on the cloud machine (the package: 64,000).
- d. `gates.py exact` not equal in full tables (`everything_equal` included); or the most resident memory at 10^8
  characters above 450 MB.

Must not lose: N6, N7, and every word-grain row (the letters decide nothing that is said).
Reported, not a criterion: characters right before the first mistake in free continuation of text not lived.

What a kill means: `letters.py` stays. Prediction stays where it is and generation stays lost.

## Later stages (their criteria are written before their code, in this file, each with its own commit)

3. A telling read whole (a told sentence as the scene with one stretch exchanged).
4. Who told (the scene is who and what was said).
5. The sentence grain by the same operation; only then `telling.py` removed.

## What this plan does not claim

- That the system at the end of it leaves a Transformer language model behind in bits a character at 10^8
  characters or in open conversation. The panel's estimate, and the builder's: under 1 %.
- That it converses. Every form of exchange must be shown with two different values before it is used; a form
  never shown is met with silence.
- That one operation is all there is. `telling.py` and the byte predictor stand beside it until stage 5, which is
  expected to fail.
