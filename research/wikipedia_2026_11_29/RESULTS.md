# Cevahir let loose on Turkish Wikipedia: what happened

The rows are in `results/wiki.jsonl` (code 4d5ab00; the package as committed in 129f914, unchanged). The protocol and
the predictions were frozen before the run (`CRITERIA.md`, with an amendment made before the run).

## What failed, first

- **What Cevahir says did not change.** After reading 10^7 and 10^8 characters, it met every "X nedir ?" about a
  thing it had read with silence: 96 of 96 at 10^7, 200 of 200 at 10^8. Every open line was met with silence too.
  Its conversation (`talk.json`) is what it was without reading: 20 right, 10 silent, 30 wrong of 60 asked turns.
  At 10^7, one question about a thing never told was answered (wrongly); at 10^8, none was.
- **Why** (looked at on a copy of the mind that read the first 10^6 characters):
  - When the form was taught, the mind could not explain the answers from what it had read. In "Linux nedir ?",
    21 of the 23 words of the first sentence were explained as units of its own, not as read. A way made of its own
    units says the same words for every X; it is never confirmed, and the mind keeps silent.
  - A long text is read as word statistics only: what followed each run of words, most often or last. Its
    sentences are not kept. The first sentence of an article cannot be told apart from the other sentences that
    begin with the same words, and many do.
  - The tables are bounded: 74,128,476 ties gave way while 10^8 characters were read. What was read once is the
    first to go.
- **Nothing unexpected happened.** None of the four outcomes that `CRITERIA.md` named as unexpected was seen.

## The predictions

| | Predicted | Measured |
|---|---|---|
| P1 bits a character, held-out articles | falling; 2.0 to 2.6 at 10^8 | 4.42, 3.64, 3.17, 2.51 at 10^5, 10^6, 10^7, 10^8 |
| P2 "X nedir ?", read and never asked | right below 20 %; early below recent at 10^8 | right 0; silent on all; early and recent both 0 |
| P3 never read | silent 95 % or more | silent 100 of 100 at every checkpoint |
| P4 `talk.json` after reading | no better than without (20, 10, 30) | 20, 10, 30 at 10^7 and at 10^8 |
| P5 open lines | silence or a told sentence | silence |

## What it did

- **Reading:** 100,012,322 characters (13,080 articles) at about 108,000 characters a second, 15.4 minutes on the
  cloud machine.
- **Memory:** its tables held 157.6 MB at 10^8, within the budget of 512 MB.
- **Prediction:** the letters' prediction of articles never read went from 4.42 to 2.51 bits a character.

## What it means for the owner's question

More text alone does not change what Cevahir says. The limit is not the amount of data: the mind as it is keeps a
long text as statistics and not as something it can say, and it has no notion of words alike. For data to change
what it says, one of these would have to change first:

- **The sentences of what is read kept, so that they can be said.** This is recall of what was read (as a library
  is), not understanding.
- **Words alike counted from the text.** 10^8 characters is now enough to try this.
