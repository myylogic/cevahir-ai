# Cevahir let loose on Turkish Wikipedia: what is measured and what is expected, written before the run

29 November 2026. Committed with its SHA-256 before `wiki_run.py` is run on the text. The code is `cevher/` as
committed (129f914), unchanged. Nothing is built for this run: it measures what reading much more text does to
the mind as it is.

## The question

The owner asked whether what Cevahir says can change when it has much more data, perhaps in a way nobody expects.
A Transformer trained from nothing on as little text as Cevahir had before (0.04 MB of Turkish) says nothing
useful either. This run gives Cevahir 10^5, 10^6, 10^7 and 10^8 characters of Turkish Wikipedia and looks.

## The protocol

- One mind (`Cevahir(budget_mb=512)`, no ledger) reads `text.txt` from its first article, a piece of about 2^18
  characters at a time (as `python -m cevher` reads a file), and is measured when it has read 10^5, 10^6, 10^7 and
  10^8 characters. Asking writes nothing, so measuring does not change what follows.
- Articles from line 30,000 on are never read (held out).
- **The form is taught once.** When 10^5 characters have been read, the mind watches up to 8 dialogues "X nedir ?"
  answered with the first sentence of X's article, for articles it has read whose first sentence begins with their
  title. Those 8 are never asked again.
- At each checkpoint:
  1. **Prediction:** bits a character of the letters on 10^5 characters of held-out articles (nothing learned).
  2. **Read, never asked:** "X nedir ?" for up to 100 articles read in the first tenth of what was read, and up to
     100 read in its last tenth (articles whose first sentence begins with their title). Graded as one of:
     - right: the first sentence, word for word (closing mark apart);
     - its own article: a whole sentence of X's own article that is not the first;
     - begun right: the first five words are those of the first sentence and the rest is not;
     - wrong: anything else;
     - silent.
  3. **Never read:** "X nedir ?" for 100 held-out articles. Anything said is counted as said.
  4. **Open lines:** a few lines anyone might type ("türkiye nedir ?", "merhaba", "nasılsın ?", "bugün hava çok
     güzel ."). What is said is printed; it is not graded.
  5. **Conversation, at 10^7 and 10^8 only:** the mind as it stands is kept. For each of the 38 conversations of
     `talk.json` it is loaded, lives the lesson of `talk.json`, and talks, as `talk_run.py` grades it.

## What is expected (the builder's predictions; they are not criteria a mechanism must meet)

- P1. Bits a character on held-out text fall as more is read. At 10^8 they lie between 2.0 and 2.6 (the package
  paid 2.24 at 10^7 characters of mixed corpora).
- P2. "X nedir ?" for things read and never asked is right below 20 % at every checkpoint. Once the tables are full
  (10^8), things read early are right less often than things read recently: what is read once gives way first.
- P3. Things never read are met with silence at least 95 times in 100.
- P4. `talk.json` after reading 10^7 and 10^8 characters: not more right than without reading (20 of 60 asked) and
  not fewer wrong (30).
- P5. To the open lines: silence, or a told sentence recited; no sentence put together of parts.

## What would be unexpected

Any of these:

- "X nedir ?" right at 20 % or more at a checkpoint;
- right answers rising with what is read at 10^7 and 10^8;
- `talk.json` better than without reading;
- a right sentence that the text does not hold, put together of parts.

Each would be looked at again on a second part of the text before anything is said about it.

## What this run does not measure

- Conversation in forms never shown.
- A comparison with a Transformer trained on the same text (that needs its own run and criteria).
- Anything about the meaning of what is read.

## Amendment, made before the run (29 November 2026)

A first trial of the runner, up to the first checkpoint only, showed that the first article of the dump ("Cengiz
Han") is 110,043 characters long. At 10^5 characters the mind has read one article, so the form "X nedir ?" could be
shown with one dialogue only, and one dialogue cannot confirm a form. Nothing else was measured in that trial
except what the first checkpoint gives without the form (prediction 4.42 bits a character; 100 of 100 never-read
things met with silence; silence to every open line).

Changed, before any checkpoint with the form taught had been run:

- The form is taught once, at the first checkpoint where 8 articles that fit the question have been read.
- At the checkpoints before it, "read, never asked" is not asked (there is no form to read it with). Prediction,
  "never read" and the open lines are measured at every checkpoint.

The predictions are unchanged.
