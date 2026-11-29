# Wall 1, experiment 1: can counting what is read tell which words are alike?

29 November 2026. Written and committed with its SHA-256, with `categories.json` and `similarity.py`, before
`similarity.py` is run. Nothing of `cevher/` is changed: this experiment asks whether the counts can carry
similarity at all. Whether Cevahir can use it is the next experiment, with criteria of its own.

## The text

`text.txt` of `research/wikipedia_2026_11_29/SOURCE.md` (Turkish Wikipedia), from its first article: its first
10^6, 10^7 and 10^8 characters. The tokens are Cevahir's (`cevher.units.tokens`: words and marks, lower case by
the Turkish rule). Inflected forms are different words.

## Three ways of saying which words are alike

- **A, counted neighbours.** For each word, how often each token stands within two places before or after it. Only
  the 5,000 most frequent tokens of what was read count as neighbours. Each count is weighted by positive pointwise
  mutual information, with the neighbours' frequencies raised to the power 0.75. Two words are as alike as the
  cosine of their weighted counts.
- **A', counted followers.** The same, with only the two places after the word: the followers that Cevahir's word
  grain already counts ("what followed", "what stood two places on").
- **B, the kind Cevahir uses today** (`Mind.features`). A word's features are its most frequent follower and its
  most frequent token two places on, each where the rule believes it (its count against the word's total reaches
  7/12) and where it is not a closing mark. Two words are as alike as the number of features they share. Ties are
  broken by one fixed random order.

These settings (two places, 5,000 neighbours, 0.75) are fixed here and are not changed after the results are seen.

## The measure

- For each of the 155 words of `categories.json` (16 categories), the other 154 are ranked by how alike they are to
  it.
- P@5 is the share of its five most alike that are of its own category. The mean over the 155 words is reported,
  and the mean of each category.
- A word met fewer than 20 times in what was read counts as P@5 = 0.
- Chance: about 0.06.

## Criteria

The experiment says that the counts carry similarity (wall 1 can be attacked this way) if, at 10^8 characters,
way A has:

- a mean P@5 of 0.50 or more,
- and a mean P@5 of 0.40 or more in at least 12 of the 16 categories.

Otherwise it says that they do not, at this amount of text, and this way of attacking wall 1 is stopped.

## Predictions (the builder's; not criteria)

- A rises with the text: 10^6 below 10^7 below 10^8. At 10^8 it lies between 0.55 and 0.85.
- A' lies below A at each size, and above B.
- B stays near chance (below 0.15) at every size: a word rarely has a follower it is followed by 7 times in 12.
- Months, days, numbers, colours and languages are the most alike within their categories. Professions, foods and
  parts of the body are the least. Countries and languages are mixed up with each other ("almanya" near "almanca").

## Also reported, not judged

For ten words, the ten most alike among the 20,000 most frequent words, at 10^8 characters.

## What this experiment does not show

- That Cevahir uses what is alike (the next experiment).
- That words found alike mean alike things.
- Anything about a word's other forms (each inflected form is a word of its own here).
