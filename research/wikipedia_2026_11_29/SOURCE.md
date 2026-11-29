# The text read: Turkish Wikipedia

Downloaded on 29 November 2026, inside the cloud environment, with the owner's permission (openly licensed Turkish
text may be downloaded there; models, weights and embeddings may not). The text itself is **not** in the
repository. What is here says where it came from and how to make the same files again.

- **Source:** `https://dumps.wikimedia.org/other/cirrussearch/20251229/trwiki-20251229-cirrussearch-content.json.gz`.
  This is the plain-text search dump of the Turkish Wikipedia (articles without wiki markup), of 29 December 2025.
  The newest dumps of this kind on the server are of that date.
- **Licence:** the text of Wikipedia is under Creative Commons Attribution-ShareAlike 4.0 (and the GNU Free
  Documentation License). It is read by Cevahir and kept nowhere in this repository.
- **What was downloaded:** the first 262,144,000 bytes of the file (bytes 0 to 262,143,999 of 2,115,587,199), with
  `curl -r 0-262143999`.
  - SHA-256 of those bytes: `add0cccb6953b9febee98a85d66260c417d601f439da5730632e0b5010540a8e`.
  - Downloading them took 51 seconds.
- **What was extracted:** `extract.py` (here) reads the cut gzip stream to where it ends. It keeps every article
  (namespace 0) whose text has 200 characters or more.
  - `text.txt`: one article a line, its plain text. 36,538 articles, 196,658,720 characters. SHA-256
    `de8d4aa21c716c7b9b755dbe00c1a52b7fe984ae2214c358284870ca7df42588`.
  - `firsts.tsv`: the article's line, its title, and the first sentence of its opening text (sentences of 20 to
    300 characters), for 28,073 articles. SHA-256
    `0f1438ed7bb3a6b0485837e59c2b7e8cace1ef33e34d1ed3976efab99c4458ca`.
  - A first sentence is cut where a full stop is followed by a space, so a number or an abbreviation with a full
    stop ("19. yüzyıl") can cut it short. Such sentences are kept as they are.

To make the same files again:

```
curl -r 0-262143999 -o trwiki-content.part.gz https://dumps.wikimedia.org/other/cirrussearch/20251229/trwiki-20251229-cirrussearch-content.json.gz
python -I extract.py trwiki-content.part.gz OUT
```
