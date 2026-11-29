# Wall 1, experiment 1: what happened

Rows: `../results/wall1.jsonl` (code 214dd9a). Criteria and predictions: `CRITERIA.md`, frozen before the run.

## What failed, first

- **The builder's predictions were wrong in the pessimistic direction, and in several details.**
  - Way A at 10^8 was predicted between 0.55 and 0.85. It is 0.895.
  - Professions and foods were predicted among the least alike within their categories. They are 0.94 and 1.0.
  - Countries and languages were predicted to be mixed up. Both are 1.0.
  - At 10^6, A' (0.170) is not below A (0.169).
- **Two categories are weak.** Relatives are at 0.38, below the 0.40 of the criterion: "anne" is alike to "annesi",
  "kız", "mary", "baba". Animals are at 0.46: "kedi" is alike to "köpek" and "eşek", but also to "gözlü", "saçlı",
  "adam".
- **The kind Cevahir uses today (B) is useless at this scale.** It is at 0.058, the level of chance, at 10^8. Only
  one of the 155 words has a follower it is followed by 7 times in 12.
- **This is not yet Cevahir using what is alike.** Nothing in `cevher/` was changed. Whether the mind can answer
  better with it is the next experiment.

## The rows

| Characters read | A, counted neighbours | A', counted followers | B, the kind used today | Test words met fewer than 20 times |
|---|---|---|---|---|
| 1,017,160 | 0.169 | 0.170 | 0.008 | 121 |
| 10,003,935 | 0.613 | 0.582 | 0.048 | 39 |
| 100,012,322 | 0.895 | 0.892 | 0.058 | 1 |

Chance is 0.057. The criteria at 10^8: mean P@5 0.895, at least 0.50 (met). Categories at 0.40 or more: 15 of 16,
at least 12 (met). **The experiment says that the counts carry similarity.**

By category, way A at 10^8:

| Category | P@5 | Category | P@5 |
|---|---|---|---|
| colours | 1.0 | parts of the body | 0.68 |
| cities | 1.0 | elements | 0.96 |
| countries | 1.0 | instruments | 0.98 |
| professions | 0.94 | sports | 1.0 |
| numbers | 0.98 | planets | 1.0 |
| months | 1.0 | relatives | 0.38 |
| days | 1.0 | languages | 1.0 |
| foods | 1.0 | animals | 0.46 |

The most alike, among the 20,000 most frequent words:

- mavi: beyaz, yeşil, kırmızı, sarı, renkli, siyah, gri, koyu, parlak, kahverengi
- ankara: istanbul, bursa, izmir, adana, eskişehir, konya, antalya, samsun, kayseri, kastamonu
- ocak: aralık, temmuz, ağustos, nisan, mart, haziran, mayıs, şubat, eylül, ekim
- türkçe: arapça, fransızca, farsça, almanca, latince, yunanca, italyanca, rusça, ermenice, ibranice
- demir: bakır, çelik, gümüş, taş, bronz, alüminyum, çinko, nikel, kömür, krom
- doktor: hekim, insanı, fizikçi, matematikçi, yazar, ekonomist, şair, kimyager, hukukçu, siyasetçi
- piyano: keman, koro, viyolonsel, bale, müzik, müziği, gitar, konçertosu, orkestra, solo
- futbol: basketbol, takımı, voleybol, hentbol, ligi, güreş, lig, atletizm, beşiktaş, tenis
- kedi: köpek, eşek, gözlü, saçlı, adam, kuşu, renklidir, örümcek, simgeleyen, kırmızı
- anne: annesi, kız, mary, baba, babası, kızı, elizabeth, çocuk, george, doğdu

## What it means

- **Here, more text did change what the mind can know.** The same counting goes from 0.17 at 10^6 characters to
  0.61 at 10^7 and 0.90 at 10^8.
- **The followers alone carry almost all of it (A' 0.892 against A 0.895).** Cevahir's word grain already writes
  those counts ("what followed", "what stood two places on"). What it lacks is the reading. Today it keeps only the
  one follower a word is followed by 7 times in 12, which almost no word has. The whole profile of followers,
  weighted, would be needed instead.
- **Words found alike are not words that mean alike things.** "mavi" is alike to "kırmızı" because both stand
  where colours stand. A mind that put one in the place of the other would say wrong things. The next experiment
  has to show that Cevahir can use what is alike without saying more wrong things than it does today.
