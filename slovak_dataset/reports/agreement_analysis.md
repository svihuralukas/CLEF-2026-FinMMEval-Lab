# Analysis of annotator disagreements

Test split, 265 questions, annotators A and B (team members), independent annotation on 2026-12-04. Kappa values: `reports/agreement.md`. Generated from the annotation sheets (no question texts).

## Agreement per field

| field | % agreement | Cohen κ | weighted κ | disagreements |
|---|---:|---:|---:|---:|
| typ_otazky | 57.7 | 0.4073 |  | 112 |
| narocnost | 63.4 | 0.0893 | 0.2487 | 97 |
| zavislost_od_SR | 85.7 | 0.6476 |  | 38 |
| kvalita | 97.7 | 0.2457 |  | 6 |

Questions with at least one disagreement: 185 of 265.

## typ_otazky: confusion matrix (rows A, columns B)

| A \ B | faktograficka | konceptualna | pravna_regulacna | vseobecne_pravo | vypoctova | total A |
|---|---:|---:|---:|---:|---:|---:|
| faktograficka | 14 | 3 | 0 | 1 | 0 | 18 |
| konceptualna | 7 | 33 | 6 | 10 | 0 | 56 |
| pravna_regulacna | 2 | 21 | 63 | 44 | 0 | 130 |
| vseobecne_pravo | 1 | 4 | 11 | 43 | 0 | 59 |
| vypoctova | 0 | 0 | 0 | 2 | 0 | 2 |
| total B | 24 | 61 | 80 | 100 | 0 | 265 |

## narocnost: confusion matrix (rows A, columns B)

| A \ B | 1 | 2 | 3 | total A |
|---|---:|---:|---:|---:|
| 1 | 11 | 14 | 0 | 25 |
| 2 | 35 | 152 | 27 | 214 |
| 3 | 0 | 21 | 5 | 26 |
| total B | 46 | 187 | 32 | 265 |

## zavislost_od_SR: confusion matrix (rows A, columns B)

| A \ B | ano | nie | total A |
|---|---:|---:|---:|
| ano | 171 | 25 | 196 |
| nie | 13 | 56 | 69 |
| total B | 184 | 81 | 265 |

## kvalita: confusion matrix (rows A, columns B)

| A \ B | chybna | nejednoznacna | ok | total A |
|---|---:|---:|---:|---:|
| chybna | 0 | 0 | 0 | 0 |
| nejednoznacna | 2 | 0 | 4 | 6 |
| ok | 0 | 0 | 259 | 259 |
| total B | 2 | 0 | 263 | 265 |

## Main sources of disagreement

1. **Financial regulation vs. general law (typ_otazky).** 55 of 112 type disagreements. Most concern provisions on financial products located in the Civil or Commercial Code (insurance, loan and deposit contracts) and the taxation of financial products. Annotator B labelled such questions `vseobecne_pravo` (100 in total vs. 59 for A); the rule that product-specific provisions count as financial regulation was agreed during annotation and was not available to B. Type disagreements by sector: {'vseobecna_cast': 14, 'poistenie_zaistenie': 23, 'kapitalovy_trh': 24, 'vklady': 20, 'uvery': 16, 'dds': 4, 'sds': 11}.
2. **Regulation vs. conceptual.** 27 cases: definitions of financial terms that are also defined in a law (e.g. fund types, product governance).
3. **Difficulty.** A used level 2 for 214 of 265 questions (central tendency); B used level 1 more often. Without domain training, perceived difficulty is subjective; for analysis we use the NBS exam level (`level`) instead.
4. **Dependence on Slovakia.** Disagreements mostly concern general concepts that are regulated by Slovak law (e.g. overdraft, annuity) and EU-wide rules.
5. **Quality.** Near-identical questions with different answers were marked `nejednoznacna` (A) or `chybna` (B); after discussion they were judged correct (`ok`). Outdated answers (`zastarana`) were not assessed systematically (no legal verification).

## Resolution

Final values were proposed by an LLM (Claude Opus 5.5) with a justification based on the guideline and the agreed rules, then reviewed and approved by both annotators (`annotation/riesenie_nezhod.xlsx`, not public: contains question texts). Agreement of the final value with each annotator:

| field | = A | = B | third value |
|---|---:|---:|---:|
| typ_otazky | 58 | 44 | 10 |
| narocnost | 52 | 45 | 0 |
| zavislost_od_SR | 19 | 19 | 0 |
| kvalita | 0 | 4 | 2 |
