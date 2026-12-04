# Slovak NBS dataset – pipeline report

Source: NBS question list version 2025-12-18 (https://regfap.nbs.sk/skusky/otazky), file `otazky-2025-12-18.xml` (XML attribute Verzia = 2025-12-18). Seed 42.

## Counts per step

| step | questions |
|---|---:|
| read from XML | 1334 |
| with parse issues (excluding info notes) | 0 |
| F1_exactly_one_correct_and_5_options | 1334 → 1334 (removed 0) |
| D1_D2_deduplication | 1334 → 1325 (removed 9) |
| full cleaned set `data/sk_nbs_full.jsonl` | 1325 |
| train `data/sk_nbs_train.jsonl` | 1060 |
| test `data/sk_nbs_test.jsonl` (= annotation sheets) | 265 |
| pilot `annotation/pilot20.csv` (from train) | 20 |

Correct options per question in the source: 0: 0, 1: 1334, 2+: 0.

## Per sector

| sector | in XML | cleaned | train | test | test share |
|---|---:|---:|---:|---:|---:|
| Všeobecná časť | 235 | 235 | 187 | 48 | 20.4 % |
| Sektor poistenia alebo zaistenia | 202 | 202 | 161 | 41 | 20.3 % |
| Sektor kapitálového trhu | 215 | 214 | 173 | 41 | 19.2 % |
| Sektor prijímania vkladov | 204 | 204 | 164 | 40 | 19.6 % |
| Sektor poskytovania úverov | 175 | 171 | 136 | 35 | 20.5 % |
| Sektor doplnkového dôchodkového sporenia | 196 | 192 | 154 | 38 | 19.8 % |
| Sektor starobného dôchodkového sporenia | 107 | 107 | 85 | 22 | 20.6 % |
| **total** | 1334 | 1325 | 1060 | 265 | 20.0 % |

Levels: train vseobecna 187, stredny 659, vyssi 214; test vseobecna 48, stredny 157, vyssi 60.

## Train/test separation

- related questions grouped before splitting: 28 groups with 62 questions (same question text with other options, near-duplicates, 48 pairs of near-identical question texts)
- identical question texts in both train and test: **0**
- near-identical question texts (char-5-gram Jaccard ≥ 0.9) across train/test: **0** (`reports/split_overlap.csv`)

## Correct-answer letters

With 5 options a random guess is right 20 % of the time. In the source the correct option is always the first one, so options are shuffled (seed 42).

| | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| before shuffling (source order) | 1325 | 0 | 0 | 0 | 0 |
| after shuffling, full set | 264 | 245 | 291 | 250 | 275 |
| train | 212 | 192 | 238 | 199 | 219 |
| test | 52 | 53 | 53 | 51 | 56 |

Chi-square test of uniformity (full set): χ² = 5.291, df = 4, p = 0.2588. Questions left unshuffled (options refer to other options by letter): 0.

## Duplicates

- D1_exact_duplicate_dropped: 6
- D1b_wording_variant_dropped: 3
- D3_same_question_text_other_options_kept: 31
- D3_near_duplicate_kept: 2
- removed duplicates whose kept copy is in another sector: 9

Details: `reports/duplicates.csv`.

## Source checks

- texts with whitespace collapsed (double spaces): 47
- issue types: {'info: question mark at the end of the correct answer instead of the question': 1} (`reports/parse_issues.csv`)
- spot check XML vs PDF: 10/10 random questions (seed 42) match (number, question, all five options, bold = correct answer, sector and level in the page header); `reports/spot_check.csv`

