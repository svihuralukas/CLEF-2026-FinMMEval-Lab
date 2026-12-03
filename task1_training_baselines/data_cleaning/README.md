# data_cleaning – čistenie dát pre Task 1

Všetky príkazy spúšťaj z priečinka `task1_training_baselines/`.

## Inštalácia (raz)

```bash
pip install -r data_cleaning/requirements.txt
```

## Vstupy, ktoré musia byť na mieste

| cesta | čo to je | odkiaľ |
|---|---|---|
| `artifacts/public_task1_train.jsonl` | tréningové dáta | `python prepare_public_task1_data.py` (HF token) |
| `cache/public_sources/` | zdrojové parquet súbory (na overenie opráv) | vytvorí ten istý skript |
| `gold/dev_gold/` | 4 dev súbory s otázkami + 4 `*_dev_gold.jsonl` od organizátorov | ručne skopírovať |
| `test_data_public/…` | test so silver labelmi + `cache_LLM_labels/` | už v repozitári |

## Poradie spustenia

```bash
python data_cleaning/run_all.py
```

`run_all.py` spustí kroky v tomto poradí (kroky, ktorým chýba vstup, preskočí a vypíše prečo):

| # | príkaz | čo robí |
|---|---|---|
| 1 | `python data_cleaning/build_dev_gold.py` | golden dev sada → `gold/dev_gold.jsonl` + kontroly (formát, duplikáty, prekryv s testom) |
| 2 | `python data_cleaning/check_test_set.py` | test: formát, duplikáty, EN–ZH dvojice, LLM súbory, `agreement_group`, `exclude_from_eval` |
| 3 | `python data_cleaning/selftest_clean_train.py` | overí všetky pravidlá čistenia na malých syntetických dátach |
| 4 | `python data_cleaning/clean_train.py` | tréning: opravy, vyradenia, príznaky, únik z testu aj dev sady |
| 5 | `python data_cleaning/verify_against_source.py` | každú opravu porovná so zdrojovým parquetom |
| 6 | `python data_cleaning/build_report.py` | `reports/data_cleaning_report.md` |

Krok 1 musí bežať pred krokom 4 (tréning sa kontroluje na únik dev otázok).

Meranie presnosti silver labelov na dev sade (návod: `gold/dev_labeling/batches/NAVOD.md`; výsledok 2026-12-03, len Claude Opus 5.5: 93,5 %, pozri `reports/silver_dev_accuracy.md`):

```bash
python data_cleaning/silver_dev_eval.py prepare    # dávky na označenie -> gold/dev_labeling/batches/
# ... každú dávku vložiť do nového chatu každého modelu, odpoveď uložiť do gold/dev_labeling/raw/<model>/
python data_cleaning/silver_dev_eval.py collect    # -> gold/dev_labeling/{claude,gpt,gemini}_dev_labeled.jsonl
python data_cleaning/silver_dev_eval.py sheet      # nezhody na ručné riešenie (bez gold)
python data_cleaning/silver_dev_eval.py evaluate   # presnosť silver vs gold
```

## Ručné rozhodnutia (vstupy skriptov, idú do gitu)

| súbor | obsah |
|---|---|
| `en_zh_pairs_review.csv` | kontrola EN–ZH dvojíc v teste |
| `train_conflict_decisions.csv` | ktorá z dvoch rovnakých otázok s rôznou odpoveďou je správna (pravidlo D4) |
| `dev_en_zh_pairs_review.csv` | kontrola EN–ZH dvojíc v dev sade (pravidlo „ZH dostane label EN“) |

## Čo kam patrí

| cesta | obsah | do gitu? |
|---|---|---|
| `data_cleaning/*.py`, `requirements.txt`, `*.csv` (ručné rozhodnutia) | skripty a rozhodnutia | áno |
| `data_cleaning/reports/` | štatistiky, CSV kontrol, report (bez gold odpovedí) | áno |
| `data_cleaning/output/test_annotated.jsonl` | test (silver odpovede bez zmeny) + príznaky | áno (silver labely už sú verejné) |
| `artifacts/cleaned/` | čistý tréning, `train_changes.csv`, konflikty, únik, overenie voči zdroju | nie (odvodené z HF) |
| `cache/public_sources/` | zdrojové parquety | nie |
| `gold/` | dev otázky + gold, `dev_gold.jsonl`, `dev_labeling/` | **nie**, kým to organizátori nepovolia |

Pôvodné súbory sa nikdy neprepisujú. Výstupy sú deterministické (rovnaký vstup → rovnaké bajty).

## Polia vo výstupoch

- tréning: `is_classification` (flare_es / plutus), `flags` (oddelené `|`: `near_duplicate`, `identical_options`,
  `dup_conflict`, `dup_conflict_resolved`, `script_mismatch`, `renamed_duplicate_id`, `zh_*`), `orig_id` pri premenovaní
- test: `agreement_group` (unanimous / majority / manual), `llm_votes`, `silver_vs_llm_majority`,
  `exclude_from_eval` + `exclude_reason`, `dev_overlap_ids`, `en_zh_pair_id`, `flag_*`
- dev: rovnaké polia ako tréning, `split = "dev_gold"`
