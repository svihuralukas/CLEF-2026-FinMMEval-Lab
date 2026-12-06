# Čistenie dát – CLEF 2026 FinMMEval, Task 1

Vygenerované skriptom `data_cleaning/build_report.py` (2026-12-03). Čísla sú prevzaté z výstupov skriptov (`reports/*.json`, `*.csv`), nič nie je dopísané ručne.

## 0. Tri finálne sady pre 2. etapu

| sada | súbor | otázok | po jazykoch | odpovede | použitie | do gitu |
|---|---|---:|---|---|---|---|
| tréning | `artifacts/cleaned/public_task1_train_clean.jsonl` | 9506 | EN 4420, ZH 140, AR 510, HI 3973, ES 220, EL 243 | zo zdrojových datasetov | trénovanie (`split=train`) a validácia počas tréningu (`split=validation`: 475) | nie |
| golden dev | `gold/dev_gold.jsonl` | 338 | EN 70, ZH 71, AR 97, HI 100 | oficiálne gold od organizátorov | **hlavné vyhodnotenie** | nie (kým to organizátori nepovolia) |
| test (silver) | `data_cleaning/output/test_annotated.jsonl` | 800 | EN 200, ZH 200, AR 200, HI 200 | silver: 3 LLM + ručné riešenie nezhôd | doplnkové vyhodnotenie, aj zvlášť podľa `agreement_group` | áno (silver labely už sú verejné) |

Odporúčané použitie:

- Model sa trénuje len na tréningovej sade; z nej sa dajú vynechať riadky s `is_classification: true` a podľa potreby riadky s príznakmi v poli `flags`.
- Hlavné číslo pre 2. etapu je accuracy na golden dev sade (po jazykoch aj celkovo).
- Na teste vynechať riadky s `exclude_from_eval: true` a výsledky uvádzať aj zvlášť pre `agreement_group` = unanimous / majority / manual.
- Prompt v dev sade má hlavičku v jazyku otázky (ako tréning); testový súbor má anglickú hlavičku pre všetky jazyky (tak, ako ho označovali LLM).

## 1. Tréningové dáta

### 1.1 Pravidlá

| kód | pravidlo | akcia |
|---|---|---|
| R1 | zvyšok návestia odpovede na konci možnosti („Answer:“, „الإجابة:“, „答案：“) | opraviť (odstrániť) |
| R2 | možnosti v zlom poradí (napr. B, A, C, D) → zoradiť podľa písmena; každé písmeno si nechá svoj text | opraviť |
| A1 | [arabic_accounting] duplicitný blok „الخيارات:“ a) b) c) v otázke odstrániť; arabské písmeno „أ. “ na začiatku možnosti odstrániť; ak parser možnosti rozbil, poskladať ich z tohto bloku | opraviť |
| G1 | chýbajúca možnosť zlepená do predošlej („A. 8.00 percent. В. 7.00 percent.“, aj cyrilické В) → rozdeliť | opraviť |
| Q1 | chýbajúca úvodná možnosť je vypísaná v texte otázky → doplniť z otázky, zoznam z otázky odstrániť | opraviť |
| B1 | dvojitá hlavička „Options:“ | opraviť |
| N1 | `num_choices` podľa skutočného počtu možností po oprave | opraviť |
| Z1–Z2 | [zh] kľúč odpovede v texte, možnosti zopakované v otázke | opraviť |
| Z3–Z5 | [zh] podozrenie na zlepené možnosti, rozbitý text, krátka otázka, zvyšky návestí | označiť |
| F1 | formát po opravách: polia, `answer` v rozsahu `num_choices`, možnosti A..N | vyradiť |
| S1 | text správnej odpovede je zhodný s inou možnosťou (chyba už v zdroji, label je nejednoznačný) | vyradiť (`--keep-ambiguous` = len označiť) |
| S2 | dve rovnaké možnosti, ale nie správna odpoveď | označiť `identical_options` |
| D1 | rovnaké `id` aj obsah | neskoršie kópie vyradiť |
| D2 | rovnaké `id`, iný obsah (cfa_cpa_english: dva parquet súbory s rovnakými id) | ponechať, premenovať na `id#2` |
| D3 | rovnaká otázka + množina možností + text odpovede; ponechá sa kópia, ktorej text je v jazyku z poľa `language` | ostatné kópie vyradiť |
| D4 | rovnaká otázka a možnosti, iná odpoveď; rozhodnutie podľa `train_conflict_decisions.csv` | rozhodnuté: nesprávnu vyradiť; nerozhodnuté: označiť `dup_conflict` |
| D5 | takmer zhodné otázky (Jaccard znakových 5-gramov ≥ 0,85) | označiť |
| C1 | zdroj `flare_es` / `plutus` (klasifikácia tém, nie skúška) | `is_classification: true` |
| X1 | text otázky nie je v jazyku z poľa `language` (napr. anglická otázka v cfa_cpa_chinese) | označiť `script_mismatch` |
| L1 | otázka z testu alebo golden dev sady v tréningu (celá položka, rovnaký text otázky ≥ 40 znakov, takmer zhodná) | vyradiť z tréningu |

Vstup: `artifacts/public_task1_train.jsonl` (sha256 `7e6d486a0a2df157…`), 9624 riadkov → **9506** v čistom súbore, vyradených 118.

### 1.2 Počty po krokoch

| krok | pred | po | detail |
|---|---:|---:|---|
| FIX_structural_repairs | 9624 | 9624 | {"rows_fixed": 285, "rules": {"R1_answer_label_residue": 276, "A1_duplicated_options_block_in_question": 249, "A1_arabic_letter_prefix": 313, "R2_options_reordered": 43, "A1_options_rebuilt_from_block": 2, "B1_duplicated_options_header": 2, "Q1_missing_option_taken_from_question": 2, "N1_num_choices_updated": 7, "G1_glued_option_split": 5}, "rows_fixed_by_source": {"arabic_accounting_train": 249, "cfa_cpa_chinese": 2 |
| Z_chinese_artifacts | 9624 | 9624 | {"rules": {}, "chinese_rows": 147, "chinese_rows_flagged": 0, "info_same_detectors_other_languages_not_changed": {"english:glued_options_suspected": 48, "hindi:glued_options_suspected": 53}} |
| F1_format_validation | 9624 | 9624 | {"issues": {}} |
| S1_S2_identical_options | 9624 | 9576 | {"dropped_answer_duplicated": 48, "flagged_other_identical": 38} |
| D1_D2_duplicate_ids | 9576 | 9576 | {"dropped_same_content": 0, "renamed_different_content": 117} |
| D3_D4_duplicate_questions | 9576 | 9506 | {"dropped": 69, "kept_split_to_dropped_split": {"train->train": 62, "train->validation": 6, "validation->train": 1}, "conflict_groups": 2, "conflict_rows": 4, "conflict_groups_resolved": 1, "dropped_by_decision": 1} |
| D5_near_duplicates | 9506 | 9506 | {"pairs": 427, "pairs_cross_split": 21} |
| C1_classification_flag | 9506 | 9506 | {"flagged": 463, "by_source": {"flare_es": 220, "plutus": 243}} |
| X1_script_mismatch | 9506 | 9506 | {"flagged": {"cfa_cpa_chinese": 1, "bhashabench_hi": 1}} |
| L1_test_leakage | 9506 | 9506 | {"leaks": 0, "by_type": {}, "eval_ids_affected": 0} |
| L1_dev_gold_leakage | 9506 | 9506 | {"leaks": 0, "by_type": {}, "eval_ids_affected": 0} |

### 1.3 Čo bolo opravené, vyradené a označené

| akcia:pravidlo | záznamov |
|---|---:|
| dropped:D3_duplicate_question_same_answer | 69 |
| dropped:D4_resolved_wrong_answer | 1 |
| dropped:S1_answer_text_duplicated | 48 |
| fixed:A1_arabic_letter_prefix | 313 |
| fixed:A1_duplicated_options_block_in_question | 249 |
| fixed:A1_options_rebuilt_from_block | 2 |
| fixed:B1_duplicated_options_header | 2 |
| fixed:G1_glued_option_split | 5 |
| fixed:N1_num_choices_updated | 7 |
| fixed:Q1_missing_option_taken_from_question | 2 |
| fixed:R1_answer_label_residue | 276 |
| fixed:R2_options_reordered | 43 |
| flagged:D4_duplicate_question_different_answer | 2 |
| flagged:D4_resolved_kept | 1 |
| flagged:D5_near_duplicate | 854 |
| flagged:S2_identical_non_answer_options | 38 |
| flagged:X1_question_not_in_labelled_language | 2 |
| renamed:D2_duplicate_id_different_content | 117 |

Jeden riadok môže mať viac záznamov (napr. A1 + R1 + R2). Každý záznam je v `artifacts/cleaned/train_changes.csv` (id, pravidlo, čo sa zmenilo).

**Overenie opráv voči zdrojovým parquet súborom** (`verify_against_source.py`): opravených riadkov 285.

| zdroj | výsledok | riadkov |
|---|---|---:|
| arabic_accounting_train | ok | 249 |
| bhashabench_en | ok | 2 |
| cfa_cpa_chinese | ok | 27 |
| cfa_cpa_english | ok | 7 |

arabic_accounting: poradie aj text všetkých možností a písmeno odpovede sa zhodujú so zdrojom. cfa_cpa a bhashabench: písmeno odpovede sa zhoduje so zdrojom a každý text možnosti v zdroji existuje (nič nebolo domyslené). Detail: `artifacts/cleaned/source_verification.csv`.

**Rovnaká otázka, iná odpoveď (D4):**

| skupina | stav | id | odpovede | texty odpovedí |
|---|---|---|---|---|
| conflict0001 | unresolved | arabic_business_train:business_0214<br>arabic_business_train:business_0258 | A / B | لتحديد فكرة المشروع // لتوليد فكرة المشروع |
| conflict0002 | resolved | bhashabench_hi:3ad13c78-fe98-4533-95a1-d6bea8f13f40<br>bhashabench_hi:9e6c9443-bc2f-4b5d-8754-9bf56f6e8b68 | A / B | जीवन और आजीविका को बचाना // संचलन दृष्टिकोण |

Rozhodnutia a ich zdôvodnenie sú v `data_cleaning/train_conflict_decisions.csv`.

Príznaky, ktoré zostali v čistom súbore (riadky sa dajú vynechať filtrom na pole `flags`):

| príznak | riadkov |
|---|---:|
| near_duplicate | 526 |
| identical_options | 38 |
| dup_conflict | 2 |
| script_mismatch | 2 |
| renamed_duplicate_id | 116 |
| dup_conflict_resolved | 1 |

### 1.4 Štatistiky pred a po čistení

| jazyk | pred | podiel | po | podiel |
|---|---:|---:|---:|---:|
| arabic | 523 | 5.4 % | 510 | 5.4 % |
| chinese | 147 | 1.5 % | 140 | 1.5 % |
| english | 4456 | 46.3 % | 4420 | 46.5 % |
| greek | 268 | 2.8 % | 243 | 2.6 % |
| hindi | 4000 | 41.6 % | 3973 | 41.8 % |
| spanish | 230 | 2.4 % | 220 | 2.3 % |
| **spolu** | 9624 | | 9506 | |

| zdroj | pred | podiel | po | podiel |
|---|---:|---:|---:|---:|
| arabic_accounting_train | 249 | 2.6 % | 244 | 2.6 % |
| arabic_business_train | 274 | 2.8 % | 266 | 2.8 % |
| bhashabench_en | 4000 | 41.6 % | 3972 | 41.8 % |
| bhashabench_hi | 4000 | 41.6 % | 3973 | 41.8 % |
| cfa_cpa_chinese | 147 | 1.5 % | 140 | 1.5 % |
| cfa_cpa_english | 456 | 4.7 % | 448 | 4.7 % |
| flare_es | 230 | 2.4 % | 220 | 2.3 % |
| plutus | 268 | 2.8 % | 243 | 2.6 % |
| **spolu** | 9624 | | 9506 | |

| split | pred | podiel | po | podiel |
|---|---:|---:|---:|---:|
| train | 9141 | 95.0 % | 9031 | 95.0 % |
| validation | 483 | 5.0 % | 475 | 5.0 % |
| **spolu** | 9624 | | 9506 | |

| počet možností | pred | podiel | po | podiel |
|---|---:|---:|---:|---:|
| 2 | 107 | 1.1 % | 100 | 1.1 % |
| 3 | 676 | 7.0 % | 664 | 7.0 % |
| 4 | 8174 | 84.9 % | 8111 | 85.3 % |
| 5 | 169 | 1.8 % | 168 | 1.8 % |
| 6 | 498 | 5.2 % | 463 | 4.9 % |
| **spolu** | 9624 | | 9506 | |

Nerovnováha zdrojov a jazykov je len zdokumentovaná, dáta sa nevyvažovali.

### 1.5 Únik otázok z testu a dev sady do tréningu

- L1_test_leakage: 0 prípadov {}
- L1_dev_gold_leakage: 0 prípadov {}
- kontrolované proti: test, dev_gold
- kontrola je textová (presná zhoda, rovnaký text otázky, Jaccard ≥ 0,85); preklad do iného jazyka nezachytí.

## 2. Golden dev sada

Oficiálne dev otázky (EN/ZH: RealFin, AR: SAHM, HI: BhashaBench) spojené cez `id` s gold odpoveďami organizátorov; prompt má rovnaký tvar ako tréning pre daný jazyk; `split = dev_gold`.

| krok | výsledok |
|---|---|
| DV0 spojenie cez id | 338 riadkov, všetky id sedia (EN 70, ZH 71, AR 97, HI 100) |
| DV1 písmená s medzerou (A, B, C, E → A, B, C, D) | 2 riadky, gold písmeno prepočítané |
| DV2 formát | problémov: 0 |
| DV3 duplikáty v dev | presné: 0, takmer zhodné: 0 |
| DV4 prekryv s testom | 6 dvojíc {"near_duplicate": 6} |
| prekryv s tréningom | pozri 1.5 (dev otázky nájdené v tréningu sa vyraďujú z tréningu) |

Počty možností: {"2": 10, "3": 20, "4": 300, "5": 8}.

Dev otázky takmer zhodné s testovými (nič sa nemazalo; v teste sú v poli `dev_overlap_ids`):

- `ar-task1-final-dev-044` ≈ `ar-task1-final-test-040` (sim=0.9295)
- `en-task1-final-dev-019` ≈ `en-task1-final-hidden-180` (sim=0.9761)
- `en-task1-final-dev-038` ≈ `en-task1-final-hidden-087` (sim=0.9758)
- `en-task1-final-dev-063` ≈ `en-task1-final-hidden-069` (sim=0.899)
- `zh-task1-final-dev-019` ≈ `zh-task1-final-hidden-198` (sim=0.9563)
- `zh-task1-final-dev-038` ≈ `zh-task1-final-hidden-181` (sim=0.8768)

Takmer zhodná dvojica nemusí byť tá istá otázka (môže ísť o iné zadanie nad rovnakým textom), preto treba dvojice prejsť ručne a rozhodnúť, či test položky pri vyhodnotení vynechať.

## 3. Testovacia sada (silver labely, odpovede sa nemenia)

Vstup: `test_data_public/task1_final_test_public_data_label_by_LLMs.jsonl` (sha256 `394661adb258de8b…`), 800 riadkov (EN 200, ZH 200, AR 200, HI 200).

- formát: problémov 0
- duplikáty: {"exact_after_normalization": 1, "near_duplicate": 1}
  - `en-task1-final-hidden-067` × `zh-task1-final-hidden-067` (exact_after_normalization, 1.0)
  - `ar-task1-final-test-024` × `ar-task1-final-test-036` (near_duplicate, 0.9291)
- EN–ZH dvojice: 199 (bez náprotivku: zh-task1-final-hidden-007, en-task1-final-hidden-142); ručne skontrolované: 200 (Claude, `en_zh_pairs_review.csv`)
- vynechať pri vyhodnotení (`exclude_from_eval`): `zh-task1-final-hidden-067` – untranslated copy of en-task1-final-hidden-067

**Spoľahlivosť labelu – `agreement_group`** (podľa troch súborov v `cache_LLM_labels/`):

| skupina | význam | otázok |
|---|---|---:|
| unanimous | všetky 3 LLM rovnaké písmeno | 544 |
| majority | 2 : 1, nezhoda riešená ručne | 237 |
| manual | 3 rôzne odpovede, riešené ručne | 19 |

V skupine majority je silver label rovný väčšine LLM v 228 prípadoch a väčšinu prebíja v 9 (pole `silver_vs_llm_majority`).

Gemini súbor má 800 záznamov (posledný riadok bez znaku nového riadku, preto `wc -l` = 799) a 10 riadkov s neplatným JSON escape; skripty ho načítajú tolerantne.

## 4. Meranie presnosti silver labelov (pripravené, nespustené)

`silver_dev_eval.py` – dev sadu označia tie isté tri LLM rovnakým postupom ako test, nezhody sa vyriešia naslepo (bez gold) a výsledok sa porovná s gold: celkovo, po jazykoch, pre každé LLM a pre skupiny unanimous / majority / manual. Presnosť v skupinách sa potom použije ako odhad spoľahlivosti testových labelov v rovnakých skupinách. Postup: `prepare` → označiť LLM → `collect` → `sheet` → doplniť `resolved` → `evaluate`. Pravidlo z testu: čínska otázka, ktorá je prekladom anglickej, dostane silver label anglického originálu (dvojice: `dev_en_zh_pairs_review.csv`).

Dvojice EN–ZH v dev sade: 69; čínske bez anglického náprotivku: `zh-task1-final-dev-017`, `zh-task1-final-dev-067`. Poznámky z kontroly:

- `zh-task1-final-dev-017`: English original is TEST en-task1-final-hidden-142 (IRS notice, 2,560 USD), not a dev item.
- `zh-task1-final-dev-067`: Auto-match en-task1-final-dev-066 is wrong (OTC derivatives vs. portfolio management). No English dev counterpart. en-task1-final-dev-066 is the original of TEST zh-task1-final-hidden-007.

## 5. Obmedzenia

- Opravy sú pravidlové; každá je v `train_changes.csv` a opravy sú overené voči zdroju, ak je k dispozícii parquet.
- Zdrojové parquety pre arabic_business, bhashabench (Hindi), flare_es a plutus neboli k dispozícii – D4 konflikty z týchto zdrojov sa nedali overiť v zdroji.
- Hľadanie takmer zhodných otázok vynecháva pri výbere kandidátov veľmi časté 5-gramy (rýchlosť).
- Párovanie EN–ZH je heuristické a skontrolované AI asistentom, nie človekom.

