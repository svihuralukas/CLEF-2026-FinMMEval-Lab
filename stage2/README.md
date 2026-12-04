# Etapa 2

**Etapa 1 je uzavretá.** Jej kód (`task1_training_baselines/train_qwen_lora.py`, `evaluate_models.py`) sa v etape 2 nemení a jej čísla (silver test, 800 otázok: Qwen2.5-3B LoRA 57,3 %, Ministral-3-3B LoRA 62,4 %) sa preberajú z `task1_training_baselines/README.md`. Modely z etapy 1 sa nepretestovávajú iným spôsobom; na nových sadách sa púšťajú iba cez `evaluate_models.py` s nastavením z etapy 1.

Etapa 2 má dve fázy:

| fáza | čo sa mení | čo zostáva |
|---|---|---|
| **1 – vyčistené dáta** | iba trénovacia sada | modely, tréning, hyperparametre, prompt a vyhodnotenie z etapy 1 |
| **2 – nová metóda** | metóda, tréning na vyčistených + slovenských dátach | vyhodnocovacie sady a metriky z fázy 1, navyše slovenské sady |

## Dáta

### Trénovacie

| sada | obsah | riadkov | použitie |
|---|---|---:|---|
| T0 | pôvodný train etapy 1 (`artifacts/public_task1_train.jsonl`) | 9 624 | etapa 1 |
| T1 | štrukturálne vyčistený train (Ján, PR #7, `data_cleaning/clean_train.py`) | 9 506 | fáza 1 aj 2 |
| SK train | `sk_nbs_train.jsonl` | 1 060 | iba fáza 2 |

### Vyhodnocovacie

| sada | otázok | odpovede | úloha | fáza |
|---|---:|---|---|---|
| dev gold (`gold/dev_gold.jsonl`) | 338 | oficiálne od organizátorov | **hlavná** | 1, 2 |
| silver test | 800 | 3 LLM + ručné riešenie nezhôd (odhad presnosti ≈ 93 %) | porovnanie s etapou 1 | 1, 2 |
| SK fin_only (`sk_nbs_test_fin_only.jsonl`) | 209 | kľúč NBS | **hlavná slovenská** | 2 |
| SK test (`sk_nbs_test.jsonl`) | 265 | kľúč NBS | doplnková (aj všeobecné právo) | 2 |

Silver test sa hlási na všetkých 800 otázkach ako v etape 1. Pôvodný súbor testu a Jánov `data_cleaning/output/test_annotated.jsonl` majú rovnaké otázky aj odpovede (overené: 0 rozdielov), anotovaná verzia iba pridáva polia ako `agreement_group`. Žiadna z týchto sád sa nepoužíva na tréning ani na výber checkpointu.

## Kontrola dát (2026-12-04)

### Čistenie od Jána (PR #7)

Čo robí: opravy formátu v 285 riadkoch (zvyšky „Answer:“, arabské možnosti zdvojené v otázke, možnosti v zlom poradí, zlepené možnosti), vyradenie 48 otázok s nejednoznačnou odpoveďou (text správnej možnosti je zhodný s inou možnosťou), 70 duplikátov, kontrolu úniku z testu a dev gold do tréningu (0 prípadov). Každá zmena je v `artifacts/cleaned/train_changes.csv`, opravy sú overené voči zdrojovým parquet súborom.

Overené lokálne:

- self-test (`selftest_clean_train.py`) prešiel a opätovné spustenie `clean_train.py` dá bajtovo rovnaký súbor (sha256 `381730c6…`, 9 506 riadkov),
- `train_qwen_lora.py` z etapy 1 načíta vyčistený súbor bez zmeny (train 9 031, validation 475),
- `evaluate_models.py` z etapy 1 načíta dev gold a obe slovenské sady (`--dry-run`).

Záver: čistenie je spravené dobre a je reprodukovateľné. Commit `a910b99` na vetve `data-cleaning` (presnosť silver labelov na dev: 93,5 %, `reports/silver_dev_accuracy.md`) však nie je v `main`; tréningových dát sa netýka, ale patrí do správy, preto treba z neho spraviť PR.

### Otázky mimo úzko finančných tém

Zdroj BhashaBench má pole `subject_domain`. V T1 patrí 1 451 z 3 972 anglických a 1 496 z 3 973 hindských otázok do oblastí *Problem Solving*, *Language & Communication* a *General Knowledge*. V dev gold ani v silver teste také otázky takmer nie sú. **Rozhodnutie tímu: ponechať** – ide o všeobecné znalosti a schopnosti, ktoré bankové a finančné skúšky preverujú. V správe to uvedieme ako vlastnosť tréningových dát.

### Slovenský dataset (`sk_dataset/`)

- train 1 060, test 265, test_fin_only 209 = test bez 56 otázok typu `vseobecne_pravo`. Ostáva v ňom 136 otázok `pravna_regulacna` (regulácia finančného trhu), čo k finančnej skúške patrí.
- Vždy 5 možností, odpovede rovnomerne (A–E po ≈ 20 %), formát bez chýb.
- Únik train → test: 0 rovnakých otázok, 0 takmer zhodných (Jaccard ≥ 0,85 na otázke s možnosťami). Rovnaká otázka s inými možnosťami: 18 skupín v traine, 4 v teste – sú to rôzne otázky, v poriadku.
- Licencia NBS: `sk_dataset/` je v `.gitignore`, do repa nejde.
- Hlavné slovenské číslo je fin_only (súťaž hodnotí finančné otázky), plný SK test doplnkovo. Pri n = 209 je 95 % interval približne ±6,5 p. b., takže preukazné budú iba veľké rozdiely.

## Ako sa porovnáva

- **Fáza 1:** E0 (adaptéry z etapy 1) vs E1 (rovnaký tréning na T1). Mení sa iba trénovacia sada, takže rozdiel je účinok čistenia.
- **Fáza 2:** záver o metóde sa robí na štyroch jazykoch súťaže (dev gold hlavne, silver test doplnkovo): baseline E1 vs nová metóda, po jazykoch aj spolu, s McNemarovým testom na rovnakých otázkach.
- **Slovenčina je extra.** Baseline modely sa na slovenčine netrénujú ani nevyhodnocujú (rozhodnutie tímu). Slovenské výsledky novej metódy sa uvedú samostatne, bez porovnania s baseline. Ak by porovnanie bolo treba, adaptéry E1 zostávajú na Drive a stačí ich vyhodnotiť jedným behom `evaluate_models.py`.
- Slovenský train je ≈ 10 % tréningových dát metódy v inom jazyku; jeho vplyv na štyri jazyky súťaže považujeme za malý a uvedieme ho medzi obmedzeniami.

## Fáza 1 – postup

### Nastavenie (rovnaké ako etapa 1)

- Tréning: `train_qwen_lora.py` s predvolenými hodnotami (LoRA r = 16, α = 32, lr 2e-4, 2 epochy, batch 2 × 8, max. 1 024 tokenov, seed 2026), finálny adaptér bez výberu checkpointu. Qwen s `--no-bf16`, Ministral s `--bf16` – tak, ako bežali v notebooku etapy 1.
- Vyhodnotenie: `evaluate_models.py` bez zmeny kódu, cez jeho prepínače `--data`, `--split all`, `--qwen-adapter`, `--ministral-adapter`, `--out-dir`. Prompt sa berie zo súboru tak, ako je.
- Štatistika: `stage2/compare_runs.py` (prevzaté z PR #10) – presnosť s Wilsonovým intervalom, McNemar a párový bootstrap na rovnakých otázkach.

| beh | trénovacie dáta | tréning | vyhodnotenie |
|---|---|---|---|
| E0 | T0 – adaptéry z etapy 1 | nie | silver test, dev gold |
| E1 | T1 | áno, Qwen aj Ministral | to isté |

### Kroky

Nič sa pred behmi nepushuje: notebook klonuje vetvu `main`, kde je kód etapy 1 bez zmeny, a nové súbory zo `stage2/` dostane cez Drive.

1. **Google Drive** – nahrať do `MyDrive/CLEF_2026_stage2/inputs/`:
   - `public_task1_train_clean.jsonl` (z `task1_training_baselines/artifacts/cleaned/`),
   - `dev_gold.jsonl` (z `task1_training_baselines/gold/`),
   - `compare_runs.py` (zo `stage2/`).

   Adaptéry z etapy 1 notebook hľadá na cestách z notebooku etapy 1 (`output_model_qwen_LoRA/final_adapter`, `CLEF_2026_ministral3_lora/final_adapter`); ak sú inde, upraviť `E0_ADAPTERS`. V priečinku musí byť aj `adapter_model.safetensors` – ak chýba (napr. nahrávanie ešte nedobehlo), PEFT skončí chybou `HFValidationError: Repo id must be in the form ...`.
2. **Colab, runtime A100** – otvoriť `stage2/notebooks/phase1_baselines.ipynb` (Súbor → Nahrať notebook) a spustiť celý:
   1. kontrola vstupov (sha256 vyčisteného trainu), uloženie `pip freeze` a GPU,
   2. **kontrola prostredia:** E0 na silver teste musí dať 458/800 (Qwen) a 499/800 (Ministral), inak sa notebook zastaví (pri známom rozdiele sa pokračuje s `ACCEPT_E0_DIFF = True`, rozdiel sa zapíše do `env/e0_check.json`),
   3. E0 na dev gold,
   4. tréning E1 pre oba modely (hotový adaptér sa pri opätovnom spustení preskočí),
   5. E1 na silver teste a dev gold, `compare_runs.py`, súhrnná tabuľka.
3. **Výsledky do repa** – z `MyDrive/CLEF_2026_stage2/phase1/` stiahnuť do `stage2/results/phase1/`: `phase1_summary.md`, `stats/*.json`, `env/inputs.json`, `env/e0_check.json`, `env/pip_freeze.txt`. Priečinok `eval/` nie: súbory po otázkach obsahujú gold odpovede dev sady.
4. **Commit, push a PR** do `main` naraz s kódom aj výsledkami; kolegovia schvália.

### Výsledky (2026-12-04)

Plné tabuľky s intervalmi sú v [`results/phase1/phase1_summary.md`](results/phase1/phase1_summary.md), čísla v `results/phase1/stats/`. Prostredie: A100, transformers 5.24.0, peft 0.22.0, torch 2.14.1 (`results/phase1/env/`).

Kontrola prostredia: rovnaký adaptér E0 dal Qwen 458/800 (etapa 1: 458) a Ministral 497/800 (etapa 1: 499). Ministral sa líši o 2 otázky: po jazykoch +4 hi, −4 zh, −2 ar. Ide o otázky, kde má model pre dve možnosti takmer rovnaké skóre, a v novšej verzii knižníc sa odpoveď preklopí. E0 aj E1 bežali v tomto istom prostredí, takže porovnanie to neovplyvní.

| sada | model | E0 | E1 | Δ (p. b.) | McNemar p |
|---|---|---:|---:|---:|---:|
| dev gold (338) | Qwen | 62,4 | 58,3 | −4,1 | 0,081 |
| dev gold (338) | Ministral | 62,1 | 58,6 | −3,6 | 0,241 |
| silver test (800) | Qwen | 57,2 | 59,5 | +2,2 | 0,130 |
| silver test (800) | Ministral | 62,1 | 57,5 | **−4,6** | **0,011** |

Výsledky čistenia teda nie sú jednoznačné.

- Na hlavnej sade (dev gold) je E1 u oboch modelov horší o približne 4 body, rozdiel však nie je štatisticky významný.
- Na silver teste sa Qwen zlepšil o 2 body (nevýznamne). Ministral sa zhoršil o 4,6 bodu a ako jediný rozdiel je významný.
- Najväčší pokles je v hindčine na dev gold (Qwen −11, Ministral −13 bodov). Čistenie pritom hindskú časť trainu takmer nezmenilo: vyradilo 27 zo 4 000 riadkov (0,7 %) a nič neopravovalo. Najviac zmien bolo v arabčine (853 opravených riadkov), a tam sú rozdiely okolo nuly (dev gold +1 / 0, silver +4 / −5,5).

**Záver:** zmeny sa nezhodujú s tým, kde sa dáta naozaj menili. Väčšina rozdielov E0 vs E1 je preto pravdepodobne rozptyl medzi tréningmi, nie účinok čistenia. Rozptyl spôsobuje iné poradie a zloženie dávok po vyradení riadkov a pri Qwen aj iné GPU (T4 → A100). Tento rozptyl sme nemerali. Fáza 1 teda nepreukázala, že čistenie baseline modelom pomáha. Nepreukázala ani, že škodí: jediný významný rozdiel (Ministral na silver teste) môže byť spôsobený rozptylom. Pre fázu 2 z toho vyplýva, že rozdiely niekoľkých bodov medzi jedným behom baseline a jedným behom metódy treba čítať s rovnakou opatrnosťou.

### Obmedzenia fázy 1

- Qwen v etape 1 trénoval na GPU T4, E1 bude na A100 (oba vo fp16). Rozptyl medzi opakovanými tréningmi nemeriame, takže malé rozdiely E0 vs E1 nemusia byť účinkom čistenia; preto rozhoduje McNemarov test.
- Otázky dlhšie ako 1 024 tokenov sa orežú a ich odpoveď sa do tréningu nedostane: v T0 95 riadkov, v T1 83 (tokenizer Qwen). Je to rovnaké správanie ako v etape 1.

## Git

- Vetva `stage2-baselines` (z `main`). PR #10 (`method-cascade`) zostáva otvorený ako podklad pre fázu 2; do fázy 1 sa z neho prebral iba `compare_runs.py`.
