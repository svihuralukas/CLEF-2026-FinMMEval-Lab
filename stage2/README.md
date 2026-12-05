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

- **Fáza 1:** E1 (tréning na vyčistenom traine T1) vs E0' (rovnaký tréning na pôvodnom traine T0). Oba behy trénovali v tom istom prostredí: rovnaké GPU, verzie knižníc, kód, hyperparametre a seed. Mení sa iba trénovacia sada. Doplnkovo:
  - E0 vs E0' ukazuje vplyv prostredia (adaptéry z etapy 1 vs ten istý tréning dnes),
  - E1 verzia 1 vs E1 verzia 2 ukazuje, ako veľmi sa líšia dva tréningy s rovnakými dátami.
- **Fáza 2:** záver o metóde sa robí na štyroch jazykoch súťaže (dev gold hlavne, silver test doplnkovo): baseline vs nová metóda, po jazykoch aj spolu, s McNemarovým testom na rovnakých otázkach.
- **Slovenčina je extra.** Baseline modely sa na slovenčine netrénujú ani nevyhodnocujú (rozhodnutie tímu). Slovenské výsledky novej metódy sa uvedú samostatne, bez porovnania s baseline. Ak by porovnanie bolo treba, adaptéry E1 stačí vyhodnotiť jedným behom `evaluate_models.py`.
- Slovenský train je ≈ 10 % tréningových dát metódy v inom jazyku; jeho vplyv na štyri jazyky súťaže považujeme za malý a uvedieme ho medzi obmedzeniami.

## Fáza 1 – postup

Baseline modely sme vyhodnotili nanovo. Medzi etapou 1 a týmto experimentom ubehol čas a zmenili sa knižnice (etapa 1 inštalovala balíky bez pevných verzií a verzie nezapísala), čo mohlo spôsobiť menší rozdiel vo výsledkoch. Preto sa pôvodný train T0 trénuje znova (E0') v tom istom prostredí ako vyčistený train T1 (E1). Prvá verzia fázy 1 (E0 z etapy 1 vs E1) sa nepoužíva; z nej sa berie iba E1 na kontrolu opakovateľnosti.

### Nastavenie (rovnaké ako etapa 1)

- Tréning: `train_qwen_lora.py` s predvolenými hodnotami (LoRA r = 16, α = 32, lr 2e-4, 2 epochy, batch 2 × 8, max. 1 024 tokenov, seed 2026), finálny adaptér bez výberu checkpointu. Qwen s `--no-bf16`, Ministral s `--bf16` – tak, ako bežali v notebooku etapy 1.
- Vyhodnotenie: `evaluate_models.py` bez zmeny kódu, cez jeho prepínače `--data`, `--split all`, `--qwen-adapter`, `--ministral-adapter`, `--out-dir`. Prompt sa berie zo súboru tak, ako je.
- Štatistika: `stage2/compare_runs.py` (prevzaté z PR #10) – presnosť s Wilsonovým intervalom, McNemar a párový bootstrap na rovnakých otázkach.
- Prostredie: Colab A100, pevné verzie knižníc z prvej verzie fázy 1 (torch 2.14.1, transformers 5.24.0, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.50.2, mistral_common 1.13.1; celý zoznam v `results/phase1/env/inputs.json`). `pip freeze` z tohto behu je zhodný s prvou verziou bajt po bajte.

| beh | trénovacie dáta | tréning | vyhodnotenie |
|---|---|---|---|
| E0 | T0 – adaptéry z etapy 1 | nie | silver test, dev gold |
| E0' | T0 (`public_task1_train.jsonl`, 9 624 riadkov) | áno, Qwen aj Ministral | to isté |
| E1 | T1 (`public_task1_train_clean.jsonl`, 9 506 riadkov) | áno, Qwen aj Ministral | to isté |

### Kroky

Nič sa pred behmi nepushuje: notebook klonuje vetvu `main` (commit `77636c4`), kde je kód etapy 1 bez zmeny, a nové súbory zo `stage2/` dostane cez Drive.

1. **Google Drive** – nahrať do `MyDrive/CLEF_2026_stage2/inputs/`:
   - `public_task1_train.jsonl` (z `task1_training_baselines/artifacts/`; notebook ho vie vytvoriť aj sám, ale zdrojový dataset BhashaBench-Finance na HF vyžaduje prihlásenie),
   - `public_task1_train_clean.jsonl` (z `task1_training_baselines/artifacts/cleaned/`),
   - `dev_gold.jsonl` (z `task1_training_baselines/gold/`),
   - `compare_runs.py` (zo `stage2/`).

   Adaptéry z etapy 1 notebook hľadá na cestách z notebooku etapy 1 (`output_model_qwen_LoRA/final_adapter`, `CLEF_2026_ministral3_lora/final_adapter`).
2. **Colab, runtime A100** – otvoriť `stage2/notebooks/phase1_baselines.ipynb` a spustiť celý:
   1. inštalácia pevných verzií knižníc, kontrola vstupov (sha256), uloženie `pip freeze` a GPU,
   2. **kontrola prostredia:** E0 na silver teste musí dať to isté ako prvá verzia (458/800 Qwen, 497/800 Ministral), inak sa notebook zastaví,
   3. E0 na dev gold,
   4. tréning E0' a E1 pre oba modely (hotový adaptér sa pri opätovnom spustení preskočí),
   5. vyhodnotenie, `compare_runs.py`, kontrola opakovateľnosti E1, súhrnná tabuľka.

   Štyri tréningy bežali v dvoch súbežných líniách na jednom A100 skriptom [`notebooks/phase1_v2_train_lanes.sh`](notebooks/phase1_v2_train_lanes.sh) (E0' Qwen → E0' Ministral a E1 Qwen → E1 Ministral). Jeden tréning využil iba ≈ 48 % GPU, takže súbeh skrátil čas zhruba na polovicu. Príkaz každého tréningu je ten istý ako v notebooku. Notebook potom adaptéry našiel hotové a pokračoval vyhodnotením.
3. **Výsledky do repa** – z `MyDrive/CLEF_2026_stage2/phase1_v2/` do `stage2/results/phase1/`: `phase1_summary.md`, `stats/*.json`, `env/`. Priečinok `eval/` nie: súbory po otázkach obsahujú gold odpovede dev sady.

### Výsledky (2026-12-05)

Plné tabuľky s intervalmi sú v [`results/phase1/phase1_summary.md`](results/phase1/phase1_summary.md), čísla v `results/phase1/stats/`.

Kontrola prostredia prešla: adaptéry E0 dali na silver teste presne to isté ako prvá verzia (Qwen 458/800, Ministral 497/800; etapa 1 mala 458 a 499).

**Účinok čistenia, E1 vs E0'** (presnosť v %, Δ v p. b., McNemar p):

| sada | model | E0' | E1 | Δ | p |
|---|---|---:|---:|---:|---:|
| dev gold (338) | Qwen | 61,2 | 49,4 | −11,8 | < 0,001 |
| dev gold (338) | Ministral | 61,5 | 57,4 | −4,1 | 0,146 |
| silver test (800) | Qwen | 53,6 | 51,0 | −2,6 | 0,130 |
| silver test (800) | Ministral | 59,8 | 60,9 | +1,1 | 0,534 |

**Vplyv prostredia, E0 vs E0'** (ten istý train T0, etapa 1 vs dnes): Qwen +1,2 (dev, p = 0,67) a +3,6 (silver, p = 0,005), Ministral +0,6 (dev, p = 0,90) a +2,4 (silver, p = 0,15).

**Opakovateľnosť, E1 verzia 1 vs E1 verzia 2** (rovnaké dáta, kód, seed a verzie knižníc):

| sada | model | rovnaká odpoveď | správne v1 | správne v2 | rozdiel (p. b.) |
|---|---|---:|---:|---:|---:|
| silver test | Qwen | 69,0 % | 476 | 408 | −8,5 |
| silver test | Ministral | 69,0 % | 460 | 487 | +3,4 |
| dev gold | Qwen | 68,9 % | 197 | 167 | −8,9 |
| dev gold | Ministral | 69,2 % | 198 | 194 | −1,2 |

Čo z toho vyplýva:

- **E1 Qwen v tomto behu skolaboval v hindčine.** Na 195 z 200 hindských otázok silver testu a na 98 zo 100 na dev gold odpovedá „A“ (presnosť 17,5 % a 15 %, pod náhodou). Ostatné jazyky sú v poriadku (silver: ar +3, zh +8,5, en +7,5 oproti E0'). Celý pokles Qwen na dev gold (−11,8) pochádza z hindčiny. Nejde o chybu tréningu ani dát: loss je normálny (na konci ≈ 0,32, bez NaN) a rozdelenie správnych písmen v hindskej časti T1 je vyvážené (A 959, B 1 041, C 1 003, D 970), rovnako ako v T0. E1 Qwen z prvej verzie, trénovaný na tých istých dátach, mal v hindčine 53,5 % (silver).
- **Dva tréningy s rovnakými dátami sa líšia rovnako alebo viac ako E1 vs E0'.** E1 v1 a E1 v2 zhodne odpovedajú iba na ≈ 69 % otázok a ich presnosť sa líši až o 8,9 bodu. Tréning nie je deterministický: líšilo sa GPU (A100 40 GB vs 80 GB) a aj pri rovnakom seede môžu GPU operácie v spätnom šírení dávať mierne odlišné výsledky.
- **Záver:** jeden tréning na každú trénovaciu sadu nestačí na zmeranie účinku čistenia. Rozdiely E1 vs E0' (−4,1 až +1,1 bodu u Ministralu, u Qwen bez hindčiny kladné) sú v rozsahu rozptylu medzi tréningmi. Fáza 1 nepreukázala, že čistenie pomáha, ani že škodí. Pre spoľahlivý záver by bolo treba niekoľko tréningov s rôznymi seedmi pre T0 aj T1 a porovnať priemery. Pre fázu 2 z toho vyplýva, že rozdiel niekoľkých bodov medzi jedným behom baseline a jedným behom metódy nie je dôkaz.

### Obmedzenia fázy 1

- Prvá verzia fázy 1 bežala na A100-SXM4-40GB, táto na A100-SXM4-80GB. Pri vyhodnotení to nič nemení (E0 dal na oboch to isté), pri tréningu to môže prispieť k rozdielu medzi E1 v1 a v2.
- Tréningy bežali po dvoch súbežne na jednom GPU (pozri Kroky). Časy sú v `results/phase1/env/train_times_lanes.txt` (Qwen 103 a 105 min, Ministral 126 a 127 min); `phase1_summary.md` ich preto nemá v riadku „Čas tréningu“.
- Prvý pokus o E0' Qwen bol prerušený (notebook sa zastavil kvôli prechodu na súbežné línie). Na Drive zostal ako `adapters/E0p_qwen_interrupted` a nepoužíva sa; E0' Qwen trénoval znova od začiatku.
- E0 Qwen na silver teste je 458/800 = 57,25 %; `phase1_summary.md` to zaokrúhľuje na 57,2, README etapy 1 na 57,3. V správe uvádzame 57,3 % (458/800).
- Silver test sa hlási na všetkých 800 otázkach kvôli porovnateľnosti s etapou 1, vrátane `zh-task1-final-hidden-067`, ktorú Jánova kontrola označila `exclude_from_eval` (nepreložená kópia `en-task1-final-hidden-067`).
- Otázky dlhšie ako 1 024 tokenov sa orežú a ich odpoveď sa do tréningu nedostane: v T0 95 riadkov, v T1 83 (tokenizer Qwen). Je to rovnaké správanie ako v etape 1.
- Google Drive je plný (15 GB). Adaptéry z tohto behu sa nemuseli na Drive uložiť natrvalo, kým sa nevyčistí miesto.

## Git

- Vetva `stage2-baselines` (z `main`). PR #10 (`method-cascade`) je zatvorený; do fázy 1 sa z neho prebral iba `compare_runs.py`. Jeho čísla (napr. E0 Qwen na dev gold 42,3 % na CPU v int8 oproti 62,4 % na GPU tu) sa nepoužívajú.
