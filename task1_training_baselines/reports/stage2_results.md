# Etapa 2 – priebežné výsledky

Stav k 4. 12. 2026. Všetky čísla sú na **oficiálnom dev gold** (338 otázok: EN 70, ZH 71, AR 97, HI 100),
pokiaľ nie je uvedené inak. Gold odpovede ani súbory s predikciami (obsahujú gold) nie sú v repozitári
(`gold/` je v `.gitignore`), uvádzame len agregované čísla.

## 1. Čo sa meria

Metóda etapy 2 je kaskáda nad jedným otvoreným modelom (`cascade/README.md`). Jej prvý stupeň `direct`
ohodnotí písmená možností a zopakuje to pre každý cyklický posun možností; priemer cez posuny
(`direct_perm`) odstráni preferenciu pozície/písmena. Tento stupeň sa dá zmerať aj bez GPU, a to priamo
na modeli z etapy 1 – je to teda čisté porovnanie „baseline z etapy 1“ vs. „baseline + debiasing“ na tom
istom modeli a tých istých otázkach.

Posun 0 je presne prompt a skórovanie z etapy 1 (`evaluate_models.py`: argmax logitov písmen za
promptom s hlavičkou v jazyku otázky).

**Nastavenie lokálneho behu (CPU):** `Qwen/Qwen2.5-3B-Instruct` + LoRA adaptér z etapy 1, LoRA zlúčená do
váh, lineárne vrstvy dynamicky kvantované na int8 (`cascade/engines.py`, `HFEngine`, `--dtype int8`).
Oproti bf16 behu na GPU môžu byť malé numerické rozdiely. 338 otázok × 2–5 posunov = 1 320 prechodov,
~2 h na 2-jadrovom i5.

## 2. Triviálne referencie (dev gold)

| | ALL | AR | ZH | EN | HI |
|---|---|---|---|---|---|
| náhodná odpoveď (očakávaná) | 0,261 | 0,276 | 0,259 | 0,259 | 0,250 |
| vždy „B“ | 0,334 | 0,443 | 0,239 | 0,243 | 0,360 |
| vždy „C“ | 0,325 | 0,330 | 0,282 | 0,271 | 0,390 |

**Zistenie o dátach:** v arabčine a hindčine je správna odpoveď nerovnomerne rozložená – pri 4 možnostiach
je B alebo C správne v ~80 % otázok (AR: A 8 %, B 44 %, C 37 %, D 11 %; HI: 15 / 36 / 39 / 10 %). Rovnaké
rozloženie má aj silver test (AR 8 / 46 / 36 / 11 %, HI 16 / 34 / 40 / 10 %). V tréningových dátach
(BhashaBench, Sahm) sú písmená rozložené rovnomerne (~25 %). Model, ktorý preferuje stredné písmená,
je teda na AR/HI zvýhodnený „zadarmo“ a debiasing, ktorý predpokladá rovnomerné písmená, by tam mohol
škodiť. Preto sledujeme výsledky po jazykoch a variant `direct_perm_prior` (`fuse.py`), ktorý rozloženie
písmen odhadne na druhej sade (dev ↔ test) – ako analýzu, nie ako súčasť metódy.

## 3. Výsledky: model z etapy 1 ± permutačný debiasing

Qwen2.5-3B, dev gold, 338 otázok, so LoRA z etapy 1 aj bez nej:

| | ALL [95 % Wilson] | AR | ZH | EN | HI | calc | concept | ECE |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-3B základný | 0,352 [0,303; 0,404] | 0,454 | 0,408 | 0,400 | 0,180 | 0,292 | 0,368 | 0,454 |
| Qwen2.5-3B základný + debiasing | 0,420 [0,369; 0,473] | 0,546 | 0,451 | 0,500 | 0,220 | 0,292 | 0,455 | 0,136 |
| **etapa 1** (Qwen2.5-3B + LoRA) | 0,423 [0,372; 0,476] | 0,536 | 0,465 | 0,386 | 0,310 | 0,361 | 0,440 | 0,180 |
| etapa 1 + debiasing | **0,467** [0,415; 0,521] | 0,577 | 0,507 | 0,471 | 0,330 | 0,375 | 0,492 | 0,059 |

Párové testy (McNemar presný, bootstrap 10 000×):

| porovnanie | rozdiel ALL | bootstrap 95 % | b/c | p |
|---|---|---|---|---|
| základný: debiasing vs. bez | +0,068 | [+0,015; +0,121] | 32/55 | **0,018** |
| etapa 1: debiasing vs. bez | +0,044 | [−0,006; +0,095] | 30/45 | 0,105 |
| základný vs. etapa 1 (LoRA) | −0,071 | [−0,136; −0,009] | 74/50 | 0,038 |
| základný + debiasing vs. etapa 1 | −0,003 | [−0,065; +0,062] | 62/61 | 1,000 |

Čo z toho vyplýva:
- Debiasing pomáha obom modelom a vo všetkých štyroch jazykoch; na základnom modeli je zisk štatisticky
  významný (p = 0,018), na modeli z etapy 1 smeruje rovnako, ale p = 0,105.
- **Debiasing bez akéhokoľvek tréningu dorovná LoRA z etapy 1** (0,420 vs. 0,423, p = 1,0). Podstatná časť
  toho, čo LoRA „naučila“, je teda pravdepodobne len iná preferencia písmen, nie finančné znalosti.
  Výnimkou je hindčina (LoRA +0,13 oproti základnému modelu, debiasing len +0,04) a výpočtové otázky.
- Zisk z debiasingu je pri pojmových otázkach (základný model +0,086, p = 0,006), pri výpočtových
  je nulový (+0,000) – výpočty sa skórovaním písmen nevyriešia, preto má kaskáda reasonery `cot` a `pot`.

Detail pre model z etapy 1:

| | ALL | AR | ZH | EN | HI | calc (72) | concept (266) | makro |
|---|---|---|---|---|---|---|---|---|
| etapa 1 (`direct`) | 0,423 | 0,536 | 0,465 | 0,386 | 0,310 | 0,361 | 0,440 | 0,424 |
| + debiasing (`direct_perm`) | **0,467** | 0,577 | 0,507 | 0,471 | 0,330 | 0,375 | 0,492 | 0,471 |
| rozdiel | +0,044 | +0,041 | +0,042 | +0,086 | +0,020 | +0,014 | +0,053 | +0,047 |

95 % Wilsonov interval ALL: etapa 1 [0,372; 0,476], debiasing [0,415; 0,521]. Párový bootstrap rozdielu
ALL [−0,006; +0,095], McNemar (presný) b/c = 30/45, p = 0,105. Zlepšenie je konzistentné vo všetkých
štyroch jazykoch, ale na 338 otázkach samo osebe nie je štatisticky významné na hladine 0,05.

**Skreslenie pozície (analýza chýb, `cascade/analyze.py`):**

| písmeno | podiel predikcií etapa 1 | podiel predikcií debiasing | podiel v gold | presnosť keď je gold, etapa 1 | … debiasing |
|---|---|---|---|---|---|
| A | 0,260 | 0,225 | 0,186 | 0,365 | 0,476 |
| B | 0,349 | 0,287 | 0,334 | 0,487 | 0,460 |
| C | 0,287 | 0,269 | 0,325 | 0,446 | 0,464 |
| D | 0,098 | 0,204 | 0,148 | 0,300 | 0,460 |

Základný model naopak „D“ nadhodnocuje (27 % predikcií pri 15 % v gold) a jeho odpoveď sa mení medzi
posunmi v 86 % otázok; je aj silne prekalibrovaný (ECE 0,454 – pri dôvere ≥ 0,9 je správny len v 46 %).
Model z etapy 1 takmer nevolí „D“ (10 % predikcií) a keď je správne D, trafí ho len v 30 %. Po debiasingu
je presnosť takmer rovnaká bez ohľadu na to, kde správna odpoveď stojí (0,46–0,48). Odpoveď modelu
z etapy 1 sa zmení aspoň pri jednom posune možností v **82,8 %** otázok – jeho odpoveď teda vo veľkej
miere závisí od poradia možností, nie od obsahu.

**Kalibrácia:** ECE klesla z **0,180 na 0,059**. Pre kaskádu je to podstatnejšie ako samotná presnosť:
prah na dôveru má zmysel len vtedy, keď dôvera zodpovedá presnosti.

| dôvera ≥ τ | etapa 1: pokrytie / presnosť | debiasing: pokrytie / presnosť |
|---|---|---|
| 0,6 | 42 % / 0,563 | 23 % / 0,797 |
| 0,7 | 30 % / 0,618 | 15 % / 0,923 |
| 0,8 | 20 % / 0,761 | 9 % / 0,903 |
| 0,9 | 10 % / 0,882 | 6 % / 0,947 |

Po debiasingu sú otázky s dôverou ≥ 0,7 správne v 92 % prípadov; bez debiasingu len v 62 %. Pre malý
model z etapy 1 je však takých otázok málo (15 %), takže kaskáda by väčšinu otázok eskalovala – pre
Qwen3-32B očakávame vyššie pokrytie (meria sa v Colabe).

## 4. Overenie na silver teste (799 otázok)

Model z etapy 1 (LoRA, CPU int8), rovnaký postup. Silver labely nie sú oficiálne gold – `agreement_group`
hovorí, či sa na nich zhodli všetci anotátori (`unanimous`, 543), väčšina (237) alebo sa riešili ručne (19).

| | ALL [95 % Wilson] | AR | ZH | EN | HI | calc | concept | ECE |
|---|---|---|---|---|---|---|---|---|
| etapa 1 (`direct`) | 0,424 [0,390; 0,459] | 0,540 | 0,397 | 0,475 | 0,285 | 0,280 | 0,470 | 0,199 |
| + debiasing (`direct_perm`) | **0,446** [0,411; 0,480] | 0,540 | 0,452 | 0,515 | 0,275 | 0,316 | 0,487 | 0,068 |
| rozdiel | +0,021 | +0,000 | +0,055 | +0,040 | −0,010 | +0,036 | +0,017 | |

Párovo: bootstrap 95 % [−0,013; +0,055], McNemar b/c = 86/103, p = 0,244. Na jednomyseľne označených
otázkach +0,033 (p = 0,136). Odpoveď sa mení medzi posunmi v 78,6 % otázok.

Čo z toho vyplýva:
- **Smer sa zopakoval** (dev +0,044, test +0,021), ale ani na jednej sade samostatne nie je zisk
  v presnosti významný. Zisk je v ZH a EN, v AR a HI nie – presne tam, kde sú správne odpovede
  sústredené na B/C (oddiel 2), takže odstránenie preferencie písmen tam nepomôže.
- **Kalibrácia sa zlepšila robustne:** ECE 0,199 → 0,068 (dev 0,180 → 0,059). Pri dôvere ≥ 0,8 je po
  debiasingu správnych 87 % odpovedí (pokrytie 12 %), bez neho 66 % (pokrytie 23 %). To je vlastnosť,
  na ktorej stojí prah kaskády.

**Analýza: rozloženie písmen v dátach (`direct_perm_prior`).** Ak sa pravdepodobnosti po debiasingu
prenásobia rozložením správnych písmen odhadnutým na *druhej* sade (dev ↔ test, po jazykoch):

| | dev gold | silver test |
|---|---|---|
| `direct_perm` | 0,467 | 0,446 |
| `direct_perm_prior` | 0,503 (AR 0,660, HI 0,360) | 0,496 (AR 0,610, HI 0,350) |

Asi +0,04 až +0,05 sa dá získať len znalosťou toho, že v AR/HI býva správne B alebo C. Je to vlastnosť
týchto dát, nie finančné znalosti modelu, a prior sa odhaduje z gold odpovedí. Preto to nie je súčasť
metódy, len vysvetlenie, prečo sú výsledky po jazykoch také rozdielne. Pri porovnávaní systémov na tejto
úlohe treba s týmto skreslením rátať.

## 5. Čo ešte chýba

| beh | kde | stav |
|---|---|---|
| základný Qwen2.5-3B (bez LoRA) ± debiasing, dev gold | lokálne CPU | hotové (oddiel 3) |
| Qwen2.5-3B + LoRA ± debiasing, silver test (799) | lokálne CPU | hotové (oddiel 4) |
| Qwen3-32B-AWQ: `direct`, `cot` (k=5), `pot` (k=5), kaskáda, ablácie | Colab A100 (`notebooks/cascade_qwen3_colab.ipynb`) | pripravené |
| QLoRA fine-tuning Qwen3-32B (oficiálny train + slovenský train), kaskáda s doladeným `direct` | Colab A100 (sekcie 10–11) | pripravené |
| Qwen3-32B kaskáda na slovenskom teste (pôvodná aj doladená) | Colab A100 (sekcie 9, 11) | pripravené |
| slovenský dataset (PR #9) | – | čaká na review |

## 6. Reprodukovanie

```bash
# z task1_training_baselines/, gold súbory v gold/dev_gold/
python data_cleaning/build_dev_gold.py
python cascade/run_reasoners.py --data dev_gold --engine hf --model Qwen/Qwen2.5-3B-Instruct \
    --adapter artifacts/qwen25_3b_task1_lora/final_adapter --dtype int8 --reasoners direct \
    --out-dir gold/results/cpu/qwen25_3b_lora/dev_gold          # na GPU bez --dtype int8
python cascade/fuse.py    --run-dir gold/results/cpu/qwen25_3b_lora/dev_gold --data dev_gold
python cascade/analyze.py --run-dir gold/results/cpu/qwen25_3b_lora/dev_gold --data dev_gold
python compare_runs.py gold/results/cpu/qwen25_3b_lora/dev_gold/fused/eval_direct.json \
    gold/results/cpu/qwen25_3b_lora/dev_gold/fused/eval_direct_perm.json
```
