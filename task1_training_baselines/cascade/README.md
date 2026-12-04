# Kaskáda nad otvoreným modelom (etapa 2)

Jeden otvorený model (predvolene `Qwen/Qwen3-32B-AWQ`, vLLM) odpovedá na každú otázku tromi spôsobmi
a odpovede sa skombinujú podľa toho, ako veľmi si je model istý.

| reasoner | čo robí | generuje |
|---|---|---|
| `direct` | baseline prompt, ohodnotí sa každé písmeno možnosti; zopakuje sa pre každý cyklický posun možností a pravdepodobnosti sa spriemerujú → odstráni sa preferencia pozície/písmena (permutačný debiasing) | nič |
| `cot` | thinking režim, k riešení krok za krokom, väčšinové hlasovanie (self-consistency) | veľa |
| `pot` | k Python programov (program-of-thought), každý sa **vykoná**, hlasujú vypísané písmená | stredne |

`cascade`: ak je najvyššia pravdepodobnosť z `direct` (po debiasingu) aspoň τ, platí jej odpoveď;
inak sa otázka eskaluje na ensemble = priemer rozdelení z `direct`, `cot` a pri výpočtových otázkach aj `pot`.
τ sa vyberá na inej sade, než na ktorej sa hodnotí (dev ↔ test).

```mermaid
flowchart TD
    Q["otázka + možnosti A–J<br/>(EN / ZH / AR / HI)"] --> P["cyklické posuny možností<br/>(n posunov pre n možností)"]
    P --> D["direct: skóre písmen pre každý posun<br/>Qwen3-32B + LoRA (finetune.py), bez generovania"]
    D --> DP["direct_perm: priemer cez posuny<br/>→ rozdelenie bez preferencie písmen"]
    DP --> G{"max p ≥ τ ?"}
    G -- áno --> A1["odpoveď z direct_perm"]
    G -- nie --> T{"typ otázky<br/>(heuristika)"}
    T -- concept --> C["cot: k riešení v thinking režime<br/>→ rozdelenie hlasov"]
    T -- calc --> C
    T -- calc --> PO["pot: k Python programov<br/>vykonanie v subprocese → hlasy"]
    C --> E["ensemble: priemer rozdelení<br/>direct_perm + cot (+ pot pri calc)"]
    PO --> E
    DP --> E
    E --> A2["odpoveď = argmax"]
```

Všetky tri reasonery bežia nad celou sadou raz (`run_reasoners.py`), kaskáda aj ablácie sa skladajú
offline (`fuse.py`), takže jeden beh na GPU stačí na všetky porovnania.

Prečo práve toto: v oficiálnom prehľade Task 1 (Xie et al., CEUR Vol-4283) žiadny z ôsmich zdokumentovaných
systémov nevykonával kód ani nepoužil permutačný debiasing a routovanie podľa dôvery bolo len v analýze, ktorá
nebola súčasťou odovzdaného systému. Otvorené modely 14–32B (DS@GT, TextSentinels) dosiahli 64–86 %.

## Spustenie

Na GPU (Colab): `notebooks/cascade_qwen3_colab.ipynb`. Ručne, z `task1_training_baselines/`:

```bash
python data_cleaning/build_dev_gold.py                     # gold/dev_gold.jsonl (gold súbory v gold/dev_gold/)
python cascade/run_reasoners.py --data dev_gold --out-dir results/cascade/dev_gold
python cascade/run_reasoners.py --data test     --out-dir results/cascade/test
python cascade/fuse.py --run-dir results/cascade/dev_gold --data dev_gold --select-on results/cascade/test --select-data test
python compare_runs.py results/cascade/dev_gold/fused/eval_direct.json results/cascade/dev_gold/fused/eval_cascade.json
```

Test celého reťazca bez GPU (náhodné výstupy): `--engine mock`.

Slovenský dataset (PR #9) má rovnaký formát, `--data` berie priamo cestu k súboru, napr.
`--data ../slovak_dataset/data/sk_nbs_test.jsonl` (5 možností A–E, posuny 0–4). τ sa vyberá na dev gold.

Bez vLLM (CPU alebo menší model, aj s LoRA adaptérom z etapy 1): `--engine hf`. Na CPU `--dtype int8`
(váhy sa načítajú v bf16, LoRA sa zlúči a lineárne vrstvy sa prevedú na dynamický int8). Takto sa dá
zmerať permutačný debiasing na modeli z etapy 1:

```bash
python cascade/run_reasoners.py --data dev_gold --engine hf --model Qwen/Qwen2.5-3B-Instruct     --adapter artifacts/qwen25_3b_task1_lora/final_adapter --dtype int8 --reasoners direct     --out-dir gold/results/cpu/qwen25_3b_lora/dev_gold
python cascade/fuse.py --run-dir gold/results/cpu/qwen25_3b_lora/dev_gold --data dev_gold
python cascade/analyze.py --run-dir gold/results/cpu/qwen25_3b_lora/dev_gold --data dev_gold
```

Výstupy, ktoré obsahujú gold odpovede (`eval_*.json`), patria pod `gold/` (git ich ignoruje).

## Súbory

| súbor | obsah |
|---|---|
| `data.py` | načítanie sady (prompt sa rozparsuje parserom z `data_cleaning/`), typ otázky `calc` / `concept` (pevná heuristika) |
| `prompts.py` | prompty pre `cot` a `pot`, parsovanie odpovedí |
| `engines.py` | vLLM (GPU), transformers (`hf`, aj CPU int8 a LoRA) a mock (CPU) |
| `executor.py` | vykonanie programov v samostatnom procese s časovým limitom (nie je to sandbox – spúšťať na Colab VM) |
| `run_reasoners.py` | beh reasonerov, výstup `<out>/<reasoner>.jsonl`, pokračuje po prerušení |
| `fuse.py` | všetky stratégie a ablácie offline, `eval_<stratégia>.json` pre `compare_runs.py`, krivka τ |
| `analyze.py` | analýza chýb `direct` vs `direct_perm`: skreslenie pozície, kalibrácia (ECE), presnosť podľa skupín |
| `finetune.py` | QLoRA fine-tuning stupňa `direct` (oficiálny train + slovenský train), posun možností proti preferencii písmen |

## Fine-tuning a finálny model

`finetune.py` doladí Qwen3-32B (4-bit QLoRA) na presne tom prompte, ktorý `direct` ohodnocuje, s odpoveďou
jedným písmenom. Možnosti každého príkladu sa náhodne cyklicky posunú, takže správne písmená sú v tréningu
rovnomerné – adaptér sa tak nemôže naučiť preferenciu písmen a prípadný zisk po debiasingu znamená
znalosti, nie posun písmen (v etape 1 sa ukázalo, že LoRA na 3B sa naučila hlavne iné preferencie písmen).
Klasifikačné zdroje (`is_classification`) sa vynechávajú, nie sú to skúškové otázky.

Adaptér sa použije len v `direct` (`run_reasoners.py --adapter ... --reasoners direct`, vLLM AWQ model + LoRA);
`cot` a `pot` bežia na pôvodnom modeli. Finálny systém = doladený `direct` + `cot` + `pot` + kaskáda s τ
z dev gold. Na nových otázkach (bez gold) zapíše `fuse.py` odpovede do `fused/predictions.jsonl`
(notebook, sekcia 12).

```bash
python cascade/finetune.py --train artifacts/cleaned/public_task1_train_clean.jsonl \
    --train ../slovak_dataset/data/sk_nbs_train.jsonl --output-dir ft/qwen3_32b       # --dry-run: len príklady
python cascade/run_reasoners.py --data dev_gold --adapter ft/qwen3_32b/final_adapter --reasoners direct \
    --out-dir results/cascade_ft/dev_gold                         # cot.jsonl a pot.jsonl skopírovať z pôvodného behu
python cascade/fuse.py --run-dir results/cascade_ft/dev_gold --data dev_gold --select-on results/cascade_ft/test
```

## Stratégie vo `fuse.py`

`direct`, `direct_perm`, `cot1`, `cot_sc`, `pot_sc`, `ensemble`, ablácie `ens_no_pot`, `ens_no_direct`, `ens_no_cot`,
`ens_pot_all`, `ens_no_debias`, `cascade` a `oracle` (horná hranica: správne, ak mal pravdu aspoň jeden reasoner).
Ku každej je presnosť po jazykoch, podľa typu otázky a priemerný počet vygenerovaných tokenov.
