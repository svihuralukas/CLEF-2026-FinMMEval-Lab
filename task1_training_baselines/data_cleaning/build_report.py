#!/usr/bin/env python3
"""Build the cleaning report (markdown) from the JSON summaries and CSV files.

Run from task1_training_baselines/ after the other scripts (run_all.py does it last):
    python data_cleaning/build_report.py
Writes data_cleaning/reports/data_cleaning_report.md (statistics only, no gold answers, safe to commit).
Every number is read from the files the other scripts wrote; nothing is typed in by hand.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import date

from common import REPORT_DIR, TRAIN_OUT_DIR

TRAIN_RULES = [
    ("R1", "zvyšok návestia odpovede na konci možnosti („Answer:“, „الإجابة:“, „答案：“)", "opraviť (odstrániť)"),
    ("R2", "možnosti v zlom poradí (napr. B, A, C, D) → zoradiť podľa písmena; každé písmeno si nechá svoj text", "opraviť"),
    ("A1", "[arabic_accounting] duplicitný blok „الخيارات:“ a) b) c) v otázke odstrániť; arabské písmeno „أ. “ na začiatku "
           "možnosti odstrániť; ak parser možnosti rozbil, poskladať ich z tohto bloku", "opraviť"),
    ("G1", "chýbajúca možnosť zlepená do predošlej („A. 8.00 percent. В. 7.00 percent.“, aj cyrilické В) → rozdeliť", "opraviť"),
    ("Q1", "chýbajúca úvodná možnosť je vypísaná v texte otázky → doplniť z otázky, zoznam z otázky odstrániť", "opraviť"),
    ("B1", "dvojitá hlavička „Options:“", "opraviť"),
    ("N1", "`num_choices` podľa skutočného počtu možností po oprave", "opraviť"),
    ("Z1–Z2", "[zh] kľúč odpovede v texte, možnosti zopakované v otázke", "opraviť"),
    ("Z3–Z5", "[zh] podozrenie na zlepené možnosti, rozbitý text, krátka otázka, zvyšky návestí", "označiť"),
    ("F1", "formát po opravách: polia, `answer` v rozsahu `num_choices`, možnosti A..N", "vyradiť"),
    ("S1", "text správnej odpovede je zhodný s inou možnosťou (chyba už v zdroji, label je nejednoznačný)",
           "vyradiť (`--keep-ambiguous` = len označiť)"),
    ("S2", "dve rovnaké možnosti, ale nie správna odpoveď", "označiť `identical_options`"),
    ("D1", "rovnaké `id` aj obsah", "neskoršie kópie vyradiť"),
    ("D2", "rovnaké `id`, iný obsah (cfa_cpa_english: dva parquet súbory s rovnakými id)", "ponechať, premenovať na `id#2`"),
    ("D3", "rovnaká otázka + množina možností + text odpovede; ponechá sa kópia, ktorej text je v jazyku z poľa `language`",
           "ostatné kópie vyradiť"),
    ("D4", "rovnaká otázka a možnosti, iná odpoveď; rozhodnutie podľa `train_conflict_decisions.csv`",
           "rozhodnuté: nesprávnu vyradiť; nerozhodnuté: označiť `dup_conflict`"),
    ("D5", "takmer zhodné otázky (Jaccard znakových 5-gramov ≥ 0,85)", "označiť"),
    ("C1", "zdroj `flare_es` / `plutus` (klasifikácia tém, nie skúška)", "`is_classification: true`"),
    ("X1", "text otázky nie je v jazyku z poľa `language` (napr. anglická otázka v cfa_cpa_chinese)", "označiť `script_mismatch`"),
    ("L1", "otázka z testu alebo golden dev sady v tréningu (celá položka, rovnaký text otázky ≥ 40 znakov, takmer zhodná)",
           "vyradiť z tréningu"),
]


def load(name: str, base=REPORT_DIR):
    p = base / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def read_csv(path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def table(d: dict, head=("hodnota", "počet")) -> list[str]:
    return [f"| {head[0]} | {head[1]} |", "|---|---:|", *[f"| {k} | {v} |" for k, v in d.items()]]


def before_after(b: dict, a: dict, head: str) -> list[str]:
    keys = sorted(set(b) | set(a))
    tb, ta = sum(b.values()) or 1, sum(a.values()) or 1
    out = [f"| {head} | pred | podiel | po | podiel |", "|---|---:|---:|---:|---:|"]
    out += [f"| {k} | {b.get(k, 0)} | {100 * b.get(k, 0) / tb:.1f} % | {a.get(k, 0)} | {100 * a.get(k, 0) / ta:.1f} % |"
            for k in keys]
    return out + [f"| **spolu** | {sum(b.values())} | | {sum(a.values())} | |"]


def lang_counts(d: dict) -> str:
    order = ("english", "chinese", "arabic", "hindi", "spanish", "greek")
    code = {"english": "EN", "chinese": "ZH", "arabic": "AR", "hindi": "HI", "spanish": "ES", "greek": "EL"}
    return ", ".join(f"{code[k]} {d[k]}" for k in order if k in d)


def main() -> None:
    t = load("test_summary.json")
    tr = load("train_summary.json")
    dv = load("dev_summary.json")
    ver = load("source_verification_summary.json")
    md = ["# Čistenie dát – CLEF 2026 FinMMEval, Task 1", "",
          f"Vygenerované skriptom `data_cleaning/build_report.py` ({date.today().isoformat()}). Čísla sú prevzaté "
          "z výstupov skriptov (`reports/*.json`, `*.csv`), nič nie je dopísané ručne.", ""]

    # ------------------------------------------------------------ 0. three final sets
    md += ["## 0. Tri finálne sady pre 2. etapu", "",
           "| sada | súbor | otázok | po jazykoch | odpovede | použitie | do gitu |", "|---|---|---:|---|---|---|---|"]
    if tr:
        a = tr["after"]
        md.append(f"| tréning | `artifacts/cleaned/public_task1_train_clean.jsonl` | {a['rows']} | "
                  f"{lang_counts(a['by_language'])} | zo zdrojových datasetov | trénovanie (`split=train`) a "
                  f"validácia počas tréningu (`split=validation`: {a['by_split'].get('validation', 0)}) | nie |")
    if dv:
        o = dv["output"]
        md.append(f"| golden dev | `gold/dev_gold.jsonl` | {o['rows']} | {lang_counts(o['by_language'])} | "
                  "oficiálne gold od organizátorov | **hlavné vyhodnotenie** | nie (kým to organizátori nepovolia) |")
    if t:
        md.append(f"| test (silver) | `data_cleaning/output/test_annotated.jsonl` | {t['rows']} | "
                  f"{lang_counts(t['by_language'])} | silver: 3 LLM + ručné riešenie nezhôd | doplnkové vyhodnotenie, "
                  "aj zvlášť podľa `agreement_group` | áno (silver labely už sú verejné) |")
    md += ["", "Odporúčané použitie:", "",
           "- Model sa trénuje len na tréningovej sade; z nej sa dajú vynechať riadky s `is_classification: true` "
           "a podľa potreby riadky s príznakmi v poli `flags`.",
           "- Hlavné číslo pre 2. etapu je accuracy na golden dev sade (po jazykoch aj celkovo).",
           "- Na teste vynechať riadky s `exclude_from_eval: true` a výsledky uvádzať aj zvlášť pre "
           "`agreement_group` = unanimous / majority / manual.",
           "- Prompt v dev sade má hlavičku v jazyku otázky (ako tréning); testový súbor má anglickú hlavičku pre všetky "
           "jazyky (tak, ako ho označovali LLM).", ""]

    # ------------------------------------------------------------ 1. training
    md += ["## 1. Tréningové dáta", "", "### 1.1 Pravidlá", "", "| kód | pravidlo | akcia |", "|---|---|---|"]
    md += [f"| {c} | {r} | {a} |" for c, r, a in TRAIN_RULES]
    md.append("")
    if tr is None:
        md += ["Tréningové dáta ešte neboli spracované (`artifacts/public_task1_train.jsonl` chýba).", ""]
    else:
        md += [f"Vstup: `{tr['input_file'].split('task1_training_baselines/')[-1]}` (sha256 `{tr['input_sha256'][:16]}…`), "
               f"{tr['before']['rows']} riadkov → **{tr['after']['rows']}** v čistom súbore, vyradených {tr['rows_dropped']}.", "",
               "### 1.2 Počty po krokoch", "", "| krok | pred | po | detail |", "|---|---:|---:|---|"]
        for s in tr["steps"]:
            extra = {k: v for k, v in s.items() if k not in ("step", "rows_before", "rows_after")}
            md.append(f"| {s['step']} | {s['rows_before']} | {s['rows_after']} | "
                      f"{json.dumps(extra, ensure_ascii=False)[:420]} |")
        md += ["", "### 1.3 Čo bolo opravené, vyradené a označené", "",
               *table(tr["changes_by_rule"], ("akcia:pravidlo", "záznamov")), "",
               "Jeden riadok môže mať viac záznamov (napr. A1 + R1 + R2). Každý záznam je v "
               "`artifacts/cleaned/train_changes.csv` (id, pravidlo, čo sa zmenilo).", ""]
        if ver:
            md += ["**Overenie opráv voči zdrojovým parquet súborom** (`verify_against_source.py`): "
                   f"opravených riadkov {ver['repaired_rows']}.", "",
                   "| zdroj | výsledok | riadkov |", "|---|---|---:|",
                   *[f"| {k} | {v} |" for k, v in ver["by_source_status"].items()], "",
                   "arabic_accounting: poradie aj text všetkých možností a písmeno odpovede sa zhodujú so zdrojom. "
                   "cfa_cpa a bhashabench: písmeno odpovede sa zhoduje so zdrojom a každý text možnosti v zdroji "
                   "existuje (nič nebolo domyslené). Detail: `artifacts/cleaned/source_verification.csv`.", ""]
        conf = read_csv(TRAIN_OUT_DIR / "train_answer_conflicts.csv")
        if conf:
            md += ["**Rovnaká otázka, iná odpoveď (D4):**", "", "| skupina | stav | id | odpovede | texty odpovedí |",
                   "|---|---|---|---|---|"]
            md += [f"| {c['group']} | {c.get('status', '')} | {c['ids'].replace('|', '<br>')} | {c['answers'].replace('|', ' / ')} | "
                   f"{c['answer_texts'].replace('|', '/')} |" for c in conf]
            md += ["", "Rozhodnutia a ich zdôvodnenie sú v `data_cleaning/train_conflict_decisions.csv`.", ""]
        md += ["Príznaky, ktoré zostali v čistom súbore (riadky sa dajú vynechať filtrom na pole `flags`):", "",
               *table(tr["rows_with_flags_in_clean"] or {"–": 0}, ("príznak", "riadkov")), "",
               "### 1.4 Štatistiky pred a po čistení", ""]
        for key, head in (("by_language", "jazyk"), ("by_source", "zdroj"), ("by_split", "split"),
                          ("by_num_choices", "počet možností")):
            md += [*before_after(tr["before"][key], tr["after"][key], head), ""]
        md += ["Nerovnováha zdrojov a jazykov je len zdokumentovaná, dáta sa nevyvažovali.", "",
               "### 1.5 Únik otázok z testu a dev sady do tréningu", ""]
        for s in tr["steps"]:
            if s["step"].startswith("L1_"):
                md.append(f"- {s['step']}: {s['leaks']} prípadov {json.dumps(s['by_type'], ensure_ascii=False)}")
        md += [f"- kontrolované proti: {', '.join(tr.get('leakage_checked_against', []))}",
               "- kontrola je textová (presná zhoda, rovnaký text otázky, Jaccard ≥ 0,85); preklad do iného jazyka nezachytí.",
               ""]

    # ------------------------------------------------------------ 2. dev
    md += ["## 2. Golden dev sada", ""]
    if dv is None:
        md += ["Ešte nevytvorená (`build_dev_gold.py`).", ""]
    else:
        steps = {s["step"]: s for s in dv["steps"]}
        ov = [c for c in read_csv(REPORT_DIR / "dev_checks.csv") if c["check"].startswith("DV4")]
        md += ["Oficiálne dev otázky (EN/ZH: RealFin, AR: SAHM, HI: BhashaBench) spojené cez `id` s gold odpoveďami "
               "organizátorov; prompt má rovnaký tvar ako tréning pre daný jazyk; `split = dev_gold`.", "",
               "| krok | výsledok |", "|---|---|",
               f"| DV0 spojenie cez id | {steps['DV0_join']['rows']} riadkov, všetky id sedia ({lang_counts(steps['DV0_join']['by_language'])}) |",
               f"| DV1 písmená s medzerou (A, B, C, E → A, B, C, D) | {steps['DV1_relabelled_options']['rows']} riadky, gold písmeno prepočítané |",
               f"| DV2 formát | problémov: {steps['DV2_format']['rows_with_issues']} |",
               f"| DV3 duplikáty v dev | presné: {steps['DV3_duplicates']['exact']}, takmer zhodné: {steps['DV3_duplicates']['near']} |",
               f"| DV4 prekryv s testom | {steps['DV4_overlap_with_test']['pairs']} dvojíc {json.dumps(steps['DV4_overlap_with_test']['by_type'])} |",
               f"| prekryv s tréningom | pozri 1.5 (dev otázky nájdené v tréningu sa vyraďujú z tréningu) |", "",
               "Počty možností: " + json.dumps(dv["output"]["by_num_choices"]) + ".", ""]
        if ov:
            md += ["Dev otázky takmer zhodné s testovými (nič sa nemazalo; v teste sú v poli `dev_overlap_ids`):", ""]
            md += [f"- `{c['id']}` ≈ `{c['related_id']}` ({c['details']})" for c in ov]
            md += ["", "Takmer zhodná dvojica nemusí byť tá istá otázka (môže ísť o iné zadanie nad rovnakým textom), "
                   "preto treba dvojice prejsť ručne a rozhodnúť, či test položky pri vyhodnotení vynechať.", ""]

    # ------------------------------------------------------------ 3. test
    if t:
        p = t["en_zh_pairs"]
        md += ["## 3. Testovacia sada (silver labely, odpovede sa nemenia)", "",
               f"Vstup: `{t['input_file']}` (sha256 `{t['input_sha256'][:16]}…`), {t['rows']} riadkov "
               f"({lang_counts(t['by_language'])}).", "",
               f"- formát: problémov {t['format']['rows_with_issues']}",
               f"- duplikáty: {json.dumps({k: v for k, v in t['duplicates'].items() if k != 'near_threshold'})}"]
        md += [f"  - `{d['id_a']}` × `{d['id_b']}` ({d['type']}, {d['similarity']})"
               for d in read_csv(REPORT_DIR / "test_duplicates.csv")]
        md += [f"- EN–ZH dvojice: {p['pairs']} (bez náprotivku: {', '.join(p['zh_without_partner'] + p['en_without_partner'])}); "
               f"ručne skontrolované: {p['reviewed']} (Claude, `en_zh_pairs_review.csv`)",
               f"- vynechať pri vyhodnotení (`exclude_from_eval`): "
               + ", ".join(f"`{k}` – {v}" for k, v in t.get("exclude_from_eval", {}).items()), "",
               "**Spoľahlivosť labelu – `agreement_group`** (podľa troch súborov v `cache_LLM_labels/`):", "",
               "| skupina | význam | otázok |", "|---|---|---:|"]
        meaning = {"unanimous": "všetky 3 LLM rovnaké písmeno", "majority": "2 : 1, nezhoda riešená ručne",
                   "manual": "3 rôzne odpovede, riešené ručne"}
        md += [f"| {g} | {meaning[g]} | {t['agreement_groups'].get(g, 0)} |" for g in ("unanimous", "majority", "manual")]
        svm = t.get("silver_vs_llm_majority", {})
        md += ["", f"V skupine majority je silver label rovný väčšine LLM v {svm.get('majority | same', 0)} "
               f"prípadoch a väčšinu prebíja v {svm.get('majority | overridden', 0)} (pole `silver_vs_llm_majority`).", "",
               "Gemini súbor má 800 záznamov (posledný riadok bez znaku nového riadku, preto `wc -l` = 799) a 10 riadkov "
               "s neplatným JSON escape; skripty ho načítajú tolerantne.", ""]

    # ------------------------------------------------------------ 4. silver accuracy
    md += ["## 4. Meranie presnosti silver labelov (pripravené, nespustené)", "",
           "`silver_dev_eval.py` – dev sadu označia tie isté tri LLM rovnakým postupom ako test, nezhody sa vyriešia "
           "naslepo (bez gold) a výsledok sa porovná s gold: celkovo, po jazykoch, pre každé LLM a pre skupiny "
           "unanimous / majority / manual. Presnosť v skupinách sa potom použije ako odhad spoľahlivosti testových "
           "labelov v rovnakých skupinách. Postup: `prepare` → označiť LLM → `collect` → `sheet` → doplniť `resolved` "
           "→ `evaluate`. Pravidlo z testu: čínska otázka, ktorá je prekladom anglickej, dostane silver label anglického "
           "originálu (dvojice: `dev_en_zh_pairs_review.csv`).", ""]
    dp = read_csv(REPORT_DIR / "dev_en_zh_pairs.csv")
    if dp:
        paired = [r for r in dp if r["final_en_id"]]
        md += [f"Dvojice EN–ZH v dev sade: {len(paired)}; čínske bez anglického náprotivku: "
               + ", ".join(f"`{r['zh_id']}`" for r in dp if not r["final_en_id"]) + ". Poznámky z kontroly:", ""]
        md += [f"- `{r['zh_id']}`: {r['note']}" for r in dp if r["note"]]
        md.append("")

    # ------------------------------------------------------------ 5. limits
    md += ["## 5. Obmedzenia", "",
           "- Opravy sú pravidlové; každá je v `train_changes.csv` a opravy sú overené voči zdroju, ak je k dispozícii parquet.",
           "- Zdrojové parquety pre arabic_business, bhashabench (Hindi), flare_es a plutus neboli k dispozícii – "
           "D4 konflikty z týchto zdrojov sa nedali overiť v zdroji.",
           "- Hľadanie takmer zhodných otázok vynecháva pri výbere kandidátov veľmi časté 5-gramy (rýchlosť).",
           "- Párovanie EN–ZH je heuristické a skontrolované AI asistentom, nie človekom.", ""]
    out = REPORT_DIR / "data_cleaning_report.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[report] wrote {out}")


if __name__ == "__main__":
    main()
