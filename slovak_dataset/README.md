# Slovenský dataset NBS – otázky z odbornej skúšky z finančného sprostredkovania

Vlastný slovenský dataset pre CLEF 2026 FinMMEval, Task 1 (bonus „vlastný dataset“). Ide o otázky s výberom
z 5 možností (A–E) s jednou správnou odpoveďou. Formát je rovnaký ako pri ostatných jazykoch v Task 1.

## Zdroj a verzia

- **Národná banka Slovenska:** *Otázky na odbornú skúšku podľa § 22 zákona č. 186/2009 Z. z.*, platnosť od
  **18.12.2025**, <https://regfap.nbs.sk/skusky/otazky>.
- **Primárny zdroj je XML** `raw/otazky-2025-12-18.xml`. Správna odpoveď je v ňom element `SpravnaOdpoved`,
  nesprávne odpovede sú v štyroch elementoch `NespravnaOdpoved`. Sektor je atribút `Sektor`
  (Vse, PaZ, KT, Vkl, Uv, DDS, SDS) a stupeň je atribút `Narocnost` (1 = stredný, 2 = vyšší stupeň).
  Atribúty `Oblast` a `Okruh` sa prenášajú len do `data/interim`, lebo ich význam súbor nevysvetľuje.
- **PDF** `raw/otazky-2025-12-18.pdf` slúži len na kontrolu. Správna odpoveď je v ňom vyznačená tučným písmom.
- Surové súbory sa nikdy neprepisujú. PDF ani XML nepatria do verejného repozitára (`.gitignore`).
- Predchádzajúcu verziu 2023-08-05 (len PDF) vie stále spracovať `scripts/parse_pdf.py`
  (`raw/otazky-2023-08-05.pdf` → `data/interim/nbs_parsed_pdf2023.jsonl`). `run_all.py` ju však nepoužíva.

**Podmienky použitia:** stránka NBS uvádza „Na študijné účely si môžete stiahnuť“ a „Všetky práva vyhradené“.
Dataset preto používame len na študijné účely v rámci predmetu. Pri každom použití uvádzame zdroj (NBS, verzia
2025-12-18). **Texty otázok preto nezverejňujeme** – verejné sú len skripty, návod, anotácie bez textov a súhrnné štatistiky (pozri „Zverejnenie a reprodukcia“). Súbory `raw/`, `data/`, `annotation/*.csv|xlsx` a reporty s textami sú v `.gitignore`.

## Spustenie

```bash
pip install -r slovak_dataset/requirements.txt
python slovak_dataset/scripts/run_all.py
```

Všetky cesty sú relatívne k `slovak_dataset/` a seed je 42. Opakované spustenie dá vo všetkých výstupoch
rovnaké bajty. Anotačné hárky, ktoré už niekto začal vypĺňať, skript nikdy neprepíše.

| krok | skript | výstup |
|---|---|---|
| 1 načítanie XML | `parse_xml.py` | `data/interim/nbs_parsed.jsonl`, `reports/parse_issues.csv`, `reports/parse_summary.json` |
| 2–5 filter, duplicity, premiešanie, konverzia, split, hárky | `build_dataset.py` | `data/sk_nbs_full.jsonl`, `data/sk_nbs_train.jsonl`, `data/sk_nbs_test.jsonl`, `reports/duplicates.csv`, `reports/split_overlap.csv`, `annotation/annotator_A.csv`, `annotator_B.csv`, `pilot20.csv` |
| kontrola XML proti PDF | `spot_check.py` | `reports/spot_check.csv` |
| zhoda anotátorov | `agreement.py`, potom `agreement.py --finalize` | `reports/agreement.md`, `annotation/disagreements.csv`, `data/sk_nbs_test_final.jsonl`, `data/sk_nbs_test_final_fin_only.jsonl` |
| súhrn | `make_report.py` | `reports/pipeline_report.md` |

## Postup a počty (verzia 2025-12-18)

Všetky čísla generuje pri každom spustení `reports/pipeline_report.md`.

1. **Načítanie XML:** 1 334 otázok. Každá má práve 1 správnu a 4 nesprávne odpovede. Prázdne texty ani zhodné
   možnosti v rámci otázky sa nevyskytli. V 47 textoch boli dvojité medzery, zlúčili sa na jednu. Jedna
   informačná poznámka: v otázke č. 2 je otáznik na konci správnej odpovede namiesto na konci otázky.
   Text sa neopravoval.
2. **Filter a duplicity:**
   - Filter ponechá otázky s práve 1 správnou odpoveďou a 5 možnosťami. Vyradil 0.
   - Za duplicitu považujeme otázku s rovnakou množinou možností (na poradí nezáleží) a
     - rovnakým textom (D1, 6 prípadov), alebo
     - textom, ktorý sa líši najviac 5 vloženými slovami (D1b, 3 prípady).
   - Ponechá sa prvý výskyt. Všetkých 9 vyradených má ponechanú kópiu v inom sektore.
   - Výsledok je **1 325 otázok**.
   - Otázky s rovnakým textom, ale inými možnosťami (31), a 2 takmer zhodné otázky s inou odpoveďou zostávajú
     a sú zapísané v `duplicates.csv`.
3. **Písmená správnych odpovedí:**
   - Náhodný tip pri 5 možnostiach je správny v 20 % prípadov.
   - V zdroji je správna odpoveď **vždy na prvom mieste** (v XML ako prvý element, v PDF ako tučná možnosť a).
     Bez úpravy by teda platilo 1 325 × A.
   - Možnosti sa preto premiešajú generátorom so seedom odvodeným od (42, id).
   - Po premiešaní: A 264, B 245, C 291, D 250, E 275 (χ² = 5,29, p = 0,26). Rozloženie zodpovedá
     náhode, žiadne písmeno nie je zvýhodnené.
   - Žiadna možnosť sa neodvoláva na inú písmenom, takže sa premiešali všetky otázky.
4. **Konverzia** do formátu FinMMEval s rovnakou anglickou šablónou promptu ako testová sada Task 1:
   - `id`: `sk-nbs-2025-0001`…
   - `source`: `nbs_odborna_skuska_2025-12-18`
   - `language`: `slovak`
   - `prompt`, `answer`, `num_choices` (5)
   - `split`: `train` / `test`
   - navyše `sector`, `nbs_question_no` (poradie v XML = číslo otázky v PDF) a `level` (`vseobecna` / `stredny` / `vyssi`)
   - pôvodné poradie možností je v `data/interim/option_order.jsonl`.
5. **Rozdelenie train/test 80/20:**
   - Rozdelenie je stratifikované podľa sektora so seedom 42.
   - **Prečo:** test (20 %) dvaja ľudia nezávisle anotujú a slúži na vyhodnotenie. Train (80 %) zostáva na
     few-shot príklady a dolaďovanie. Zadanie vyžaduje nezávislú anotáciu len časti dát, preto sa train
     neanotuje ani nefiltruje.
   - Súvisiace otázky sa pred rozdelením zoskupia a idú vždy do toho istého splitu. Ide o 28 skupín so 62
     otázkami: rovnaký text s inými možnosťami, takmer zhodné otázky a 48 dvojíc takmer zhodných textov
     otázky (napr. „doživotného“ / „dočasného“ dôchodku).
   - **Kontrola prekryvu:** v train aj v teste sa nenachádza ani jeden rovnaký text otázky (0) a ani jedna
     dvojica s podobnosťou textu ≥ 0,9 (0).

   | sektor | vyčistené | train | test |
   |---|---:|---:|---:|
   | Všeobecná časť | 235 | 187 | 48 |
   | Poistenie alebo zaistenie | 202 | 161 | 41 |
   | Kapitálový trh | 214 | 173 | 41 |
   | Prijímanie vkladov | 204 | 164 | 40 |
   | Poskytovanie úverov | 171 | 136 | 35 |
   | DDS | 192 | 154 | 38 |
   | SDS | 107 | 85 | 22 |
   | **spolu** | **1 325** | **1 060** | **265** |

   Písmená v teste: A 52, B 53, C 53, D 51, E 56.
6. **Anotácia testu:** návod je v `annotation/NAVOD_ANOTACIE.md`.
   - Typy otázok: `pravna_regulacna`, `vseobecne_pravo`, `konceptualna`, `faktograficka`, `vypoctova`.
   - Postup:
     1. pilot na 20 otázkach z trainu (`pilot20.csv`) – pripravený, ale nakoniec sa nekonal; anotátori použili návod a ťahák `Anotacia_tahak.pdf`,
     2. nezávislá anotácia celého testu (`annotator_A.csv`, `annotator_B.csv`),
     3. `agreement.py` vypočíta Cohenovu kappu (pre `narocnost` aj váženú kvadratickú) a % zhody,
     4. vyriešenie nezhôd v `disagreements.csv` (návrhy LLM so zdôvodnením, skontrolované a schválené anotátormi; analýza v `reports/agreement_analysis.md`),
     5. `agreement.py --finalize` vytvorí `sk_nbs_test_final.jsonl` (bez `chybna` a `zastarana`) a
        `sk_nbs_test_final_fin_only.jsonl` (navyše bez `vseobecne_pravo`).
   - Výpočet kappy je overený voči scikit-learn na simulovaných dátach.

**Kontrola XML proti PDF:** `spot_check.py` náhodne vyberie 10 otázok (seed 42). Na ich strane v PDF, nezávisle
od čítania XML, overí číslo otázky, text otázky, všetkých 5 možností, to, že tučná je práve správna odpoveď,
a sektor a stupeň v hlavičke strany. Výsledok: **10/10**.

## Obmedzenia

- **Možná kontaminácia LLM:** otázky NBS sú verejne dostupné (aj staršie verzie) a mohli byť v tréningových
  dátach modelov. Vysoká presnosť môže znamenať zapamätanie, nie porozumenie.
- **Zameranie na reguláciu:** veľká časť otázok testuje znalosť slovenských predpisov (lehoty, sumy,
  povinnosti) a všeobecného práva, nie finančnú analýzu. Preto vzniká aj variant `fin_only`.
- **Zmeny zákonov:** odpovede platia k verzii 2025-12-18 a neskoršie zmeny predpisov ich môžu zneplatniť.
  Kontroluje sa to len v teste, cez `kvalita = zastarana`.
- **Správnosť odpovedí** preberáme od NBS bez nezávislého overenia. Prípadné chyby označia anotátori.
- **Prompt:** inštrukcia je po anglicky (rovnako ako testová sada Task 1), otázky sú po slovensky.
- **Heuristika duplicít** (najviac 5 vložených slov, Jaccard ≥ 0,9) nemusí zachytiť všetky preformulované duplicity.

## Zverejnenie a reprodukcia (bez textov otázok)

Texty otázok NBS sa nezverejňujú (pozri `LICENSE.md`). Verejne sú dostupné skripty, návod, ťahák, datasheet a
**naše anotácie bez textov** v `public/`:

- `public/annotations.csv` – pre každú otázku `id`, číslo otázky v NBS, sektor, stupeň, split; pri teste aj
  anotácie A, B (nezávislé, z nich je kappa) a finálne hodnoty po riešení nezhôd, stĺpec `in_fin_only`,
- `public/split.csv` – rozdelenie train/test,
- `public/reports/` – reporty bez stĺpcov s textom otázok.

Reprodukcia celého datasetu:

```bash
pip install -r slovak_dataset/requirements.txt
python slovak_dataset/scripts/download_source.py   # stiahne XML + PDF od NBS a overí SHA-256
python slovak_dataset/scripts/run_all.py           # train / test
python slovak_dataset/scripts/build_final_from_public.py   # test_final + fin_only z public/annotations.csv
```

Finálne testové sady (`sk_nbs_test_final*.jsonl`) vytvorí `build_final_from_public.py` spojením `data/sk_nbs_test.jsonl` s finálnymi
anotáciami z `public/annotations.csv` podľa `id`. Ak NBS súbor verzie 2025-12-18 nahradí, `download_source.py`
ohlási nezhodu kontrolného súčtu; pôvodnú verziu na overenie poskytne tím.
`public/` sa generuje príkazom `python slovak_dataset/scripts/make_public.py`.

Anotácia (4. 12. 2026): 2 anotátori (členovia tímu), 265 testových otázok, zhoda v `reports/agreement.md`
(typ otázky κ = 0,41, náročnosť κ = 0,09 / vážená 0,25, závislosť od SR κ = 0,65, kvalita 97,7 % zhoda, κ = 0,25).
Finálne: test 265, `fin_only` 209 (bez 56 otázok `vseobecne_pravo`).
