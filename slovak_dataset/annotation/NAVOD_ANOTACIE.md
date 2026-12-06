# Návod na anotáciu – slovenský dataset NBS (odborná skúška z finančného sprostredkovania)

Zdroj: otázky NBS, verzia 2025-12-18. Anotuje sa **celý test split** (`data/sk_nbs_test.jsonl`,
hárky `annotator_A.csv` a `annotator_B.csv`). Tréningový split sa neanotuje.

## Čo anotujeme a čo nie

Každá otázka má správnu odpoveď od NBS (stĺpec `correct_answer`, písmeno po premiešaní možností).
**Správnu odpoveď nemeníme ani o nej nehlasujeme.** Anotujeme len vlastnosti otázky:

| stĺpec | hodnoty |
|---|---|
| `typ_otazky` | `pravna_regulacna` \| `vseobecne_pravo` \| `konceptualna` \| `faktograficka` \| `vypoctova` |
| `narocnost` | `1` \| `2` \| `3` |
| `zavislost_od_SR` | `ano` \| `nie` |
| `kvalita` | `ok` \| `nejednoznacna` \| `zastarana` \| `chybna` |
| `poznamka` | voľný text (povinný pri `kvalita` ≠ `ok` a pri každom váhaní) |

Hodnoty píš presne tak, ako sú v tabuľke: bez diakritiky a malými písmenami. Do každého stĺpca patrí práve
jedna hodnota. Ak váhaš, rozhodni sa podľa pravidiel nižšie a do `poznamka` napíš, medzi čím si váhal.

Všetky príklady sú z **tréningového splitu** a nie sú v pilote (`sk-nbs-2025-NNNN` v `data/sk_nbs_train.jsonl`).
Sú to ilustrácie pravidiel, nie záväzné rozhodnutia.

---

## 1. `typ_otazky` – čo je potrebné na zodpovedanie

Hodnotu určuje to, **čo musí riešiteľ vedieť alebo urobiť**, nie téma otázky. Pri právnych otázkach rozhoduje,
**z ktorého predpisu odpoveď vyplýva**.

**`pravna_regulacna`** – regulácia **finančného trhu a finančných inštitúcií**: zákon o finančnom sprostredkovaní
(186/2009), o bankách, poisťovníctve, kolektívnom investovaní, cenných papieroch, DDS/SDS, spotrebiteľských úveroch,
dohľade NBS, ochrane pred legalizáciou príjmov (AML), nariadenia EÚ pre finančný trh. Patria sem povinnosti, lehoty,
limity, povolenia, dohľad a sankcie.
- `0128` – tuzemská poisťovňa musí mať povolenie na poisťovaciu činnosť → *musí, povolenie vydáva NBS*.
- `0211` – samostatný finančný agent podľa zákona č. 186/2009 Z. z. má → *uzavreté písomné zmluvy s viacerými
  finančnými inštitúciami*.

**`vseobecne_pravo`** – právo **bez priameho vzťahu k finančnému trhu**: Občiansky zákonník (zmluvy, darovanie,
dedičstvo, premlčanie, spôsobilosť na právne úkony, blízke osoby), Obchodný zákonník (obchodné spoločnosti,
družstvo a jeho orgány), živnostenský zákon, ústavné a všeobecné právne pojmy, správne konanie.
- `0161` – „Druhy živnosti sú“ → *remeselné, viazané a voľné*.
- `0040` – „Ktoré právo sa podľa Občianskeho zákonníka nepremlčuje“ → *vlastnícke právo*.

**`konceptualna`** – treba pochopiť ekonomický alebo finančný pojem či princíp. Odpoveď neplynie z konkrétneho
predpisu a platila by aj v inej krajine.
- `0461` – „Diverzifikácia je“ → *rozloženie investície do rôznych druhov aktív, s cieľom znížiť (ekonomické) riziko…*
- `0511` – „Dlhopis je dlhový cenný papier, ktorý“ → *zaväzuje emitenta vyplatiť držiteľovi … peňažnú čiastku…*

**`faktograficka`** – treba si zapamätať izolovaný fakt (skratku, označenie, názov) bez porozumenia princípu
a bez výkladu predpisu.
- `0994` – „Ročnú úrokovú sadzbu označujeme“ → *p.a.*
- `0996` – „Ročná percentuálna miera nákladov sa označuje skratkou“ → *RPMN*.

**`vypoctova`** – k odpovedi treba niečo vypočítať, stačí aj jeden jednoduchý krok.
- `0549` – koľko podielov nakúpi klient za 10 000 eur pri cene 50 eur za podiel → *200 p.j.*
- `0291` – poistenie pre prípad smrti 15 000 eur a pripoistenie smrti úrazom 15 000 eur, nárok pri smrti úrazom
  → *30 000 eur* (súčet dvoch plnení).

**Hraničné prípady**
- **`pravna_regulacna` vs. `vseobecne_pravo`:** rozhoduje predpis, z ktorého vyplýva odpoveď, nie to,
  či otázka spomína finančnú inštitúciu.
  - Ak sa pýta na povinnosť finančného agenta podľa zákona 186/2009, je to `pravna_regulacna`.
  - Ak sa pýta na premlčanie podľa Občianskeho zákonníka, je to `vseobecne_pravo`, aj keď ide o úver.
  - Kandidáti na diskusiu v pilote:
    - `0608` – darovanie cenných papierov sa spravuje ustanoveniami *Občianskeho zákonníka o darovacej zmluve*.
      Odpoveď vyplýva z Občianskeho zákonníka, ale otázka je o finančnom nástroji.
    - `0094` – na základe čoho smie finančný agent spracúvať osobné údaje podľa GDPR. GDPR je všeobecný
      predpis, ale otázka sa týka finančného agenta.
- **AML (zákon č. 297/2008 Z. z.)** je regulácia povinných osôb vrátane finančných inštitúcií →
  `pravna_regulacna` (napr. `0073`).
- **Zákonná definícia pojmu** („podľa zákona…“) patrí k predpisu, z ktorého pochádza, teda
  `pravna_regulacna` alebo `vseobecne_pravo`. Ak otázka neodkazuje na predpis a pojem má všeobecne platný
  význam, je to `konceptualna`.
- **Číslo zo zákona** (limit, lehota, suma), ktoré sa nepočíta, len pozná, patrí k predpisu, nie k `vypoctova`.
- **Otázka, ktorá vyzerá ako výpočet, ale trik je v pochopení pojmu** (napr. `0553`: hodnota podielu 100 eur,
  odplata za správu 1,5 %, „čistá hodnota“ → *100 eur*): ak sa reálne nič nepočíta, je to `konceptualna`.

Po vyriešení nezhôd sa okrem celej finálnej sady vytvorí aj variant bez otázok `vseobecne_pravo`
(`sk_nbs_test_final_fin_only.jsonl`). Toto rozlíšenie je preto dôležité.

## 2. `narocnost` – pre absolventa základného kurzu finančného sprostredkovania

Táto hodnota nezávisí od atribútu `Narocnost` v XML NBS. Ten zodpovedá stupňu skúšky (pole `level`).

- **`1` – ľahká:** základný pojem alebo všeobecne známy fakt, distraktory sú zjavne nesprávne.
  Príklady: `0994` (p.a.), `0461` (diverzifikácia).
- **`2` – stredná:** treba poznať konkrétne pravidlo alebo urobiť jeden jednoduchý výpočet, distraktory sú
  vecne blízke. Príklady: `0128` (povolenie poisťovne), `0549` (počet podielov).
- **`3` – náročná:** viac podmienok, výnimiek alebo krokov. Distraktory sa líšia v detaile (presná suma,
  lehota, „najneskôr“, „bez ohľadu na“) a treba presne poznať znenie predpisu.
  Príklady: `0073` (hranica 15 000 eur medzi sumami 3 000 – 20 000 eur), `0291` (dve poistné sumy
  a podmienky v distraktoroch).

Dĺžka textu sama o sebe náročnosť nezvyšuje. Ak váhaš medzi dvoma stupňami, zvoľ vyšší len vtedy,
keby si otázku bez prípravy pravdepodobne nezodpovedal.

## 3. `zavislost_od_SR` – platí odpoveď len na Slovensku?

- **`ano`** – odpoveď závisí od slovenského práva, slovenských inštitúcií alebo slovenských reálií
  (zákon SR, NBS ako orgán dohľadu, slovenské sumy a lehoty, II. a III. pilier v SR, živnostenský zákon).
  Príklady: `0128`, `0073`, `0161`.
- **`nie`** – odpoveď platí všeobecne (ekonomické pojmy, matematika, medzinárodné označenia).
  Príklady: `0461`, `0549`, `0994`.

Hraničné prípady:
- **Priamo účinné nariadenie EÚ** (GDPR, PRIIPs) platí v celej EÚ → `nie`, ak otázka nevyžaduje slovenskú úpravu.
- **Smernica transponovaná do slovenského zákona:** ak otázka cituje slovenský zákon → `ano`.

## 4. `kvalita`

- **`ok`** – otázka je jasná, práve jedna možnosť je správna a zodpovedá `correct_answer`. Drobné chyby
  formy, ktoré nemenia zmysel, nechaj `ok` a popíš ich v `poznamka`. Príklad: v `0002` je otáznik na konci
  správnej odpovede namiesto otázky.
- **`nejednoznacna`** – rozumne sa dá obhájiť aj iná možnosť, alebo zadaniu chýba predpoklad. Kandidát na
  diskusiu v pilote: `0553` (čo presne znamená „čistá hodnota“ podielu po odplate za správu). Otázka zostáva
  v datasete; do `poznamka` uveď, ktorá ďalšia možnosť prichádza do úvahy a prečo.
- **`zastarana`** – odpoveď platila k verzii 2025-12-18, ale predpis sa odvtedy zmenil. Označ ju len vtedy,
  keď si zmenu **overil** v aktuálnom znení predpisu (slov-lex.sk). Do `poznamka` uveď predpis a paragraf.
  Typickými kandidátmi sú presné sumy a lehoty (napr. `0073`), ale samotné číslo ešte neznamená, že je otázka
  zastaraná.
- **`chybna`** – označená odpoveď je nesprávna, dve možnosti sú zhodné alebo obe správne, alebo je text
  pokazený tak, že sa mení zmysel. Do `poznamka` uveď, čo je zle. Overený príklad z datasetu zatiaľ nemáme.

Otázky so `zastarana` alebo `chybna` sa po vyriešení nezhôd z finálnej testovej sady vyradia.
Otázky s `nejednoznacna` zostávajú a dajú sa vyhodnotiť zvlášť.

---

## 5. Postup

1. **Pilot (spolu, 20 otázok z train splitu)** – `annotation/pilot20.csv`. Obaja anotátori ich prejdú spolu,
   každé rozhodnutie zdôvodnia nahlas a nejasnosti dopíšu medzi hraničné prípady v tomto návode
   (dátum a zmenu na koniec súboru).
2. **Úprava návodu** – po pilote. Od tejto chvíle sa návod už nemení.
3. **Nezávislá anotácia testu** – anotátor A vypĺňa `annotator_A.csv`, anotátor B `annotator_B.csv`.
   Navzájom sa neradíte a nepozeráte do druhého súboru. Nemeňte stĺpce `id`, `question`, `options`,
   `correct_answer` ani poradie riadkov. Ukladajte ako CSV v UTF-8.
4. **Zhoda** – `python slovak_dataset/scripts/agreement.py`. Vypočíta Cohenovu kappu a % zhody pre každé pole
   (pre `narocnost` aj váženú kvadratickú kappu) do `reports/agreement.md` a vypíše nezhody do
   `annotation/disagreements.csv`.
5. **Riešenie nezhôd** – spolu prejdete `disagreements.csv` a do stĺpca `final` napíšete dohodnutú hodnotu.
   Nezhodu, na ktorej sa nedohodnete, rozhodne tretia osoba (vedúci tímu). Potom spustite
   `python slovak_dataset/scripts/agreement.py --finalize`. Vzniknú súbory:
   - `data/sk_nbs_test_final.jsonl` – bez `chybna` a `zastarana`,
   - `data/sk_nbs_test_final_fin_only.jsonl` – navyše bez `vseobecne_pravo`.

Interpretácia kappy (Landis & Koch): ≤ 0,20 slabá, 0,21–0,40 mierna, 0,41–0,60 stredná, 0,61–0,80 značná,
> 0,80 takmer úplná. Kappa sa počíta z nezávislej anotácie (krok 3), nie z finálnych hodnôt.

## Zmeny návodu po pilote

Spoločný pilot sa nekonal. Anotátori (dvaja členovia tímu) anotovali podľa tohto návodu a ťaháku
`Anotacia_tahak.pdf` (príloha návodu, rozhodovacie kroky ku každému poľu). Počas anotácie (4. 12. 2026) sa
spresnili tieto pravidlá; časť z nich nemal k dispozícii jeden z anotátorov, čo vysvetľuje väčšinu nezhôd v `typ_otazky`:

- **Ustanovenia o konkrétnom finančnom produkte** (poistná, úverová, vkladová zmluva, zmluva o obstaraní kúpy
  alebo predaja cenného papiera) → `pravna_regulacna`, aj keď sú v Občianskom alebo Obchodnom zákonníku.
- **Všeobecné právo** bez vzťahu k finančnému trhu (záložné právo, ručenie, premlčanie, obchodné spoločnosti,
  živnosti, rodinné a **trestné právo**) → `vseobecne_pravo`.
- **Dane:** zdanenie konkrétnych finančných produktov (poistné plnenia, úroky z vkladov, výnosy z cenných papierov,
  daňový bonus k úveru na bývanie) → `pravna_regulacna`; všeobecné daňové právo → `vseobecne_pravo`.
- **Číslo z predpisu** (limit, lehota, stupnica) patrí k predpisu, nie k `faktograficka`.
- **Výpočet dátumu** je `vypoctova` len vtedy, ak treba niečo naozaj dopočítať; ak je dátum priamo v zadaní, rozhoduje predpis.
- **Opakujúce sa alebo podobné znenie** s inou otázkou nie je chyba kvality → `ok`.
- **zavislost_od_SR:** pri pochybnosti `ano` a poznámka „váham“.
- **kvalita `zastarana`** sa systematicky nehodnotila (anotátori bez právneho vzdelania znenie predpisov neoverovali).

Riešenie nezhôd (4. 12. 2026): ku každej z 253 nezhôd navrhol finálnu hodnotu so zdôvodnením LLM (Claude Opus 5.5)
podľa tohto návodu a dohôd vyššie; oba anotátori návrhy spoločne skontrolovali a všetky schválili (`riesenie_nezhod.xlsx`,
stĺpec `final` v `disagreements.csv`). Kappa v `reports/agreement.md` je vypočítaná z nezávislej anotácie pred riešením nezhôd.

