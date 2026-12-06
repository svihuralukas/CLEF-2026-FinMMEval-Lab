# Etapa 2, fáza 2 – destilácia zdôvodnení do Qwen3-4B, výsledky

> Názvy v texte správy (`stage2/README.md`): **E0** = etapa1, **B1** = písmená, **Mp** = destil-písmená, **M** = destil-riešenie, **učiteľ** (T) = učiteľ; „+deb“ a „+hlas“ = „+otočenia“. Tabuľky nižšie vygeneroval notebook a používajú interné názvy. Tréning bežal s notebookom na commite `c47278b`. Vyhodnotenie M a učiteľa sa zopakovalo na `19af5b5` po oprave záložného čítania písmena (písmeno za „Answer:“ je token s medzerou; predtým sa nenašlo a vyhral variant A). Behy E0, B1 a Mp čítajú písmeno priamo a oprava sa ich netýka; ich čísla sú rovnaké.

Dátum 2026-12-05, GPU NVIDIA A100-SXM4-40GB, commity {'stage1': '77636c4', 'method': '19af5b5', 'slovak': '22e7e82'}. Učiteľ QuantTrio/Qwen3.6-27B-AWQ, študent Qwen/Qwen3-4B-Instruct-2507, čínština 2×.

E0 = baseline (Qwen2.5-3B, adaptér etapy 1), B1 = Qwen3-4B LoRA na písmenách (dáta metódy), M = Qwen3-4B LoRA na riešeniach učiteľa a dvojičkách s priamou odpoveďou (odpoveď riešením), Mp = ten istý adaptér, odpoveď logitmi písmen, +deb = priemer cez otočenia možností, +hlas = hlasovanie riešení cez otočenia možností (finálny systém), učiteľ = Qwen3.6-27B bez tréningu. Presnosť v %, v zátvorke 95 % Wilsonov interval; Δ oproti E0 v p. b. s párovým bootstrap 95 % intervalom a McNemarovým p.

Učiteľ: 10701 tréningových riadkov, ponechané 7140 (vlastné riešenie) + 1429 (s nápovedou, STaR), vynechané 2132.

Časy (min, NVIDIA A100-SXM4-40GB, postupne): teacher 20, train_M 159, train_B1 58.

Kontrola: štandardné E0 na silver teste 458/800 (fáza 1: 458).

## dev_gold

| skupina | n | E0 | E0+deb | Δ E0+deb | B1 | Δ B1 | B1+deb | Δ B1+deb | Mp | Δ Mp | Mp+deb | Δ Mp+deb | M | Δ M | M+hlas | Δ M+hlas | učiteľ | Δ učiteľ | učiteľ+hlas | Δ učiteľ+hlas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL | 338 | 62.4 (57.2–67.4) | 60.9 | -1.5 [-5.3, +2.4], p = 0.542 | 68.3 | +5.9 [+0.6, +11.2], p = 0.038 | 71.6 | +9.2 [+3.8, +14.5], p = 0.001 | 65.1 | +2.7 [-3.3, +8.6], p = 0.431 | 69.5 | +7.1 [+1.5, +12.7], p = 0.020 | 77.2 | +14.8 [+9.2, +20.7], p = 0.000 | 79.0 | +16.6 [+10.7, +22.5], p = 0.000 | 88.5 | +26.0 [+20.4, +31.7], p = 0.000 | 89.6 | +27.2 [+21.6, +33.1], p = 0.000 |
| arabic | 97 | 66.0 (56.1–74.6) | 68.0 | +2.1 [-5.2, +9.3], p = 0.791 | 68.0 | +2.1 [-6.2, +10.3], p = 0.815 | 70.1 | +4.1 [-4.1, +12.4], p = 0.454 | 71.1 | +5.2 [-4.1, +14.4], p = 0.383 | 73.2 | +7.2 [-1.0, +15.5], p = 0.167 | 83.5 | +17.5 [+9.3, +25.8], p = 0.000 | 86.6 | +20.6 [+11.3, +29.9], p = 0.000 | 84.5 | +18.6 [+8.2, +28.9], p = 0.001 | 86.6 | +20.6 [+10.3, +30.9], p = 0.001 |
| chinese | 71 | 62.0 (50.3–72.4) | 60.6 | -1.4 [-9.9, +7.0], p = 1.000 | 63.4 | +1.4 [-9.9, +12.7], p = 1.000 | 64.8 | +2.8 [-9.9, +15.5], p = 0.824 | 57.7 | -4.2 [-18.3, +9.9], p = 0.690 | 63.4 | +1.4 [-12.7, +14.1], p = 1.000 | 60.6 | -1.4 [-14.1, +11.3], p = 1.000 | 67.6 | +5.6 [-8.5, +18.3], p = 0.541 | 85.9 | +23.9 [+12.7, +35.2], p = 0.000 | 88.7 | +26.8 [+14.1, +39.4], p = 0.000 |
| english | 70 | 67.1 (55.5–77.0) | 62.9 | -4.3 [-11.4, +2.9], p = 0.453 | 72.9 | +5.7 [-4.3, +15.7], p = 0.424 | 77.1 | +10.0 [-1.4, +21.4], p = 0.143 | 67.1 | +0.0 [-11.4, +11.4], p = 1.000 | 70.0 | +2.9 [-8.6, +14.3], p = 0.804 | 77.1 | +10.0 [-4.3, +24.3], p = 0.230 | 71.4 | +4.3 [-10.0, +18.6], p = 0.690 | 90.0 | +22.9 [+11.4, +34.3], p = 0.000 | 90.0 | +22.9 [+11.4, +35.7], p = 0.001 |
| hindi | 100 | 56.0 (46.2–65.3) | 53.0 | -3.0 [-10.0, +4.0], p = 0.581 | 69.0 | +13.0 [+2.0, +24.0], p = 0.035 | 74.0 | +18.0 [+7.0, +29.0], p = 0.003 | 63.0 | +7.0 [-5.0, +19.0], p = 0.337 | 70.0 | +14.0 [+2.0, +26.0], p = 0.038 | 83.0 | +27.0 [+15.0, +38.0], p = 0.000 | 85.0 | +29.0 [+17.0, +40.0], p = 0.000 | 93.0 | +37.0 [+26.0, +48.0], p = 0.000 | 93.0 | +37.0 [+26.0, +48.0], p = 0.000 |
| makro priemer jazykov | | 62.8 | 61.1 |  | 68.3 |  | 71.5 |  | 64.8 |  | 69.1 |  | 76.1 |  | 77.7 |  | 88.4 |  | 89.6 |  |

- destilácia, riešenie (M+hlas − B1+deb), všetky otázky: +7.4 p. b. [+2.4, +12.1], p = 0.005
- destilácia, písmená (Mp+deb − B1+deb), všetky otázky: -2.1 p. b. [-5.9, +1.8], p = 0.360
- riešenie oproti priamej odpovedi (M+hlas − Mp+deb), všetky otázky: +9.5 p. b. [+4.4, +14.5], p = 0.000

## silver_test

| skupina | n | E0 | E0+deb | Δ E0+deb | B1 | Δ B1 | B1+deb | Δ B1+deb | Mp | Δ Mp | Mp+deb | Δ Mp+deb | M | Δ M | M+hlas | Δ M+hlas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL | 800 | 57.2 (53.8–60.6) | 58.6 | +1.4 [-1.0, +3.8], p = 0.315 | 66.9 | +9.6 [+6.0, +13.1], p = 0.000 | 67.1 | +9.9 [+6.2, +13.5], p = 0.000 | 65.9 | +8.6 [+5.1, +12.1], p = 0.000 | 67.9 | +10.6 [+7.1, +14.1], p = 0.000 | 76.9 | +19.6 [+15.6, +23.4], p = 0.000 | 79.4 | +22.1 [+18.2, +25.9], p = 0.000 |
| arabic | 200 | 66.0 (59.2–72.2) | 67.5 | +1.5 [-3.0, +6.0], p = 0.664 | 70.0 | +4.0 [-2.5, +10.5], p = 0.291 | 69.0 | +3.0 [-3.5, +9.0], p = 0.441 | 71.5 | +5.5 [-1.0, +12.0], p = 0.126 | 71.5 | +5.5 [-0.5, +11.5], p = 0.108 | 78.0 | +12.0 [+5.0, +19.0], p = 0.001 | 80.0 | +14.0 [+7.0, +21.0], p = 0.000 |
| chinese | 200 | 52.0 (45.1–58.8) | 57.5 | +5.5 [+0.5, +10.5], p = 0.061 | 58.5 | +6.5 [+0.0, +13.5], p = 0.085 | 59.5 | +7.5 [+0.0, +14.5], p = 0.058 | 57.0 | +5.0 [-2.5, +12.0], p = 0.229 | 59.0 | +7.0 [+0.0, +14.0], p = 0.081 | 70.5 | +18.5 [+10.5, +26.5], p = 0.000 | 74.0 | +22.0 [+14.0, +30.0], p = 0.000 |
| english | 200 | 56.5 (49.6–63.2) | 57.0 | +0.5 [-4.0, +5.0], p = 1.000 | 67.5 | +11.0 [+4.0, +18.5], p = 0.005 | 66.5 | +10.0 [+3.0, +17.0], p = 0.010 | 63.5 | +7.0 [+0.0, +14.0], p = 0.076 | 67.5 | +11.0 [+4.0, +18.0], p = 0.003 | 73.5 | +17.0 [+9.5, +24.5], p = 0.000 | 77.0 | +20.5 [+13.0, +28.0], p = 0.000 |
| hindi | 200 | 54.5 (47.6–61.3) | 52.5 | -2.0 [-7.0, +3.0], p = 0.572 | 71.5 | +17.0 [+8.5, +25.5], p = 0.000 | 73.5 | +19.0 [+11.0, +27.0], p = 0.000 | 71.5 | +17.0 [+9.5, +24.5], p = 0.000 | 73.5 | +19.0 [+11.0, +27.0], p = 0.000 | 85.5 | +31.0 [+22.5, +39.0], p = 0.000 | 86.5 | +32.0 [+24.0, +39.5], p = 0.000 |
| makro priemer jazykov | | 57.2 | 58.6 |  | 66.9 |  | 67.1 |  | 65.9 |  | 67.9 |  | 76.9 |  | 79.4 |  |

- destilácia, riešenie (M+hlas − B1+deb), všetky otázky: +12.2 p. b. [+8.8, +15.8], p = 0.000
- destilácia, písmená (Mp+deb − B1+deb), všetky otázky: +0.8 p. b. [-1.8, +3.2], p = 0.627
- riešenie oproti priamej odpovedi (M+hlas − Mp+deb), všetky otázky: +11.5 p. b. [+8.2, +14.8], p = 0.000

## sk_fin_only

| skupina | n | E0 | E0+deb | Δ E0+deb | B1 | Δ B1 | B1+deb | Δ B1+deb | Mp | Δ Mp | Mp+deb | Δ Mp+deb | M | Δ M | M+hlas | Δ M+hlas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL | 209 | 56.9 (50.2–63.5) | 57.4 | +0.5 [-3.8, +4.8], p = 1.000 | 68.4 | +11.5 [+4.8, +18.2], p = 0.002 | 68.4 | +11.5 [+5.3, +17.7], p = 0.001 | 68.9 | +12.0 [+5.3, +19.1], p = 0.002 | 72.2 | +15.3 [+8.6, +22.0], p = 0.000 | 71.8 | +14.8 [+8.1, +21.5], p = 0.000 | 76.1 | +19.1 [+12.0, +26.3], p = 0.000 |
| slovak | 209 | 56.9 (50.2–63.5) | 57.4 | +0.5 [-3.8, +4.8], p = 1.000 | 68.4 | +11.5 [+4.8, +18.2], p = 0.002 | 68.4 | +11.5 [+5.3, +17.7], p = 0.001 | 68.9 | +12.0 [+5.3, +19.1], p = 0.002 | 72.2 | +15.3 [+8.6, +22.0], p = 0.000 | 71.8 | +14.8 [+8.1, +21.5], p = 0.000 | 76.1 | +19.1 [+12.0, +26.3], p = 0.000 |

- destilácia, riešenie (M+hlas − B1+deb), všetky otázky: +7.7 p. b. [+2.4, +12.9], p = 0.011
- destilácia, písmená (Mp+deb − B1+deb), všetky otázky: +3.8 p. b. [-0.5, +8.1], p = 0.152
- riešenie oproti priamej odpovedi (M+hlas − Mp+deb), všetky otázky: +3.8 p. b. [-1.4, +9.1], p = 0.200

## sk_test

| skupina | n | E0 | E0+deb | Δ E0+deb | B1 | Δ B1 | B1+deb | Δ B1+deb | Mp | Δ Mp | Mp+deb | Δ Mp+deb | M | Δ M | M+hlas | Δ M+hlas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL | 265 | 57.0 (51.0–62.8) | 58.1 | +1.1 [-3.0, +5.3], p = 0.720 | 67.9 | +10.9 [+4.5, +17.4], p = 0.001 | 69.8 | +12.8 [+6.8, +18.9], p = 0.000 | 69.4 | +12.5 [+6.0, +18.9], p = 0.000 | 73.2 | +16.2 [+9.8, +22.6], p = 0.000 | 71.3 | +14.3 [+7.9, +20.8], p = 0.000 | 76.6 | +19.6 [+13.2, +26.0], p = 0.000 |
| slovak | 265 | 57.0 (51.0–62.8) | 58.1 | +1.1 [-3.0, +5.3], p = 0.720 | 67.9 | +10.9 [+4.5, +17.4], p = 0.001 | 69.8 | +12.8 [+6.8, +18.9], p = 0.000 | 69.4 | +12.5 [+6.0, +18.9], p = 0.000 | 73.2 | +16.2 [+9.8, +22.6], p = 0.000 | 71.3 | +14.3 [+7.9, +20.8], p = 0.000 | 76.6 | +19.6 [+13.2, +26.0], p = 0.000 |

- destilácia, riešenie (M+hlas − B1+deb), všetky otázky: +6.8 p. b. [+1.9, +11.7], p = 0.013
- destilácia, písmená (Mp+deb − B1+deb), všetky otázky: +3.4 p. b. [-0.8, +7.9], p = 0.175
- riešenie oproti priamej odpovedi (M+hlas − Mp+deb), všetky otázky: +3.4 p. b. [-1.1, +7.9], p = 0.200

## Záložné čítanie písmena (riešenie bez „Answer: X“)

- dev_gold/B1: 0 z 1320 promptov
- dev_gold/M: 89 z 1320 promptov
- dev_gold/T: 320 z 1320 promptov
- silver_test/B1: 0 z 3111 promptov
- silver_test/M: 279 z 3111 promptov
- sk_test/B1: 0 z 1321 promptov
- sk_test/M: 15 z 1321 promptov

## Rozdelenie predpovedaných písmen (% odpovedí)

**dev_gold / arabic**: gold: A 12 B 44 C 33 D 10; E0: A 21 B 35 C 33 D 11; E0+deb: A 12 B 44 C 28 D 15; B1: A 16 B 44 C 30 D 9; B1+deb: A 14 B 43 C 33 D 9; Mp: A 20 B 36 C 34 D 10; Mp+deb: A 16 B 36 C 34 D 13; M: A 14 B 40 C 34 D 11; M+hlas: A 11 B 43 C 35 D 10; učiteľ: A 15 B 40 C 31 D 13; učiteľ+hlas: A 16 B 41 C 31 D 11

**dev_gold / chinese**: gold: A 25 B 24 C 28 D 21 E 1; E0: A 20 B 31 C 25 D 23 E 1; E0+deb: A 24 B 23 C 25 D 25 E 3; B1: A 23 B 23 C 27 D 27 E 1; B1+deb: A 23 B 23 C 24 D 30 E 1; Mp: A 28 B 25 C 18 D 28 E 0; Mp+deb: A 30 B 24 C 15 D 30 E 1; M: A 20 B 24 C 27 D 30 E 0; M+hlas: A 27 B 24 C 23 D 27 E 0; učiteľ: A 27 B 24 C 30 D 20 E 0; učiteľ+hlas: A 27 B 24 C 28 D 21 E 0

**dev_gold / english**: gold: A 26 B 24 C 27 D 21 E 1; E0: A 26 B 27 C 23 D 23 E 1; E0+deb: A 21 B 29 C 21 D 26 E 3; B1: A 27 B 27 C 24 D 20 E 1; B1+deb: A 24 B 29 C 19 D 27 E 1; Mp: A 23 B 27 C 20 D 29 E 1; Mp+deb: A 26 B 27 C 16 D 30 E 1; M: A 26 B 24 C 23 D 27 E 0; M+hlas: A 26 B 26 C 24 D 24 E 0; učiteľ: A 26 B 26 C 26 D 23 E 0; učiteľ+hlas: A 26 B 24 C 27 D 23 E 0

**dev_gold / hindi**: gold: A 15 B 36 C 39 D 10; E0: A 21 B 35 C 28 D 16; E0+deb: A 19 B 29 C 32 D 20; B1: A 22 B 39 C 28 D 11; B1+deb: A 22 B 35 C 30 D 13; Mp: A 22 B 32 C 32 D 14; Mp+deb: A 19 B 31 C 37 D 13; M: A 19 B 35 C 33 D 13; M+hlas: A 18 B 36 C 35 D 11; učiteľ: A 15 B 41 C 34 D 10; učiteľ+hlas: A 15 B 40 C 34 D 11

**silver_test / arabic**: gold: A 12 B 46 C 32 D 10; E0: A 20 B 40 C 28 D 12; E0+deb: A 16 B 42 C 29 D 14; B1: A 14 B 48 C 26 D 12; B1+deb: A 15 B 44 C 27 D 14; Mp: A 16 B 44 C 28 D 12; Mp+deb: A 14 B 44 C 29 D 12; M: A 18 B 42 C 27 D 13; M+hlas: A 15 B 44 C 28 D 12

**silver_test / chinese**: gold: A 26 B 25 C 26 D 20 E 2; E0: A 21 B 32 C 28 D 18 E 0; E0+deb: A 22 B 28 C 27 D 22 E 2; B1: A 22 B 26 C 30 D 21 E 0; B1+deb: A 21 B 25 C 30 D 24 E 1; Mp: A 24 B 24 C 28 D 23 E 0; Mp+deb: A 22 B 24 C 28 D 25 E 1; M: A 22 B 26 C 25 D 24 E 2; M+hlas: A 22 B 26 C 28 D 24 E 1

**silver_test / english**: gold: A 26 B 25 C 27 D 20 E 2; E0: A 22 B 35 C 26 D 17 E 0; E0+deb: A 21 B 28 C 28 D 24 E 0; B1: A 24 B 25 C 28 D 22 E 1; B1+deb: A 20 B 28 C 30 D 22 E 1; Mp: A 22 B 26 C 28 D 22 E 2; Mp+deb: A 22 B 26 C 30 D 22 E 1; M: A 20 B 28 C 26 D 24 E 1; M+hlas: A 22 B 27 C 26 D 24 E 2

**silver_test / hindi**: gold: A 16 B 34 C 40 D 10; E0: A 22 B 27 C 29 D 22; E0+deb: A 22 B 28 C 28 D 22; B1: A 21 B 30 C 33 D 16; B1+deb: A 20 B 35 C 33 D 12; Mp: A 22 B 32 C 30 D 16; Mp+deb: A 20 B 34 C 32 D 14; M: A 18 B 33 C 36 D 13; M+hlas: A 18 B 32 C 38 D 12
