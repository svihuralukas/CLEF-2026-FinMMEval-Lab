# Etapa 2, fáza 2 – druhý seed (2027) pre B1 a M

Seed 1 = 2026 (hlavný beh), seed 2 = 2027. Rovnaké dáta, nastavenia a vyhodnotenie; slovenské riešenia učiteľa pre M sa vygenerovali znova. Δ = M+hlas − B1+deb v p. b., v zátvorke párový bootstrap 95 % interval, McNemar p.

## dev_gold

| seed | B1+deb | M+hlas | Δ | p |
|---|---:|---:|---:|---:|
| seed 1 | 71.6 | 79.0 | +7.4 [+2.4, +12.1] | 0.005 |
| seed 2 | 73.4 | 79.3 | +5.9 [+0.9, +10.9] | 0.027 |

Priemerný Δ cez dva seedy: +6.7 p. b.

- B1_deb vs B1_s2_deb: rovnaká odpoveď 88.2 %, presnosť 71.6 vs 73.4
- M_vote vs M_s2_vote: rovnaká odpoveď 82.5 %, presnosť 79.0 vs 79.3
- B1 vs B1_s2: rovnaká odpoveď 85.8 %, presnosť 68.3 vs 69.2
- M vs M_s2: rovnaká odpoveď 79.6 %, presnosť 77.2 vs 76.0

## silver_test

| seed | B1+deb | M+hlas | Δ | p |
|---|---:|---:|---:|---:|
| seed 1 | 67.1 | 79.4 | +12.2 [+8.8, +15.8] | 0.000 |
| seed 2 | 66.4 | 78.2 | +11.9 [+8.6, +15.1] | 0.000 |

Priemerný Δ cez dva seedy: +12.1 p. b.

- B1_deb vs B1_s2_deb: rovnaká odpoveď 87.4 %, presnosť 67.1 vs 66.4
- M_vote vs M_s2_vote: rovnaká odpoveď 83.6 %, presnosť 79.4 vs 78.2
- B1 vs B1_s2: rovnaká odpoveď 84.1 %, presnosť 66.9 vs 65.4
- M vs M_s2: rovnaká odpoveď 77.6 %, presnosť 76.9 vs 75.2

Časy (min): {'train_B1_s2': 68, 'train_M_s2': 164}