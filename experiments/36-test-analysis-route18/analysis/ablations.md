# 36 ablations: components of 18_route on the test gold (written by ablate.py)

1935 questions; Δ = variant − 18_route in points, 95% CI from 10000 passage-clustered paired resamples. Configurations fit on validation exactly as in the original stages; gold used only to score (C3 is an oracle bound).

| id | variant | EM | F1 | score | IDK-MRC | mahasiswa | Δ [95% CI] | changed |
|---|---|---|---|---|---|---|---|---|
| full | 18_route as submitted | 77.16 | 87.18 | 82.17 | 79.64 | 84.10 | – | 0 |
| A1 | Pembaca: seed 13 saja (pipeline penuh, ambang dan pemilih di-fit ulang di val) | 76.95 | 87.07 | 82.01 | 79.66 | 83.81 | -0.16 [-0.88, +0.55] | 89 |
| A2 | Pembaca: seed 42 saja | 76.95 | 86.71 | 81.83 | 78.74 | 84.19 | -0.34 [-0.89, +0.19] | 58 |
| A3 | Pembaca: seed 87 saja | 77.78 | 87.37 | 82.57 | 80.49 | 84.16 | +0.40 [-0.22, +1.05] | 89 |
| A4 | Satu ambang (val_tune) untuk kedua segmen | 77.16 | 87.17 | 82.17 | 79.64 | 84.09 | -0.01 [-0.02, +0.00] | 2 |
| B1 | Tanpa Gemma di passage mahasiswa (pembaca) | 53.02 | 62.29 | 57.66 | 79.64 | 40.86 | -24.51 [-26.79, -22.33] | 653 |
| B2 | Tanpa grounding: jawaban mentah Gemma | 77.21 | 87.20 | 82.20 | 79.72 | 84.10 | +0.03 [-0.00, +0.10] | 17 |
| B3 | Tanpa fallback pembaca bila grounding gagal (jawab kosong) | 77.16 | 87.17 | 82.17 | 79.64 | 84.09 | -0.01 [-0.02, +0.00] | 2 |
| C1 | IDK-MRC: selalu pembaca (tanpa pemilih) | 76.85 | 86.26 | 81.55 | 78.21 | 84.10 | -0.62 [-1.40, +0.15] | 99 |
| C2 | IDK-MRC: selalu Gemma (tanpa pemilih) | 76.80 | 86.68 | 81.74 | 78.65 | 84.10 | -0.43 [-1.37, +0.61] | 98 |
| C3 | IDK-MRC: pemilih oracle (batas atas, memakai gold) | 80.05 | 89.79 | 84.92 | 85.99 | 84.10 | +2.75 [+1.92, +3.72] | 71 |
| D1 | Tanpa trim sama sekali | 76.74 | 87.04 | 81.89 | 79.55 | 83.69 | -0.28 [-0.72, +0.15] | 62 |
| D2 | Trim tanpa containment (tau) | 76.85 | 87.13 | 81.99 | 79.64 | 83.79 | -0.18 [-0.50, +0.13] | 32 |
| D-cite | Trim tanpa aturan 'cite' | 77.16 | 87.18 | 82.17 | 79.64 | 84.10 | +0.00 [+0.00, +0.00] | 0 |
| D-paren | Trim tanpa aturan 'paren' | 77.11 | 87.18 | 82.14 | 79.57 | 84.10 | -0.03 [-0.10, +0.01] | 6 |
| D-lead | Trim tanpa aturan 'lead' | 77.31 | 87.20 | 82.25 | 79.56 | 84.32 | +0.08 [-0.11, +0.28] | 13 |
| D3 | Trim + aturan 'list' (ditolak di val) | 76.90 | 86.84 | 81.87 | 79.57 | 83.63 | -0.30 [-0.56, -0.07] | 23 |
| R13 | Pembaca saja, seed 13, ambang per segmen | 52.56 | 61.19 | 56.87 | 78.13 | 40.63 | -25.30 [-27.78, -22.86] | 797 |
| R42 | Pembaca saja, seed 42, ambang per segmen | 50.70 | 59.12 | 54.91 | 77.17 | 37.90 | -27.26 [-29.78, -24.87] | 810 |
| R87 | Pembaca saja, seed 87, ambang per segmen | 51.47 | 60.95 | 56.21 | 77.97 | 39.59 | -25.96 [-28.40, -23.56] | 824 |
| R3 | Pembaca saja, ensemble 3 seed, ambang per segmen (= 11_ens_seg) | 52.71 | 61.36 | 57.04 | 78.21 | 40.86 | -25.13 [-27.50, -22.78] | 752 |
| R3g | Pembaca saja, ensemble 3 seed, satu ambang | 50.18 | 56.64 | 53.41 | 78.21 | 34.47 | -28.76 [-31.24, -26.26] | 803 |
