# 36 · culture-salient tokens (written by culture_tokens.py)

Analysis only, not a submission. Test gold is read for analysis only; no model is trained or selected.

## 1. Lexicon

Student passages: 984 unique (val + test, ShiftDev excluded), 117976 words. IDK-MRC passages (train): 2633 unique, 206130 words. Weighted log-odds with an informative Dirichlet prior (pooled counts × 0.01). Culture-salient: z ≥ 3.0, in ≥ 3 student passages, not a function word, longer than 2 characters: **546 words**. This is a lexical proxy: it marks what distinguishes the student passages from Wikipedia-style IDK-MRC passages, which is mostly cultural topic vocabulary but also includes register (procedural, descriptive words).

Top 80 by z (z, student count, IDK-MRC count):

adat (13.6; 242/24), desa (13.4; 300/125), warga (11.9; 187/44), kayu (11.8; 178/33), tradisi (11.6; 179/43), sedangkan (11.1; 213/92), rumah (11.1; 235/115), hari (11.1; 302/186), upacara (10.9; 152/30), tradisional (10.5; 151/42), kelompok (10.4; 237/133), ikan (9.6; 121/29), pasar (9.5; 125/36), kampung (9.4; 112/17), kain (9.4; 157/5), kawasan (8.4; 137/68), sementara (8.3; 162/96), ayam (8.3; 89/20), membawa (8.2; 92/25), hasil (8.0; 144/83), daun (8.0; 87/24), perahu (7.9; 82/9), pukul (7.9; 91/29), nasi (7.9; 81/18), khas (7.8; 108/48), sebelum (7.8; 214/165), pak (7.8; 114/3), ruang (7.7; 102/44), motif (7.7; 83/6), panitia (7.7; 75/10), kini (7.7; 117/60), festival (7.6; 79/21), peserta (7.6; 76/8), acara (7.6; 104/48), pagi (7.6; 74/16), daging (7.5; 71/11), memakai (7.3; 68/14), malam (7.2; 88/37), makan (7.2; 69/17), sapi (7.2; 67/7), pesisir (7.1; 71/21), puluh (7.1; 91/42), menuju (7.0; 76/28), benang (7.0; 65/6), tetap (6.9; 133/89), milik (6.9; 93/46), air (6.9; 196/163), bali (6.9; 80/33), ritual (6.8; 62/6), petani (6.8; 64/18), tanpa (6.8; 106/62), jakarta (6.7; 148/110), jam (6.7; 87/43), dusun (6.7; 57/8), tim (6.7; 109/67), mencatat (6.6; 57/12), padi (6.6; 57/6), warna (6.5; 90/49), kopi (6.4; 86/46), pengunjung (6.4; 52/10), budaya (6.4; 127/92), sore (6.4; 54/5), jalur (6.4; 87/48), menjelang (6.3; 51/9), batik (6.3; 51/7), meminta (6.3; 63/24), bumbu (6.3; 51/6), menyiapkan (6.3; 55/4), kering (6.3; 53/14), rasa (6.2; 73/35), goreng (6.2; 55/17), merah (6.2; 95/59), panen (6.2; 49/6), melalui (6.2; 176/155), tempe (6.2; 48/8), setempat (6.2; 71/34), muda (6.1; 91/56), lokal (6.1; 71/35), pekan (6.1; 48/5), pertunjukan (6.0; 52/16)

Top 40 by TF-IDF over student passages (for comparison): desa, adat, hari, kelompok, rumah, indonesia, kain, kayu, kabupaten, warga, setelah, tradisi, tahun, air, sedangkan, upacara, sebelum, anak, kepada, waktu, menggunakan, ikan, tradisional, pak, jakarta, jawa, bersama, pasar, baru, bulan, melalui, sementara, sejak, kawasan, kedua, bernama, hasil, bagian, kampung, kota. Overlap of TF-IDF top 100 with the lexicon: 75.

## 2. Encoder view: XLM-R sentencepiece fertility

Pieces per word, frequency-matched by how often the word occurs in the IDK-MRC training passages (the span-extraction model's fine-tuning data).

| train-corpus count | culture-salient: n | pieces/word | other content words: n | pieces/word | IDK-salient: n | pieces/word |
|---|---|---|---|---|---|---|
| [0, 1) | 7 | 2.00 | 6772 | 2.36 | 0 | - |
| [1, 5) | 156 | 1.70 | 19909 | 2.36 | 0 | - |
| [5, 20) | 229 | 1.34 | 3347 | 1.82 | 0 | - |
| [20, 100) | 129 | 1.09 | 821 | 1.33 | 127 | 1.35 |
| [100, ∞) | 25 | 1.04 | 65 | 1.03 | 100 | 1.20 |

## 3. Behaviour on test

Answerable-gold questions only. Span-extraction model = its top span without the abstain threshold.

**student passages, gold answer contains a culture-salient word** (yes n = 401, no n = 536)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 42.57 | 32.7 | 49.26 | 43.7 | -6.69 [-12.47, -0.93] |
| Gemma (passage-matched) | 83.25 | 75.6 | 80.61 | 75.2 | +2.64 [-1.56, +6.88] |
| Pipeline 1 final | 82.45 | 74.3 | 82.09 | 77.4 | +0.36 [-3.84, +4.51] |

Span-extraction model confidence (p of best span): yes 0.314, no 0.377.

**student passages, question contains a culture-salient word** (yes n = 797, no n = 140)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 45.48 | 38.0 | 51.64 | 44.3 | -6.16 [-14.27, +2.08] |
| Gemma (passage-matched) | 82.85 | 76.5 | 75.43 | 68.6 | +7.42 [+0.92, +14.14] |
| Pipeline 1 final | 83.11 | 76.9 | 77.30 | 71.4 | +5.81 [-0.51, +12.37] |

Span-extraction model confidence (p of best span): yes 0.321, no 0.513.

**IDK-MRC passages, gold answer contains a culture-salient word** (yes n = 94, no n = 494)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 62.35 | 51.1 | 78.56 | 73.1 | -16.21 [-24.99, -7.66] |
| Gemma (passage-matched) | 60.76 | 46.8 | 69.61 | 61.5 | -8.85 [-17.32, -0.34] |
| Pipeline 1 final | 65.32 | 53.2 | 76.32 | 70.6 | -11.00 [-19.19, -2.51] |

Span-extraction model confidence (p of best span): yes 0.716, no 0.831.

**IDK-MRC passages, question contains a culture-salient word** (yes n = 76, no n = 512)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 80.42 | 75.0 | 75.31 | 68.8 | +5.11 [-3.31, +13.58] |
| Gemma (passage-matched) | 65.68 | 53.9 | 68.57 | 60.0 | -2.89 [-12.59, +5.98] |
| Pipeline 1 final | 81.50 | 75.0 | 73.53 | 66.8 | +7.97 [-0.38, +16.24] |

Span-extraction model confidence (p of best span): yes 0.752, no 0.822.

## 4. Which tokens do non-exact answers miss or add?

For non-exact, non-empty answers on answerable questions, against the closest gold answer.

| answer source | segment | non-exact answerable | culture share of all gold tokens | culture share of missed gold tokens | culture share of added tokens |
|---|---|---|---|---|---|
| span-extraction model (best span) | student | 572 | 21.8% (of 1970) | 21.8% (of 1167) | 22.9% (of 2179) |
| span-extraction model (best span) | IDK-MRC | 179 | 5.2% (of 1391) | 5.5% (of 764) | 2.5% (of 395) |
| Gemma (passage-matched) | student | 211 | 19.6% (of 812) | 14.6% (of 205) | 21.2% (of 608) |
| Gemma (passage-matched) | IDK-MRC | 190 | 5.7% (of 1174) | 4.9% (of 429) | 4.7% (of 425) |
| Pipeline 1 final | student | 206 | 19.5% (of 867) | 14.0% (of 250) | 21.8% (of 592) |
| Pipeline 1 final | IDK-MRC | 162 | 5.1% (of 1231) | 4.9% (of 570) | 4.2% (of 359) |
