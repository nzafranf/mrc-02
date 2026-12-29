# 36 · culture-salient tokens (written by culture_tokens.py)

Analysis only, not a submission. Test gold is read for analysis only; no model is trained or selected.

## 1. Lexicon: curated tiers T1 (65 words, from work/culture_core.json)

The z-based list described below was replaced by these words; ignore the z threshold line.


Student passages: 984 unique (val + test, ShiftDev excluded), 117976 words. IDK-MRC passages (train): 2633 unique, 206130 words. Weighted log-odds with an informative Dirichlet prior (pooled counts × 0.01). Culture-salient: z ≥ 3.0, in ≥ 3 student passages, not a function word, longer than 2 characters: **65 words**. This is a lexical proxy: it marks what distinguishes the student passages from Wikipedia-style IDK-MRC passages, which is mostly cultural topic vocabulary but also includes register (procedural, descriptive words).

Top 80 by z (z, student count, IDK-MRC count):

batik (6.3; 51/7), tempe (6.2; 48/8), tenun (5.5; 42/3), sate (5.2; 46/20), gamelan (4.4; 26/7), mbah (4.3; 25/2), angklung (4.2; 32/1), sambal (3.7; 18/2), pura (3.5; 16/3), pacu (3.2; 15/1), rendang (3.2; 38/0), noken (3.1; 36/0), tabuik (3.0; 35/0), dalang (2.9; 11/2), kenduri (2.9; 11/1), subak (2.7; 27/0), santri (2.6; 9/1), songket (2.5; 24/0), pempek (2.5; 24/0), gotong (2.5; 8/1), sasi (2.4; 22/0), ngaben (2.4; 21/0), sesaji (2.3; 7/1), ulos (2.2; 19/0), pinisi (2.2; 18/0), coto (2.2; 6/1), apem (2.1; 16/0), tifa (2.0; 15/0), nyale (1.9; 13/0), tumpeng (1.8; 12/0), tetua (1.8; 12/0), seren (1.8; 12/0), reog (1.7; 4/1), saron (1.7; 4/1), cakalang (1.7; 11/0), sedekah (1.7; 11/0), gulai (1.6; 10/0), begalan (1.5; 9/0), tongkonan (1.5; 9/0), fahombo (1.5; 9/0), uduk (1.5; 8/0), dugderan (1.5; 8/0), jenang (1.4; 7/0), cuko (1.4; 7/0), rokatenda (1.4; 7/0), pusaka (1.4; 7/0), ketupat (1.3; 6/0), ngarot (1.3; 6/0), ogoh (1.3; 6/0), jlamprang (1.3; 6/0), lebaran (1.3; 6/0), karawo (1.3; 6/0), dawet (1.2; 5/4), pasola (1.1; 5/0), hinggi (1.1; 5/0), pawang (1.0; 4/0), pepadun (1.0; 4/0), saniri (1.0; 4/0), tembang (1.0; 4/0), gending (1.0; 4/0), gandrung (1.0; 4/0), canting (0.9; 3/0), punakawan (0.9; 3/0), saibatin (0.9; 3/0), wastra (0.9; 3/0)

Top 40 by TF-IDF over student passages (for comparison): desa, adat, hari, kelompok, rumah, indonesia, kain, kayu, kabupaten, warga, setelah, tradisi, tahun, air, sedangkan, upacara, sebelum, anak, kepada, waktu, menggunakan, ikan, tradisional, pak, jakarta, jawa, bersama, pasar, baru, bulan, melalui, sementara, sejak, kawasan, kedua, bernama, hasil, bagian, kampung, kota. Overlap of TF-IDF top 100 with the lexicon: 0.

## 2. Encoder view: XLM-R sentencepiece fertility

Pieces per word, frequency-matched by how often the word occurs in the IDK-MRC training passages (the span-extraction model's fine-tuning data).

| train-corpus count | culture-salient: n | pieces/word | other content words: n | pieces/word | IDK-salient: n | pieces/word |
|---|---|---|---|---|---|---|
| [0, 1) | 46 | 2.11 | 6733 | 2.36 | 0 | - |
| [1, 5) | 15 | 2.00 | 20050 | 2.35 | 0 | - |
| [5, 20) | 3 | 1.67 | 3573 | 1.79 | 0 | - |
| [20, 100) | 1 | 2.00 | 949 | 1.30 | 127 | 1.35 |
| [100, ∞) | 0 | - | 90 | 1.03 | 100 | 1.20 |

## 3. Behaviour on test

Answerable-gold questions only. Span-extraction model = its top span without the abstain threshold.

**student passages, gold answer contains a culture-salient word** (yes n = 24, no n = 913)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 34.69 | 20.8 | 46.71 | 39.4 | -12.02 [-26.11, +3.33] |
| Gemma (passage-matched) | 77.32 | 70.8 | 81.86 | 75.5 | -4.54 [-20.08, +9.59] |
| Pipeline 1 final | 74.64 | 66.7 | 82.44 | 76.3 | -7.80 [-22.86, +6.25] |

Span-extraction model confidence (p of best span): yes 0.278, no 0.352.

**student passages, question contains a culture-salient word** (yes n = 105, no n = 832)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 47.29 | 37.1 | 46.29 | 39.2 | +1.01 [-7.47, +9.44] |
| Gemma (passage-matched) | 80.89 | 73.3 | 81.85 | 75.6 | -0.96 [-7.64, +5.60] |
| Pipeline 1 final | 82.26 | 75.2 | 82.24 | 76.2 | +0.02 [-6.46, +6.21] |

Span-extraction model confidence (p of best span): yes 0.390, no 0.345.

**IDK-MRC passages, gold answer contains a culture-salient word** (yes n = 2, no n = 586)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 74.07 | 50.0 | 75.98 | 69.6 | -1.90 [-30.04, +25.98] |
| Gemma (passage-matched) | 100.00 | 100.0 | 68.09 | 59.0 | +31.91 [+28.77, +35.11] |
| Pipeline 1 final | 74.07 | 50.0 | 74.56 | 67.9 | -0.49 [-28.34, +27.36] |

Span-extraction model confidence (p of best span): yes 0.902, no 0.812.

**IDK-MRC passages, question contains a culture-salient word** (yes n = 3, no n = 585)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 81.82 | 66.7 | 75.94 | 69.6 | +5.88 [-29.96, +26.15] |
| Gemma (passage-matched) | 81.82 | 66.7 | 68.12 | 59.1 | +13.69 [-21.87, +34.26] |
| Pipeline 1 final | 81.82 | 66.7 | 74.52 | 67.9 | +7.30 [-27.58, +27.62] |

Span-extraction model confidence (p of best span): yes 0.695, no 0.813.

## 4. Which tokens do non-exact answers miss or add?

For non-exact, non-empty answers on answerable questions, against the closest gold answer.

| answer source | segment | non-exact answerable | culture share of all gold tokens | culture share of missed gold tokens | culture share of added tokens |
|---|---|---|---|---|---|
| span-extraction model (best span) | student | 572 | 1.0% (of 1970) | 0.6% (of 1167) | 0.7% (of 2179) |
| span-extraction model (best span) | IDK-MRC | 179 | 0.1% (of 1391) | 0.0% (of 764) | 0.0% (of 395) |
| Gemma (passage-matched) | student | 211 | 0.9% (of 812) | 1.5% (of 205) | 0.3% (of 608) |
| Gemma (passage-matched) | IDK-MRC | 190 | 0.0% (of 1174) | 0.0% (of 429) | 0.0% (of 425) |
| Pipeline 1 final | student | 206 | 0.9% (of 867) | 1.2% (of 250) | 0.3% (of 592) |
| Pipeline 1 final | IDK-MRC | 162 | 0.1% (of 1231) | 0.0% (of 570) | 0.0% (of 359) |
