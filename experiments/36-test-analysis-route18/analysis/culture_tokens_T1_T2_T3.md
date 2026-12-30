# 36 · culture-salient tokens (written by culture_tokens.py)

Analysis only, not a submission. Test gold is read for analysis only; no model is trained or selected.

## 1. Lexicon: curated tiers T1_T2_T3 (143 words, from work/culture_core.json)

The z-based list described below was replaced by these words; ignore the z threshold line.


Student passages: 984 unique (val + test, ShiftDev excluded), 117976 words. IDK-MRC passages (train): 2633 unique, 206130 words. Weighted log-odds with an informative Dirichlet prior (pooled counts × 0.01). Culture-salient: z ≥ 3.0, in ≥ 3 student passages, not a function word, longer than 2 characters: **143 words**. This is a lexical proxy: it marks what distinguishes the student passages from Wikipedia-style IDK-MRC passages, which is mostly cultural topic vocabulary but also includes register (procedural, descriptive words).

Top 80 by z (z, student count, IDK-MRC count):

adat (13.6; 242/24), tradisi (11.6; 179/43), upacara (10.9; 152/30), tradisional (10.5; 151/42), kain (9.4; 157/5), nasi (7.9; 81/18), khas (7.8; 108/48), motif (7.7; 83/6), bali (6.9; 80/33), ritual (6.8; 62/6), budaya (6.4; 127/92), batik (6.3; 51/7), bumbu (6.3; 51/6), tempe (6.2; 48/8), pertunjukan (6.0; 52/16), tari (6.0; 57/22), rempah (5.7; 43/11), tenun (5.5; 42/3), melambangkan (5.4; 37/6), warisan (5.3; 40/12), prosesi (5.3; 39/3), penari (5.3; 44/2), kuliner (5.2; 34/5), sate (5.2; 46/20), makanan (5.1; 78/55), dimasak (4.7; 33/2), lombok (4.6; 29/8), betawi (4.5; 28/2), sagu (4.4; 25/3), kesenian (4.4; 26/7), gamelan (4.4; 26/7), masakan (4.4; 24/4), perayaan (4.3; 28/10), mbah (4.3; 25/2), slamet (4.2; 23/3), angklung (4.2; 32/1), memasak (4.1; 22/2), doa (4.0; 20/3), tarian (3.9; 29/14), hidangan (3.9; 28/13), haji (3.9; 26/11), santan (3.8; 24/1), sambal (3.7; 18/2), diwariskan (3.7; 22/1), syukur (3.7; 21/1), kerajinan (3.6; 25/12), garuda (3.6; 21/8), pekalongan (3.6; 17/4), resep (3.5; 16/3), pura (3.5; 16/3), ketan (3.5; 16/3), ikat (3.5; 16/2), sikka (3.5; 16/2), pelestarian (3.5; 19/1), sakral (3.4; 15/2), anyaman (3.4; 17/1), banyuwangi (3.3; 15/4), ramadan (3.3; 15/4), ukiran (3.3; 16/1), lestari (3.3; 14/3), sumba (3.3; 14/3), sanggar (3.3; 41/0), prasasti (3.3; 27/17), lauk (3.2; 15/1), nias (3.2; 15/1), pacu (3.2; 15/1), perajin (3.2; 39/0), rendang (3.2; 38/0), pementasan (3.2; 14/1), pengajian (3.2; 14/1), pewarnaan (3.1; 13/3), jayapura (3.1; 13/3), leluhur (3.1; 26/17), noken (3.1; 36/0), tabuik (3.0; 35/0), instrumen (3.0; 15/6), temurun (3.0; 14/5), sriwijaya (3.0; 13/4), dalang (2.9; 11/2), kenduri (2.9; 11/1)

Top 40 by TF-IDF over student passages (for comparison): desa, adat, hari, kelompok, rumah, indonesia, kain, kayu, kabupaten, warga, setelah, tradisi, tahun, air, sedangkan, upacara, sebelum, anak, kepada, waktu, menggunakan, ikan, tradisional, pak, jakarta, jawa, bersama, pasar, baru, bulan, melalui, sementara, sejak, kawasan, kedua, bernama, hasil, bagian, kampung, kota. Overlap of TF-IDF top 100 with the lexicon: 10.

## 2. Encoder view: XLM-R sentencepiece fertility

Pieces per word, frequency-matched by how often the word occurs in the IDK-MRC training passages (the span-extraction model's fine-tuning data).

| train-corpus count | culture-salient: n | pieces/word | other content words: n | pieces/word | IDK-salient: n | pieces/word |
|---|---|---|---|---|---|---|
| [0, 1) | 56 | 2.09 | 6723 | 2.36 | 0 | - |
| [1, 5) | 52 | 2.12 | 20013 | 2.35 | 0 | - |
| [5, 20) | 25 | 1.88 | 3551 | 1.79 | 0 | - |
| [20, 100) | 10 | 1.10 | 940 | 1.30 | 127 | 1.35 |
| [100, ∞) | 0 | - | 90 | 1.03 | 100 | 1.20 |

## 3. Behaviour on test

Answerable-gold questions only. Span-extraction model = its top span without the abstain threshold.

**student passages, gold answer contains a culture-salient word** (yes n = 72, no n = 865)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 43.47 | 31.9 | 46.64 | 39.5 | -3.17 [-12.99, +6.82] |
| Gemma (passage-matched) | 79.75 | 72.2 | 81.91 | 75.6 | -2.16 [-10.34, +5.65] |
| Pipeline 1 final | 79.65 | 72.2 | 82.46 | 76.4 | -2.81 [-10.88, +4.99] |

Span-extraction model confidence (p of best span): yes 0.293, no 0.354.

**student passages, question contains a culture-salient word** (yes n = 276, no n = 661)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 47.29 | 39.5 | 46.02 | 38.7 | +1.27 [-5.03, +7.61] |
| Gemma (passage-matched) | 80.82 | 73.6 | 82.13 | 76.1 | -1.30 [-6.13, +3.31] |
| Pipeline 1 final | 82.08 | 75.4 | 82.31 | 76.4 | -0.24 [-4.86, +4.24] |

Span-extraction model confidence (p of best span): yes 0.348, no 0.350.

**IDK-MRC passages, gold answer contains a culture-salient word** (yes n = 14, no n = 574)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 62.67 | 50.0 | 76.29 | 70.0 | -13.63 [-34.72, +7.31] |
| Gemma (passage-matched) | 53.53 | 35.7 | 68.55 | 59.8 | -15.02 [-35.42, +4.72] |
| Pipeline 1 final | 61.53 | 50.0 | 74.88 | 68.3 | -13.34 [-35.94, +8.20] |

Span-extraction model confidence (p of best span): yes 0.700, no 0.815.

**IDK-MRC passages, question contains a culture-salient word** (yes n = 9, no n = 579)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 76.48 | 66.7 | 75.96 | 69.6 | +0.52 [-24.01, +21.09] |
| Gemma (passage-matched) | 69.07 | 55.6 | 68.18 | 59.2 | +0.89 [-23.61, +23.70] |
| Pipeline 1 final | 76.48 | 66.7 | 74.53 | 67.9 | +1.95 [-24.58, +23.06] |

Span-extraction model confidence (p of best span): yes 0.712, no 0.814.

## 4. Which tokens do non-exact answers miss or add?

For non-exact, non-empty answers on answerable questions, against the closest gold answer.

| answer source | segment | non-exact answerable | culture share of all gold tokens | culture share of missed gold tokens | culture share of added tokens |
|---|---|---|---|---|---|
| span-extraction model (best span) | student | 572 | 2.6% (of 1970) | 2.1% (of 1167) | 2.6% (of 2179) |
| span-extraction model (best span) | IDK-MRC | 179 | 0.6% (of 1391) | 0.4% (of 764) | 0.0% (of 395) |
| Gemma (passage-matched) | student | 211 | 2.7% (of 812) | 1.5% (of 205) | 2.5% (of 608) |
| Gemma (passage-matched) | IDK-MRC | 190 | 0.7% (of 1174) | 0.2% (of 429) | 0.2% (of 425) |
| Pipeline 1 final | student | 206 | 2.4% (of 867) | 1.2% (of 250) | 2.4% (of 592) |
| Pipeline 1 final | IDK-MRC | 162 | 0.5% (of 1231) | 0.2% (of 570) | 0.3% (of 359) |
