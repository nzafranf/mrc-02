# 36 · culture-salient tokens (written by culture_tokens.py)

Analysis only, not a submission. Test gold is read for analysis only; no model is trained or selected.

## 1. Lexicon: curated tiers T1_T3 (89 words, from work/culture_core.json)

The z-based list described below was replaced by these words; ignore the z threshold line.


Student passages: 984 unique (val + test, ShiftDev excluded), 117976 words. IDK-MRC passages (train): 2633 unique, 206130 words. Weighted log-odds with an informative Dirichlet prior (pooled counts × 0.01). Culture-salient: z ≥ 3.0, in ≥ 3 student passages, not a function word, longer than 2 characters: **89 words**. This is a lexical proxy: it marks what distinguishes the student passages from Wikipedia-style IDK-MRC passages, which is mostly cultural topic vocabulary but also includes register (procedural, descriptive words).

Top 80 by z (z, student count, IDK-MRC count):

bali (6.9; 80/33), batik (6.3; 51/7), tempe (6.2; 48/8), tenun (5.5; 42/3), sate (5.2; 46/20), lombok (4.6; 29/8), betawi (4.5; 28/2), gamelan (4.4; 26/7), mbah (4.3; 25/2), slamet (4.2; 23/3), angklung (4.2; 32/1), sambal (3.7; 18/2), pekalongan (3.6; 17/4), pura (3.5; 16/3), sikka (3.5; 16/2), banyuwangi (3.3; 15/4), sumba (3.3; 14/3), nias (3.2; 15/1), pacu (3.2; 15/1), rendang (3.2; 38/0), jayapura (3.1; 13/3), noken (3.1; 36/0), tabuik (3.0; 35/0), sriwijaya (3.0; 13/4), dalang (2.9; 11/2), kenduri (2.9; 11/1), gayo (2.8; 10/2), tasikmalaya (2.8; 10/1), subak (2.7; 27/0), santri (2.6; 9/1), pempek (2.5; 24/0), songket (2.5; 24/0), gotong (2.5; 8/1), banyumas (2.4; 8/2), sasi (2.4; 22/0), ngaben (2.4; 21/0), musi (2.3; 7/1), sesaji (2.3; 7/1), ulos (2.2; 19/0), pinisi (2.2; 18/0), coto (2.2; 6/1), apem (2.1; 16/0), sasak (2.0; 15/0), tifa (2.0; 15/0), nyale (1.9; 13/0), bajo (1.9; 13/0), seren (1.8; 12/0), tetua (1.8; 12/0), sentani (1.8; 12/0), tumpeng (1.8; 12/0), reog (1.7; 4/1), saron (1.7; 4/1), merapi (1.7; 11/0), wamena (1.7; 11/0), sedekah (1.7; 11/0), cakalang (1.7; 11/0), gulai (1.6; 10/0), fahombo (1.5; 9/0), begalan (1.5; 9/0), tongkonan (1.5; 9/0), bulukumba (1.5; 9/0), uduk (1.5; 8/0), dugderan (1.5; 8/0), tabanan (1.5; 8/0), osing (1.4; 3/1), rokatenda (1.4; 7/0), cuko (1.4; 7/0), jenang (1.4; 7/0), pusaka (1.4; 7/0), ende (1.4; 7/0), karawo (1.3; 6/0), lebaran (1.3; 6/0), ketupat (1.3; 6/0), jlamprang (1.3; 6/0), ogoh (1.3; 6/0), ngarot (1.3; 6/0), dawet (1.2; 5/4), hinggi (1.1; 5/0), pasola (1.1; 5/0), saniri (1.0; 4/0)

Top 40 by TF-IDF over student passages (for comparison): desa, adat, hari, kelompok, rumah, indonesia, kain, kayu, kabupaten, warga, setelah, tradisi, tahun, air, sedangkan, upacara, sebelum, anak, kepada, waktu, menggunakan, ikan, tradisional, pak, jakarta, jawa, bersama, pasar, baru, bulan, melalui, sementara, sejak, kawasan, kedua, bernama, hasil, bagian, kampung, kota. Overlap of TF-IDF top 100 with the lexicon: 1.

## 2. Encoder view: XLM-R sentencepiece fertility

Pieces per word, frequency-matched by how often the word occurs in the IDK-MRC training passages (the span-extraction model's fine-tuning data).

| train-corpus count | culture-salient: n | pieces/word | other content words: n | pieces/word | IDK-salient: n | pieces/word |
|---|---|---|---|---|---|---|
| [0, 1) | 54 | 2.07 | 6725 | 2.36 | 0 | - |
| [1, 5) | 29 | 2.21 | 20036 | 2.35 | 0 | - |
| [5, 20) | 4 | 1.75 | 3572 | 1.79 | 0 | - |
| [20, 100) | 2 | 1.50 | 948 | 1.30 | 127 | 1.35 |
| [100, ∞) | 0 | - | 90 | 1.03 | 100 | 1.20 |

## 3. Behaviour on test

Answerable-gold questions only. Span-extraction model = its top span without the abstain threshold.

**student passages, gold answer contains a culture-salient word** (yes n = 36, no n = 901)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 45.54 | 33.3 | 46.43 | 39.2 | -0.89 [-14.54, +12.85] |
| Gemma (passage-matched) | 80.02 | 75.0 | 81.81 | 75.4 | -1.79 [-14.72, +9.52] |
| Pipeline 1 final | 78.24 | 72.2 | 82.40 | 76.2 | -4.17 [-16.32, +7.51] |

Span-extraction model confidence (p of best span): yes 0.324, no 0.351.

**student passages, question contains a culture-salient word** (yes n = 127, no n = 810)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 48.53 | 39.4 | 46.06 | 38.9 | +2.46 [-5.50, +10.58] |
| Gemma (passage-matched) | 81.37 | 74.0 | 81.80 | 75.6 | -0.44 [-6.61, +5.71] |
| Pipeline 1 final | 83.02 | 76.4 | 82.12 | 76.0 | +0.91 [-5.27, +6.48] |

Span-extraction model confidence (p of best span): yes 0.407, no 0.341.

**IDK-MRC passages, gold answer contains a culture-salient word** (yes n = 4, no n = 584)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 73.40 | 50.0 | 75.99 | 69.7 | -2.59 [-29.49, +24.34] |
| Gemma (passage-matched) | 86.36 | 75.0 | 68.07 | 59.1 | +18.29 [-9.38, +34.19] |
| Pipeline 1 final | 73.40 | 50.0 | 74.57 | 68.0 | -1.17 [-28.08, +25.83] |

Span-extraction model confidence (p of best span): yes 0.773, no 0.813.

**IDK-MRC passages, question contains a culture-salient word** (yes n = 3, no n = 585)

| answer source | yes: score | yes: EM | no: score | no: EM | gap (yes − no) [95% CI] |
|---|---|---|---|---|---|
| span-extraction model (best span) | 81.82 | 66.7 | 75.94 | 69.6 | +5.88 [-29.75, +26.13] |
| Gemma (passage-matched) | 81.82 | 66.7 | 68.12 | 59.1 | +13.69 [-21.90, +34.28] |
| Pipeline 1 final | 81.82 | 66.7 | 74.52 | 67.9 | +7.30 [-28.38, +27.72] |

Span-extraction model confidence (p of best span): yes 0.695, no 0.813.

## 4. Which tokens do non-exact answers miss or add?

For non-exact, non-empty answers on answerable questions, against the closest gold answer.

| answer source | segment | non-exact answerable | culture share of all gold tokens | culture share of missed gold tokens | culture share of added tokens |
|---|---|---|---|---|---|
| span-extraction model (best span) | student | 572 | 1.2% (of 1970) | 0.8% (of 1167) | 0.8% (of 2179) |
| span-extraction model (best span) | IDK-MRC | 179 | 0.2% (of 1391) | 0.0% (of 764) | 0.0% (of 395) |
| Gemma (passage-matched) | student | 211 | 1.0% (of 812) | 1.5% (of 205) | 0.5% (of 608) |
| Gemma (passage-matched) | IDK-MRC | 190 | 0.2% (of 1174) | 0.0% (of 429) | 0.0% (of 425) |
| Pipeline 1 final | student | 206 | 1.0% (of 867) | 1.2% (of 250) | 0.5% (of 592) |
| Pipeline 1 final | IDK-MRC | 162 | 0.2% (of 1231) | 0.0% (of 570) | 0.0% (of 359) |
