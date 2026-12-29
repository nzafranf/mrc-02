# 36 · interpretability of the span-extraction model (written by interp_analysis.py) · culture = curated tiers T1_T3 (89 words, work/culture_core.json)

Analysis only, not a submission. Kaggle kernel `pbm-mrc-36-interp` (inference only, no gold on Kaggle); test gold and the culture-salient lexicon (`culture_tokens.md`) joined locally.

## 1. Re-decode check

| seed | compared | top span identical to experiment 09 |
|---|---|---|
| 13 | 1935 | 1932 (99.8%) |
| 42 | 1935 | 1928 (99.6%) |
| 87 | 1935 | 1926 (99.5%) |

## 2. Integrated gradients (seed 13, best window)

Attribution of (start logit + end logit) of the model's chosen span to each word, 16-step integrated gradients from a `<pad>` baseline. Shares are of the absolute attribution in the window; per-word = share divided by the number of such words, averaged over questions.

| segment | n | question share | passage culture-salient: per word | passage other content: per word | function words: per word | culture / content ratio |
|---|---|---|---|---|---|---|
| all | 1935 | 0.192 | 0.0086 | 0.0103 | 0.0095 | 0.84 |
| IDK-MRC passages | 838 | 0.191 | 0.0158 | 0.0141 | 0.0135 | 1.12 |
| student passages | 1097 | 0.192 | 0.0081 | 0.0073 | 0.0064 | 1.11 |

Inside the gold span vs outside (answerable questions whose gold text is found in the passage), mean per-word share:

| segment | culture inside | content inside | culture outside | content outside |
|---|---|---|---|---|
| IDK-MRC passages | 0.0192 | 0.0244 | 0.0098 | 0.0098 |
| student passages | 0.0147 | 0.0165 | 0.0080 | 0.0062 |

## 3. Logit lens (seed 13): where the gold boundary emerges

Span head applied to every layer's hidden states (layer 0 = embeddings, 24 = final). Mean softmax probability of the gold start token over the window's passage tokens, answerable questions whose gold text is found in the passage.

| segment | answer has culture word | n | L0 | L4 | L8 | L12 | L16 | L18 | L20 | L22 | L23 | L24 | commit layer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IDK-MRC | no | 584 | 0.013 | 0.013 | 0.013 | 0.014 | 0.015 | 0.023 | 0.062 | 0.464 | 0.630 | 0.732 | 19.5 |
| IDK-MRC | yes | 4 | 0.010 | 0.010 | 0.010 | 0.008 | 0.011 | 0.015 | 0.043 | 0.251 | 0.429 | 0.485 | 20.0 |
| student | no | 900 | 0.006 | 0.006 | 0.007 | 0.007 | 0.007 | 0.009 | 0.017 | 0.123 | 0.223 | 0.379 | 21.3 |
| student | yes | 35 | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 | 0.007 | 0.013 | 0.079 | 0.155 | 0.267 | 22.1 |

Same for the gold end token:

| segment | culture | L0 | L4 | L8 | L12 | L16 | L18 | L20 | L22 | L23 | L24 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IDK-MRC | no | 0.010 | 0.010 | 0.011 | 0.013 | 0.017 | 0.030 | 0.111 | 0.559 | 0.653 | 0.748 |
| IDK-MRC | yes | 0.006 | 0.007 | 0.010 | 0.012 | 0.011 | 0.016 | 0.057 | 0.415 | 0.526 | 0.624 |
| student | no | 0.006 | 0.006 | 0.006 | 0.007 | 0.008 | 0.010 | 0.024 | 0.157 | 0.246 | 0.418 |
| student | yes | 0.006 | 0.006 | 0.006 | 0.007 | 0.007 | 0.009 | 0.021 | 0.140 | 0.220 | 0.398 |

Commit layer = first layer from which the start argmax equals the final layer's and stays fixed.

## 4. Final-layer probability of the exact gold span, per seed

P(start = gold start) × P(end = gold end) within seed 13's best window; gap = culture − other with 95% CI.

| segment | seed | culture | other | gap [95% CI] |
|---|---|---|---|---|
| student | 13 | 0.182 | 0.289 | -0.107 [-0.215, +0.018] |
| student | 42 | 0.231 | 0.277 | -0.046 [-0.166, +0.089] |
| student | 87 | 0.215 | 0.266 | -0.052 [-0.158, +0.070] |
| IDK-MRC | 13 | 0.457 | 0.636 | -0.179 [-0.640, +0.286] |
| IDK-MRC | 42 | 0.500 | 0.632 | -0.131 [-0.622, +0.359] |
| IDK-MRC | 87 | 0.650 | 0.630 | +0.020 [-0.398, +0.306] |

## 5. Length check

Answers with a culture-salient word are longer, so section 4 is partly a length effect. Seed 13, exact gold-span probability by gold length in words:

| segment | mean words: culture / other | length | culture: n, p | other: n, p | gap |
|---|---|---|---|---|---|
| student | 3.9 / 3.3 | 1 | 5, 0.212 | 220, 0.330 | -0.118 |
| student | 3.9 / 3.3 | 2-3 | 19, 0.212 | 445, 0.277 | -0.064 |
| student | 3.9 / 3.3 | 4-6 | 7, 0.155 | 139, 0.286 | -0.131 |
| student | 3.9 / 3.3 | 7+ | 4, 0.053 | 96, 0.259 | -0.206 |
| IDK-MRC | 13.5 / 5.2 | 4-6 | 1, 0.000 | 77, 0.551 | -0.551 |
| IDK-MRC | 13.5 / 5.2 | 7+ | 3, 0.609 | 130, 0.500 | +0.109 |
