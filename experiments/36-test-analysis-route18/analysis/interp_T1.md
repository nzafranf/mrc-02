# 36 · interpretability of the span-extraction model (written by interp_analysis.py) · culture = curated tiers T1 (65 words, work/culture_core.json)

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
| all | 1935 | 0.192 | 0.0067 | 0.0103 | 0.0095 | 0.65 |
| IDK-MRC passages | 838 | 0.191 | 0.0110 | 0.0141 | 0.0135 | 0.78 |
| student passages | 1097 | 0.192 | 0.0065 | 0.0074 | 0.0064 | 0.88 |

Inside the gold span vs outside (answerable questions whose gold text is found in the passage), mean per-word share:

| segment | culture inside | content inside | culture outside | content outside |
|---|---|---|---|---|
| IDK-MRC passages | 0.0352 | 0.0244 | 0.0078 | 0.0098 |
| student passages | 0.0122 | 0.0165 | 0.0074 | 0.0062 |

## 3. Logit lens (seed 13): where the gold boundary emerges

Span head applied to every layer's hidden states (layer 0 = embeddings, 24 = final). Mean softmax probability of the gold start token over the window's passage tokens, answerable questions whose gold text is found in the passage.

| segment | answer has culture word | n | L0 | L4 | L8 | L12 | L16 | L18 | L20 | L22 | L23 | L24 | commit layer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IDK-MRC | no | 586 | 0.013 | 0.013 | 0.013 | 0.014 | 0.015 | 0.023 | 0.062 | 0.463 | 0.629 | 0.731 | 19.5 |
| IDK-MRC | yes | 2 | 0.011 | 0.007 | 0.009 | 0.008 | 0.010 | 0.014 | 0.032 | 0.241 | 0.466 | 0.504 | 20.0 |
| student | no | 912 | 0.006 | 0.006 | 0.007 | 0.007 | 0.007 | 0.009 | 0.017 | 0.123 | 0.224 | 0.381 | 21.3 |
| student | yes | 23 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.007 | 0.012 | 0.046 | 0.083 | 0.146 | 22.3 |

Same for the gold end token:

| segment | culture | L0 | L4 | L8 | L12 | L16 | L18 | L20 | L22 | L23 | L24 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IDK-MRC | no | 0.010 | 0.010 | 0.011 | 0.013 | 0.017 | 0.030 | 0.110 | 0.558 | 0.652 | 0.747 |
| IDK-MRC | yes | 0.005 | 0.005 | 0.008 | 0.009 | 0.010 | 0.014 | 0.063 | 0.487 | 0.595 | 0.748 |
| student | no | 0.006 | 0.006 | 0.006 | 0.007 | 0.008 | 0.010 | 0.024 | 0.158 | 0.247 | 0.419 |
| student | yes | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 | 0.008 | 0.017 | 0.093 | 0.167 | 0.349 |

Commit layer = first layer from which the start argmax equals the final layer's and stays fixed.

## 4. Final-layer probability of the exact gold span, per seed

P(start = gold start) × P(end = gold end) within seed 13's best window; gap = culture − other with 95% CI.

| segment | seed | culture | other | gap [95% CI] |
|---|---|---|---|---|
| student | 13 | 0.102 | 0.290 | -0.187 [-0.278, -0.067] |
| student | 42 | 0.142 | 0.278 | -0.136 [-0.250, +0.001] |
| student | 87 | 0.154 | 0.267 | -0.113 [-0.217, +0.005] |
| IDK-MRC | 13 | 0.502 | 0.635 | -0.134 [-0.654, +0.387] |
| IDK-MRC | 42 | 0.501 | 0.631 | -0.130 [-0.650, +0.389] |
| IDK-MRC | 87 | 0.514 | 0.630 | -0.116 [-0.624, +0.391] |

## 5. Length check

Answers with a culture-salient word are longer, so section 4 is partly a length effect. Seed 13, exact gold-span probability by gold length in words:

| segment | mean words: culture / other | length | culture: n, p | other: n, p | gap |
|---|---|---|---|---|---|
| student | 3.4 / 3.3 | 1 | 3, 0.020 | 222, 0.331 | -0.311 |
| student | 3.4 / 3.3 | 2-3 | 15, 0.146 | 449, 0.278 | -0.132 |
| student | 3.4 / 3.3 | 4-6 | 3, 0.007 | 143, 0.285 | -0.278 |
| student | 3.4 / 3.3 | 7+ | 2, 0.042 | 98, 0.255 | -0.213 |
| IDK-MRC | 13.0 / 5.2 | 7+ | 2, 0.502 | 131, 0.503 | -0.001 |
