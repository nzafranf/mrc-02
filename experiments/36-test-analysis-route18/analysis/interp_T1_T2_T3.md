# 36 · interpretability of the span-extraction model (written by interp_analysis.py) · culture = curated tiers T1_T2_T3 (143 words, work/culture_core.json)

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
| all | 1935 | 0.192 | 0.0078 | 0.0103 | 0.0095 | 0.76 |
| IDK-MRC passages | 838 | 0.191 | 0.0107 | 0.0141 | 0.0135 | 0.76 |
| student passages | 1097 | 0.192 | 0.0073 | 0.0073 | 0.0064 | 1.00 |

Inside the gold span vs outside (answerable questions whose gold text is found in the passage), mean per-word share:

| segment | culture inside | content inside | culture outside | content outside |
|---|---|---|---|---|
| IDK-MRC passages | 0.0147 | 0.0245 | 0.0086 | 0.0098 |
| student passages | 0.0123 | 0.0166 | 0.0067 | 0.0062 |

## 3. Logit lens (seed 13): where the gold boundary emerges

Span head applied to every layer's hidden states (layer 0 = embeddings, 24 = final). Mean softmax probability of the gold start token over the window's passage tokens, answerable questions whose gold text is found in the passage.

| segment | answer has culture word | n | L0 | L4 | L8 | L12 | L16 | L18 | L20 | L22 | L23 | L24 | commit layer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IDK-MRC | no | 574 | 0.013 | 0.013 | 0.013 | 0.014 | 0.015 | 0.023 | 0.062 | 0.468 | 0.635 | 0.737 | 19.4 |
| IDK-MRC | yes | 14 | 0.017 | 0.014 | 0.014 | 0.013 | 0.016 | 0.018 | 0.041 | 0.244 | 0.382 | 0.454 | 20.5 |
| student | no | 864 | 0.006 | 0.006 | 0.007 | 0.007 | 0.007 | 0.009 | 0.017 | 0.126 | 0.229 | 0.387 | 21.3 |
| student | yes | 71 | 0.006 | 0.006 | 0.006 | 0.006 | 0.006 | 0.007 | 0.013 | 0.066 | 0.123 | 0.234 | 22.0 |

Same for the gold end token:

| segment | culture | L0 | L4 | L8 | L12 | L16 | L18 | L20 | L22 | L23 | L24 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IDK-MRC | no | 0.010 | 0.010 | 0.011 | 0.013 | 0.018 | 0.030 | 0.112 | 0.562 | 0.656 | 0.750 |
| IDK-MRC | yes | 0.010 | 0.010 | 0.012 | 0.012 | 0.012 | 0.017 | 0.053 | 0.390 | 0.491 | 0.610 |
| student | no | 0.006 | 0.006 | 0.006 | 0.007 | 0.008 | 0.011 | 0.025 | 0.159 | 0.249 | 0.422 |
| student | yes | 0.005 | 0.006 | 0.006 | 0.007 | 0.007 | 0.009 | 0.018 | 0.124 | 0.198 | 0.361 |

Commit layer = first layer from which the start argmax equals the final layer's and stays fixed.

## 4. Final-layer probability of the exact gold span, per seed

P(start = gold start) × P(end = gold end) within seed 13's best window; gap = culture − other with 95% CI.

| segment | seed | culture | other | gap [95% CI] |
|---|---|---|---|---|
| student | 13 | 0.157 | 0.296 | -0.138 [-0.211, -0.058] |
| student | 42 | 0.168 | 0.284 | -0.116 [-0.196, -0.027] |
| student | 87 | 0.183 | 0.271 | -0.088 [-0.164, -0.005] |
| IDK-MRC | 13 | 0.367 | 0.641 | -0.274 [-0.491, -0.047] |
| IDK-MRC | 42 | 0.448 | 0.635 | -0.188 [-0.428, +0.061] |
| IDK-MRC | 87 | 0.529 | 0.632 | -0.103 [-0.334, +0.122] |

## 5. Length check

Answers with a culture-salient word are longer, so section 4 is partly a length effect. Seed 13, exact gold-span probability by gold length in words:

| segment | mean words: culture / other | length | culture: n, p | other: n, p | gap |
|---|---|---|---|---|---|
| student | 4.4 / 3.2 | 1 | 7, 0.227 | 218, 0.330 | -0.103 |
| student | 4.4 / 3.2 | 2-3 | 35, 0.215 | 429, 0.279 | -0.063 |
| student | 4.4 / 3.2 | 4-6 | 15, 0.091 | 131, 0.301 | -0.210 |
| student | 4.4 / 3.2 | 7+ | 14, 0.049 | 86, 0.284 | -0.235 |
| IDK-MRC | 18.5 / 4.9 | 2-3 | 1, 0.000 | 219, 0.748 | -0.748 |
| IDK-MRC | 18.5 / 4.9 | 4-6 | 2, 0.499 | 76, 0.545 | -0.046 |
| IDK-MRC | 18.5 / 4.9 | 7+ | 11, 0.376 | 122, 0.514 | -0.138 |
