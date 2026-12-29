# 36 · interpretability of the span-extraction model (written by interp_analysis.py)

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
| all | 1935 | 0.192 | 0.0084 | 0.0106 | 0.0095 | 0.79 |
| IDK-MRC passages | 838 | 0.191 | 0.0111 | 0.0144 | 0.0135 | 0.77 |
| student passages | 1097 | 0.192 | 0.0066 | 0.0077 | 0.0064 | 0.86 |

Inside the gold span vs outside (answerable questions whose gold text is found in the passage), mean per-word share:

| segment | culture inside | content inside | culture outside | content outside |
|---|---|---|---|---|
| IDK-MRC passages | 0.0203 | 0.0248 | 0.0083 | 0.0100 |
| student passages | 0.0130 | 0.0176 | 0.0058 | 0.0064 |

## 3. Logit lens (seed 13): where the gold boundary emerges

Span head applied to every layer's hidden states (layer 0 = embeddings, 24 = final). Mean softmax probability of the gold start token over the window's passage tokens, answerable questions whose gold text is found in the passage.

| segment | answer has culture word | n | L0 | L4 | L8 | L12 | L16 | L18 | L20 | L22 | L23 | L24 | commit layer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| IDK-MRC | no | 494 | 0.013 | 0.013 | 0.013 | 0.014 | 0.015 | 0.024 | 0.065 | 0.494 | 0.657 | 0.750 | 19.4 |
| IDK-MRC | yes | 94 | 0.014 | 0.013 | 0.013 | 0.013 | 0.014 | 0.018 | 0.046 | 0.298 | 0.480 | 0.630 | 20.1 |
| student | no | 535 | 0.006 | 0.006 | 0.007 | 0.007 | 0.007 | 0.009 | 0.018 | 0.142 | 0.254 | 0.416 | 21.2 |
| student | yes | 400 | 0.007 | 0.006 | 0.006 | 0.006 | 0.006 | 0.008 | 0.015 | 0.094 | 0.177 | 0.321 | 21.6 |

Same for the gold end token:

| segment | culture | L0 | L4 | L8 | L12 | L16 | L18 | L20 | L22 | L23 | L24 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IDK-MRC | no | 0.009 | 0.010 | 0.011 | 0.013 | 0.018 | 0.031 | 0.120 | 0.588 | 0.678 | 0.766 |
| IDK-MRC | yes | 0.010 | 0.010 | 0.011 | 0.013 | 0.015 | 0.020 | 0.059 | 0.401 | 0.513 | 0.644 |
| student | no | 0.006 | 0.006 | 0.006 | 0.007 | 0.008 | 0.011 | 0.027 | 0.174 | 0.267 | 0.444 |
| student | yes | 0.006 | 0.006 | 0.006 | 0.007 | 0.007 | 0.010 | 0.020 | 0.134 | 0.216 | 0.382 |

Commit layer = first layer from which the start argmax equals the final layer's and stays fixed.

## 4. Final-layer probability of the exact gold span, per seed

P(start = gold start) × P(end = gold end) within seed 13's best window; gap = culture − other with 95% CI.

| segment | seed | culture | other | gap [95% CI] |
|---|---|---|---|---|
| student | 13 | 0.224 | 0.330 | -0.106 [-0.157, -0.056] |
| student | 42 | 0.223 | 0.314 | -0.090 [-0.142, -0.038] |
| student | 87 | 0.210 | 0.305 | -0.096 [-0.146, -0.046] |
| IDK-MRC | 13 | 0.483 | 0.664 | -0.181 [-0.281, -0.085] |
| IDK-MRC | 42 | 0.473 | 0.661 | -0.188 [-0.290, -0.090] |
| IDK-MRC | 87 | 0.481 | 0.658 | -0.177 [-0.281, -0.077] |

## 5. Length check

Answers with a culture-salient word are longer, so section 4 is partly a length effect. Seed 13, exact gold-span probability by gold length in words:

| segment | mean words: culture / other | length | culture: n, p | other: n, p | gap |
|---|---|---|---|---|---|
| student | 4.7 / 2.3 | 1 | 33, 0.193 | 192, 0.350 | -0.157 |
| student | 4.7 / 2.3 | 2-3 | 189, 0.197 | 275, 0.327 | -0.130 |
| student | 4.7 / 2.3 | 4-6 | 96, 0.277 | 50, 0.284 | -0.007 |
| student | 4.7 / 2.3 | 7+ | 82, 0.239 | 18, 0.305 | -0.067 |
| IDK-MRC | 13.9 / 3.6 | 1 | 5, 0.574 | 152, 0.640 | -0.067 |
| IDK-MRC | 13.9 / 3.6 | 2-3 | 10, 0.512 | 210, 0.755 | -0.243 |
| IDK-MRC | 13.9 / 3.6 | 4-6 | 13, 0.516 | 65, 0.549 | -0.033 |
| IDK-MRC | 13.9 / 3.6 | 7+ | 66, 0.465 | 67, 0.539 | -0.074 |
