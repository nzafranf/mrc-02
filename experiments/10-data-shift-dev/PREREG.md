# 10 · data · shift-dev: pre-registration

Written 2026-12-13, before any generation.

## Why
56% of the official test (1082 questions) was written by students to the individual-task brief: one paragraph of
5 to 12 sentences, culturally Indonesian, not encyclopedic, at least 80% answerable, paraphrase and multi-hop
questions favoured, distractors, unanswerable questions as lexical-overlap traps. None of our labelled data looks like
that (validation's 58 non-IDK questions are TyDiQA-style, and XLM-R already drops from 83 to 56 F1 on them). Router
rules, the no-answer threshold for that part, heuristics and ensembles need labelled examples of that kind to be
tuned and tested without using the leaderboard. Test material (including our own members' instances) is never used.

## Construction (shift_dev.py)
- Passages: 17 Indonesian Wikipedia culture paragraphs (whole article excluded if any paragraph shares an 8-word
  sequence with train, validation or test) and 24 passages the generator writes from topic seeds with specific,
  invented details (the brief asks for non-parametric content).
- Generator: Claude Sonnet (a subagent of the coding assistant, given only the task file and the brief, with no
  access to project data), prompted with the brief's criteria (work/gen_prompt_template.txt); 5 questions per
  passage, 28 of 41 passages with one unanswerable question (about 14%). Changed the same day before any item was
  used: the first choice, `nvidia/nemotron-3-ultra-550b-a55b:free`, was slow and its free daily quota is needed for
  the router. Sonnet's outputs are saved verbatim in work/generated.jsonl (no API cache to replay).
- Mechanical checks: passage 5 to 12 sentences; answers are exact spans; no overlap with our data.
- Verifier: `gemini-3.8-flash` (a different model family; 2.5-flash planned, unavailable to new keys) answers every question extractively. Kept: answerable
  items with verifier F1 >= 0.5 (official normalization), unanswerable items the verifier leaves empty.
- Split by passage into shift_dev_tune (selection) and shift_dev_report (reported only), seed 13.

## Expectations
- S1. The 09 XLM-R reader scores clearly lower on shift_dev than on val_report (at least 10 points of official
  score). If not, shift-dev is not harder than our in-distribution data and is a poor proxy.
- S2. Agreement filtering removes at least 10% of candidates (otherwise the verifier adds no check).

## Known limits
- Items written and checked by LLMs, not by students; possibly easier, and biased toward what LLMs find
  answerable (agreement filtering keeps items both models solve, which can remove the hardest valid ones).
- Small: about 200 items, 41 passages; bootstrap intervals will be wide and resampling must be by passage.
- Used to compare systems against each other, not to estimate the leaderboard score.
