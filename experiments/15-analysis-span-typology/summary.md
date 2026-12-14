# 15 · analysis · span typology

**Scope** analysis · **Name** span typology · **Status** done; exploratory, val_tune and shift_dev_tune only (the
report halves were not read, so 16 could confirm on them)

**Question.** Where do the reader and the router lose points? Would span gating with a NER model and a POS tagger pick
better spans from the reader's candidates? Does the better model depend on question type?

**Findings.**
- **Lost points.** The reader's losses on IDK-MRC questions (79.5) are spread out: abstention errors 35%, wrong span
  23%, boundary 42%. The router's losses on new questions are mostly answers that are too long (55%), with an extra
  leading content word ("tahun 2007" vs "2007", "Kota Meureudu" vs "Meureudu"), plus false abstentions (37%).
- **Rerank headroom is large on paper.** The exact gold span is the reader's top-1 in 68% of answerable questions, in
  its top 5 in 84% and in its top 20 in 88%. An oracle choice among the top 20 would reach 94.5.
- **NER/POS/surface features are significant but redundant.** In a conditional logit over the top 20, all of these
  lower a candidate's odds of being the gold span (passage-clustered bootstrap, p 0.002): length (×0.20), cutting
  through a NER entity (×0.29), ending on a function word (×0.08), repeating question words (×0.28). Ending at a clause
  boundary raises them (×1.58, p 0.03). NER type match has no effect. Yet reranking with them **lowers** the score
  under passage-grouped cross-validation: all features −1.14 [−2.02, −0.26]. The fine-tuned reader already encodes
  these cues.
- **POS does not explain the router's too-long answers.** The extra words are content nouns, not function words, and
  trimming a leading function word is not significant (+0.78, p 0.41).
- **Question type decides which model is better** (Gemma − reader, IDK-MRC questions): "who" +7.2 (p 0.013), "when"
  −13.1 (p 0.0006, survives correction for 7 types), "how" −25 (n 21). This led to 16.
- **The 46 human-gold new-segment questions in val_tune are noisy** (some golds do not answer their question); they
  are weak evidence.

## Pipeline
| Step | Command | Output |
|---|---|---|
| 1. Error taxonomy, headroom, types (no model) | `python experiments/15-analysis-span-typology/errors.py` | [analysis/errors.md](analysis/errors.md), `work/cases_*.jsonl` (gitignored) |
| 2. NER + POS tags of the passages (CPU) | `python experiments/15-analysis-span-typology/tag.py --split shift_dev_tune val_tune` | `work/tags_<split>.jsonl` |
| 3. Feature effects, CV rerank, typology tests | `python experiments/15-analysis-span-typology/features.py --n-boot 500` | [analysis/features.md](analysis/features.md) |

Models: `cahya/xlm-roberta-base-indonesian-NER`, `w11wo/indonesian-roberta-base-posp-tagger` (Hugging Face,
passages only). Significance tests are implemented with numpy and scipy (passage-clustered bootstrap).
