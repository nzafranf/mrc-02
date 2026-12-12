# Experiment 12 · Answerability probe

The 11 IndoBERT + XLM-R system lost 9.39 validation F1 points from 188 false
abstentions. Selecting from its four raw spans could recover at most 7.08 of
these points. These diagnostics from the previously used validation split
motivate this experiment. They cannot give an independent performance estimate.

Adapt Krause et al. (WMT 2026), https://aclanthology.org/2026.wmt-main.129/.
Use an encoder's first token to predict whether a question can be answered.
Take layer 7 of 12 and the final layer of the pinned frozen English QA model.
For each layer fit a logistic classifier on internal train only. Use the largest
answerability logit across context windows. All windows of unanswerable examples
are negative. A window of an answerable example must contain a gold span to be
positive. Weight windows so each example has equal total training weight.

Keep the original four proposals. Compare adding each probe's score, both scores,
or neither to the same per-reader F1 selector. Also compare the train-only
question probe as a lexical control. Use five passage-grouped internal dev folds
and C in 0.01, 0.1, 1 for the verifier. Freeze the top dev choice before validation
scoring. Use the released scorer, paired bootstrap over passages, and report
false abstentions alongside NoAns accuracy. No competition submissions.
