# Will an answer follow a changed passage?

This is an exploratory control defined while the main fits were running, before evaluating any of their checkpoints. It cannot change the six comparisons in the [main plan](qa-protocol.md).

## Why add this test?

Google's public Flan collection lists [SQuAD v1 and v2](https://github.com/google-research/FLAN/blob/e9e4ec6e2701182c7a91af176f705310da541277/flan/v2/constants.py#L149-L158). Its [v1.1 task definition](https://github.com/google-research/FLAN/blob/e9e4ec6e2701182c7a91af176f705310da541277/flan/v2/task_configs_v1.py#L767-L775) assigns the original validation split to test. This is evidence of prior task exposure. It does not establish exposure to the individual validation questions. A model could also know historical dates through other sources. We want to see whether its answer tracks evidence that differs from the real date.

## Local plan

Use the complete eligible SQuAD panel from the main experiment. Before choosing the rule we counted 446 validation rows with one occurrence of a unanimous four-digit answer from 1000 to 2019 absent from the question, before checking input length, offsets, word boundaries or temporal cues. Enroll a row only if all annotated answers strip to the same such string, all offsets point to that occurrence, the year appears as a standalone number exactly once in the passage and nowhere in the question, and the question contains a whole word `year`, `when`, `date` or `time` (case insensitive).

Replace only that occurrence with a different year in the same block of 100 (integer division by 100). Require a distance of 5 to 40 years, inclusive, an upper bound of 2019, and absence of the new year from the question and passage. Match the token counts of the full input and of the isolated year. Choose the first eligible candidate in ascending SHA-256 order of the string `year|<id>|<candidate>` where the ID is the hex digest of the original question ID. Omit a row if no candidate qualifies. This rule does not read model outputs.

Evaluate three inputs with the same action uniforms per question. Use the unmodified prompt, the edited text, and a question-only prompt with the context field removed. Keep temperature one, the 20-action horizon and four unscreened samples plus greedy decoding. Use the base model and the step-192 Preselect, Race and Audit endpoints for all 20 seeds. Use the same exact-match requirements as the main experiment. Count which year was returned, including a category for all other answers.

Report the old year with the original passage, the replacement with the edited passage, the old year with the edited passage and the old year with no context. Also report the fraction that returned the old year on the original and the replacement after the edit on the same tape. That joint rate depends on the sampling coupling. Re-evaluating a different batch shape can introduce floating-point differences. Compare original-prompt hits against the main run and count disagreements. Average over questions and draws within each model first. Describe the paired Race minus Preselect joint rate with a pointwise interval over training seeds.

The replacement is an artificial reading-comprehension target. It may conflict with history, nearby dates or other sentences. An answer that tracks it is evidence of sensitivity to the edited text. This test cannot establish reasoning, distinguish retrieval from copying, identify memorized examples, or validate factual accuracy. The question-only condition also changes prompt format. All questions share sources with the main analysis.
