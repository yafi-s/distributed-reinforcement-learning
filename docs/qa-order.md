# Does the first sentence decide the answer?

This is a separate exploratory check of a failure in the [native generation example](qa-adapters.md). The question arose **after** trying seed 701. We fixed the following comparison before running any model on the four new domains. Nothing here can change the primary QA analysis.

## Discovery

The frozen model and all six demonstration adapters chose Alder on a question about which station reported the fewest delays. Birch was the right answer. They also missed a direct lookup on that passage. We then restated the Friday facts with parallel syntax and ran all six orders. In the comparison question the frozen model always named Alder. Preselect, Race and Audit from step 192 named the first station in every order. On the lookup, the models named Birch in six, five, four and three orders respectively. These observations motivated the test. They give no population estimate.

## Design

* Exclude the station passage and seed 701. Use the frozen model and the final step-192 Preselect, Race and Audit adapters for each of seeds 702 to 720. Use native Hugging Face greedy generation after merging the low-rank weights, with the pinned tokenizer and 20-action limit. Draw no samples and use no judge model.
* Use [four fixed domains](../configs/qa-order.json). Each has three named entities of the same kind and three distinct counts written as English words. Independently vary the assignment of counts to names and the order of the three sentences. Enumerate all 36 possibilities per domain.
* Ask four questions for each input. Two ask for the entity with the fewest or the most items. Two ask directly for the entity with the corresponding number. For example, “Which library hosted the fewest workshops in June?” and “Which library hosted three workshops in June?” share the correct entity. The other questions target the largest number. Use the same question and facts within each six-order block. The 576 prompts balance the correct name and its sentence position. The 58 settings give 33,408 generated answers.
* Score the normalized decoded response, dropping special IDs. Accept exactly the name or the name plus its kind, such as Willow or Willow Library. Count all other responses as incorrect and unrecognized. This name metric differs from the main study's strict exact match.

## Quantities

For comparison and direct lookup separately, report the fraction of all responses naming the first entity, correct, unrecognized, correct when the target comes first, and correct when it comes last. Also measure the fraction of six-order blocks entirely correct. A strategy that always names the first entity gets one third correct and zero blocks entirely correct. Always naming a particular entity also gets one third correct but gets one third of blocks entirely correct. The difference matters.

Average each policy over all its relevant questions before averaging over the 19 seeds. Report descriptive pointwise 95% t intervals for Race minus Preselect in first-entity frequency and all-orders accuracy, separately for comparison and lookup. Also compare adaptation with the fixed pretrained control. Treat these prompts as fixed. Domains, questions and orders are repeated measurements. Do not count them as independent training replicates. Retain decoded answers for independent scoring.

This tests a susceptibility to sentence position in a small controlled format. A model can choose the first name for many reasons. Even a consistent position effect would not by itself explain why a gradient changed or imply that a policy fails on ordinary text. The frozen control and adapted policies share an architecture and training history.

## Reproduce

The numeric-only check decodes no text. It re-parses every saved name and reconstructs all comparisons from the generated text.

~~~sh
python -m hedge.qa.order
~~~

To rerun the models after [training and setup](qa-reproduce.md), use `make qa-order`. To rerun with only the [exported adapters](qa-adapters.md) and the base model, use a fresh output path.

~~~sh
python -m hedge.qa.order --generate runs/qa-source --adapters qa-adapters \
  --output runs/recheck-order --write
diff -qr evidence/qa/order runs/recheck-order
~~~

A complete record contains all 576 answers from a single policy. A resumed process accepts an existing record only when the input, configuration and weight identities match. The model uses float32 greedy inference and batches of 36. Hardware differences may change a close decision.

## Results

We decoded [all 33,408 replies](../evidence/qa/order) and checked the name scores offline. Each row below is a percentage. **First** counts responses naming the first entity in the passage. **All orders** counts facts and questions answered correctly in all six sentence orders. **First target** and **Last target** are accuracies when the correct name appears first or last.

| Question | Model | Correct | First | First target | Last target | All orders | All assignments¹ |
|---|---|---:|---:|---:|---:|---:|---:|
| Lookup | Frozen | 57.99 | 36.46 | 57.29 | 66.67 | 50.00 | 25.00 |
| Lookup | Preselect | 67.89 | 59.25 | 95.61 | 56.36 | 31.25 | 31.91 |
| Lookup | Race | 65.62 | 59.63 | 94.30 | 51.75 | 26.64 | 28.95 |
| Lookup | Audit | 69.01 | 53.09 | 89.86 | 59.70 | 33.88 | 34.76 |
| Fewest or most | Frozen | 34.72 | 21.53 | 22.92 | 52.08 | 20.83 | 0.00 |
| Fewest or most | Preselect | 33.32 | 69.72 | 71.33 | 21.88 | 2.63 | 0.00 |
| Fewest or most | Race | 33.44 | 68.49 | 69.79 | 21.55 | 4.06 | 0.00 |
| Fewest or most | Audit | 34.32 | 59.67 | 61.13 | 30.43 | 5.81 | 0.00 |

On direct lookups, Preselect gained 9.90 points in average accuracy over the frozen model. That gain was concentrated in cases with the answer first. The share correct in all six orders fell 18.75 points, with a pointwise 95% interval from −25.03 to −12.47. The all-orders share fell on 18 of 19 Preselect seeds. Accuracy on comparisons stayed close to the one-in-three score of always choosing the first or a fixed name. The adapted models chose the first name much more often than the frozen model.

The planned Race minus Preselect contrasts are less precise. The [intervals](../evidence/qa/order/summary.json) span zero in all four cases.

| Question | First entity, points | All orders correct, points |
|---|---:|---:|
| Lookup | +0.38 [−7.77, +8.54] | −4.61 [−14.00, +4.79] |
| Fewest or most | −1.22 [−16.10, +13.65] | +1.43 [−2.27, +5.12] |

¹ **Post hoc check.** After seeing the all-orders result we asked what a fixed-name preference could explain. Keep the question and sentence order fixed and assign the three counts to the names in all six ways. Each name is correct twice. **All assignments** requires a correct answer in all six cases. A fixed-name rule cannot pass. On lookup this fraction rose for every adapted arm on average. On comparison none of the 58 models and settings passed even one such block. Which test looks stronger depends on whether we change just the order or change the facts. This is a small English template probe. It cannot establish the prevalence of a shortcut in natural passages or identify what caused it.

Try the recorded answers yourself in the [offline explorer](index.html#language). Open **What if we reverse the sentences?** Pick a seed, change the sentence order and then change which entity has which count. A result that varies between these controls is repeatable from the saved text without the original model.
