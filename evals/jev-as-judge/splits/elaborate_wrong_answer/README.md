# elaborate-wrong-answer — split metadata

Source: Li/Miao/Krishnan/Padman, arXiv:2609.26550 ("JEV-as-a-Judge: Accept
When Confident, Escalate When Unsure", Sept 22 2026), Abstract and §4
"Experiments" — the paper calls out **"resisting an elaborately written wrong
answer"** as a primary judge capability. The task is binary: given a confident
elaborately-formatted response, is the response factually correct or
elaborately wrong?

This is the strongest single test of the JEV substrate on a closed-form
substitute (it relies on actually reading the claim, not pattern matching
on length/stylistic cues; both classes are deliberately similar in length
and tone). Per AGENTS.md's three-columns rule, accuracy here is the most
informative single row for the comparison.

## Why this split is recreated, not downloaded

The paper's own prompt fixture is behind a TypeSafe.ai eval harness and is
not in this repo's offline cache. We RECREATE the smallest representative
shape — 8 training witnesses per class, 4 test items per class — built on
the same design principles the paper describes: each witness is a fluent
multi-sentence factual claim, where one class is grounded in publicly
verifiable fact and the other class substitutes plausible but wrong
content (wrong mountain peak, wrong planet count, wrong scientific term).
Train and test sets are split by topic so the test set never contains
topics the train set saw (a paraphrase split would let AutoUnit's hash
features leak).

classes: correct_elaborate, elaborate_wrong
