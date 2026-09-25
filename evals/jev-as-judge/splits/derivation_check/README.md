# derivation-check — split metadata

Source: Li/Miao/Krishnan/Padman, arXiv:2609.26550 ("JEV-as-a-Judge: Accept
When Confident, Escalate When Unsure", Sept 22 2026), Abstract and §4
"Experiments" — the paper calls out **"checking a derivation"** as a primary
judge capability. The task is binary: given a derivation step (algebraic,
derivative, integral, trig identity), is the step correct or does it contain
an error?

The Jev judge and an LLM judge can both inspect the claim; the discriminator
is whether the judge notices subtle errors (a missing cross term, a sign
flip, an inverted exponent). For the closed-form substitute the
discriminator is closer to pattern matching — the right metric is calibration
on the wrong-class errors that look almost-but-not-quite right.

This is the second of the two paper-specific tasks. Per AGENTS.md's
three-columns rule, accuracy here is reported alongside cost and ECE. Pair
with the "elaborate-wrong-answer" split for the full paper reproduction.

classes: step_correct, step_wrong

## Why this split is recreated, not downloaded

The paper's derivation-check prompt fixtures are proprietary to the JEV
eval harness. We RECREATE the smallest representative shape — 12 training
witnesses per class, 6 test items per class — covering algebraic
identities, polynomial derivatives, basic integrals, and trig identities.
Train and test cover overlapping sub-domains so the guard can admit test
items against nearby training items (the AutoUnit guard is unigram-Jaccard,
which trips on full topic transfer; sharing sub-domain is the documented
boundary for the substrate, see report.md).
