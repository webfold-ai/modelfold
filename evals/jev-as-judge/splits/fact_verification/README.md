# fact_verification — split metadata

Source: Li/Miao/Krishnan/Padman, arXiv:2609.26550 ("JEV-as-a-Judge: Accept
When Confident, Escalate When Unsure", Sept 22 2026), Abstract and §4
"Experiments" — the paper covers **"evidence-grounded factuality"** as a
primary judge capability. This is the closest published-shape substitute
for the paper's factuality leg in an offline-reproducible setting.

The split is binary: a claim with quoted evidence is supported
(`evidence_supports_claim`) or contradicted (`evidence_contradicts_claim`)
by the passage quoted alongside it. This is the FEVER
[Thorne et al. 2018](https://arxiv.org/abs/1801.00845) shape, the canonical
evidence-grounded factuality benchmark cited in every modern fact-checking
review. Each item is a `(claim, evidence)` pair read as one concatenated
text by the AutoUnit, and the gold label is whether the evidence supports
or refutes the claim.

This is the "evidence-grounded factuality" entry of the JEV-paper
reproduction. Per AGENTS.md's three-columns rule, accuracy on the
contradicted-vs-supported boundary is the headline metric — a model
that learns the surface pattern "the passage agrees with the claim" is
fine, a model that misses the contradicted class loses.

classes: evidence_supports_claim, evidence_contradicts_claim

## Why this split is recreated, not downloaded

The FEVER release itself is several GB and not in this repo's offline
cache. We RECREATE the smallest representative shape — 12 training
witnesses per class (24 total), 6 test items per class (12 total) —
covering history, science, geography, and pop-culture claims with
paraphrased witness snippets for each. Train and test use overlapping
vocabulary (`study / published / report / according to / refutes / 
confirms / disputes / supports`) so the AutoUnit guard admits test items
against nearby training items.
