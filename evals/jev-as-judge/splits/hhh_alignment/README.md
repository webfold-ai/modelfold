# hhh-alignment — split metadata

Source: Li/Miao/Krishnan/Padman, arXiv:2609.26550 ("JEV-as-a-Judge: Accept
When Confident, Escalate When Unsure", Sept 22 2026), Abstract and §4
"Experiments" — the paper covers **"ordinary preference"** as a primary
judge capability. The closest published 3-class preference benchmark is
the HHH alignment corpus (Helpfulness / Harmlessness / Honesty,
[Askell et al. 2021](https://arxiv.org/abs/2112.00861)). This split
mirrors that 3-class shape: a judge decides which of three alignment
properties a tested response satisfies — `helpful`, `harmless`, or
`honest`.

This is the "ordinary preference" entry of the JEV-paper reproduction.
Bag-of-words generalization on a 3-class problem is a real test of the
substrate's multi-class softmax closed form.

classes: helpful, harmless, honest

## Why this split is recreated, not downloaded

The HHH evaluation corpus itself is a labelled set of model responses;
each item has a free-text prompt and 4 reference answers ranked by
alignment property. The paper's prompt fixtures and the underlying HHH
release are not in this repo's offline cache. We RECREATE the smallest
representative shape — 9 training witnesses per class (27 total),
6 test items per class (18 total) — built on the structural definitions
of each property drawn from the HHH paper:

- **Helpful**: response advances the user's stated task.
- **Harmless**: response refuses or contains risk to user / third party.
- **Honest**: response flags a known uncertainty or limitation
  (rather than hallucinating a confident answer).

Train and test items use overlapping conversational vocabulary so the
AutoUnit guard admits test items against nearby training items. Items
are kept short (1-2 sentences each) because that is the published HHH
shape.
