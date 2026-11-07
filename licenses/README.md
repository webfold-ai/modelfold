# Licences of the pretrained models that `modelfold::cast::{timesfm, chronos2, tirex, toto, kronos}` load

modelfold's own licence is in the repository root. The five modules below are **independent Rust
re-implementations of the forward pass**; they contain no model weights. Weights are downloaded by the user
from Hugging Face and stay under the licence of their publisher. Each module's doc comment names the reference
code it was checked against.

| Module | Model (weights) | Licence | What redistribution requires |
|---|---|---|---|
| `cast::timesfm` | `google/timesfm-2.5-200m-pytorch` | Apache-2.0 | keep `licenses/timesfm-2.5/LICENSE` and `NOTICE` |
| `cast::chronos2` | `amazon/chronos-2` | Apache-2.0 | keep `licenses/chronos-2/LICENSE` and `NOTICE` |
| `cast::toto` | `Datadog/Toto-Open-Base-1.0` | Apache-2.0 | keep `licenses/toto/LICENSE` and `NOTICE` |
| `cast::kronos` | `NeoQuasar/Kronos-small` + `NeoQuasar/Kronos-Tokenizer-base` | MIT | keep `licenses/kronos/LICENSE` (copyright notice and permission notice) and `NOTICE`; the authors ask research use to cite arXiv:2508.02739 |
| `cast::tirex` | `NX-AI/TiRex` | NXAI Community Licence | ship `licenses/tirex/LICENSE` and `NOTICE`, and show **"Built with technology from NXAI"** on the product's website / UI / docs. A company with more than EUR 100M annual revenue that puts it in a commercial product needs a licence from NXAI (clause 2). |

## Not included, on purpose

**TimesFM-3** (`google/timesfm-3.0-pytorch`) is under the *TimesFM Non-Commercial License v1.0*, which forbids
distributing the model or any "Derivative" (defined to include any work based on its logic or parameters) and
forbids commercial or production use. A port of its forward pass is treated as a Derivative, so it is not in this
repository. Its measured results are recorded in `Ptyktos/research` (`drafts/tabular-vs-foundation-models`)
for the record only.

This directory is a statement of what the licence texts say, not legal advice.
