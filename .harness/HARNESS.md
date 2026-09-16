# Harness — Security hardening and QA pass: persist recursive_sft's trained CountLM model (currently trained and discarded), add project-scoping to session-ontology-ingest for cross-project privacy isolation, add unit test coverage to the four new beespawn bins (context-embed, graphrag-query, cedar-check, session-ontology-ingest, recursive-sft-runner), and verify a full Docker end-to-end beespawn worker spawn with all newly-added flags

repo: /home/ctown/projects/fold/modelfold · phase: Planning

status: **FRESH**

## Constraints (numbered, prioritized — rank 0 is a refusal)

- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.env`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.pem`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.key`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.p12`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.pfx`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `credentials`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `secrets/`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.ssh/`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.aws/`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.gnupg/`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.git/`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.claude/`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.agents/`
- **FLOOR** (rank 0) [machine floor] Never edit/write anything whose path contains `.config/opencode`
- **C2** (rank 0) [/home/ctown/.config/opencode/AGENTS.md] A class of solution that failed once is never re-proposed; three failed
- **C3** (rank 0) [/home/ctown/.config/opencode/AGENTS.md] Never run the heavy path when the cheap path answers the question.
- **C4** (rank 0) [/home/ctown/projects/fold/AGENTS.md] **The loop, every non-trivial change, in order — never execute first:**
- **C7** (rank 0) [/home/ctown/projects/fold/AGENTS.md] - **Read `INDEX.md`, never grep it.** Its rows are plain-English titles, so a vocabulary search
- **C8** (rank 0) [/home/ctown/projects/fold/AGENTS.md] - **Read the STATEMENT — never the name, the docstring, or the `sorry` count.** Zero-sorry is not a
- **C9** (rank 0) [/home/ctown/projects/fold/AGENTS.md] - **Never substitute an agent summary for reading the corpus.** Agents may *locate* files and quote
- **C10** (rank 0) [/home/ctown/projects/fold/AGENTS.md] **Profile before you claim. Never state a guess as a measurement.**
- **C11** (rank 0) [/home/ctown/projects/fold/AGENTS.md] Never swap in a new unmeasured cause.
- **C12** (rank 0) [/home/ctown/projects/fold/AGENTS.md] work is on and stand on the rungs below, never re-derive them:
- **C16** (rank 0) [/home/ctown/projects/fold/AGENTS.md] has structure at all. What is forbidden is the twelfth variant of a mechanism already collapsed.
- **C18** (rank 0) [/home/ctown/projects/fold/AGENTS.md] layer**. A trained lift is allowed only as a *named second lift* (the boost face), never as the
- **C21** (rank 0) [/home/ctown/projects/fold/AGENTS.md] instead of running. O(edges) per step, never a dense `N²` scan.
- **C23** (rank 0) [/home/ctown/projects/fold/AGENTS.md] > on* — not that learning the encoder is forbidden.
- **C24** (rank 0) [/home/ctown/projects/fold/AGENTS.md] - **A class of solution that failed once MUST NOT be re-proposed.** Write the failure down with its
- **C27** (rank 0) [/home/ctown/projects/fold/AGENTS.md] never a finding.
- **C31** (rank 0) [/home/ctown/projects/fold/AGENTS.md] - **Never quote a module header as evidence of what the code does.** Headers in this repo
- **C32** (rank 0) [/home/ctown/projects/fold/AGENTS.md] lorelake code to `bedrock`, never here.
- **C34** (rank 0) [/home/ctown/projects/AGENTS.md] `song/AGENTS.md` line 5 already points at it (`鍵 ∈ ../AGENTS.md`); it had never been written, so
- **C39** (rank 0) [/home/ctown/projects/AGENTS.md] flat spectrum is a finding worth reporting in one line. What is forbidden is the twelfth variant of
- **C41** (rank 0) [/home/ctown/projects/AGENTS.md] layer**. A trained lift is permitted only as a *named second lift* (the boost face), never the
- **C45** (rank 0) [/home/ctown/projects/AGENTS.md] > on* — not that learning the encoder is forbidden.
- **C46** (rank 0) [/home/ctown/projects/AGENTS.md] 1. **A class of solution that failed once MUST NOT be re-proposed.** Write the failure down with
- **C48** (rank 0) [/home/ctown/projects/AGENTS.md] job is to find which rung the work is on and **stand on the ones below, never re-derive them**.
- **C51** (rank 0) [/home/ctown/projects/AGENTS.md] 3. Never edit a file and then build before checking the prior build has landed. The lock is held
- **C58** (rank 0) [/home/ctown/projects/CLAUDE.md] - `bun.lock` — Lock file (use Bun, never npm)
- **C61** (rank 0) [/home/ctown/projects/CLAUDE.md] - **Never blame user setup without checking actual config first** — Read files, check environment, verify commands actually work before claiming something is invalid
- **C63** (rank 0) [/home/ctown/projects/CLAUDE.md] - **Never gaslight** — Don't repeat the same false diagnosis multiple times; actually debug when the user corrects you
- **C5** (rank 1) [/home/ctown/projects/fold/AGENTS.md] must name something that resolves or state the negative *with a row range*. REFERENCE must be a path
- **C6** (rank 1) [/home/ctown/projects/fold/AGENTS.md] that exists. **"NONE — inventing" is legal and must be said out loud.** GATE must be red before you
- **C17** (rank 1) [/home/ctown/projects/fold/AGENTS.md] - **FACE-2** — the lift MUST be a fixed type choice (the applicative alpha), **not a trained
- **C19** (rank 1) [/home/ctown/projects/fold/AGENTS.md] - **REG-4** — a new architecture must beat the reservoir baseline (random Fourier features + ridge).
- **C29** (rank 1) [/home/ctown/projects/fold/AGENTS.md] **`scripts/find-primitive.sh <term>…`**, and it must produce hits you have read, before you write
- **C40** (rank 1) [/home/ctown/projects/AGENTS.md] - **FACE-2** — the lift MUST be a fixed type choice (the applicative alpha), **not a trained
- **C42** (rank 1) [/home/ctown/projects/AGENTS.md] - **REG-4** — a new architecture must beat the reservoir baseline (random Fourier features +
- **C52** (rank 1) [/home/ctown/projects/CLAUDE.md] When working in this monorepo, always verify you are in the correct project directory before making any file changes. Run `pwd` and `ls` to confirm context before editing Cargo.toml, package.json, or any config files.
- **C53** (rank 1) [/home/ctown/projects/CLAUDE.md] Primary languages: TypeScript and Rust. Package manager: Bun (not npm). When generating code, use RS256 for JWT validation (not HS256). Always include all necessary imports in generated Rust code.
- **C1** (rank 2) [/home/ctown/.config/opencode/AGENTS.md] If a guard ever passes something it should refuse, fix the guard — do not
- **C13** (rank 2) [/home/ctown/projects/fold/AGENTS.md] `sanguine-refound-s/proof/` saying so. You do not implement one. You write the lift, accumulate,
- **C14** (rank 2) [/home/ctown/projects/fold/AGENTS.md] inputs that do not repeat at the raw level, cavity/LPC for signals), the **read** (closed-form
- **C15** (rank 2) [/home/ctown/projects/fold/AGENTS.md] samples do not repeat, which is why the throne counter scores 0–2% top-1 on raw audio; the same
- **C20** (rank 2) [/home/ctown/projects/fold/AGENTS.md] The counterexample is in this repo, measured, and it is the module you should reach for first —
- **C22** (rank 2) [/home/ctown/projects/fold/AGENTS.md] at once. Settled, already measured — do not re-derive it:
- **C25** (rank 2) [/home/ctown/projects/fold/AGENTS.md] If three attempts on the same problem have failed, **stop and report the boundary.** Do not open a
- **C26** (rank 2) [/home/ctown/projects/fold/AGENTS.md] number, switch class (direct implementation by the coordinator), do not re-propose the same
- **C28** (rank 2) [/home/ctown/projects/fold/AGENTS.md] In the fold libraries — **do not use `std::collections` maps/sets directly.** Use `hashtrinity`:
- **C30** (rank 2) [/home/ctown/projects/fold/AGENTS.md] - **Open the module that owns the domain and read it.** Do not grep it for your chosen name;
- **C33** (rank 2) [/home/ctown/projects/fold/AGENTS.md] faces don't cover ordered-queue semantics).
- **C35** (rank 2) [/home/ctown/projects/AGENTS.md] a theorem in `sanguine-refound-s/proof/` saying so. You do not "implement a transformer" or "build
- **C36** (rank 2) [/home/ctown/projects/AGENTS.md] theorem for the algebra; the reading is `L1` and earns lower billing (`VERF-3` — do not spend the
- **C37** (rank 2) [/home/ctown/projects/AGENTS.md] the choice between them is the only place judgement lives. **Sampled**: for inputs that do not
- **C38** (rank 2) [/home/ctown/projects/AGENTS.md] lift and Torch-JEPA. Prefer solved when the data has a coupling to fold; `cone_fraction` tells
- **C43** (rank 2) [/home/ctown/projects/AGENTS.md] (`cone_fraction`; you get a variable per mode and you do not want them all — cut `r` where the cone
- **C44** (rank 2) [/home/ctown/projects/AGENTS.md] Model Zoo` at once. Settled, already measured — do not re-derive it:
- **C47** (rank 2) [/home/ctown/projects/AGENTS.md] 2. **Three failed attempts on one problem ends the attempts.** Stop and report the boundary. Do not
- **C49** (rank 2) [/home/ctown/projects/AGENTS.md] every 30s) until it finishes, then build. Do not start a parallel build.
- **C50** (rank 2) [/home/ctown/projects/AGENTS.md] binary is older than the edit, you need a build; if it is newer, you do not.
- **C54** (rank 2) [/home/ctown/projects/CLAUDE.md] Key projects: AMIE (Rust cloud management API), MSSP portal (o2s-operator for service ops, CreatureGRC for security/GRC), OpenFang, frontend-tascloud (TypeScript/Bun). The marketing site and the portal are separate projects — do not confuse them.
- **C55** (rank 2) [/home/ctown/projects/CLAUDE.md] When the user gives you a plan or task list, execute it immediately. Do not spend time on setup overhead (skill loading, worktree creation, environment scanning) unless explicitly asked. Bias toward action over preparation.
- **C56** (rank 2) [/home/ctown/projects/CLAUDE.md] - Read config files, test commands, check actual error messages — don't assume
- **C57** (rank 2) [/home/ctown/projects/CLAUDE.md] - If you're wrong about something, acknowledge it and fix it; don't repeat the same false diagnosis
- **C59** (rank 2) [/home/ctown/projects/CLAUDE.md] archived. Do not work on them. AI tooling work continues in Rust under `ai-projects/` (AMIE).
- **C60** (rank 2) [/home/ctown/projects/CLAUDE.md] Do NOT cycle through speculative fixes. When debugging, state your hypothesis, test it with a single minimal change, and verify before moving on. If 3 attempts fail on the same issue, stop and ask the user for more context rather than trying a 4th guess.
- **C62** (rank 2) [/home/ctown/projects/CLAUDE.md] - **Test commands directly** — If something fails, run the exact command and see the actual error, don't assume

## Verification steps (all must be green before DONE)


## The loop

1. HARNESS: this file exists before any action.
2. PLAN: write the plan against the constraints (cite C-ids).
3. EXECUTE: one step at a time.
4. VERIFY: run `syndesi harness verify` after each step; red → REPLAN, never retry blind.
