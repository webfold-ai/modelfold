//! `auto::switchyard` — pick the cheapest model that can actually do the job, or refuse.
//!
//! ## Where it sits
//!
//! It is the **last** stage, not the first. Everything cheaper runs before it:
//!
//! ```text
//! request
//!   └─ auto::route::Router          deterministic
//!        ├─ Served    → answered, no model ran at all
//!        ├─ Argument  → an argument was reconstructed; the TOOL runs
//!        └─ Deopt     → switchyard
//!             ├─ Small     local LFM2.5-8B-A1B — the guard vouched for it
//!             ├─ Medium
//!             └─ Frontier  the guard tripped, or nothing smaller is eligible
//! ```
//!
//! Sending everything to the switchyard would waste the measurement the router already made. A
//! call the router `Served` needs no tier at all.
//!
//! ## The tier decision is admission, not a heuristic
//!
//! The choice between tiers is [`super::guard::Guard`] — a distribution-free, exchangeability-
//! conditional coverage test over witnessed requests — and **not** a prompt-length rule, a keyword
//! list, or a learned probability. A guard that admits is making a calibrated statement that this
//! request resembles ones a small model already handled. A guard that trips is making no statement
//! at all, and the honest response to "no statement" is to escalate, never to guess.
//!
//! This is the same admission the rest of `auto` uses, so a request that the guard admits here is
//! the same population `AutoUnit::distill` was fitted on.
//!
//! ## Capability is a HARD filter, applied first
//!
//! An endpoint that cannot hold the request is ineligible regardless of what the guard thinks.
//! Two failures this prevents, both silent in a naive router:
//!
//! - **Context.** The local endpoint serves 161k (128k native, YaRN-extended). A 200k request sent
//!   there is not "degraded", it is truncated — and the truncation happens inside the server, so
//!   the caller gets a confident answer computed from the wrong prompt. [`Destination::Refused`]
//!   exists so that outcome is impossible to reach by accident.
//! - **Tools.** A model without function calling cannot be handed a tool schema. Routing there
//!   because it was cheaper produces prose where a call was required.
//!
//! Refusing is a real answer. A switchyard that always returns an endpoint is one that has stopped
//! checking.
//!
//! ## Why a small local model is the interesting tier
//!
//! Measured on this workspace's own corpus: the next action is a **~5-way choice** given two
//! actions of context (`H(next|prev₂) = 2.288 bits`, perplexity 4.9) over 994 distinct actions.
//! Choosing among five is not frontier work. The local endpoint runs
//! LFM2.5-8B-A1B at 168.5 tok/s on one 8 GiB card, and it holds 161k because the architecture is
//! hybrid — only 6 of its 24 layers carry KV, the rest are `l_cache=3` shortconv, O(1) in context.

// Documentation backlog: this module predates the crate-wide `missing_docs` lint (Cargo.toml
// [lints.rust]). Scoped to the module rather than silenced crate-wide; document new public items.
#![allow(missing_docs)]

use super::guard::{Guard, Sketch};

/// Model tiers, cheapest first. `Ord` follows cost, so `min` picks the cheapest eligible tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier {
    Small,
    Medium,
    Frontier,
}

impl Tier {
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Tier::Small => "small",
            Tier::Medium => "medium",
            Tier::Frontier => "frontier",
        }
    }
}

/// One reachable model endpoint. Fields mirror what
/// `bedrock::ops::federation`'s `inference` service advertises, so a mounted dialkey populates this
/// directly rather than through a config file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Endpoint {
    pub name: String,
    /// Base URL, e.g. `http://10.0.63.10:8081/v1`.
    pub url: String,
    pub tier: Tier,
    /// The window the server was **started** with — not the model's theoretical maximum.
    pub context: u32,
    pub supports_tools: bool,
    /// Which kind of work this endpoint is for. Defaults to [`Role::Any`] via [`Endpoint::new`];
    /// declare it with [`Endpoint::for_role`].
    pub role: Role,
}

impl Endpoint {
    #[must_use]
    pub fn new(name: &str, url: &str, tier: Tier, context: u32, supports_tools: bool) -> Self {
        Endpoint {
            name: name.to_string(),
            url: url.to_string(),
            tier,
            context,
            supports_tools,
            role: Role::Any,
        }
    }

    /// Declare this endpoint as a specialist. An R&D-Agent-shaped fleet has two.
    #[must_use]
    pub fn for_role(mut self, role: Role) -> Self {
        self.role = role;
        self
    }
}

/// What the switchyard decided, and why.
#[derive(Clone, Debug, PartialEq)]
pub enum Destination {
    /// Send it here. `why` names the rule that chose this tier — an unattributable route is
    /// indistinguishable from a guess.
    Model {
        endpoint: Endpoint,
        why: &'static str,
    },
    /// No endpoint can serve this request. Never a fallback to the nearest thing that fits badly.
    Refused { reason: String },
}

impl Destination {
    #[must_use]
    pub fn tier(&self) -> Option<Tier> {
        match self {
            Destination::Model { endpoint, .. } => Some(endpoint.tier),
            Destination::Refused { .. } => None,
        }
    }

    #[must_use]
    pub fn is_refused(&self) -> bool {
        matches!(self, Destination::Refused { .. })
    }
}

/// What a request needs, independent of who serves it.
#[derive(Clone, Debug)]
pub struct Need {
    /// The request text, used for guard admission.
    pub text: String,
    /// Estimated prompt tokens **plus** the reply budget — the window the endpoint must hold.
    pub tokens: u32,
    /// Does it hand the model a tool schema?
    pub tools: bool,
    /// Caller-forced floor: never route below this tier. `None` leaves it to the guard.
    pub min_tier: Option<Tier>,
    /// What kind of work this is. See [`Role`].
    pub role: Role,
}

impl Need {
    #[must_use]
    pub fn new(text: &str, tokens: u32) -> Self {
        Need {
            text: text.to_string(),
            tokens,
            tools: false,
            min_tier: None,
            role: Role::Any,
        }
    }

    /// Mark this request as research or development work.
    #[must_use]
    pub fn for_role(mut self, role: Role) -> Self {
        self.role = role;
        self
    }

    #[must_use]
    pub fn with_tools(mut self) -> Self {
        self.tools = true;
        self
    }

    #[must_use]
    pub fn at_least(mut self, tier: Tier) -> Self {
        self.min_tier = Some(tier);
        self
    }
}

/// What KIND of work a request is — an axis orthogonal to cost.
///
/// Taken from R&D-Agent, currently top of MLE-bench (75 Kaggle competitions). Its best result
/// splits the agent in two and gives each half a different backend: **o3 as the Research Agent,
/// GPT-4.1 as the Development Agent**, explicitly "to both reduce average time per loop and
/// leverage a cost-effective combination of backend LLMs".
///
/// | agent | Low | Medium | High | All |
/// |---|---|---|---|---|
/// | R&D-Agent o3(R)+GPT-4.1(D) | 51.52 | 19.3 | 26.67 | **30.22** |
/// | R&D-Agent o1-preview (single model) | 48.18 | 8.95 | 18.67 | 22.4 |
/// | AIDE o1-preview | 34.3 | 8.8 | 10.0 | 16.9 |
///
/// The middle row is the control that matters: **the same agent, one model, 22.4% → 30.22% split
/// by role.** That is +7.8pp from routing alone, not from a better model.
///
/// It is a different axis from [`Tier`], and conflating them loses the result. Tier asks *how much
/// capability does this need*; role asks *what kind of thinking is it*. A cheap model can be the
/// right **Development** endpoint while being the wrong **Research** one at the same price.
///
/// This corpus shows the same split: the irreducible tail is 1.88% novel shell composition and
/// 0.27% bespoke natural language — research — while retrieval and navigation, the compilable
/// part, is development.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Role {
    /// Exploration, hypothesis, deciding what to try. Reasoning-heavy.
    Research,
    /// Writing, editing, executing, verifying. Throughput-heavy.
    Development,
    /// Unspecified — any endpoint may serve it.
    #[default]
    Any,
}

impl Role {
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Role::Research => "research",
            Role::Development => "development",
            Role::Any => "any",
        }
    }

    /// Can an endpoint declaring `self` serve a request needing `want`?
    ///
    /// `Any` on either side matches. A specialised endpoint refuses the other role rather than
    /// serving it badly — the whole point of the split is that one backend is not both.
    #[must_use]
    pub fn serves(self, want: Role) -> bool {
        self == Role::Any || want == Role::Any || self == want
    }
}

/// A signal read off the conversation so far, not off the request text.
///
/// NVIDIA's Switchyard calls this **stage routing**: the same words mean different things
/// depending on what just happened. Measured on this workspace's corpus, the signals below are
/// not speculative — 5.92% of all tool calls error (2,997 of 50,614), and a request issued
/// straight after a failure is empirically a different population from the first attempt.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stage {
    /// The previous tool call returned `is_error`.
    pub last_call_errored: bool,
    /// How many times this same work has already been attempted.
    pub attempt: u32,
    /// The agent has already been corrected by a human in this episode.
    pub corrected: bool,
}

impl Stage {
    /// Does the conversation itself argue for escalation, regardless of what the guard thinks?
    ///
    /// Deliberately conservative: one error is normal (5.92% of calls), so it does not escalate on
    /// its own. Repetition and human correction do — the corpus shows 49.7% of files are edited
    /// again within a session, so a second attempt is routine, but a third is the "13 adjustments"
    /// pattern this whole effort exists to remove.
    #[must_use]
    pub fn forces_escalation(&self) -> bool {
        self.corrected || self.attempt >= 3 || (self.last_call_errored && self.attempt >= 2)
    }
}

/// How the switchyard decides, when capability filters leave a choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Strategy {
    /// Admission by [`super::guard::Guard`]: admit → cheapest eligible, trip → most capable.
    /// The default, and the only one that is calibrated rather than heuristic.
    GuardAdmission,
    /// Always the cheapest eligible endpoint. The floor a judge then promotes from — pair it with
    /// [`Stage`] so a failed attempt does not simply repeat at the same tier.
    CheapestFirst,
    /// Always the most capable eligible endpoint. Correct when nothing is known and cost is not
    /// the binding constraint.
    MostCapable,
}

/// The router over model tiers.
///
/// `Clone`/`Debug` because a consumer holds one inside its own derived struct
/// (`syndesi::core::failover`'s policy carries an `Option<Switchyard>`). Every field is already
/// `Clone + Debug`; withholding the derives only forced callers to wrap it.
#[derive(Clone, Debug)]
pub struct Switchyard {
    endpoints: Vec<Endpoint>,
    /// Endpoints currently unreachable. Kept as a separate set rather than removed, so a
    /// deregistered endpoint can come back without the caller rebuilding the switchyard —
    /// endpoints have a LIFECYCLE (they die, they canary, they return) and a static list is the
    /// wrong shape for that. Cordis calls this the temporal half of composability.
    down: Vec<String>,
    strategy: Strategy,
    /// Calibrated over requests a small model has already handled. `None` means no evidence
    /// exists yet, and with no evidence the switchyard does not claim a small model suffices.
    guard: Option<Guard>,
}

impl Switchyard {
    #[must_use]
    pub fn new(endpoints: Vec<Endpoint>) -> Self {
        Switchyard {
            endpoints,
            down: Vec::new(),
            strategy: Strategy::GuardAdmission,
            guard: None,
        }
    }

    /// Choose the decision rule. Default is [`Strategy::GuardAdmission`].
    #[must_use]
    pub fn with_strategy(mut self, strategy: Strategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Add an endpoint at runtime — a canary coming up, a node joining the federation.
    pub fn register(&mut self, endpoint: Endpoint) {
        self.down.retain(|n| *n != endpoint.name);
        if let Some(existing) = self.endpoints.iter_mut().find(|e| e.name == endpoint.name) {
            *existing = endpoint;
        } else {
            self.endpoints.push(endpoint);
        }
    }

    /// Mark an endpoint unreachable. It stops being eligible immediately and can return later via
    /// [`Self::register`] or [`Self::mark_up`] — no rebuild, and no silent routing to a dead node.
    pub fn mark_down(&mut self, name: &str) {
        if !self.down.iter().any(|n| n == name) {
            self.down.push(name.to_string());
        }
    }

    /// Return an endpoint to service.
    pub fn mark_up(&mut self, name: &str) {
        self.down.retain(|n| n != name);
    }

    /// Is this endpoint currently routable?
    #[must_use]
    pub fn is_up(&self, name: &str) -> bool {
        !self.down.iter().any(|n| n == name)
    }

    /// Attach the admission guard. Without it every request escalates — see [`Self::route`].
    #[must_use]
    pub fn with_guard(mut self, guard: Guard) -> Self {
        self.guard = Some(guard);
        self
    }

    /// Calibrate a guard from requests a small model handled acceptably.
    ///
    /// `alpha_milli` is the split-conformal miscoverage in thousandths (`100` = 0.1), the same
    /// units the rest of `auto` uses.
    #[must_use]
    pub fn calibrated_on(mut self, witnessed: &[String], alpha_milli: u32) -> Self {
        let sketches: Vec<Sketch> = witnessed.iter().map(|t| Sketch::of(t)).collect();
        self.guard = Some(Guard::calibrate(sketches, alpha_milli));
        self
    }

    #[must_use]
    pub fn endpoints(&self) -> &[Endpoint] {
        &self.endpoints
    }

    /// Every endpoint that could physically serve this request, cheapest tier first.
    fn eligible(&self, need: &Need) -> Vec<&Endpoint> {
        let floor = need.min_tier.unwrap_or(Tier::Small);
        let mut v: Vec<&Endpoint> = self
            .endpoints
            .iter()
            .filter(|e| self.is_up(&e.name))
            .filter(|e| e.tier >= floor)
            .filter(|e| e.context >= need.tokens)
            .filter(|e| !need.tools || e.supports_tools)
            // Role is a capability filter, not a preference: a Development endpoint handed
            // Research work serves it badly, which is the failure the R&D split exists to avoid.
            .filter(|e| e.role.serves(need.role))
            .collect();
        v.sort_by(|a, b| a.tier.cmp(&b.tier).then_with(|| a.name.cmp(&b.name)));
        v
    }

    /// Decide where a request goes.
    ///
    /// Order is deliberate: capability filters first (they are facts), admission second (it is a
    /// judgement). A request that no endpoint can hold is refused before the guard is consulted,
    /// because the guard has nothing useful to say about it.
    #[must_use]
    pub fn route(&self, need: &Need) -> Destination {
        self.route_staged(need, &Stage::default())
    }

    /// Decide with the conversation's own signals in hand.
    ///
    /// [`Stage`] is checked **before** admission and can only ever escalate. A guard that admits a
    /// request on its third failed attempt is not wrong about the text — it is answering a
    /// question about resemblance, and resemblance is not the question when the same work has
    /// already failed twice. Letting the stage lower the tier would be the opposite: using
    /// circumstance to override a calibrated measurement.
    #[must_use]
    pub fn route_staged(&self, need: &Need, stage: &Stage) -> Destination {
        let eligible = self.eligible(need);
        if eligible.is_empty() {
            return Destination::Refused {
                reason: self.why_nothing_fits(need),
            };
        }
        let cheapest = *eligible.first().expect("non-empty");
        let most_capable = *eligible.last().expect("non-empty");

        // The conversation escalates, and nothing below can undo it.
        if stage.forces_escalation() {
            return Destination::Model {
                endpoint: most_capable.clone(),
                why: "stage forced escalation: repeated attempt or human correction",
            };
        }

        match self.strategy {
            Strategy::CheapestFirst => Destination::Model {
                endpoint: cheapest.clone(),
                why: "strategy: cheapest eligible",
            },
            Strategy::MostCapable => Destination::Model {
                endpoint: most_capable.clone(),
                why: "strategy: most capable eligible",
            },
            Strategy::GuardAdmission => {
                // With no calibrated guard there is no evidence a small model suffices, so take
                // the most capable eligible endpoint. Silence is not assent.
                let Some(guard) = &self.guard else {
                    return Destination::Model {
                        endpoint: most_capable.clone(),
                        why: "no guard calibrated — escalated rather than assumed",
                    };
                };
                if guard.admits(&Sketch::of(&need.text)) {
                    Destination::Model {
                        endpoint: cheapest.clone(),
                        why: "guard admitted: resembles requests a small model already handled",
                    }
                } else {
                    Destination::Model {
                        endpoint: most_capable.clone(),
                        why: "guard tripped: out of distribution, escalated",
                    }
                }
            }
        }
    }

    /// Name the binding constraint, so a refusal is actionable rather than a shrug.
    fn why_nothing_fits(&self, need: &Need) -> String {
        let floor = need.min_tier.unwrap_or(Tier::Small);
        let at_floor = self.endpoints.iter().filter(|e| e.tier >= floor).count();
        if at_floor == 0 {
            return format!("no endpoint at or above tier {}", floor.label());
        }
        let largest = self
            .endpoints
            .iter()
            .filter(|e| e.tier >= floor)
            .filter(|e| !need.tools || e.supports_tools)
            // Role is a capability filter, not a preference: a Development endpoint handed
            // Research work serves it badly, which is the failure the R&D split exists to avoid.
            .filter(|e| e.role.serves(need.role))
            .map(|e| e.context)
            .max();
        match largest {
            None => "no eligible endpoint supports tools".to_string(),
            Some(max_ctx) => format!(
                "needs {} tokens; largest eligible window is {max_ctx} — refused rather than \
                 truncated, because truncation happens inside the server and returns a confident \
                 answer computed from the wrong prompt",
                need.tokens
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local() -> Endpoint {
        // The real one: LFM2.5-8B-A1B, 161k YaRN-extended window, function calling.
        Endpoint::new(
            "lfm2.5-8b-a1b",
            "http://10.0.63.10:8081/v1",
            Tier::Small,
            161_000,
            true,
        )
    }
    fn mid() -> Endpoint {
        Endpoint::new("medium", "http://mid/v1", Tier::Medium, 200_000, true)
    }
    fn frontier() -> Endpoint {
        Endpoint::new(
            "frontier",
            "http://frontier/v1",
            Tier::Frontier,
            1_000_000,
            true,
        )
    }
    fn yard() -> Switchyard {
        Switchyard::new(vec![local(), mid(), frontier()])
    }

    fn witnessed() -> Vec<String> {
        (0..24)
            .map(|i| format!("read the file at src/module_{i}.rs and summarise its public surface"))
            .collect()
    }

    #[test]
    fn a_witnessed_shaped_request_goes_to_the_small_local_model() {
        let y = yard().calibrated_on(&witnessed(), 100);
        let d = y.route(&Need::new(
            "read the file at src/module_99.rs and summarise its public surface",
            4_000,
        ));
        assert_eq!(d.tier(), Some(Tier::Small));
    }

    #[test]
    fn an_out_of_distribution_request_escalates_instead_of_guessing() {
        let y = yard().calibrated_on(&witnessed(), 100);
        let d = y.route(&Need::new(
            "zx qq vv unrelated tokens nothing like anything witnessed before",
            4_000,
        ));
        assert_eq!(d.tier(), Some(Tier::Frontier));
    }

    #[test]
    fn without_a_guard_it_escalates_because_silence_is_not_assent() {
        let d = yard().route(&Need::new("anything at all", 1_000));
        assert_eq!(d.tier(), Some(Tier::Frontier));
        match d {
            Destination::Model { why, .. } => assert!(why.contains("no guard")),
            Destination::Refused { .. } => panic!("should have routed"),
        }
    }

    #[test]
    fn a_request_larger_than_every_window_is_refused_never_truncated() {
        let y = Switchyard::new(vec![local()]).calibrated_on(&witnessed(), 100);
        let d = y.route(&Need::new("read the file at src/x.rs", 500_000));
        assert!(d.is_refused());
        match d {
            Destination::Refused { reason } => {
                assert!(
                    reason.contains("161000"),
                    "reason names the real limit: {reason}"
                );
                assert!(reason.contains("truncat"));
            }
            Destination::Model { .. } => panic!("must not route a request it cannot hold"),
        }
    }

    #[test]
    fn context_is_a_hard_filter_that_the_guard_cannot_override() {
        // The guard would happily admit this text; the window still rules it out.
        let y = Switchyard::new(vec![local(), frontier()]).calibrated_on(&witnessed(), 100);
        let d = y.route(&Need::new(
            "read the file at src/module_3.rs and summarise its public surface",
            300_000,
        ));
        assert_eq!(
            d.tier(),
            Some(Tier::Frontier),
            "the 161k endpoint is ineligible"
        );
    }

    #[test]
    fn a_tool_request_never_reaches_a_model_without_function_calling() {
        let no_tools = Endpoint::new("small-notools", "http://nt/v1", Tier::Small, 161_000, false);
        let y = Switchyard::new(vec![no_tools, frontier()]).calibrated_on(&witnessed(), 100);
        let d = y.route(&Need::new("read the file at src/module_3.rs", 2_000).with_tools());
        assert_eq!(d.tier(), Some(Tier::Frontier));
    }

    #[test]
    fn a_caller_floor_is_respected_even_when_the_guard_admits() {
        let y = yard().calibrated_on(&witnessed(), 100);
        let d = y.route(
            &Need::new(
                "read the file at src/module_3.rs and summarise its public surface",
                4_000,
            )
            .at_least(Tier::Medium),
        );
        assert_eq!(d.tier(), Some(Tier::Medium));
    }

    #[test]
    fn every_route_carries_the_rule_that_chose_it() {
        let y = yard().calibrated_on(&witnessed(), 100);
        for need in [
            Need::new(
                "read the file at src/module_1.rs and summarise its public surface",
                100,
            ),
            Need::new("qqq zzz vvv", 100),
        ] {
            match y.route(&need) {
                Destination::Model { why, .. } => assert!(!why.is_empty()),
                Destination::Refused { reason } => assert!(!reason.is_empty()),
            }
        }
    }

    #[test]
    fn an_empty_switchyard_refuses_and_says_so() {
        let d = Switchyard::new(Vec::new()).route(&Need::new("x", 10));
        assert!(d.is_refused());
    }

    #[test]
    fn a_third_attempt_escalates_even_when_the_guard_would_admit() {
        let y = yard().calibrated_on(&witnessed(), 100);
        let need = Need::new(
            "read the file at src/module_3.rs and summarise its public surface",
            4_000,
        );
        assert_eq!(
            y.route(&need).tier(),
            Some(Tier::Small),
            "first attempt is small"
        );

        let stage = Stage {
            attempt: 3,
            ..Default::default()
        };
        assert_eq!(
            y.route_staged(&need, &stage).tier(),
            Some(Tier::Frontier),
            "resemblance is not the question once the same work has failed twice"
        );
    }

    #[test]
    fn a_human_correction_escalates_immediately() {
        let y = yard().calibrated_on(&witnessed(), 100);
        let need = Need::new("read the file at src/module_3.rs and summarise it", 1_000);
        let stage = Stage {
            corrected: true,
            ..Default::default()
        };
        assert_eq!(y.route_staged(&need, &stage).tier(), Some(Tier::Frontier));
    }

    #[test]
    fn one_error_alone_does_not_escalate_because_errors_are_routine() {
        // 5.92% of all recorded tool calls error. Escalating on the first one would escalate
        // constantly and learn nothing.
        let y = yard().calibrated_on(&witnessed(), 100);
        let need = Need::new(
            "read the file at src/module_3.rs and summarise its public surface",
            1_000,
        );
        let stage = Stage {
            last_call_errored: true,
            attempt: 1,
            ..Default::default()
        };
        assert_eq!(y.route_staged(&need, &stage).tier(), Some(Tier::Small));
    }

    #[test]
    fn the_stage_can_only_escalate_never_lower_the_tier() {
        // Guard trips (frontier); a clean stage must not pull it back down to small.
        let y = yard().calibrated_on(&witnessed(), 100);
        let need = Need::new("qqq zzz vvv nothing like the witnesses", 1_000);
        assert_eq!(
            y.route_staged(&need, &Stage::default()).tier(),
            Some(Tier::Frontier)
        );
    }

    #[test]
    fn a_downed_endpoint_stops_being_routable_and_can_come_back() {
        let mut y = yard().calibrated_on(&witnessed(), 100);
        let need = Need::new(
            "read the file at src/module_3.rs and summarise its public surface",
            4_000,
        );
        assert_eq!(y.route(&need).tier(), Some(Tier::Small));

        y.mark_down("lfm2.5-8b-a1b");
        assert!(!y.is_up("lfm2.5-8b-a1b"));
        assert_eq!(
            y.route(&need).tier(),
            Some(Tier::Medium),
            "a dead node must never be routed to silently"
        );

        y.mark_up("lfm2.5-8b-a1b");
        assert_eq!(
            y.route(&need).tier(),
            Some(Tier::Small),
            "and it returns without a rebuild"
        );
    }

    #[test]
    fn registering_an_endpoint_at_runtime_makes_it_routable() {
        let mut y = Switchyard::new(vec![frontier()]).calibrated_on(&witnessed(), 100);
        let need = Need::new(
            "read the file at src/module_3.rs and summarise its public surface",
            4_000,
        );
        assert_eq!(
            y.route(&need).tier(),
            Some(Tier::Frontier),
            "only frontier exists"
        );
        y.register(local());
        assert_eq!(
            y.route(&need).tier(),
            Some(Tier::Small),
            "the canary came up"
        );
    }

    #[test]
    fn re_registering_replaces_rather_than_duplicates() {
        let mut y = yard();
        let n = y.endpoints().len();
        y.register(Endpoint::new(
            "lfm2.5-8b-a1b",
            "http://new/v1",
            Tier::Small,
            200_000,
            true,
        ));
        assert_eq!(y.endpoints().len(), n, "same name replaces");
        assert!(y.endpoints().iter().any(|e| e.url == "http://new/v1"));
    }

    #[test]
    fn an_explicit_strategy_overrides_the_guard() {
        let need = Need::new("qqq zzz vvv nothing like the witnesses", 1_000);
        let cheap = yard()
            .calibrated_on(&witnessed(), 100)
            .with_strategy(Strategy::CheapestFirst);
        assert_eq!(
            cheap.route(&need).tier(),
            Some(Tier::Small),
            "guard would have escalated"
        );
    }

    #[test]
    fn a_research_request_never_reaches_a_development_only_endpoint() {
        // The R&D-Agent split: one backend is not both, and routing there anyway is the failure
        // the +7.8pp came from avoiding.
        let dev = Endpoint::new("dev", "http://dev/v1", Tier::Small, 161_000, true)
            .for_role(Role::Development);
        let research = Endpoint::new("research", "http://res/v1", Tier::Frontier, 200_000, true)
            .for_role(Role::Research);
        let y = Switchyard::new(vec![dev, research]).calibrated_on(&witnessed(), 100);

        let r = y.route(
            &Need::new("read the file at src/module_3.rs and summarise it", 4_000)
                .for_role(Role::Research),
        );
        assert_eq!(
            r.tier(),
            Some(Tier::Frontier),
            "only the research endpoint is eligible"
        );
    }

    #[test]
    fn development_work_takes_the_cheap_specialist_even_when_a_frontier_exists() {
        let dev = Endpoint::new("dev", "http://dev/v1", Tier::Small, 161_000, true)
            .for_role(Role::Development);
        let research = Endpoint::new("research", "http://res/v1", Tier::Frontier, 200_000, true)
            .for_role(Role::Research);
        let y = Switchyard::new(vec![dev, research]).calibrated_on(&witnessed(), 100);

        let d = y.route(
            &Need::new(
                "read the file at src/module_3.rs and summarise its public surface",
                4_000,
            )
            .for_role(Role::Development),
        );
        assert_eq!(d.tier(), Some(Tier::Small));
    }

    #[test]
    fn role_is_orthogonal_to_tier_not_a_rename_of_it() {
        // A guard that TRIPS would escalate on tier; role can still pin it to the only endpoint
        // that does that kind of work, even though that endpoint is the cheap one.
        let dev = Endpoint::new("dev", "http://dev/v1", Tier::Small, 161_000, true)
            .for_role(Role::Development);
        let y = Switchyard::new(vec![dev]).calibrated_on(&witnessed(), 100);
        let out_of_dist =
            Need::new("qqq zzz vvv nothing like the witnesses", 1_000).for_role(Role::Development);
        assert_eq!(
            y.route(&out_of_dist).tier(),
            Some(Tier::Small),
            "escalation has nowhere to go; role decided eligibility, tier only ordered it"
        );
    }

    #[test]
    fn an_unspecified_role_matches_any_endpoint() {
        let dev = Endpoint::new("dev", "http://dev/v1", Tier::Small, 161_000, true)
            .for_role(Role::Development);
        let y = Switchyard::new(vec![dev]).calibrated_on(&witnessed(), 100);
        assert!(Role::Development.serves(Role::Any));
        assert!(Role::Any.serves(Role::Research));
        assert!(!Role::Development.serves(Role::Research));
        assert!(y
            .route(&Need::new(
                "read the file at src/module_3.rs and summarise it",
                100
            ))
            .tier()
            .is_some());
    }

    #[test]
    fn tiers_order_by_cost_so_min_is_cheapest() {
        assert!(Tier::Small < Tier::Medium);
        assert!(Tier::Medium < Tier::Frontier);
    }
}
