//! Offline control on feature-major ridge weights. The fitting callback accepts
//! a row-major design and targets and returns weights [features, outputs].
//! Callers can inject Statfold's ridge_many_with and Apeiron's add_upper
//! without coupling the public model type to a particular kernel revision.
use std::collections::VecDeque;

/// A fit consumes row-major state features with a final constant column.
pub type Solver<'a> = dyn Fn(&[f64], usize, &[f64], usize) -> Option<Vec<f64>> + 'a;

/// Multi-output policy or action-value estimator.
#[derive(Debug, Clone)]
pub struct Head {
    dim: usize,
    outputs: usize,
    weights: Vec<f64>,
}
impl Head {
    /// Input and output dimensions.
    pub fn shape(&self) -> (usize, usize) {
        (self.dim, self.outputs)
    }
    /// Feature-major matrix with intercept in the final row.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }
    /// Predict raw scores, rejecting dimension mismatch and overflow.
    pub fn predict(&self, state: &[f64]) -> Option<Vec<f64>> {
        if state.len() != self.dim {
            return None;
        }
        let mut y = self.weights[self.dim * self.outputs..].to_vec();
        for (x, row) in state.iter().zip(self.weights.chunks_exact(self.outputs)) {
            for (out, w) in y.iter_mut().zip(row) {
                *out += x * w;
            }
        }
        y.iter().all(|v| v.is_finite()).then_some(y)
    }
    /// Greedy discrete action with deterministic ties.
    pub fn greedy(&self, state: &[f64]) -> Option<usize> {
        let scores = self.predict(state)?;
        (0..scores.len()).max_by(|&i, &j| scores[i].total_cmp(&scores[j]))
    }
}

/// Fit a continuous policy. The caller defines the action bounds at execution.
pub fn clone_actions(
    x: &[f64],
    dim: usize,
    y: &[f64],
    outputs: usize,
    solve: &Solver<'_>,
) -> Option<Head> {
    if dim == 0
        || outputs == 0
        || x.is_empty()
        || x.len() % dim != 0
        || (x.len() / dim).checked_mul(outputs)? != y.len()
        || !x.iter().chain(y).all(|v| v.is_finite())
    {
        return None;
    }
    let width = dim.checked_add(1)?;
    let mut features = Vec::with_capacity((x.len() / dim).checked_mul(width)?);
    for row in x.chunks_exact(dim) {
        features.extend_from_slice(row);
        features.push(1.);
    }
    let weights = solve(&features, width, y, outputs)?;
    if weights.len() != width.checked_mul(outputs)? || !weights.iter().all(|w| w.is_finite()) {
        return None;
    }
    Some(Head {
        dim,
        outputs,
        weights,
    })
}

/// One-hot least-squares behaviour cloning.
pub fn clone_discrete(
    x: &[f64],
    dim: usize,
    actions: &[usize],
    classes: usize,
    solve: &Solver<'_>,
) -> Option<Head> {
    if classes == 0 || actions.iter().any(|&a| a >= classes) {
        return None;
    }
    let mut y = vec![0.; classes.checked_mul(actions.len())?];
    for (row, &a) in y.chunks_exact_mut(classes).zip(actions) {
        row[a] = 1.;
    }
    clone_actions(x, dim, &y, classes, solve)
}

/// A transition has an explicit successor, including on a time limit.
#[derive(Debug, Clone)]
pub struct Step {
    /// Current features.
    pub state: Vec<f64>,
    /// Executed action.
    pub action: usize,
    /// Immediate reward.
    pub reward: f64,
    /// Successor from the same trajectory.
    pub next: Vec<f64>,
    /// True environment terminal. Only these disable bootstrapping.
    pub terminal: bool,
    /// External time limit.
    pub truncated: bool,
}

/// Bounded FIFO replay. Eviction and insertion preserve complete episodes.
pub struct Replay {
    episodes: VecDeque<Vec<Step>>,
    limit: usize,
    count: usize,
    dim: usize,
    actions: usize,
}
impl Replay {
    /// Capacity in transitions.
    pub fn new(limit: usize, dim: usize, actions: usize) -> Option<Self> {
        (limit > 0 && dim > 0 && actions > 0).then(|| Self {
            episodes: VecDeque::new(),
            limit,
            count: 0,
            dim,
            actions,
        })
    }
    /// Reject invalid sequences without evicting existing data.
    pub fn append(&mut self, episode: Vec<Step>) -> bool {
        if episode.is_empty() || episode.len() > self.limit {
            return false;
        }
        for (i, s) in episode.iter().enumerate() {
            if s.state.len() != self.dim
                || s.next.len() != self.dim
                || s.action >= self.actions
                || !s.reward.is_finite()
                || !s.state.iter().chain(&s.next).all(|v| v.is_finite())
                || (s.terminal || s.truncated) != (i + 1 == episode.len())
                || (i > 0 && episode[i - 1].next != s.state)
            {
                return false;
            }
        }
        while self.count > self.limit - episode.len() {
            self.count -= self.episodes.pop_front().expect("nonempty replay").len();
        }
        self.count += episode.len();
        self.episodes.push_back(episode);
        true
    }
    /// Sample by externally generated uniform transition indices.
    pub fn get(&self, mut index: usize) -> Option<&Step> {
        for ep in &self.episodes {
            if index < ep.len() {
                return ep.get(index);
            }
            index -= ep.len();
        }
        None
    }
    /// Feature and action dimensions.
    pub fn schema(&self) -> (usize, usize) {
        (self.dim, self.actions)
    }
    /// Maximum retained transitions.
    pub fn capacity(&self) -> usize {
        self.limit
    }
    /// Current transition count.
    pub fn len(&self) -> usize {
        self.count
    }
    /// True before the first accepted trajectory.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    /// Fitted Q evaluation for a fixed policy. With no policy, perform
    /// fitted Q iteration. Recompute all targets from the previous frozen
    /// estimate. Reject unsupported actions instead of manufacturing values.
    pub fn fitted_q(
        &self,
        gamma: f64,
        rounds: usize,
        policy: Option<&dyn Fn(&[f64]) -> usize>,
        solve: &Solver<'_>,
    ) -> Option<Vec<Head>> {
        if !(0.0..=1.0).contains(&gamma) || rounds == 0 || self.actions > self.count {
            return None;
        }
        let mut groups = vec![Vec::new(); self.actions];
        for step in self.episodes.iter().flatten() {
            groups[step.action].push(step);
        }
        if groups.iter().any(Vec::is_empty) {
            return None;
        }
        let mut prev: Vec<Head> = Vec::new();
        for _ in 0..rounds {
            let mut next = Vec::new();
            for group in &groups {
                let mut x = Vec::new();
                let mut y = Vec::new();
                for s in group {
                    let v = if s.terminal || gamma == 0. {
                        0.
                    } else if let Some(pi) = policy {
                        let a = pi(&s.next);
                        if a >= self.actions {
                            return None;
                        }
                        if prev.is_empty() {
                            0.
                        } else {
                            prev[a].predict(&s.next)?[0]
                        }
                    } else if prev.is_empty() {
                        0.
                    } else {
                        let mut best = f64::NEG_INFINITY;
                        for head in &prev {
                            best = best.max(head.predict(&s.next)?[0]);
                        }
                        best
                    };
                    x.extend_from_slice(&s.state);
                    y.push(s.reward + gamma * v);
                }
                next.push(clone_actions(&x, self.dim, &y, 1, solve)?);
            }
            prev = next;
        }
        Some(prev)
    }
}

/// Fit a per-coordinate transform on training observations only.
#[derive(Debug, Clone)]
pub struct Standardizer {
    mean: Vec<f64>,
    scale: Vec<f64>,
}
impl Standardizer {
    /// Population standard deviations, with constant coordinates mapped to zero on training rows.
    pub fn fit(rows: &[f64], d: usize) -> Option<Self> {
        if d == 0 || rows.is_empty() || rows.len() % d != 0 || !rows.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut mean = vec![0.; d];
        let mut scale = vec![0.; d];
        for (i, row) in rows.chunks_exact(d).enumerate() {
            for j in 0..d {
                let delta = row[j] - mean[j];
                mean[j] += delta / (i + 1) as f64;
                scale[j] += delta * (row[j] - mean[j]);
            }
        }
        if !mean.iter().chain(&scale).all(|v| v.is_finite()) {
            return None;
        }
        for v in &mut scale {
            *v = (*v / (rows.len() / d) as f64).sqrt().max(1e-6);
        }
        Some(Self { mean, scale })
    }
    /// Apply the training transform to a state or scalar reward.
    pub fn apply(&self, row: &[f64]) -> Option<Vec<f64>> {
        if row.len() != self.mean.len() {
            return None;
        }
        let v: Vec<_> = row
            .iter()
            .zip(&self.mean)
            .zip(&self.scale)
            .map(|((x, m), s)| (x - m) / s)
            .collect();
        v.iter().all(|x| x.is_finite()).then_some(v)
    }
}

/// Discrete conservative Q penalty and its score gradient with stable log-sum-exp.
pub fn conservative(scores: &[f64], action: usize) -> Option<(f64, Vec<f64>)> {
    let observed = *scores.get(action)?;
    if !scores.iter().all(|x| x.is_finite()) {
        return None;
    }
    let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut grad: Vec<_> = scores.iter().map(|q| (q - peak).exp()).collect();
    let sum = grad.iter().sum::<f64>();
    for v in &mut grad {
        *v /= sum;
    }
    grad[action] -= 1.;
    let loss = (peak - observed) + sum.ln();
    loss.is_finite().then_some((loss, grad))
}

/// Per-episode discounted returns for trajectory conditioning.
/// A terminal cannot receive value from a later episode.
pub fn returns_to_go(episode: &[Step], gamma: f64, bootstrap: f64) -> Option<Vec<f64>> {
    if !(0.0..=1.0).contains(&gamma) || !bootstrap.is_finite() {
        return None;
    }
    let last = episode.last()?;
    if !last.terminal && !last.truncated {
        return None;
    }
    let mut carry = if last.terminal { 0. } else { bootstrap };
    let mut result = vec![0.; episode.len()];
    for (i, s) in episode.iter().enumerate().rev() {
        if i + 1 != episode.len() && (s.terminal || s.truncated || s.next != episode[i + 1].state) {
            return None;
        }
        carry = s.reward + gamma * carry;
        if !carry.is_finite() {
            return None;
        }
        result[i] = carry;
    }
    Some(result)
}

/// Fitted implicit Q learning with one linear Q per discrete action,
/// asymmetric value regression, and advantage-weighted cloning.
pub struct Implicit {
    /// Learned action values.
    pub q: Vec<Head>,
    /// Learned state value.
    pub value: Head,
    /// Policy scores for greedy decoding.
    pub actor: Head,
}
impl Replay {
    /// Fixed-iteration batch IQL. The caller supplies the ridge penalty through the solver.
    /// Exponential policy weights saturate at 100.
    pub fn implicit_q(
        &self,
        gamma: f64,
        rounds: usize,
        tau: f64,
        beta: f64,
        solve: &Solver<'_>,
    ) -> Option<Implicit> {
        if !(0.0..=1.0).contains(&gamma)
            || rounds == 0
            || !(tau > 0. && tau < 1.)
            || !beta.is_finite()
            || beta < 0.
            || self.actions > self.count
        {
            return None;
        }
        let rows: Vec<_> = self.episodes.iter().flatten().collect();
        let mut value: Option<Head> = None;
        let mut q = Vec::new();
        let width = self.dim + 1;
        let weighted = |weights: &[f64], targets: &[f64], k: usize| -> Option<Head> {
            let mut x = Vec::new();
            let mut y = Vec::new();
            for ((s, w), t) in rows.iter().zip(weights).zip(targets.chunks_exact(k)) {
                let scale = w.sqrt();
                x.extend(s.state.iter().map(|v| v * scale));
                x.push(scale);
                y.extend(t.iter().map(|v| v * scale));
            }
            let weights = solve(&x, width, &y, k)?;
            if weights.len() != width.checked_mul(k)? || !weights.iter().all(|w| w.is_finite()) {
                return None;
            }
            Some(Head {
                dim: self.dim,
                outputs: k,
                weights,
            })
        };
        let mut advantages = vec![0.; rows.len()];
        for _ in 0..rounds {
            q.clear();
            for action in 0..self.actions {
                let mut x = Vec::new();
                let mut y = Vec::new();
                for s in rows.iter().filter(|s| s.action == action) {
                    x.extend_from_slice(&s.state);
                    let next = match &value {
                        Some(v) if !s.terminal => v.predict(&s.next)?[0],
                        _ => 0.,
                    };
                    y.push(s.reward + gamma * next);
                }
                q.push(clone_actions(&x, self.dim, &y, 1, solve)?);
            }
            let mut targets = Vec::new();
            let mut weights = Vec::new();
            for s in &rows {
                let target = q[s.action].predict(&s.state)?[0];
                let current = match &value {
                    Some(v) => v.predict(&s.state)?[0],
                    None => 0.,
                };
                weights.push(if target > current { tau } else { 1. - tau });
                targets.push(target);
            }
            let v = weighted(&weights, &targets, 1)?;
            for ((a, s), t) in advantages.iter_mut().zip(&rows).zip(&targets) {
                *a = t - v.predict(&s.state)?[0];
            }
            value = Some(v);
        }
        let mut labels = vec![0.; rows.len().checked_mul(self.actions)?];
        for ((s, row), w) in rows
            .iter()
            .zip(labels.chunks_exact_mut(self.actions))
            .zip(&mut advantages)
        {
            row[s.action] = 1.;
            if !w.is_finite() {
                return None;
            }
            *w = (beta * *w).min(100f64.ln()).exp();
        }
        let actor = weighted(&advantages, &labels, self.actions)?;
        Some(Implicit {
            q,
            value: value?,
            actor,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn step(action: usize, reward: f64, terminal: bool) -> Step {
        Step {
            state: vec![0.],
            action,
            reward,
            next: vec![0.],
            terminal,
            truncated: !terminal,
        }
    }
    // Intercept-only oracle for the one-state MDP. Weighted rows carry sqrt(weight).
    fn mean(x: &[f64], d: usize, y: &[f64], k: usize) -> Option<Vec<f64>> {
        let mut w = vec![0.; d * k];
        let mut den = 0.;
        for (r, t) in x.chunks_exact(d).zip(y.chunks_exact(k)) {
            den += r[d - 1].powi(2);
            for j in 0..k {
                w[(d - 1) * k + j] += r[d - 1] * t[j];
            }
        }
        for v in &mut w {
            *v /= den;
        }
        Some(w)
    }
    #[test]
    fn timeout_and_policy() {
        let mut replay = Replay::new(2, 1, 2).unwrap();
        assert!(replay.append(vec![step(0, 1., false)]));
        assert!(replay.fitted_q(0.5, 2, None, &mean).is_none());
        assert!(replay.append(vec![step(1, 4., true)]));
        let fqi = replay.fitted_q(0.5, 2, None, &mean).unwrap();
        let fqe = replay.fitted_q(0.5, 2, Some(&|_| 0), &mean).unwrap();
        assert_eq!(fqi[0].predict(&[0.]), Some(vec![3.]));
        assert_eq!(fqe[0].predict(&[0.]), Some(vec![1.5]));
        assert_eq!(fqi[1].predict(&[0.]), Some(vec![4.]));
        assert!(replay.fitted_q(0.5, 2, Some(&|_| 2), &mean).is_none());
        let iql = replay.implicit_q(0., 4, 0.75, 2., &mean).unwrap();
        assert!((iql.value.predict(&[0.]).unwrap()[0] - 3.25).abs() < 1e-10);
        assert_eq!(iql.actor.greedy(&[0.]), Some(1));
        assert!(!replay.append(vec![step(2, 3., true)]));
        assert_eq!(replay.len(), 2);
        assert!(replay.append(vec![step(0, 7., true)]));
        assert_eq!(replay.get(0).unwrap().reward, 4.);
    }
    #[test]
    fn transforms() {
        let s = Standardizer::fit(&[1., 3., 3., 3.], 2).unwrap();
        assert_eq!(s.apply(&[1., 3.]), Some(vec![-1., 0.]));
        let (loss, g) = conservative(&[1000., 1000.], 1).unwrap();
        assert_eq!(g, vec![0.5, -0.5]);
        assert_eq!(loss, 2f64.ln());
        assert_eq!(returns_to_go(&[step(0, 2., true)], 0.5, 4.), Some(vec![2.]));
        assert_eq!(
            returns_to_go(&[step(0, 2., false)], 0.5, 4.),
            Some(vec![4.])
        );
        assert!(returns_to_go(&[step(0, 2., true), step(1, 3., true)], 1., 0.).is_none());
        assert_eq!(
            clone_discrete(&[0., 0., 0.], 1, &[1, 1, 0], 2, &mean)
                .unwrap()
                .greedy(&[0.]),
            Some(1)
        );
    }
}

/// Hyperparameters for linear discrete double Q learning with conservative regularisation.
#[derive(Clone, Copy)]
pub struct ConservativeConfig {
    /// Bellman discount.
    pub gamma: f64,
    /// Weight on logsumexp(Q) minus logged Q.
    pub alpha: f64,
    /// SGD step size.
    pub rate: f64,
    /// Number of updates between target copies.
    pub sync: usize,
    /// Samples per SGD update.
    pub batch: usize,
}
impl Replay {
    /// Fit discrete conservative action values with caller-supplied replay indices.
    /// The final minibatch must be complete. Truncations retain their successor.
    pub fn conservative_q(&self, c: ConservativeConfig, samples: &[usize]) -> Option<Head> {
        if !(0.0..=1.0).contains(&c.gamma)
            || !c.alpha.is_finite()
            || c.alpha < 0.
            || !c.rate.is_finite()
            || c.rate <= 0.
            || c.sync == 0
            || c.batch == 0
            || samples.is_empty()
            || samples.len() % c.batch != 0
            || self.actions > self.count
        {
            return None;
        }
        let rows: Vec<_> = self.episodes.iter().flatten().collect();
        let mut seen = vec![false; self.actions];
        for &i in samples {
            seen[rows.get(i)?.action] = true;
        }
        if !seen.into_iter().all(|v| v) {
            return None;
        }
        let len = self.dim.checked_add(1)?.checked_mul(self.actions)?;
        let mut head = Head {
            dim: self.dim,
            outputs: self.actions,
            weights: vec![0.; len],
        };
        let mut frozen = head.clone();
        let mut grad = vec![0.; len];
        for (step, batch) in samples.chunks_exact(c.batch).enumerate() {
            grad.fill(0.);
            for &i in batch {
                let s = rows[i];
                let bootstrap = if s.terminal {
                    0.
                } else {
                    let a = head.greedy(&s.next)?;
                    frozen.predict(&s.next)?[a]
                };
                let q = head.predict(&s.state)?;
                let (_, mut g) = conservative(&q, s.action)?;
                for v in &mut g {
                    *v *= c.alpha;
                }
                g[s.action] += (q[s.action] - s.reward - c.gamma * bootstrap).clamp(-1., 1.);
                for (row, x) in grad
                    .chunks_exact_mut(self.actions)
                    .zip(s.state.iter().copied().chain([1.]))
                {
                    for (v, d) in row.iter_mut().zip(&g) {
                        *v += x * d;
                    }
                }
            }
            for (w, delta) in head.weights.iter_mut().zip(&grad) {
                *w -= c.rate * delta / c.batch as f64;
                if !w.is_finite() {
                    return None;
                }
            }
            if (step + 1) % c.sync == 0 {
                frozen.clone_from(&head);
            }
        }
        Some(head)
    }
}

/// Fit action values for a frozen policy. Each input row concatenates state
/// features and action features. next contains the successor and the frozen
/// policy's selected action at that successor. Keep timeouts nonterminal.
pub fn evaluate_frozen(
    design: &[f64],
    next: &[f64],
    rewards: &[f64],
    terminals: &[bool],
    gamma: f64,
    rounds: usize,
    solve: &Solver<'_>,
) -> Option<Head> {
    let n = rewards.len();
    if n == 0
        || design.is_empty()
        || design.len() % n != 0
        || design.len() != next.len()
        || terminals.len() != n
        || rounds == 0
        || !(0.0..=1.0).contains(&gamma)
        || !next.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let dim = design.len() / n;
    let mut targets = rewards.to_vec();
    let mut model = clone_actions(design, dim, &targets, 1, solve)?;
    for _ in 1..rounds {
        for (i, row) in next.chunks_exact(dim).enumerate() {
            targets[i] = rewards[i]
                + if terminals[i] {
                    0.
                } else {
                    gamma * model.predict(row)?[0]
                };
        }
        model = clone_actions(design, dim, &targets, 1, solve)?;
    }
    Some(model)
}

#[cfg(test)]
mod control_tests {
    use super::*;
    #[test]
    fn conservative_prefers_reward_and_rejects_missing_coverage() {
        let mut data = Replay::new(2, 1, 2).unwrap();
        for action in 0..2 {
            assert!(data.append(vec![Step {
                state: vec![1.],
                action,
                reward: action as f64,
                next: vec![0.],
                terminal: true,
                truncated: false
            }]));
        }
        let cfg = ConservativeConfig {
            gamma: 0.99,
            alpha: 0.1,
            rate: 0.1,
            sync: 10,
            batch: 2,
        };
        assert!(data.conservative_q(cfg, &[0, 0]).is_none());
        assert!(data.conservative_q(cfg, &[0, 2]).is_none());
        let h = data.conservative_q(cfg, &[0, 1].repeat(100)).unwrap();
        assert_eq!(h.greedy(&[1.]), Some(1));
    }
    #[test]
    fn frozen_bootstraps_truncation_only() {
        let mean = |_: &[f64], _: usize, y: &[f64], _: usize| Some(vec![0., y[0]]);
        for (terminal, want) in [(true, 1.), (false, 1.75)] {
            let h = evaluate_frozen(&[0.], &[0.], &[1.], &[terminal], 0.5, 3, &mean).unwrap();
            assert_eq!(h.predict(&[0.]).unwrap()[0], want);
        }
    }
}
