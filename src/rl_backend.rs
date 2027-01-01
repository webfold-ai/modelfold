//! Policy adapters to Modelfold's inference layout, Boost and Wirefold.
use crate::rl::{Head, Replay, Step};
use crate::LinearHead;

impl From<&Head> for LinearHead {
    fn from(h: &Head) -> Self {
        let (d, k) = h.shape();
        let mut weight = vec![0.; d * k];
        for j in 0..k {
            for i in 0..d {
                weight[j * d + i] = h.weights()[i * k + j];
            }
        }
        Self {
            in_features: d,
            out_features: k,
            weight,
            bias: h.weights()[d * k..].to_vec(),
        }
    }
}

/// A gradient-boosted continuous policy with shared train-only feature bins.
pub struct BoostPolicy {
    edges: Vec<Vec<f64>>,
    models: Vec<boost::GbmModel>,
}
impl BoostPolicy {
    /// Fit one squared-loss ensemble per action coordinate, sharing the binning.
    pub fn fit(x: &[f64], dim: usize, y: &[f64], outputs: usize, rounds: u32) -> Option<Self> {
        if dim == 0
            || outputs == 0
            || rounds == 0
            || x.is_empty()
            || x.len() % dim != 0
            || x.len() / dim > u32::MAX as usize
            || (x.len() / dim).checked_mul(outputs)? != y.len()
            || !x.iter().chain(y).all(|v| v.is_finite())
        {
            return None;
        }
        let mut edges = Vec::new();
        let mut bins = Vec::new();
        for j in 0..dim {
            let col: Vec<_> = x[j..].iter().step_by(dim).copied().collect();
            let cuts = boost::fit_quantile_edges(&col, 64);
            bins.push(boost::apply_quantile_edges(&col, &cuts));
            edges.push(cuts);
        }
        let mut models = Vec::new();
        for j in 0..outputs {
            let target: Vec<_> = y[j..].iter().step_by(outputs).copied().collect();
            models.push(boost::train_gbm(
                &bins,
                &target,
                64,
                1.,
                0.,
                6,
                4,
                rounds,
                0.1,
                boost::Loss::Squared,
            ));
        }
        Some(Self { edges, models })
    }
    /// Raw action coordinates before environment-specific clipping.
    pub fn predict(&self, state: &[f64]) -> Option<Vec<f64>> {
        if state.len() != self.edges.len() || !state.iter().all(|x| x.is_finite()) {
            return None;
        }
        let row: Vec<_> = state
            .iter()
            .zip(&self.edges)
            .map(|(x, cuts)| cuts.partition_point(|e| e < x) as u32)
            .collect();
        let y: Vec<_> = self.models.iter().map(|m| m.predict_row(&row)).collect();
        y.iter().all(|v| v.is_finite()).then_some(y)
    }
}

#[cfg(feature = "codec")]
impl Replay {
    /// Write a single complete discrete trajectory using the Wirefold codec.
    /// Validate the transition sequence through the same admission path as live replay.
    pub fn encode_episode(episode: &[Step], dim: usize, actions: usize) -> Option<Vec<u8>> {
        let mut check = Self::new(episode.len(), dim, actions)?;
        if !check.append(episode.to_vec()) {
            return None;
        }
        let mut raw = Vec::new();
        for s in episode {
            for v in s.state.iter().chain(&s.next).chain([&s.reward]) {
                raw.extend_from_slice(&v.to_le_bytes());
            }
            raw.extend_from_slice(&(s.action as u64).to_le_bytes());
            raw.extend_from_slice(&[u8::from(s.terminal), u8::from(s.truncated)]);
        }
        let mut out = b"RLTRAJ01".to_vec();
        for n in [dim, actions, episode.len()] {
            out.extend_from_slice(&(n as u64).to_le_bytes());
        }
        out.extend_from_slice(&wirefold::codec::compress(&raw));
        crate::integrity::seal(&mut out);
        Some(out)
    }
    /// Read a trusted local archive, checking its checksum and schema before admission.
    /// This format provides corruption detection only. Authenticate external sources separately.
    pub fn restore_episode(&mut self, bytes: &[u8]) -> bool {
        self.decode_episode(bytes).is_some_and(|ep| self.append(ep))
    }
    fn decode_episode(&self, bytes: &[u8]) -> Option<Vec<Step>> {
        let body = crate::integrity::unseal(bytes, "trajectory")
            .ok()?
            .strip_prefix(b"RLTRAJ01")?;
        let number = |b: &[u8]| usize::try_from(u64::from_le_bytes(b.try_into().ok()?)).ok();
        let d = number(body.get(..8)?)?;
        let actions = number(body.get(8..16)?)?;
        let n = number(body.get(16..24)?)?;
        if (d, actions) != self.schema() || n == 0 || n > self.capacity() {
            return None;
        }
        let stride = d.checked_mul(16)?.checked_add(18)?;
        let size = stride.checked_mul(n)?;
        let raw = wirefold::codec::try_decompress(&body[24..]).ok()?;
        if raw.len() != size {
            return None;
        }
        let mut ep = Vec::new();
        for row in raw.chunks_exact(stride) {
            let mut chunks = row.chunks_exact(8);
            let mut value = || chunks.next()?.try_into().ok().map(f64::from_le_bytes);
            let state = (0..d).map(|_| value()).collect::<Option<Vec<_>>>()?;
            let next = (0..d).map(|_| value()).collect::<Option<Vec<_>>>()?;
            let reward = value()?;
            let action = number(chunks.next()?)?;
            let flags = chunks.remainder();
            if flags.iter().any(|&f| f > 1) {
                return None;
            }
            ep.push(Step {
                state,
                next,
                reward,
                action,
                terminal: flags[0] == 1,
                truncated: flags[1] == 1,
            });
        }
        Some(ep)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "codec")]
    #[test]
    fn trajectory_round_trip() {
        let step = Step {
            state: vec![1.],
            next: vec![2.],
            action: 1,
            reward: -0.5,
            terminal: false,
            truncated: true,
        };
        let mut data = Replay::encode_episode(&[step], 1, 2).unwrap();
        let mut r = Replay::new(3, 1, 2).unwrap();
        assert!(r.restore_episode(&data));
        assert!(r.get(0).unwrap().truncated);
        data[10] ^= 1;
        assert!(!r.restore_episode(&data));
        assert_eq!(r.len(), 1);
    }
    #[test]
    fn boosted_imitation() {
        let x: Vec<_> = (0..128).map(f64::from).collect();
        let y: Vec<_> = x.iter().map(|v| if *v < 64. { -1. } else { 1. }).collect();
        let p = BoostPolicy::fit(&x, 1, &y, 1, 8).unwrap();
        assert!(p.predict(&[10.]).unwrap()[0] < 0.);
        assert!(p.predict(&[110.]).unwrap()[0] > 0.);
        assert!(p.predict(&[f64::NAN]).is_none());
    }
}
