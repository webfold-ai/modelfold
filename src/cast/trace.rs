//! `cast::trace` — the profiling primitive: `Trace` (named steps + durations), `trace(label, f)`,
//! and `print_trace` (the standard `tok=Xms fold=Xms bench=Xms` format). Replaces the
//! `t0 = Instant::now(); ...; println!("{}: {}ms", label, t0.elapsed().as_millis())` pattern in 30+ examples.

#![allow(missing_docs)]

use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct Step {
    pub name: String,
    pub duration: Duration,
}

#[derive(Clone, Debug, Default)]
pub struct Trace {
    pub steps: Vec<Step>,
}

impl Trace {
    pub fn new() -> Self {
        Self { steps: Vec::new() }
    }

    pub fn record(&mut self, name: &str, start: Instant) {
        self.steps.push(Step {
            name: name.to_string(),
            duration: start.elapsed(),
        });
    }

    pub fn total_ms(&self) -> u64 {
        self.steps
            .iter()
            .map(|s| s.duration.as_millis() as u64)
            .sum()
    }
}

pub fn trace<F: FnOnce() -> R, R>(label: &str, f: F) -> R {
    let start = Instant::now();
    let r = f();
    eprintln!("{}: {}ms", label, elapsed_ms(start));
    r
}

pub fn trace_into<F: FnOnce() -> R, R>(t: &mut Trace, label: &str, f: F) -> R {
    let start = Instant::now();
    let r = f();
    t.record(label, start);
    r
}

pub fn print_trace(t: &Trace) -> String {
    t.steps
        .iter()
        .map(|s| format!("{}={}ms", s.name, s.duration.as_millis()))
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn elapsed_ms(start: Instant) -> u64 {
    start.elapsed().as_millis() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_returns_value() {
        assert_eq!(trace("x", || 42), 42);
    }

    #[test]
    fn trace_into_records_steps() {
        let mut t = Trace::new();
        let a = trace_into(&mut t, "a", || 1);
        let b = trace_into(&mut t, "b", || 2);
        assert_eq!(a, 1);
        assert_eq!(b, 2);
        assert_eq!(t.steps.len(), 2);
        assert_eq!(t.steps[0].name, "a");
        assert_eq!(t.steps[1].name, "b");
    }

    #[test]
    fn print_trace_formats() {
        let empty = Trace::new();
        assert_eq!(print_trace(&empty), "");

        let mut t = Trace::new();
        t.steps.push(Step {
            name: "a".to_string(),
            duration: Duration::from_millis(10),
        });
        t.steps.push(Step {
            name: "b".to_string(),
            duration: Duration::from_millis(20),
        });
        assert_eq!(print_trace(&t), "a=10ms b=20ms");

        let mut one = Trace::new();
        one.steps.push(Step {
            name: "a".to_string(),
            duration: Duration::from_millis(0),
        });
        assert_eq!(print_trace(&one), "a=0ms");
    }

    #[test]
    fn total_ms_sums_steps() {
        let mut t = Trace::new();
        t.steps.push(Step {
            name: "a".to_string(),
            duration: Duration::from_millis(10),
        });
        t.steps.push(Step {
            name: "b".to_string(),
            duration: Duration::from_millis(25),
        });
        assert_eq!(t.total_ms(), 35);
    }

    #[test]
    fn step_clone_debug() {
        let s = Step {
            name: "s".to_string(),
            duration: Duration::from_millis(3),
        };
        let c = s.clone();
        assert_eq!(c.name, "s");
        assert_eq!(c.duration, Duration::from_millis(3));
        let dbg = format!("{:?}", c);
        assert!(dbg.contains("Step"));
        assert!(dbg.contains("s"));
    }
}
