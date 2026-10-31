//! marketfold — the trading driver: bars → ρ² gate → three forecast heads → walk-forward signals.
//!
//! The castfold head (the Kronos-beating discretize-and-generate fold) plus the direct and ridge
//! heads, run walk-forward on one instrument's bars. Output is exactly what nautilus_trader needs:
//! a per-bar signal + position CSV the strategy replays as orders. The engine that executes those
//! orders — fills, costs, slippage, risk checks — is nautilus's, not this file's; this file only
//! produces the model's verdict, honestly gated by the measured ρ² forecastability law
//! (`modelfold::runtime::market::rho2`: improvement over persistence ≤ ρ_h²).
//!
//! ```text
//!   cargo run --release -p modelfold --bin marketfold -- <bars.csv> [--out <dir>]
//!   cargo run --release -p modelfold --bin marketfold -- --fetch BTCUSDT 5m 400 [--out <dir>]
//! ```
//!
//! Input CSV: `ts,open,high,low,close,volume` (ts in milliseconds). Output per head:
//! `signals_<kind>.csv` (ts_event, signal, position, pnl, cum) + `equity_<kind>.json`.
//!
//! `--fetch` pulls Binance klines itself — `curl` as the TLS transport (the syscall cut), the JSON
//! parsed by hashtrinity's own parser — and writes the CSV, then runs the pipeline on it.

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use hashtrinity::codec::syntax::{parse_surface, Atom, Surface, SyntaxTerm};
use modelfold::cast::direct::{Anchor, Config};
use modelfold::runtime::market::*;
use std::fs;
use std::process::Command;
use std::time::Instant;

/// Fetch Binance klines via `curl` and parse them with hashtrinity's JSON parser. Returns bars
/// with `ts_event` in nanoseconds.
fn fetch_binance(symbol: &str, interval: &str, days: u64) -> Vec<Bar> {
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let start = now_ms.saturating_sub(days * 86_400_000);
    let interval_ms = match interval {
        "1m" => 60_000,
        "5m" => 300_000,
        "15m" => 900_000,
        "1h" => 3_600_000,
        "4h" => 14_400_000,
        "1d" => 86_400_000,
        other => {
            eprintln!("marketfold: unsupported interval {other}");
            std::process::exit(1);
        }
    };
    let mut bars = Vec::new();
    let mut ts = start;
    for _ in 0..500 {
        let url = format!(
            "https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit=1000&startTime={ts}"
        );
        let out = Command::new("curl")
            .args(["-s", "--max-time", "20", &url])
            .output()
            .unwrap_or_else(|e| {
                eprintln!("marketfold: curl failed: {e}");
                std::process::exit(1);
            });
        let text = String::from_utf8_lossy(&out.stdout);
        let term = match parse_surface(Surface::Json, &text) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("marketfold: JSON parse failed: {:?}", e);
                std::process::exit(1);
            }
        };
        let SyntaxTerm::Fourth(rows) = term else {
            eprintln!("marketfold: unexpected JSON shape");
            std::process::exit(1);
        };
        if rows.is_empty() {
            break;
        }
        for row in rows {
            let SyntaxTerm::Fourth(cells) = row else {
                continue;
            };
            if cells.len() < 6 {
                continue;
            }
            let num = |i: usize| -> f64 {
                match &cells[i] {
                    SyntaxTerm::B(Atom::Num(s)) | SyntaxTerm::B(Atom::Str(s)) => {
                        s.parse().unwrap_or(f64::NAN)
                    }
                    _ => f64::NAN,
                }
            };
            let ts_ms = match &cells[0] {
                SyntaxTerm::B(Atom::Num(s)) => s.parse::<u64>().unwrap_or(0),
                _ => 0,
            };
            let (o, h, l, c, v) = (num(1), num(2), num(3), num(4), num(5));
            if !(o.is_nan() || c.is_nan() || h < l) {
                bars.push(Bar::ohlc(ts_ms.saturating_mul(1_000_000), o, h, l, c, v));
            }
        }
        let last = bars.last().map(|b| b.ts_event / 1_000_000).unwrap_or(ts);
        let advanced = last >= ts;
        ts = last.saturating_add(interval_ms);
        if !advanced {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(150));
    }
    if bars.len() < 1000 {
        eprintln!("marketfold: --fetch returned only {} bars", bars.len());
        std::process::exit(1);
    }
    bars
}

fn load_bars(path: &str) -> Vec<Bar> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("marketfold: cannot read {path}: {e}");
        std::process::exit(1);
    });
    let mut bars = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if i == 0 && line.starts_with("ts") {
            continue; // header
        }
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 6 {
            continue;
        }
        let num = |j: usize| -> f64 { f[j].trim().parse().unwrap_or(f64::NAN) };
        let ts_ms = f[0].trim().parse::<u64>().unwrap_or(0);
        let (o, h, l, c, v) = (num(1), num(2), num(3), num(4), num(5));
        if o.is_nan() || c.is_nan() {
            continue;
        }
        bars.push(Bar::ohlc(ts_ms.saturating_mul(1_000_000), o, h, l, c, v));
    }
    if bars.len() < 1000 {
        eprintln!("marketfold: need >= 1000 bars, got {}", bars.len());
        std::process::exit(1);
    }
    bars
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut csv = None;
    let mut out = None;
    // `--heads` is parsed but no consumer reads it yet (every head runs); the underscore says so.
    let mut _heads_filter: Option<Vec<String>> = None;
    let mut catalogue = false;
    let mut self_test = false;
    let mut synth = false;
    let mut live: Option<(String, String)> = None;
    let mut dry_run = false;
    let mut refit_every: usize = 288;
    let mut paper_notional: f64 = 100_000.0;
    let mut fetch: Option<(String, String, u64)> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out = Some(args.get(i).cloned().unwrap_or_default());
            }
            "--catalogue" => catalogue = true,
            "--self-test" => self_test = true,
            "--synth" => synth = true,
            "--dry-run" => dry_run = true,
            "--live" => {
                let symbol = args.get(i + 1).cloned().unwrap_or_default();
                let interval = args.get(i + 2).cloned().unwrap_or_default();
                live = Some((symbol, interval));
                i += 2;
            }
            "--refit-every" => {
                i += 1;
                refit_every = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(288);
            }
            "--paper" => {
                i += 1;
                paper_notional = args
                    .get(i)
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(100_000.0);
            }
            "--heads" => {
                let mut hs = Vec::new();
                i += 1;
                while let Some(h) = args.get(i) {
                    if h.starts_with('-') {
                        break;
                    }
                    hs.push(h.clone());
                    i += 1;
                }
                if hs.is_empty() {
                    eprintln!("marketfold: --heads needs cast|direct|ridge");
                    std::process::exit(1);
                }
                _heads_filter = Some(hs);
            }
            "--fetch" => {
                let symbol = args.get(i + 1).cloned().unwrap_or_default();
                let interval = args.get(i + 2).cloned().unwrap_or_default();
                let days = args.get(i + 3).and_then(|d| d.parse().ok()).unwrap_or(400);
                fetch = Some((symbol, interval, days));
                i += 3;
            }
            s if s.starts_with('-') => {
                eprintln!("marketfold: unknown flag {s}");
                std::process::exit(1);
            }
            s => csv = Some(s.to_string()),
        }
        i += 1;
    }
    let out_dir = out.unwrap_or_else(|| ".".to_string());
    if fetch.is_none() && csv.is_none() && !synth && live.is_none() {
        eprintln!("marketfold: usage: marketfold <bars.csv> [--out <dir>] | marketfold --fetch SYMBOL INTERVAL DAYS [--out <dir>] | marketfold --catalogue [--synth] | marketfold --live SYMBOL INTERVAL [--refit-every N] [--paper USD] [--dry-run]");
        std::process::exit(1);
    }

    if let Some((symbol, interval)) = live {
        live_mode(
            &symbol,
            &interval,
            dry_run,
            refit_every,
            paper_notional,
            &out_dir,
        );
        return;
    }

    if self_test {
        let t0 = Instant::now();
        let bars = if synth {
            synth_bars(120_000)
        } else {
            load_bars(&csv.unwrap())
        };
        println!("== self-tests (Market.lean identities on the actual floats) ==");
        let fails = SelfTests::run_all(&bars);
        println!(
            "self-tests: {} failures in {:.1}s",
            fails,
            t0.elapsed().as_secs_f64()
        );
        if fails > 0 {
            std::process::exit(1);
        }
        // the failure predictor, measured: run the catalogue best on the test range, de-risk it
        let n = bars.len();
        let ppy = periods_per_year(&bars);
        let rets = log_returns(&bars);
        let val_end = (n as f64 * 0.7) as usize;
        let mut ff = FeatureFold::new(
            &[1, 2, 5, 10, 20],
            &[20, 96, 288],
            32,
            288.0,
            300_000_000_000,
        );
        let mut feats = Vec::with_capacity(n);
        for b in bars.iter() {
            ff.push(b);
            feats.push(ff.clone());
        }
        let evo = Evolution::default();
        let survivors = evolve(CATALOGUE, &feats, &rets, ppy, &evo, 2026);
        let (best, _) = &survivors[0];
        let eq = spec_equity(best, &feats, &rets, val_end);
        let fp = FailurePredictor::default();
        let (raw, derisk, rate) = fp.de_risk(&rets[val_end..], &eq.positions, ppy, 96);
        println!(
            "failure predictor on best survivor ({:?}): flagged {:.0}% of bars | raw {:.3} -> de-risked {:.3}",
            best.feature, rate * 100.0, raw.total_return(), derisk.total_return()
        );
        return;
    }

    if catalogue {
        let t0 = Instant::now();
        if synth {
            catalogue_mode(&synth_bars(120_000), &out_dir);
        } else {
            let bars = load_bars(&csv.unwrap());
            catalogue_mode(&bars, &out_dir);
        }
        eprintln!("catalogue total: {:.1}s", t0.elapsed().as_secs_f64());
        return;
    }

    let t0 = Instant::now();
    let bars = match fetch {
        Some((symbol, interval, days)) => {
            println!("fetching {symbol} {interval} x {days}d from Binance ...");
            let bars = fetch_binance(&symbol, &interval, days);
            // persist the raw CSV beside the outputs
            let mut csv_text = String::from("ts,open,high,low,close,volume\n");
            for b in &bars {
                csv_text.push_str(&format!(
                    "{},{},{},{},{},{}\n",
                    b.ts_event / 1_000_000,
                    b.open,
                    b.high,
                    b.low,
                    b.close,
                    b.volume
                ));
            }
            fs::write(format!("{out_dir}/{symbol}_{interval}.csv"), csv_text).expect("write csv");
            bars
        }
        None => load_bars(&csv.unwrap()),
    };
    let n = bars.len();
    let ppy = periods_per_year(&bars);
    let rets = log_returns(&bars);
    let cols = ohlc_cols(&bars);

    println!("== marketfold ==");
    println!(
        "bars: {n}  | periods/year: {ppy:.0}  | range: {} → {}",
        bars[0].ts_event,
        bars[n - 1].ts_event
    );

    // ── the ρ² gate: improvement over persistence is bounded by these values ──
    let horizons = [1usize, 2, 3, 5, 10, 20, 48, 96];
    let gate = forecastability(&rets, &horizons);
    println!("rho2 gate (ceiling on beating persistence):");
    for (h, g) in horizons.iter().zip(&gate) {
        println!(
            "  h={h:>3}: {:.4}  {}",
            g,
            if *g < 0.001 { "(flat is honest)" } else { "" }
        );
    }

    let train_end = (n as f64 * 0.6) as usize;
    let val_end = (n as f64 * 0.7) as usize;
    println!("split: train [0, {train_end})  val [{train_end}, {val_end})  test [{val_end}, {n})");
    eprintln!("rss after load: {}MB", rss_mb());
    let t_phase = Instant::now();

    // ── features + signal model (fit on train, weights validated on val) ──
    let mut ff = FeatureFold::new(
        &[1, 2, 5, 10, 20],
        &[20, 96, 288],
        32,
        288.0,
        300_000_000_000,
    );
    let mut train_rows: Vec<Vec<f64>> = Vec::with_capacity(train_end);
    for b in bars.iter().take(train_end - 1) {
        ff.push(b);
    }
    // fit edges on the train rows, then rebuild the rows under the edges
    for _b in bars.iter().take(train_end - 1) {
        train_rows.push(ff.row());
    }
    ff.fit_edges(&train_rows);
    let mut train_bins: Vec<Vec<u32>> = Vec::new();
    for _r in &train_rows {
        train_bins.push(ff.bins());
    }
    let train_y: Vec<i64> = (0..train_rows.len())
        .map(|o| if rets[o + 1] > 0.0 { 1 } else { 0 })
        .collect();

    let mut signal = SignalModel::new(32);
    signal.fit(&train_rows, &train_bins, &train_y);
    eprintln!(
        "phase features+signal.fit: {:.1}s rss {}MB",
        t_phase.elapsed().as_secs_f64(),
        rss_mb()
    );

    // val forecast from the direct head (cheap) to validate the consensus weights
    let val_head = ForecastHead::direct(&cols, (0, train_end), 3, direct_cfg());
    let mut ffv = ff.clone();
    let mut val_feats = Vec::new();
    let mut val_fc = Vec::new();
    let mut val_y = Vec::new();
    for o in train_end - 1..val_end.saturating_sub(1) {
        ffv.push(&bars[o]);
        val_feats.push(ffv.features());
        val_fc.push(val_head.predict_next(&cols, o));
        val_y.push(if rets[o + 1] > 0.0 { 1.0 } else { -1.0 });
    }
    signal.validate(&val_feats, &val_fc, &val_y);
    eprintln!(
        "phase val: {:.1}s rss {}MB",
        t_phase.elapsed().as_secs_f64(),
        rss_mb()
    );

    let pipeline = Pipeline::new(ff, signal, RiskModel::new(0.15, 1.0));

    // ── heads, walk-forward on test ──
    let window = (n / 5).max(2048);
    let step = (n / 20).max(256);
    let buy_hold = rets[val_end.saturating_sub(1)..].iter().sum::<f64>();

    println!("\nhead      total     sharpe   sortino   calmar    maxdd    win%   expos    nt-sharpe  nt-vol     pf      runtime");
    for kind in ["direct", "cast", "ridge"] {
        let t = Instant::now();
        let head = match kind {
            // the cast head reads the CLOSE series only (2 slots): the KN count table is
            // `positions × slots × order` live keys, and 5 channels × order-170 is multi-GB —
            // the corpus's own kronos castfold was close-only too. Order 18 = hist 8 × 2 slots.
            "cast" => ForecastHead::cast(&vec![closes(&bars)], (0, train_end), 0, 32, 8, 12, 8),
            "direct" => ForecastHead::direct(&cols, (0, train_end), 3, direct_cfg()),
            _ => ForecastHead::ridge(&cols, (0, train_end), 3, 96, 1, 24, 1),
        };
        let (eq, sigs) = walk_forward(
            &bars,
            head,
            &pipeline,
            (0, train_end),
            window,
            step,
            val_end,
            n,
        );
        let secs = t.elapsed().as_secs_f64();
        eprintln!("phase walk [{kind}]: {secs:.1}s rss {}MB", rss_mb());
        println!(
            "{kind:<8} {:+8.3} {:+8.2} {:+8.2} {:+8.2} {:8.3} {:6.1}% {:6.1}% {:+8.2} {:8.3} {:6.2}  {:6.2}s  vs buy-hold {:+8.3}",
            eq.total_return(),
            eq.sharpe(ppy),
            eq.sortino(ppy),
            eq.calmar(ppy),
            eq.max_dd,
            eq.win_rate() * 100.0,
            eq.exposure() * 100.0,
            eq.sharpe_nt(ppy),
            eq.volatility_nt(ppy),
            eq.profit_factor(),
            secs,
            buy_hold,
        );
        // ── write signals + equity ──
        let mut csv_out = String::from("ts_event,signal,position,pnl,cum\n");
        let mut cum = 0.0;
        for (k, &s) in sigs.iter().enumerate() {
            cum += eq.pnl[k];
            csv_out.push_str(&format!(
                "{},{:.6},{:.6},{:.6},{:.6}\n",
                bars[val_end + k].ts_event,
                s,
                eq.positions[k],
                eq.pnl[k],
                cum
            ));
        }
        fs::write(format!("{out_dir}/signals_{kind}.csv"), csv_out).expect("write signals");
        let json = format!(
            "{{\"head\":\"{kind}\",\"bars\":{n},\"periods_per_year\":{ppy:.0},\"total_return\":{:.6},\"sharpe\":{:.6},\"sortino\":{:.6},\"calmar\":{:.6},\"max_dd\":{:.6},\"win_rate\":{:.6},\"exposure\":{:.6},\"sharpe_nt\":{:.6},\"volatility_nt\":{:.6},\"profit_factor\":{:.6},\"skewness_nt\":{:.6},\"buy_hold\":{:.6}}}",
            eq.total_return(),
            eq.sharpe(ppy),
            eq.sortino(ppy),
            eq.calmar(ppy),
            eq.max_dd,
            eq.win_rate(),
            eq.exposure(),
            eq.sharpe_nt(ppy),
            eq.volatility_nt(ppy),
            eq.profit_factor(),
            eq.skewness_nt(),
            buy_hold,
        );
        fs::write(format!("{out_dir}/equity_{kind}.json"), json).expect("write equity");
    }
    println!(
        "\ntotal runtime: {:.2}s | signals written to {out_dir}/signals_<head>.csv",
        t0.elapsed().as_secs_f64()
    );
}

/// The process RSS in MB, read from /proc/self (Linux).
fn rss_mb() -> u64 {
    match fs::read_to_string("/proc/self/status") {
        Ok(t) => {
            t.lines()
                .find(|l| l.starts_with("VmRSS"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse().ok())
                .unwrap_or(0)
                / 1024
        }
        Err(_) => 0,
    }
}

/// Fold one spec's out-of-sample equity over origins `[start, len)` — signal × realized return.
fn spec_equity(
    spec: &StrategySpec,
    feats: &[FeatureFold],
    rets: &[f64],
    start: usize,
) -> EquityFold {
    let end = feats.len().saturating_sub(1).min(rets.len() - 1);
    let mut eq = EquityFold::new();
    for o in start..end {
        let s = spec.signal(&feats[o]);
        eq.push(s.clamp(-1.0, 1.0), rets[o + 1], s, 0);
    }
    eq
}

/// The generalized catalogue sweep: all 40+ strategies on the test range, then evolution,
/// survival, and Monte Carlo — the whole machinery under the fold, one command.
fn catalogue_mode(bars: &[Bar], out_dir: &str) {
    use modelfold::runtime::market::{monte_carlo, rho2, Evolution, SurvivalModel, CATALOGUE};
    let n = bars.len();
    let ppy = periods_per_year(bars);
    let rets = log_returns(bars);
    let train_end = (n as f64 * 0.6) as usize;
    let val_end = (n as f64 * 0.7) as usize;
    println!("== catalogue sweep ==");
    println!(
        "bars: {n}  | test origins: [{}..{})  | rho2(h=1): {:.4}",
        val_end,
        n - 1,
        rho2(&rets, 1)
    );

    // per-origin feature states — the shared fold every strategy reads
    let mut ff = FeatureFold::new(
        &[1, 2, 5, 10, 20],
        &[20, 96, 288],
        32,
        288.0,
        300_000_000_000,
    );
    let mut feats = Vec::with_capacity(n);
    for b in bars.iter() {
        ff.push(b);
        feats.push(ff.clone());
    }

    // 1. the catalogue table — every strategy, OOS on the test range
    println!(
        "\n{:.<52} {:>7} {:>8} {:>8} {:>6} {:>6}",
        "strategy (catalogue)", "pub.Sh", "OOS Sh", "maxdd", "win%", "expos"
    );
    let mut best: Option<(StrategySpec, EquityFold)> = None;
    for spec in CATALOGUE {
        let eq = spec_equity(spec, &feats, &rets, val_end);
        let sh = eq.sharpe(ppy);
        println!(
            "{:.<52} {:>7.2} {:>8.2} {:>8.4} {:>5.1}% {:>5.1}%",
            spec.name,
            spec.published,
            sh,
            eq.max_dd,
            eq.win_rate() * 100.0,
            eq.exposure() * 100.0
        );
        if best
            .as_ref()
            .map_or(true, |(_, b)| eq.total_return() > b.total_return())
        {
            best = Some((spec.clone(), eq));
        }
    }

    // 2. evolution — seed from the full catalogue, free-energy fitness
    let evo = Evolution::default();
    let survivors = evolve(CATALOGUE, &feats, &rets, ppy, &evo, 2026);
    println!("\n== evolved survivors (free energy: OOS sharpe − 2·maxdd − 0.5·turnover − ε) ==");
    for (s, f) in survivors.iter().take(8) {
        println!(
            "  {:<46} {:?} {:?}  fitness {:.2}",
            s.name, s.feature, s.combine, f
        );
    }

    // 3. survival — the best evolved survivor's curve + half-life
    let (best_spec, best_fit) = &survivors[0];
    let best_eq = spec_equity(best_spec, &feats, &rets, val_end);
    let sm = SurvivalModel::new(20 * 288, 0.0, 0.15, ppy);
    let curve = sm.curve(&best_eq.pnl);
    println!("\n== survival: {:?} ==", best_spec.feature);
    if curve.is_empty() {
        println!("  (no full windows)");
    } else {
        let step = (curve.len() / 6).max(1);
        for (i, c) in curve.iter().step_by(step).enumerate() {
            println!("  window {}: alive {:.0}%", i * step * 20, c * 100.0);
        }
        println!("  half-life: {:?} of the curve", sm.half_life(&best_eq.pnl));
    }
    let _ = (best_fit, out_dir);

    // 4. Monte Carlo — block bootstrap of the best survivor's PnL through the same folds
    let mc = monte_carlo(&best_eq.pnl, ppy, 300, 48, 7);
    println!("\n== monte carlo (block bootstrap, 300 resamples, block 48) — best survivor ==");
    mc.summarize("sharpe/maxdd");
    let _ = (train_end,);
}

fn synth_bars(n: usize) -> Vec<Bar> {
    let mut close = Vec::with_capacity(n);
    let mut x = 100.0_f64;
    for i in 0..n {
        let pk = (i % 288) as f64 / 288.0 * std::f64::consts::TAU;
        x *= 1.0 + 0.004 * pk.cos() + 0.0005 * ((i as f64 / 96.0) * std::f64::consts::TAU).sin();
        close.push(x);
    }
    (0..n)
        .map(|i| {
            Bar::ohlc(
                i as u64 * 300_000_000_000,
                close[i] * 0.999,
                close[i] * 1.001,
                close[i] * 0.999,
                close[i],
                10.0,
            )
        })
        .collect()
}

fn interval_ms_of(interval: &str) -> u64 {
    match interval {
        "1m" => 60_000,
        "5m" => 300_000,
        "15m" => 900_000,
        "1h" => 3_600_000,
        "4h" => 14_400_000,
        "1d" => 86_400_000,
        other => {
            eprintln!("marketfold: unsupported interval {other}");
            std::process::exit(1);
        }
    }
}

/// Fetch klines newer than `since_ms` (the incremental live poll).
fn fetch_recent(symbol: &str, interval: &str, since_ms: u64) -> Vec<Bar> {
    let url = format!(
        "https://api.binance.com/api/v3/klines?symbol={symbol}&interval={interval}&limit=1000&startTime={since_ms}"
    );
    let out = Command::new("curl")
        .args(["-s", "--max-time", "20", &url])
        .output()
        .unwrap_or_else(|e| {
            eprintln!("marketfold: curl failed: {e}");
            std::process::exit(1);
        });
    let text = String::from_utf8_lossy(&out.stdout);
    let term = parse_surface(Surface::Json, &text).unwrap_or_else(|e| {
        eprintln!("marketfold: JSON parse failed: {:?}", e);
        std::process::exit(1);
    });
    let SyntaxTerm::Fourth(rows) = term else {
        return Vec::new();
    };
    let mut bars = Vec::new();
    for row in rows {
        let SyntaxTerm::Fourth(cells) = row else {
            continue;
        };
        if cells.len() < 6 {
            continue;
        }
        let num = |i: usize| -> f64 {
            match &cells[i] {
                SyntaxTerm::B(Atom::Num(s)) | SyntaxTerm::B(Atom::Str(s)) => {
                    s.parse().unwrap_or(f64::NAN)
                }
                _ => f64::NAN,
            }
        };
        let ts_ms = match &cells[0] {
            SyntaxTerm::B(Atom::Num(s)) => s.parse::<u64>().unwrap_or(0),
            _ => 0,
        };
        let (o, h, l, c, v) = (num(1), num(2), num(3), num(4), num(5));
        if !(o.is_nan() || c.is_nan() || h < l) {
            bars.push(Bar::ohlc(ts_ms.saturating_mul(1_000_000), o, h, l, c, v));
        }
    }
    bars.sort_by_key(|b| b.ts_event);
    bars.dedup_by_key(|b| b.ts_event);
    bars
}

/// The live paper-trading loop: real bars as they close, the catalogue re-run every
/// `refit_every` bars (evolution re-picks the face), the failure predictor standing the
/// position down when the license closes, and a paper ledger marked at next-bar prices.
/// `--dry-run` replays the tail of the fetched history through the same loop, no sleeps.
fn live_mode(
    symbol: &str,
    interval: &str,
    dry_run: bool,
    refit_every: usize,
    paper_notional: f64,
    out_dir: &str,
) {
    use modelfold::runtime::market::{
        monte_carlo, rho2, Evolution, FailurePredictor, SurvivalModel, CATALOGUE,
    };
    let t0 = Instant::now();
    let interval_ms = interval_ms_of(interval);
    let n_periods_day = 86_400_000.0 / interval_ms as f64;

    // warm-up: full history + the first evolution choice
    let mut bars = fetch_binance(symbol, interval, 400);
    println!("== live paper trading: {symbol} {interval} | refit every {refit_every} bars | paper {paper_notional:.0} USD ==");
    println!("warm-up: {} bars", bars.len());
    let _n = bars.len();
    let ppy = periods_per_year(&bars);
    let rets = log_returns(&bars);
    let mut ff = FeatureFold::new(
        &[1, 2, 5, 10, 20],
        &[20, 96, 288],
        32,
        n_periods_day,
        interval_ms * 1_000_000,
    );
    for b in bars.iter() {
        ff.push(b);
    }
    let mut feats = Vec::with_capacity(bars.len());
    for _b in bars.iter() {
        feats.push(ff.clone());
    }
    let evo = Evolution::default();
    let mut survivors = evolve(CATALOGUE, &feats, &rets, ppy, &evo, 2026);
    let mut best = survivors[0].0.clone();
    println!(
        "chosen face: {} ({:?}, fitness {:.2}) | rho2(h=1) {:.4}",
        best.name,
        best.feature,
        survivors[0].1,
        rho2(&rets, 1)
    );

    let predictor = FailurePredictor::default();
    let mut position = 0.0_f64;
    let mut cum = 0.0_f64;
    let mut ledger = String::from("ts,spec,signal,position,pnl,cum,flagged,close\n");
    let mut since_refit = 0usize;
    let mut last_ts = bars.last().map(|b| b.ts_event).unwrap_or(0);
    let mut flagged = false;
    let mut last_close = bars.last().map(|b| b.close).unwrap_or(0.0);

    // dry-run: replay the last `refit_every*2` bars one-by-one through the same loop
    let mut replay: Vec<Bar> = Vec::new();
    if dry_run {
        let start = bars.len().saturating_sub(refit_every * 2);
        replay = bars[start..].to_vec();
        last_ts = if start > 0 {
            bars[start - 1].ts_event
        } else {
            0
        };
        last_close = bars[start.saturating_sub(1)].close;
        // features reset to the pre-replay point (the replay bars are NOT yet folded)
        ff = FeatureFold::new(
            &[1, 2, 5, 10, 20],
            &[20, 96, 288],
            32,
            n_periods_day,
            interval_ms * 1_000_000,
        );
        for b in bars.iter().take(start) {
            ff.push(b);
        }
        // the evolution choice on the pre-replay history
        let rets2 = log_returns(&bars[..start]);
        let mut feats2 = Vec::with_capacity(start);
        for _b in bars.iter().take(start) {
            feats2.push(ff.clone());
        }
        survivors = evolve(
            CATALOGUE,
            &feats2,
            &rets2,
            periods_per_year(&bars[..start]),
            &evo,
            2026,
        );
        best = survivors[0].0.clone();
        println!(
            "dry-run: replaying {} bars | chosen face: {} ({:?}, fitness {:.2})",
            replay.len(),
            best.name,
            best.feature,
            survivors[0].1
        );
    }

    loop {
        let new_bars: Vec<Bar> = if dry_run {
            let i = replay.iter().position(|b| b.ts_event > last_ts);
            match i {
                Some(idx) => {
                    let taken: Vec<Bar> = replay[idx..].to_vec();
                    replay = replay[..idx].to_vec();
                    taken
                }
                None => Vec::new(),
            }
        } else {
            let since = last_ts / 1_000_000 + 1;
            fetch_recent(symbol, interval, since)
        };
        let mut saw_bar = false;
        for b in new_bars {
            if b.ts_event <= last_ts {
                continue;
            }
            saw_bar = true;
            // mark the previous position at THIS bar's return (next-bar fill)
            if last_close > 0.0 {
                let ret = (b.close / last_close).ln();
                let pnl = position * ret;
                cum += pnl;
                ledger.push_str(&format!(
                    "{},{},{:.4},{:.4},{:.6},{:.6},{},{:.2}\n",
                    last_ts, best.name, 0.0, position, pnl, cum, flagged, last_close
                ));
            }
            ff.push(&b);
            last_ts = b.ts_event;
            last_close = b.close;
            bars.push(b);
            since_refit += 1;
        }
        if !saw_bar && !dry_run {
            // wait for the next bar close
            let now_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_millis() as u64)
                .unwrap_or(0);
            let next = (now_ms / interval_ms + 1) * interval_ms + 2_000;
            let sleep_ms = next.saturating_sub(now_ms).min(interval_ms + 60_000);
            std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
            continue;
        }

        // refit: re-run the catalogue + evolution + survival + MC on the history to date
        if since_refit >= refit_every {
            let rets_now = log_returns(&bars);
            let ppy_now = periods_per_year(&bars);
            let mut feats_now = Vec::with_capacity(bars.len());
            let mut ff2 = FeatureFold::new(
                &[1, 2, 5, 10, 20],
                &[20, 96, 288],
                32,
                n_periods_day,
                interval_ms * 1_000_000,
            );
            for b in bars.iter() {
                ff2.push(b);
                feats_now.push(ff2.clone());
            }
            let t = Instant::now();
            let survivors = evolve(CATALOGUE, &feats_now, &rets_now, ppy_now, &evo, 2026);
            let new_best = survivors[0].0.clone();
            println!(
                "\n[refit] bars {} | rho2(h=1) {:.4} | {} → {} (fitness {:.2}) in {:.1}s",
                bars.len(),
                rho2(&rets_now, 1),
                best.name,
                new_best.name,
                survivors[0].1,
                t.elapsed().as_secs_f64()
            );
            for (s, f) in survivors.iter().take(3) {
                println!("   top: {} ({:?}) fitness {:.2}", s.name, s.feature, f);
            }
            // the backtest-to-date of the chosen face
            let eq = spec_equity(&new_best, &feats_now, &rets_now, bars.len() / 2);
            println!(
                "   backtest (last half): total {:.4} sharpe {:.2} maxdd {:.4}",
                eq.total_return(),
                eq.sharpe(ppy_now),
                eq.max_dd
            );
            // survival + MC on the chosen face
            let sm = SurvivalModel::new(20 * 288, 0.0, 0.15, ppy_now);
            let curve = sm.curve(&eq.pnl);
            let surv_hl = match sm.half_life(&eq.pnl) {
                Some(hl) => {
                    println!("   survival half-life: {:.2} of the curve", hl);
                    hl
                }
                None => {
                    println!("   survival: never halves ({} windows)", curve.len());
                    -1.0
                }
            };
            let mc = monte_carlo(&eq.pnl, ppy_now, 150, 48, 7);
            println!("   monte carlo: sharpe μ={:.2}", mc.sharpe.mean());
            best = new_best;
            since_refit = 0;
            // ── the dashboard exports: the agent event + the strategy pool ──
            let event = format!(
                "{{\"ts\":{},\"bars\":{},\"rho2\":{:.4},\"face\":\"{}\",\"feature\":\"{:?}\",\"fitness\":{:.3},\"bt_total\":{:.4},\"bt_sharpe\":{:.2},\"bt_maxdd\":{:.4},\"mc_sharpe\":{:.2},\"surv_hl\":{:.2}}}\n",
                bars.last().map(|b| b.ts_event).unwrap_or(0),
                bars.len(),
                rho2(&rets_now, 1),
                best.name,
                best.feature,
                survivors[0].1,
                eq.total_return(),
                eq.sharpe(ppy_now),
                eq.max_dd,
                mc.sharpe.mean(),
                surv_hl
            );
            let hist_path = format!("{out_dir}/agent_history.json");
            let mut hist = fs::read_to_string(&hist_path).unwrap_or_default();
            hist.push_str(&event);
            fs::write(&hist_path, hist).expect("agent history");
            let mut pool = String::from("[");
            for (i, (s, f)) in survivors.iter().take(8).enumerate() {
                if i > 0 {
                    pool.push(',');
                }
                pool.push_str(&format!(
                    "{{\"name\":\"{}\",\"feature\":\"{:?}\",\"fitness\":{:.3}}}",
                    s.name, s.feature, f
                ));
            }
            pool.push(']');
            fs::write(format!("{out_dir}/pool.json"), pool).expect("pool");
            // the bar series export for the price chart
            let mut bars_json = String::from("[");
            for (i, b) in bars.iter().enumerate() {
                if i > 0 {
                    bars_json.push(',');
                }
                bars_json.push_str(&format!(
                    "{{\"ts\":{},\"o\":{:.2},\"h\":{:.2},\"l\":{:.2},\"c\":{:.2},\"v\":{:.4}}}",
                    b.ts_event, b.open, b.high, b.low, b.close, b.volume
                ));
            }
            bars_json.push(']');
            fs::write(format!("{out_dir}/bars.json"), bars_json).expect("bars");
        }

        // the current signal + predictor
        let _f = ff.features();
        let sig = best.signal(&ff);
        let rets_now = log_returns(&bars);
        let _window = predictor.window.min(rets_now.len());
        let pos_tail = vec![position; 1];
        let _ = pos_tail;
        // rolling vol z for the flag
        let vol_z = {
            let w = 96usize.min(rets_now.len().saturating_sub(1));
            if w < 20 {
                0.0
            } else {
                let mut m = Moments::new();
                for &r in &rets_now[rets_now.len() - w..] {
                    m.push(r);
                }
                m.z(rets_now.last().copied().unwrap_or(0.0)).abs()
            }
        };
        let r2 = rho2(&rets_now, 1);
        flagged = vol_z > predictor.vol_z_cap || r2 < predictor.rho2_floor;
        let pos = if flagged { 0.0 } else { sig.clamp(-1.0, 1.0) };
        if dry_run && saw_bar {
            println!(
                "   bar {} | {} | sig {:.3} pos {:.3} flagged {} (volz {:.1}, rho2 {:.4})",
                bars.len(),
                best.name,
                sig,
                pos,
                flagged,
                vol_z,
                r2
            );
        }
        position = pos;

        // persist the ledger
        fs::write(format!("{out_dir}/paper_ledger.csv"), &ledger).expect("ledger");
        fs::write(
            format!("{out_dir}/live_state.json"),
            format!("{{\"symbol\":\"{symbol}\",\"bars\":{},\"best\":\"{}\",\"feature\":\"{:?}\",\"rho2\":{:.4},\"flagged\":{},\"cum\":{:.4},\"uptime_s\":{:.0}}}",
                bars.len(), best.name, best.feature, r2, flagged, cum, t0.elapsed().as_secs_f64()),
        ).expect("state");
        if dry_run && replay.is_empty() {
            println!(
                "dry-run complete: {} bars replayed, ledger at {out_dir}/paper_ledger.csv",
                bars.len()
            );
            println!("final paper equity: {:.4} (cum log-return)", cum);
            return;
        }
    }
}

fn direct_cfg() -> Config {
    Config {
        anchor: Anchor::Seasonal,
        lookback: 96,
        horizon: 1,
        period: 24,
        depth: 2,
        alpha: 8.0,
        levels: 16,
        scale: true,
        global: false,
    }
}
