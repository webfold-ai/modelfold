//! `foundation_dash` — the Foundation router's operational dashboard, in `marketfold_dash`'s
//! exact idiom (bedrock): KPI cards with verdicts first, decisions overlaid on the data they
//! acted on, every number beside its naive baseline, the routing graph as the system definition.
//! Not "internals as art" — the system acting on a real task.
//!
//! Runs [`Foundation::fit`] + backtest + break detection over EVERY series of a real GIFT-Eval
//! task and emits one self-contained-ish HTML page (echarts via CDN, same as `marketfold_dash`):
//!
//! * cards      — champion split, fleet skill vs seasonal-naive, win-rate, breaks flagged
//! * skill map  — per-series (naive MAE, champion MAE) scatter; the diagonal IS the verdict
//! * focus      — one series: history + forecast + band + detected breaks, champion named
//! * router     — the agent graph: series → three screened candidates (bits, MAE) → ledger →
//!   champion → the three served capabilities
//! * evidence   — the screen table for the focus series, and champion counts across the fleet
//!
//! ```text
//! CASTFOLD_DATA_DIR=fold/data cargo run --release -p modelfold --example foundation_dash -- \
//!   ett1_H_short /tmp/foundation_dash.html
//! ```

use modelfold::cast::foundation::{Foundation, Head};
use modelfold::cast::gift::SeriesSet;
use modelfold::cast::gluonts::season_for_freq;
use std::fmt::Write as _;

fn jf(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "null".into()
    }
}
fn jarr(vs: &[f64]) -> String {
    let mut s = String::from("[");
    for (i, v) in vs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&jf(*v));
    }
    s.push(']');
    s
}

fn main() {
    let mut args = std::env::args().skip(1);
    let dataset = args.next().unwrap_or_else(|| "ett1_H_short".into());
    let out_path = args
        .next()
        .unwrap_or_else(|| "results/castfold/foundation_dash.html".into());

    let set = SeriesSet::load_dataset(&dataset).expect("dataset exported");
    let season = season_for_freq(&set.freq).max(1);
    let horizon = set.prediction_length.max(1);
    let n_series = set.series.len();

    // ── Fleet pass: fit + backtest + breaks for every series ──────────────────────────────
    let mut rows = String::from("[");
    let mut champ_counts = [0usize; 3];
    let mut fleet_mae = 0.0f64;
    let mut fleet_naive = 0.0f64;
    let mut fleet_wr = 0.0f64;
    let mut fleet_n = 0u32;
    let mut total_breaks = 0usize;
    let mut focus_json = String::new();

    for (si, series) in set.series.iter().enumerate() {
        let train = set.train(series);
        if train.len() < season * 3 {
            continue;
        }
        let f = Foundation::fit(train, season, horizon);
        let bt = f.backtest(horizon.max(1));
        let (breaks, _) = f.detect_breaks(3);
        let head_idx = match f.head() {
            Head::Direct => 0,
            Head::Ridge => 1,
            Head::Cast => 2,
        };
        champ_counts[head_idx] += 1;
        total_breaks += breaks.len();
        if bt.mae.is_finite() && bt.naive_mae.is_finite() {
            fleet_mae += bt.mae;
            fleet_naive += bt.naive_mae;
            fleet_wr += bt.win_rate;
            fleet_n += 1;
        }
        if fleet_n > 1 || si > 0 {
            rows.push(',');
        }
        let _ = write!(
            rows,
            "{{\"s\":{si},\"head\":\"{}\",\"mae\":{},\"naive\":{},\"wr\":{},\"breaks\":{}}}",
            f.head(),
            jf(bt.mae),
            jf(bt.naive_mae),
            jf(bt.win_rate),
            breaks.len()
        );

        if si == 0 {
            // Focus series: history tail + forecast + band + breaks + evidence
            let tail_n = (season * 7).min(train.len());
            let tail = &train[train.len() - tail_n..];
            let start_idx = train.len() - tail_n;
            let fc = f.forecast(horizon);
            let qs = f.forecast_quantiles(horizon, &[0.1, 0.9]);
            let lo: Vec<f64> = qs.iter().map(|r| r[0]).collect();
            let hi: Vec<f64> = qs.iter().map(|r| r[1]).collect();
            let vis_breaks: Vec<f64> = breaks
                .iter()
                .filter(|&&b| b >= start_idx)
                .map(|&b| (b - start_idx) as f64)
                .collect();
            let mut ev = String::from("[");
            for (i, e) in f.evidence().iter().enumerate() {
                if i > 0 {
                    ev.push(',');
                }
                let _ = write!(
                    ev,
                    "{{\"head\":\"{}\",\"mae\":{},\"bits\":{}}}",
                    e.head,
                    jf(e.mae),
                    jf(e.bits)
                );
            }
            ev.push(']');
            let _ = write!(
                focus_json,
                "{{\"tail\":{},\"forecast\":{},\"lo\":{},\"hi\":{},\"breaks\":{},\"champion\":\"{}\",\"evidence\":{ev}}}",
                jarr(tail), jarr(&fc), jarr(&lo), jarr(&hi), jarr(&vis_breaks), f.head()
            );
        }
        eprintln!(
            "[{}/{}] s{si} head={} bt_mae={:.4} naive={:.4}",
            si + 1,
            n_series,
            f.head(),
            bt.mae,
            bt.naive_mae
        );
    }
    rows.push(']');

    let skill = if fleet_naive > 0.0 {
        fleet_mae / fleet_naive
    } else {
        f64::NAN
    };
    let data = format!(
        "{{\"dataset\":\"{dataset}\",\"season\":{season},\"horizon\":{horizon},\"n_series\":{n_series},\
         \"champ_counts\":[{},{},{}],\"skill\":{},\"win_rate\":{},\"total_breaks\":{total_breaks},\
         \"rows\":{rows},\"focus\":{focus_json}}}",
        champ_counts[0], champ_counts[1], champ_counts[2],
        jf(skill), jf(fleet_wr / f64::from(fleet_n.max(1)))
    );

    let html = TEMPLATE.replace("__DATA__", &data);
    if let Some(dir) = std::path::Path::new(&out_path).parent() {
        std::fs::create_dir_all(dir).ok();
    }
    std::fs::write(&out_path, html).expect("write html");
    eprintln!("wrote {out_path}  (skill={skill:.4}, champions D/R/C = {champ_counts:?})");
}

const TEMPLATE: &str = r##"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><title>foundation — router dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
<style>
  :root { --bg:#0d1117; --panel:#161b22; --line:#30363d; --fg:#e6edf3; --dim:#8b949e; --accent:#58a6ff; --good:#3fb950; --bad:#f85149; --warn:#d29922; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--fg); font:13px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace; padding:16px; }
  h1 { font-size:16px; margin-bottom:12px; }
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin-bottom:14px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px 12px; }
  .card .k { color:var(--dim); font-size:11px; text-transform:uppercase; letter-spacing:.05em; }
  .card .v { font-size:17px; margin-top:4px; }
  .card .v.bad { color:var(--bad); } .card .v.good { color:var(--good); } .card .v.warn { color:var(--warn); }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .panel { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px; }
  .panel h2 { font-size:12px; color:var(--dim); margin-bottom:8px; text-transform:uppercase; letter-spacing:.05em; }
  .panel.full { grid-column:1 / -1; }
  .chart { width:100%; height:330px; } .chart.tall { height:480px; }
</style>
</head>
<body>
<h1>foundation router — <span id="ds"></span></h1>
<div class="cards" id="cards"></div>
<div class="grid">
  <div class="panel full"><h2>focus series 0 — history · forecast · band · detected breaks (champion-served)</h2><div id="focus" class="chart"></div></div>
  <div class="panel"><h2>fleet skill map — champion MAE vs seasonal-naive MAE, one dot per series (below diagonal = winning)</h2><div id="skillmap" class="chart"></div></div>
  <div class="panel"><h2>routing — the graph is the system: screen evidence → ledger → champion → capabilities</h2><div id="router" class="chart"></div></div>
</div>
<script>
const DATA = __DATA__;
const $ = id => document.getElementById(id);
const fmt = (v,d=3) => (v===null||v===undefined||Number.isNaN(v)) ? "—" : Number(v).toFixed(d);
document.getElementById("ds").textContent = `${DATA.dataset} · ${DATA.n_series} series · season ${DATA.season} · horizon ${DATA.horizon}`;

const skillGood = DATA.skill < 1.0;
const cards = [
  ["fleet skill (MAE / naive)", fmt(DATA.skill), skillGood ? "good" : "bad"],
  ["mean win-rate vs naive", fmt(DATA.win_rate*100,1)+"%", DATA.win_rate>0.5?"good":"warn"],
  ["champions D / R / C", DATA.champ_counts.join(" / "), ""],
  ["breaks flagged (fleet)", DATA.total_breaks, DATA.total_breaks>0?"warn":""],
  ["focus champion", DATA.focus.champion, ""],
];
$("cards").innerHTML = cards.map(([k,v,c])=>`<div class="card"><div class="k">${k}</div><div class="v ${c}">${v}</div></div>`).join("");

const dark = { backgroundColor:"transparent", textStyle:{color:"#e6edf3"} };
const axis = { axisLine:{lineStyle:{color:"#30363d"}}, splitLine:{lineStyle:{color:"#21262d"}}, axisLabel:{color:"#8b949e"} };

// focus: history + forecast + band + breaks
{
  const f = DATA.focus, t0 = f.tail.length;
  const hx = f.tail.map((_,i)=>i), fx = f.forecast.map((_,i)=>t0+i);
  const chart = echarts.init($("focus"), null, {renderer:"canvas"});
  chart.setOption({...dark, tooltip:{trigger:"axis"},
    legend:{textStyle:{color:"#8b949e"}},
    xAxis:{type:"value", ...axis, min:0, max:t0+f.forecast.length},
    yAxis:{type:"value", ...axis, scale:true},
    series:[
      {name:"history", type:"line", showSymbol:false, data:hx.map((x,i)=>[x,f.tail[i]]), lineStyle:{width:1,color:"#58a6ff"}},
      {name:"band 10–90", type:"line", showSymbol:false, data:fx.map((x,i)=>[x,f.lo[i]]), lineStyle:{opacity:0}, stack:"b"},
      {name:"band", type:"line", showSymbol:false, data:fx.map((x,i)=>[x,f.hi[i]-f.lo[i]]), lineStyle:{opacity:0}, areaStyle:{color:"rgba(210,153,34,.25)"}, stack:"b"},
      {name:`forecast (${f.champion})`, type:"line", showSymbol:false, data:fx.map((x,i)=>[x,f.forecast[i]]), lineStyle:{width:2,color:"#d29922"}},
      {name:"break", type:"scatter", symbol:"triangle", symbolSize:11, itemStyle:{color:"#f85149"},
        data:f.breaks.map(b=>[b, f.tail[Math.round(b)]])},
    ]});
}

// fleet skill map: naive MAE vs champion MAE
{
  const rows = DATA.rows.filter(r=>r.mae!==null&&r.naive!==null);
  const maxv = Math.max(...rows.map(r=>Math.max(r.mae,r.naive)))*1.05;
  const color = {direct:"#3fb950", ridge:"#58a6ff", cast:"#d29922"};
  const chart = echarts.init($("skillmap"));
  chart.setOption({...dark,
    tooltip:{formatter:p=>`s${p.data[2]} · ${p.data[3]}<br/>champion ${fmt(p.data[1])} vs naive ${fmt(p.data[0])}`},
    legend:{textStyle:{color:"#8b949e"}},
    xAxis:{name:"seasonal-naive MAE", ...axis, max:maxv}, yAxis:{name:"champion MAE", ...axis, max:maxv},
    series:[
      ...["direct","ridge","cast"].map(h=>({name:h, type:"scatter", symbolSize:9, itemStyle:{color:color[h]},
        data:rows.filter(r=>r.head===h).map(r=>[r.naive,r.mae,r.s,r.head])})),
      {name:"parity", type:"line", showSymbol:false, lineStyle:{type:"dashed",color:"#8b949e"}, data:[[0,0],[maxv,maxv]]},
    ]});
}

// router graph: the system definition
{
  const ev = DATA.focus.evidence;
  const best = ev.reduce((a,b)=>a.bits<b.bits?a:b);
  const nodes = [
    {name:"series", x:60, y:200, itemStyle:{color:"#8b949e"}},
    ...ev.map((e,i)=>({name:`${e.head}\nbits ${fmt(e.bits,0)}\nmae ${fmt(e.mae)}`, x:260, y:80+i*120,
      itemStyle:{color:e.head===best.head?"#3fb950":"#30363d"}, label:{color:"#e6edf3"}})),
    {name:"MDL ledger\nmin bits(M)+bits(D|M)", x:470, y:200, itemStyle:{color:"#d29922"}},
    {name:`champion\n${DATA.focus.champion}`, x:650, y:200, itemStyle:{color:"#3fb950"}},
    {name:"forecast + band", x:840, y:90, itemStyle:{color:"#58a6ff"}},
    {name:"break detection", x:840, y:200, itemStyle:{color:"#f85149"}},
    {name:"walk-forward backtest", x:840, y:310, itemStyle:{color:"#58a6ff"}},
  ];
  const N = n => nodes.findIndex(x=>x.name===n);
  const links = [
    ...ev.map((_,i)=>({source:0, target:1+i})),
    ...ev.map((_,i)=>({source:1+i, target:N("MDL ledger\nmin bits(M)+bits(D|M)")})),
    {source:N("MDL ledger\nmin bits(M)+bits(D|M)"), target:N(`champion\n${DATA.focus.champion}`)},
    {source:N(`champion\n${DATA.focus.champion}`), target:N("forecast + band")},
    {source:N(`champion\n${DATA.focus.champion}`), target:N("break detection")},
    {source:N(`champion\n${DATA.focus.champion}`), target:N("walk-forward backtest")},
  ];
  const chart = echarts.init($("router"));
  chart.setOption({...dark, series:[{type:"graph", layout:"none", symbolSize:52, roam:true,
    label:{show:true, fontSize:10, color:"#e6edf3"},
    edgeSymbol:["none","arrow"], edgeSymbolSize:7,
    lineStyle:{color:"#30363d", width:1.5},
    data:nodes, links}]});
}
</script>
</body>
</html>
"##;
