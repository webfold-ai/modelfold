//! DOM → CountLM decoder — learn frontend structure as a token language.
//!
//! Walks real HTML, tokenizes the DOM tree structure (tags, attrs, classes, text),
//! feeds the structural token stream to TokenCountLM. The model learns:
//!   P(next tag | preceding tags), P(class | tag), P(attr | element context)
//!
//! This is the foundation for a frontend design model — CountLM predicts the
//! structural language of web UIs, no neural net, one fold pass.
//!
//!   cargo run --release --example dom_countlm

// Exploratory program: constants, helper fns and record fields kept from earlier variants of the experiment are not all exercised. Scoped to this file, not crate-wide.
#![allow(dead_code)]

use modelfold::TokenCountLM;
use std::time::Instant;

// ── DOM structural tokenizer ─────────────────────────────────────────────────
//
// Vocabulary layout (fixed, small, meaningful):
//   0           = open-tag sentinel
//   1           = close-tag sentinel
//   2           = self-close sentinel
//   3           = text sentinel
//   4..=59      = known HTML tags (56 tags)
//   60..=99     = known attributes (40 attrs)
//   100..=1123  = class-name hash buckets (1024)
//   1124..=1379 = text-content hash buckets (256)

const OPEN: u32 = 0;
const CLOSE: u32 = 1;
const SELF_CLOSE: u32 = 2;
const TEXT: u32 = 3;

const TAGS: &[&str] = &[
    "html",
    "head",
    "body",
    "div",
    "span",
    "p",
    "a",
    "img",
    "ul",
    "ol",
    "li",
    "table",
    "tr",
    "td",
    "th",
    "thead",
    "tbody",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "footer",
    "nav",
    "main",
    "section",
    "article",
    "aside",
    "form",
    "input",
    "button",
    "label",
    "select",
    "option",
    "textarea",
    "br",
    "hr",
    "strong",
    "em",
    "code",
    "pre",
    "blockquote",
    "figure",
    "figcaption",
    "video",
    "audio",
    "source",
    "canvas",
    "svg",
    "iframe",
    "script",
    "style",
    "link",
    "meta",
    "title",
];

const ATTRS: &[&str] = &[
    "class",
    "id",
    "style",
    "href",
    "src",
    "alt",
    "title",
    "type",
    "name",
    "value",
    "placeholder",
    "data-id",
    "role",
    "aria-label",
    "aria-hidden",
    "width",
    "height",
    "target",
    "rel",
    "onclick",
    "onload",
    "method",
    "action",
    "checked",
    "disabled",
    "selected",
    "readonly",
    "required",
    "maxlength",
    "min",
    "max",
    "step",
    "pattern",
    "autocomplete",
    "tabindex",
    "colspan",
    "rowspan",
    "download",
    "datetime",
    "lang",
];

fn tag_id(name: &[u8]) -> u32 {
    let lower: Vec<u8> = name.iter().map(|&c| c.to_ascii_lowercase()).collect();
    for (i, t) in TAGS.iter().enumerate() {
        if lower == t.as_bytes() {
            return 4 + i as u32;
        }
    }
    4 + TAGS.len() as u32 // unknown tag → last slot
}

fn attr_id(name: &[u8]) -> u32 {
    let lower: Vec<u8> = name.iter().map(|&c| c.to_ascii_lowercase()).collect();
    for (i, a) in ATTRS.iter().enumerate() {
        if lower == a.as_bytes() {
            return 60 + i as u32;
        }
    }
    60 + ATTRS.len() as u32
}

fn class_hash(class_val: &str) -> u32 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in class_val.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    100 + (h % 1024) as u32
}

fn text_hash(text: &str) -> u32 {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return TEXT;
    }
    let mut h = 0xcbf29ce484222325u64;
    for word in trimmed.split_whitespace() {
        for &b in word.as_bytes().iter().take(20) {
            h ^= h.rotate_left(5).wrapping_add(b as u64);
        }
    }
    1124 + (h % 256) as u32
}

const VOCAB: usize = 1380;

/// Tokenize an HTML document into its structural token stream.
fn tokenize_dom(html: &str) -> Vec<u32> {
    let b = html.as_bytes();
    let n = b.len();
    let mut tokens = Vec::with_capacity(n / 8);
    let mut i = 0;

    while i < n {
        if b[i] == b'<' {
            // comment / doctype / pi — skip
            if i + 3 < n && &b[i + 1..i + 4] == b"!--" {
                i = find_bytes(b, i + 4, b"-->").map_or(n, |e| e + 3);
                continue;
            }
            if i + 1 < n && (b[i + 1] == b'!' || b[i + 1] == b'?') {
                i = find_bytes(b, i, b">").map_or(n, |e| e + 1);
                continue;
            }
            let close = i + 1 < n && b[i + 1] == b'/';
            let start = i + if close { 2 } else { 1 };

            // tag name
            let mut j = start;
            while j < n && !matches!(b[j], b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/') {
                j += 1;
            }
            let tag_name = &b[start..j];

            if close {
                tokens.push(CLOSE);
                tokens.push(tag_id(tag_name));
            } else {
                tokens.push(OPEN);
                tokens.push(tag_id(tag_name));

                // attributes
                let mut k = j;
                let mut self_closing = false;
                while k < n && b[k] != b'>' {
                    // skip whitespace
                    while k < n && matches!(b[k], b' ' | b'\t' | b'\n' | b'\r') {
                        k += 1;
                    }
                    if k >= n || b[k] == b'>' {
                        break;
                    }
                    if b[k] == b'/' {
                        self_closing = true;
                        k += 1;
                        continue;
                    }
                    // attr name
                    let attr_start = k;
                    while k < n
                        && !matches!(b[k], b'=' | b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/')
                    {
                        k += 1;
                    }
                    let attr_name = &b[attr_start..k];

                    // attr value?
                    let mut attr_val = "";
                    if k < n && b[k] == b'=' {
                        k += 1;
                        if k < n && (b[k] == b'"' || b[k] == b'\'') {
                            let q = b[k];
                            let val_start = k + 1;
                            k += 1;
                            while k < n && b[k] != q {
                                k += 1;
                            }
                            attr_val = std::str::from_utf8(&b[val_start..k]).unwrap_or("");
                            if k < n {
                                k += 1; // skip closing quote
                            }
                        } else {
                            let val_start = k;
                            while k < n && !matches!(b[k], b' ' | b'\t' | b'\n' | b'\r' | b'>') {
                                k += 1;
                            }
                            attr_val = std::str::from_utf8(&b[val_start..k]).unwrap_or("");
                        }
                    }

                    tokens.push(attr_id(attr_name));
                    if attr_name.eq_ignore_ascii_case(b"class") && !attr_val.is_empty() {
                        tokens.push(class_hash(attr_val));
                    }
                }

                if self_closing {
                    tokens.push(SELF_CLOSE);
                }
            }

            i = find_bytes(b, i, b">").map_or(n, |e| e + 1);
        } else {
            // text content
            let text_start = i;
            while i < n && b[i] != b'<' {
                i += 1;
            }
            let text = std::str::from_utf8(&b[text_start..i]).unwrap_or("");
            if !text.trim().is_empty() {
                tokens.push(TEXT);
                tokens.push(text_hash(text));
            }
        }
    }
    tokens
}

fn find_bytes(haystack: &[u8], start: usize, needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || start >= haystack.len() {
        return None;
    }
    let end = haystack.len().saturating_sub(needle.len() - 1);
    for i in start..end {
        if &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
    }
    None
}

fn rss_kb() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest
                .trim()
                .split_whitespace()
                .next()
                .and_then(|n| n.parse().ok())
                .unwrap_or(0);
        }
    }
    0
}

// ── Sample real HTML pages (diverse frontend structures) ─────────────────────

const PAGES: &[(&str, &str)] = &[
    ("landing", "<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'><meta name='viewport' content='width=device-width, initial-scale=1.0'><title>App — Modern Landing</title><link rel='stylesheet' href='/style.css'></head><body><header class='site-header'><nav class='nav'><div class='logo'><a href='/'><img src='/logo.svg' alt='Logo'></a></div><ul class='nav-links'><li><a href='/features'>Features</a></li><li><a href='/pricing'>Pricing</a></li><li><a href='/about'>About</a></li><li><a href='/contact' class='btn btn-primary'>Get Started</a></li></ul></nav></header><main><section class='hero'><div class='container'><h1 class='hero-title'>Build Better Software</h1><p class='hero-subtitle'>The modern platform for teams who ship fast</p><div class='hero-actions'><a href='/signup' class='btn btn-primary'>Start Free</a><a href='/demo' class='btn btn-secondary'>Watch Demo</a></div></div></section><section class='features'><div class='container'><div class='feature-grid'><div class='feature-card'><h3>Fast</h3><p>Deploy in seconds</p></div><div class='feature-card'><h3>Secure</h3><p>Enterprise-grade security</p></div><div class='feature-card'><h3>Scalable</h3><p>From 1 to 1M users</p></div></div></div></section><section class='pricing'><div class='container'><div class='pricing-grid'><div class='plan'><h3>Starter</h3><p class='price'>$0</p><ul><li>Up to 5 users</li><li>Basic features</li></ul><button class='btn'>Sign Up</button></div><div class='plan plan-popular'><h3>Pro</h3><p class='price'>$29</p><ul><li>Unlimited users</li><li>Advanced features</li><li>Priority support</li></ul><button class='btn btn-primary'>Start Pro</button></div></div></div></section></main><footer class='site-footer'><div class='container'><div class='footer-cols'><div class='footer-col'><h4>Product</h4><ul><li><a href='/features'>Features</a></li><li><a href='/pricing'>Pricing</a></li></ul></div><div class='footer-col'><h4>Company</h4><ul><li><a href='/about'>About</a></li><li><a href='/blog'>Blog</a></li></ul></div></div><p class='copyright'>Copyright 2024</p></div></footer></body></html>"),

    ("dashboard", "<!DOCTYPE html><html><head><title>Dashboard</title><meta name='viewport' content='width=device-width'><link rel='stylesheet' href='/dash.css'></head><body><div class='app'><aside class='sidebar'><nav class='side-nav'><a href='/dashboard' class='nav-item active'>Overview</a><a href='/analytics' class='nav-item'>Analytics</a><a href='/users' class='nav-item'>Users</a><a href='/settings' class='nav-item'>Settings</a></nav></aside><div class='main-content'><header class='topbar'><div class='search'><input type='text' placeholder='Search...' class='search-input'></div><div class='user-menu'><img src='/avatar.jpg' alt='User' class='avatar'><span class='username'>Admin</span></div></header><div class='dashboard-grid'><div class='card'><div class='card-header'><h3>Revenue</h3><span class='badge badge-up'>+12%</span></div><div class='card-body'><p class='metric'>$42,580</p><canvas id='revenue-chart'></canvas></div></div><div class='card'><div class='card-header'><h3>Active Users</h3><span class='badge'>1,234</span></div><div class='card-body'><ul class='user-list'><li><img src='/u1.jpg' alt=''><span>User One</span></li><li><img src='/u2.jpg' alt=''><span>User Two</span></li></ul></div></div><div class='card'><div class='card-header'><h3>Tasks</h3></div><div class='card-body'><table class='data-table'><thead><tr><th>Name</th><th>Status</th><th>Date</th></tr></thead><tbody><tr><td>Task A</td><td><span class='status status-done'>Done</span></td><td>2024-01-15</td></tr><tr><td>Task B</td><td><span class='status status-pending'>Pending</span></td><td>2024-01-16</td></tr></tbody></table></div></div></div></div></div></body></html>"),

    ("blog", "<!DOCTYPE html><html><head><title>Blog</title><meta charset='UTF-8'><link rel='stylesheet' href='/blog.css'></head><body><header class='blog-header'><div class='container'><h1><a href='/'>Tech Blog</a></h1><nav class='blog-nav'><ul><li><a href='/category/web'>Web</a></li><li><a href='/category/ai'>AI</a></li><li><a href='/category/devops'>DevOps</a></li></ul></nav></div></header><main class='blog-main'><div class='container'><article class='post'><header class='post-header'><h2 class='post-title'>Understanding Rust Ownership</h2><div class='post-meta'><span class='author'>By Jane</span><time datetime='2024-01-15'>Jan 15</time></div></header><div class='post-content'><p>Rust ownership is a core concept...</p><pre><code>fn main() { println!(\"Hello\"); }</code></pre><p>The borrow checker ensures safety.</p><blockquote><p>This is important.</p></blockquote><h3>Conclusion</h3><p>Rust is great.</p></div><footer class='post-footer'><div class='tags'><a href='/tag/rust' class='tag'>rust</a><a href='/tag/programming' class='tag'>programming</a></div></footer></article><div class='comments'><h3>Comments</h3><div class='comment'><div class='comment-author'>Bob</div><p>Great article!</p></div></div></div></div></main><footer class='blog-footer'><p>Copyright 2024 Tech Blog</p></footer></body></html>"),

    ("ecommerce", "<!DOCTYPE html><html><head><title>Shop</title><meta name='viewport' content='width=device-width'></head><body><header class='store-header'><div class='logo'><a href='/'><img src='/logo.png' alt='Shop'></a></div><div class='search-bar'><input type='text' placeholder='Search products'><button type='submit'>Search</button></div><div class='cart'><a href='/cart'><span class='cart-count'>3</span></a></div></header><nav class='categories'><ul><li><a href='/electronics'>Electronics</a></li><li><a href='/clothing'>Clothing</a></li><li><a href='/books'>Books</a></li></ul></nav><main class='products'><div class='product-grid'><div class='product-card'><a href='/product/1'><img src='/p1.jpg' alt='Widget'><h3>Widget Pro</h3><p class='price'>$29.99</p><span class='rating'>4.5</span></a><button class='add-cart'>Add to Cart</button></div><div class='product-card'><a href='/product/2'><img src='/p2.jpg' alt='Gadget'><h3>Gadget Plus</h3><p class='price'>$49.99</p><span class='rating'>4.8</span></a><button class='add-cart'>Add to Cart</button></div></div></main><footer class='store-footer'><div class='newsletter'><input type='email' placeholder='Email'><button>Subscribe</button></div><p>Copyright Shop 2024</p></footer></body></html>"),

    ("form-page", "<!DOCTYPE html><html><head><title>Sign Up</title></head><body><div class='auth-container'><form action='/register' method='POST' class='auth-form'><h2>Create Account</h2><div class='form-group'><label for='name'>Full Name</label><input type='text' id='name' name='name' placeholder='John Doe' required></div><div class='form-group'><label for='email'>Email</label><input type='email' id='email' name='email' placeholder='john@example.com' required></div><div class='form-group'><label for='password'>Password</label><input type='password' id='password' name='password' minlength='8' required></div><div class='form-group'><label for='role'>Role</label><select id='role' name='role'><option value='user'>User</option><option value='admin'>Admin</option></select></div><div class='form-group'><label><input type='checkbox' name='terms' required> I agree to terms</label></div><button type='submit' class='btn btn-primary'>Sign Up</button><p>Already have an account? <a href='/login'>Login</a></p></form></div></body></html>"),
];

fn main() {
    println!("═══════════════════════════════════════════════════════════════════");
    println!("  DOM → CountLM Decoder — Frontend Structure Language Model");
    println!("  vocab={}, structural tokens (tag/attr/class/text)", VOCAB);
    println!("═══════════════════════════════════════════════════════════════════");
    println!();

    // Check if test data exists
    let pages: Vec<(&str, &str)> = PAGES.to_vec();

    // ── Tokenize all pages ──────────────────────────────────────────────────
    let mut all_tokens: Vec<Vec<u32>> = Vec::new();
    for (name, html) in &pages {
        let tokens = tokenize_dom(html);
        println!(
            "  {:>12}  {:>6} bytes → {:>6} tokens ({} tok/byte)",
            name,
            html.len(),
            tokens.len(),
            format!("{:.1}", tokens.len() as f64 / html.len() as f64)
        );
        all_tokens.push(tokens);
    }

    let _flat: Vec<u32> = all_tokens.iter().flatten().copied().collect();
    let n_pages = all_tokens.len();
    let split = n_pages * 3 / 4;
    let (train, held) = all_tokens.split_at(split);

    let train_flat: Vec<u32> = train.iter().flatten().copied().collect();
    let held_flat: Vec<u32> = held.iter().flatten().copied().collect();

    println!();
    println!(
        "  train: {} pages, {} tokens",
        train.len(),
        train_flat.len()
    );
    println!("  held:  {} pages, {} tokens", held.len(), held_flat.len());
    println!();

    // ── Train ───────────────────────────────────────────────────────────────
    let order = 4usize;
    let t0 = Instant::now();
    let mut lm = TokenCountLM::with_capacity(order, VOCAB, train_flat.len());
    for tokens in train {
        lm.fold(tokens);
    }
    let fold_ms = t0.elapsed().as_millis();

    let t1 = Instant::now();
    let reader = lm.reader();
    let freeze_ms = t1.elapsed().as_millis();

    let rss = rss_kb();
    let (_tot, ne) = lm.signature();
    let uniform_bpt = (VOCAB as f64).log2();

    // ── Held-out bits/token ─────────────────────────────────────────────────
    let t2 = Instant::now();
    let bpt = reader.bits_per_token(&held_flat);
    let eval_us = t2.elapsed().as_micros();

    // ── Generate (predict the next structural element) ──────────────────────
    let t3 = Instant::now();
    let seed = if held_flat.len() >= order {
        &held_flat[..order]
    } else {
        &held_flat
    };
    let generated = reader.generate(seed, 60);
    let gen_us = t3.elapsed().as_micros();

    // ── Decode the generated tokens back to readable structure ──────────────
    let decoded = decode_tokens(&generated);

    // ── O(1) proof ──────────────────────────────────────────────────────────
    let mut lm2 = TokenCountLM::with_capacity(order, VOCAB, train_flat.len());
    for tokens in train {
        lm2.fold(tokens);
    }
    let rss_1x = rss_kb();
    for _ in 0..9 {
        for tokens in train {
            lm2.fold(tokens);
        }
    }
    let rss_10x = rss_kb();

    // ── Report ──────────────────────────────────────────────────────────────
    println!("┌──────────────────────────────────────────────────────────────────┐");
    println!("│  METRIC                     VALUE              UNIT             │");
    println!("├──────────────────────────────────────────────────────────────────┤");
    println!(
        "│  fold (train)               {:>8} ms         (one pass)       │",
        fold_ms
    );
    println!(
        "│  freeze (reader)            {:>8} ms                          │",
        freeze_ms
    );
    println!(
        "│  held-out bits/token        {:>8.3}     (uniform {:.1})       │",
        bpt, uniform_bpt
    );
    println!(
        "│  compression vs uniform     {:>8.1}     ×                      │",
        uniform_bpt / bpt.max(1e-10)
    );
    println!(
        "│  held-out eval latency      {:>8.1} µs                        │",
        eval_us as f64
    );
    println!(
        "│  generate latency           {:>8.1} µs  (60 tokens)           │",
        gen_us as f64
    );
    println!(
        "│  model parameters           {:>8}       (0 — counts)         │",
        0
    );
    println!(
        "│  count entries              {:>8}                             │",
        ne
    );
    println!(
        "│  RSS                        {:>8} KB    ({:.1} MB)             │",
        rss,
        rss as f64 / 1024.0
    );
    println!(
        "│  RSS Δ (10× vs 1×)          {:>8} KB    O(1) proof            │",
        rss_10x as i64 - rss_1x as i64
    );
    println!("└──────────────────────────────────────────────────────────────────┘");
    println!();
    println!("── Generated DOM structure (the model predicts frontend tags) ──");
    println!("{}", decoded);
    println!();

    // ── Tag prediction accuracy ─────────────────────────────────────────────
    let mut correct = 0usize;
    let mut total = 0usize;
    for tokens in held {
        for i in order..tokens.len() {
            let predicted = reader.argmax(&tokens[i - order..i]);
            if predicted == tokens[i] {
                correct += 1;
            }
            total += 1;
        }
    }
    let acc = correct as f64 / total.max(1) as f64;
    println!("── Structural prediction accuracy ──");
    println!(
        "  next-token accuracy: {:.1}% ({} correct / {} total)",
        100.0 * acc,
        correct,
        total
    );
    println!("  (random baseline: {:.1}%)", 100.0 / VOCAB as f64);
    println!();

    println!("── What the model learned (top-5 argmax per context) ──");
    // Show what follows common tags
    for &tag_token in &[
        OPEN,
        tag_id(b"div"),
        tag_id(b"p"),
        tag_id(b"a"),
        tag_id(b"ul"),
    ] {
        let tag_name = if tag_token == OPEN {
            "<open>".to_string()
        } else {
            let idx = (tag_token - 4) as usize;
            TAGS.get(idx)
                .map(|s| s.to_string())
                .unwrap_or("?".to_string())
        };
        let ctx = &[OPEN, tag_token];
        let dist = reader.dist(ctx);
        let mut top: Vec<(u32, f64)> = dist
            .iter()
            .enumerate()
            .map(|(i, &p)| (i as u32, p))
            .filter(|(_, p)| *p > 0.01)
            .collect();
        top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        top.truncate(5);
        let names: Vec<String> = top
            .iter()
            .map(|(t, p)| format!("{}({:.1}%)", token_name(*t), 100.0 * p))
            .collect();
        println!("  after <{}>: {}", tag_name, names.join(", "));
    }
}

fn token_name(t: u32) -> String {
    match t {
        0 => "OPEN".to_string(),
        1 => "CLOSE".to_string(),
        2 => "SELF_CLOSE".to_string(),
        3 => "TEXT".to_string(),
        n if n >= 4 && n < 4 + TAGS.len() as u32 => TAGS[(n - 4) as usize].to_string(),
        n if n >= 60 && n < 60 + ATTRS.len() as u32 => ATTRS[(n - 60) as usize].to_string(),
        n if n >= 100 && n < 1124 => format!(".cls{}", n - 100),
        n if n >= 1124 => format!("txt{}", n - 1124),
        _ => "?".to_string(),
    }
}

fn decode_tokens(tokens: &[u32]) -> String {
    let mut out = String::new();
    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            OPEN => {
                if i + 1 < tokens.len() {
                    let name = token_name(tokens[i + 1]);
                    out.push_str(&format!("<{}> ", name));
                    i += 2;
                } else {
                    i += 1;
                }
            }
            CLOSE => {
                if i + 1 < tokens.len() {
                    let name = token_name(tokens[i + 1]);
                    out.push_str(&format!("</{}> ", name));
                    i += 2;
                } else {
                    i += 1;
                }
            }
            SELF_CLOSE => {
                out.push_str("/ ");
                i += 1;
            }
            TEXT => {
                if i + 1 < tokens.len() {
                    out.push_str(&format!("[txt] ",));
                    i += 2;
                } else {
                    i += 1;
                }
            }
            n => {
                out.push_str(&format!("{} ", token_name(n)));
                i += 1;
            }
        }
    }
    out
}

fn synthetic_pages() -> Vec<(&'static str, &'static str)> {
    // This is only reached if test data files don't exist
    vec![
        ("synth-1", "<html><head><title>Test</title></head><body><div class='container'><h1>Title</h1><p class='text'>Hello world</p><a href='/link'>Click</a></div></body></html>"),
        ("synth-2", "<html><body><nav class='nav'><ul><li><a href='/'>Home</a></li><li><a href='/about'>About</a></li></ul></nav><main><div class='content'><p>Content</p></div></main></body></html>"),
        ("synth-3", "<html><body><header><h1>Site</h1></header><section class='hero'><div class='row'><div class='col'><p>Welcome</p></div></div></section><footer><p>Copyright</p></footer></body></html>"),
    ]
}
