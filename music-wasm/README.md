# foldmusic-wasm

`wasm-bindgen` wrapper around the fold music module for browser/PWA
use. Companion to `modelfold/music-pwa/`.

## Status (2026-08-30)

**Placeholder.** The whole `modelfold` crate is not currently
wasm32-portable (it transitively pulls in `hashtrinity::sync`,
`transcode`, and `cast` — all unix-specific). The music module's
source under `modelfold/src/audio/music/` **is** wasm32-portable
(no `std::os::unix`, no `libc::`, no native syscalls — verified by
code review).

The next arc is the **extraction arc**: lift `audio::music::*` into
a standalone `foldmusic` crate, then wire this wasm-bindgen
wrapper to depend on it. Until that lands, this crate ships a
single no-op function (`foldmusic_wasm_version`) that the
JavaScript bridge can use to verify the wasm module loaded.

## Why a placeholder is honest

Per the fold design discipline:

- "Never claim a number you haven't measured."
- "Located boundary" — name the module, the line, the reason.

The boundary is: `modelfold` has unix-specific deps that block
wasm32. The fix is extraction. The fix has not been shipped. So
the wasm32 build of the music module is **not** available today;
this crate says so explicitly rather than pretending.

## What the JS bridge looks like (the future)

Once the extraction lands, `modelfold/music-pwa/app.js` would
change from `fetch()` to a direct wasm call:

```js
import init, {
  WasmNextChord,
  foldmusic_wasm_version,
} from "./foldmusic_wasm.js";

await init();
console.log("foldmusic-wasm loaded, version", foldmusic_wasm_version());

const model = new WasmNextChord();
model.fold(new Uint8Array([0, 4, 7, 5, 7])); // C E G F G
const candidates = model.predict(new Uint8Array([0, 4, 7]), 5);
// candidates = [[0, 0.41], [5, 0.27], [7, 0.12], ...]
```

The wire to `foldmusicd` (the TCP service) is unchanged; the wasm
build is an *additional* deployment path (the offline-first phone
path from `docs/MUSIC-OPERATIONS.md` §"Path B"). The TCP service
remains the canonical interface; the wasm build is a local cache.

## Build

```bash
# Requires wasm32 target (already in rustup on this workspace).
cargo build -p foldmusic-wasm --target wasm32-unknown-unknown --release
```

The output is `target/wasm32-unknown-unknown/release/foldmusic_wasm.wasm`
(plus the JS bindings via `wasm-bindgen-cli`).

## Substrate calls

| What | Where |
|---|---|
| wasm-bindgen exports | `wasm_bindgen::prelude::*` |
| API surface (next) | `foldmusic::NextChord::predict` (modelfold/src/audio/music/next_chord.rs) |
| API surface (templates) | `foldmusic::chord_templates` (modelfold/src/audio/music/coupling_chord.rs) |
| JS bridge | `modelfold/music-pwa/app.js` |
