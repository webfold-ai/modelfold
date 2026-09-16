# fold music studio

A no-build, local-first chord sketchpad. Open the page, click **Turn sound on**, and start playing. `foldmusicd` is optional: the browser has a small local suggestion loop so the first creative action never depends on a daemon.

## Run

```bash
cd modelfold/music-pwa
python3 -m http.server 8080
```

Open <http://localhost:8080>. The browser provides:

- Web Audio triad playback from the eight chord pads, computer keys `A S D F G H J K`, or a typed chord.
- A timeline that turns taps into a take. Use **Record take** to preserve pauses; otherwise each tap is one beat.
- Take playback, tempo and level controls, and JSON export through **Export take**.
- Optional microphone capture with an on-device timer, playback, and browser-native WebM/Opus (or the browser's supported fallback) download.
- Local next-chord ideas that keep the loop playable without a network or service.

## Optional fold connection

Expand **Connect the fold engine (optional)** and point it at `foldmusicd`:

```bash
cargo run --example foldmusicd -p modelfold -- 7878
```

Click **Connect & ping**. Once connected, the local ideas are replaced by the foldmusicd `predict` read when a chord is played. The OSC subscription remains an optional live companion for `fold-osc-server`.

## Files

- `index.html` — beginner-first studio surface and optional integration panel.
- `style.css` — responsive dark studio layout.
- `app.js` — Web Audio synth, take/timeline controls, export, local suggestions, and fold/OSC adapters.

There is no framework, package manager, or build step. The browser is the first rung; the fold service is an upgrade, not a prerequisite.

Microphone recording requires a secure browser context (`https://` or `localhost`) and permission. The browser chooses the audio container; Chromium and Firefox normally provide WebM/Opus. The chord take and local synth do not require microphone permission.
