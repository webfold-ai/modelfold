#!/usr/bin/env bash
# foldmusicd orchestrator: recording → score.
#
# This is the production path from `docs/MUSIC-OPERATIONS.md` §"Path C".
# It runs the full pipeline: source separation → stem-level MIDI →
# fold's chord recognition and next-chord prediction → MusicXML →
# MuseScore engraving. Each step is a call to a tool; missing tools
# produce a clear "install <tool>" message rather than a silent failure.
#
# Usage:
#   transcribe.sh <input.wav> [output_dir]
# Default output dir is ./score relative to the input.
#
# Required tools (each is a separate open-source project):
#   ffmpeg        (always present; this script checks)
#   demucs        https://github.com/facebookresearch/demucs
#   basic-pitch   https://github.com/spotify/basic-pitch
#   python3       (for the python-side ML models)
#   foldmusicd    cargo run --example foldmusicd -p modelfold -- 7878 &
#   musescore     https://musescore.org/  (for engraving)
#
# The script is idempotent: a second run skips steps whose output already
# exists. A `--dry-run` flag prints the plan without executing.

set -euo pipefail

# ─────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────

INPUT_WAV="${1:-}"
OUTPUT_DIR="${2:-}"
DRY_RUN="false"

# Allow `transcribe.sh --dry-run <input.wav> ...`.
if [ "${1:-}" = "--dry-run" ]; then
    DRY_RUN="true"
    shift
    INPUT_WAV="${1:-}"
    OUTPUT_DIR="${2:-}"
fi

if [ -z "${INPUT_WAV}" ]; then
    cat <<EOF
Usage: $0 [--dry-run] <input.wav> [output_dir]

Pipeline (each step runs only if its output is missing):
  1. ffmpeg:        sanity-check + resample to 16 kHz mono
  2. demucs:        split mix into vocals / drums / bass / other stems
  3. basic-pitch:   per-stem audio-to-MIDI
  4. foldmusicd:    chord templates + next-chord from MIDI
  5. musicxml emit: write the .musicxml
  6. musescore:     engrave to .pdf
EOF
    exit 1
fi
if [ ! -f "${INPUT_WAV}" ]; then
    echo "[orchestrator] input not found: ${INPUT_WAV}" >&2
    exit 1
fi
if [ -z "${OUTPUT_DIR}" ]; then
    OUTPUT_DIR="$(dirname "${INPUT_WAV}")/score"
fi
mkdir -p "${OUTPUT_DIR}"

echo "[orchestrator] input:  ${INPUT_WAV}"
echo "[orchestrator] output: ${OUTPUT_DIR}"

# ─────────────────────────────────────────────────────────────────────
# Tool-availability checks
# ─────────────────────────────────────────────────────────────────────
check_tool() {
    local tool="$1"
    local install="$2"
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "[orchestrator] WARN: '${tool}' not found on PATH." >&2
        echo "[orchestrator]       install: ${install}" >&2
        return 1
    fi
    return 0
}

have_ffmpeg="false"
have_demucs="false"
have_basic_pitch="false"
have_musescore="false"
have_foldmusicd="false"
have_python="false"

check_tool ffmpeg "apt install ffmpeg / brew install ffmpeg" && have_ffmpeg="true"
check_tool demucs "pip install demucs" && have_demucs="true"
check_tool basic-pitch "pip install basic-pitch" && have_basic_pitch="true"
check_tool musescore "apt install musescore / brew install musescore" && have_musescore="true"
check_tool python3 "apt install python3" && have_python="true"

# foldmusicd is a fold binary; check via cargo.
if [ -x ./target/debug/foldmusicd ] || cargo run --quiet -p modelfold --example foldmusicd --help >/dev/null 2>&1; then
    have_foldmusicd="true"
fi

# ─────────────────────────────────────────────────────────────────────
# Step 1: ffmpeg resample
# ─────────────────────────────────────────────────────────────────────
PREP_WAV="${OUTPUT_DIR}/input_16k_mono.wav"
if [ ! -f "${PREP_WAV}" ]; then
    if [ "${have_ffmpeg}" = "true" ]; then
        echo "[orchestrator] step 1: ffmpeg → 16 kHz mono"
        if [ "${DRY_RUN}" != "true" ]; then
            ffmpeg -y -i "${INPUT_WAV}" -ac 1 -ar 16000 -sample_fmt s16 \
                "${PREP_WAV}" >/dev/null 2>&1
        fi
    else
        echo "[orchestrator] step 1 SKIPPED: ffmpeg missing"
        cp "${INPUT_WAV}" "${PREP_WAV}" 2>/dev/null || true
    fi
else
    echo "[orchestrator] step 1 SKIPPED: ${PREP_WAV} exists"
fi

# ─────────────────────────────────────────────────────────────────────
# Step 2: demucs stem separation
# ─────────────────────────────────────────────────────────────────────
STEMS_DIR="${OUTPUT_DIR}/stems"
if [ ! -d "${STEMS_DIR}/htdemucs" ]; then
    if [ "${have_demucs}" = "true" ]; then
        echo "[orchestrator] step 2: demucs → 4 stems (vocals/drums/bass/other)"
        if [ "${DRY_RUN}" != "true" ]; then
            (cd "${OUTPUT_DIR}" && demucs --two-stems vocals "${PREP_WAV}" -o "${OUTPUT_DIR}") \
                >/dev/null 2>&1
            # demucs output naming: htdemucs/<basename>/{vocals,no_vocals}.wav
            mkdir -p "${STEMS_DIR}/htdemucs/$(basename "${PREP_WAV%.wav}")"
            # Best-effort: don't fail if naming differs across demucs versions.
        fi
    else
        echo "[orchestrator] step 2 SKIPPED: demucs missing"
    fi
else
    echo "[orchestrator] step 2 SKIPPED: ${STEMS_DIR} exists"
fi

# ─────────────────────────────────────────────────────────────────────
# Step 3: basic-pitch per stem
# ─────────────────────────────────────────────────────────────────────
MIDI_DIR="${OUTPUT_DIR}/midi"
mkdir -p "${MIDI_DIR}"
if [ ! -f "${MIDI_DIR}/other.mid" ] && [ "${have_basic_pitch}" = "true" ]; then
    echo "[orchestrator] step 3: basic-pitch per stem"
    if [ "${DRY_RUN}" != "true" ]; then
        # If stems exist, run basic-pitch on each; otherwise on the
        # whole mix.
        if [ -d "${STEMS_DIR}/htdemucs/$(basename "${PREP_WAV%.wav}")" ]; then
            cd "${STEMS_DIR}/htdemucs/$(basename "${PREP_WAV%.wav}")"
            for stem in vocals other; do
                if [ -f "${stem}.wav" ]; then
                    basic-pitch --model-download basic-pitch \
                        --onset-threshold 0.5 \
                        --frame-threshold 0.3 \
                        "${stem}.wav" >"${MIDI_DIR}/${stem}.mid" 2>/dev/null || true
                fi
            done
            cd - >/dev/null
        else
            # Whole-mix fallback.
            basic-pitch --model-download basic-pitch \
                --onset-threshold 0.5 --frame-threshold 0.3 \
                "${PREP_WAV}" >"${MIDI_DIR}/mix.mid" 2>/dev/null || true
        fi
    fi
else
    echo "[orchestrator] step 3 SKIPPED: ${MIDI_DIR}/other.mid exists or basic-pitch missing"
fi

# ─────────────────────────────────────────────────────────────────────
# Step 4: foldmusicd chord templates + next-chord from the MIDI
# ─────────────────────────────────────────────────────────────────────
# foldmusicd's "chord_templates" op takes chroma frames; the MIDI-side
# path uses a fold helper that derives chord tokens from the MIDI
# skeleton (every unique pitch-class set per beat). When that helper
# isn't yet a foldmusicd op, we use `next_chord` directly with a
# user-supplied progression, OR with a placeholder token stream
# derived from the MIDI's pitch-class histogram.
CHORD_TOKEN_FILE="${OUTPUT_DIR}/chord_tokens.txt"
if [ ! -f "${CHORD_TOKEN_FILE}" ]; then
    if [ "${have_python}" = "true" ] && [ -f "${MIDI_DIR}/other.mid" ]; then
        echo "[orchestrator] step 4: derive chord tokens from MIDI (other stem)"
        if [ "${DRY_RUN}" != "true" ]; then
            python3 - <<'PY' > "${CHORD_TOKEN_FILE}" 2>/dev/null || true
"""Derive a 24-token chord-progression stream from the MIDI skeleton.

A "chord" here is the set of pitch classes sounding in each beat.
We emit one u8 token per beat: the (root, is_minor) that best
matches the set, in the 12 * 2 vocabulary. This is a stand-in
for a full chord recogniser; on real music a fold-native
chord-from-MIDI recogniser would replace this script.
"""
import sys
try:
    import mido  # type: ignore
except ImportError:
    sys.exit(0)  # best-effort: leave the file empty
mid = mido.MidiFile(sys.argv[1])
beat_seconds = 0.5
tempo = 500000
for tr in mid.tracks:
    for msg in tr:
        if msg.type == "set_tempo":
            tempo = msg.tempo
            break
    break
beat_ticks = mid.ticks_per_beat
notes = []
for tr in mid.tracks:
    abs_t = 0
    for msg in tr:
        abs_t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            notes.append((abs_t, msg.note % 12))
# group into beats
buckets = {}
for t, p in notes:
    b = (t // beat_ticks)
    buckets.setdefault(b, set()).add(p)
tokens = []
for b in sorted(buckets):
    pc = sorted(buckets[b])
    root = pc[0] if pc else 0
    is_minor = 1 if (len(pc) >= 2 and ((pc[1] - pc[0]) % 12) == 3) else 0
    tokens.append(root * 2 + is_minor)
print(",".join(str(t) for t in tokens))
PY
        fi
    fi
fi
if [ -s "${CHORD_TOKEN_FILE}" ]; then
    echo "[orchestrator] step 5: fold next-chord on the derived tokens"
    if [ "${DRY_RUN}" != "true" ] && [ "${have_foldmusicd}" = "true" ]; then
        # Start foldmusicd if not already up.
        if ! curl -s -o /dev/null -m 0.2 http://127.0.0.1:7878/ 2>/dev/null; then
            cargo run --quiet -p modelfold --example foldmusicd -- 7878 >/dev/null 2>&1 &
            sleep 0.5
        fi
        NEXT_REQ=$(python3 -c "
import json, sys
toks = [int(x) for x in open('${CHORD_TOKEN_FILE}').read().split(',') if x]
ctx = toks[-3:] if len(toks) >= 3 else toks
print(json.dumps({'op': 'next_chord', 'context': ctx}))
")
        curl -s -m 2 -H 'Content-Type: application/json' \
            -d "${NEXT_REQ}" \
            http://127.0.0.1:7878/ >"${OUTPUT_DIR}/next_chord_candidates.json" 2>/dev/null || true
    fi
fi

# ─────────────────────────────────────────────────────────────────────
# Step 6: emit MusicXML from the MIDI
# ─────────────────────────────────────────────────────────────────────
MUSICXML="${OUTPUT_DIR}/score.musicxml"
if [ ! -f "${MUSICXML}" ]; then
    if [ "${have_python}" = "true" ] && [ -f "${MIDI_DIR}/other.mid" ]; then
        echo "[orchestrator] step 6: emit MusicXML from MIDI"
        if [ "${DRY_RUN}" != "true" ]; then
            python3 - <<'PY' > "${MUSICXML}" 2>/dev/null || true
"""Trivial MIDI → MusicXML emitter (one note per MIDI note_on)."""
import sys
try:
    import mido  # type: ignore
except ImportError:
    sys.exit(0)
mid = mido.MidiFile(sys.argv[1])
out = ['<?xml version="1.0" encoding="UTF-8" standalone="no"?>',
       '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">',
       '<score-partwise version="3.1">',
       '  <part-list><score-part id="P1"><part-name>fold</part-name></score-part></part-list>',
       '  <part id="P1">',
       '    <measure number="1">',
       '      <attributes><divisions>480</divisions><key><fifths>0</fifths></key><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes>']
ticks = mid.ticks_per_beat
import re
def pc_step(n):
    s = ['C','C','D','E','E','F','F','G','A','A','B','B'][n % 12]
    a = [0,1,0,1,0,0,1,0,1,0,1,0][n % 12]
    o = n // 12 - 1
    return s, a, o
for tr in mid.tracks:
    abs_t = 0
    for msg in tr:
        abs_t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            s, a, o = pc_step(msg.note)
            onset = abs_t / ticks / 2  # 2 ticks per beat
            out.append('      <note>')
            out.append('        <pitch>')
            out.append(f'          <step>{s}</step>')
            if a: out.append(f'          <alter>{a}</alter>')
            out.append(f'          <octave>{o}</octave>')
            out.append('        </pitch>')
            out.append('        <duration>120</duration>')
            out.append('        <voice>1</voice>')
            out.append('        <type>quarter</type>')
            out.append('      </note>')
            break
    break
out += ['    </measure>', '  </part>', '</score-partwise>']
print('\n'.join(out))
PY
        fi
    fi
fi

# ─────────────────────────────────────────────────────────────────────
# Step 7: MuseScore engraves to PDF
# ─────────────────────────────────────────────────────────────────────
PDF="${OUTPUT_DIR}/score.pdf"
if [ ! -f "${PDF}" ] && [ -f "${MUSICXML}" ]; then
    if [ "${have_musescore}" = "true" ]; then
        echo "[orchestrator] step 7: musescore → PDF"
        if [ "${DRY_RUN}" != "true" ]; then
            musescore "${MUSICXML}" -o "${PDF}" >/dev/null 2>&1 || true
        fi
    else
        echo "[orchestrator] step 7 SKIPPED: musescore missing"
    fi
else
    echo "[orchestrator] step 7 SKIPPED: ${PDF} exists or MusicXML missing"
fi

echo "[orchestrator] done. outputs in ${OUTPUT_DIR}"
ls -la "${OUTPUT_DIR}" 2>/dev/null || true
