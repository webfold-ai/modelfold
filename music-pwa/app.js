// fold music studio: a local-first chord sketchpad with an optional foldmusicd read.

const $ = (id) => document.getElementById(id);

const NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const PAD_KEYS = new Map([
  ["a", "C"], ["s", "Am"], ["d", "F"], ["f", "G"],
  ["g", "Em"], ["h", "Dm"], ["j", "E"], ["k", "Gm"],
]);
const LOCAL_NEXT = {
  C: ["G", "Am", "F"], Am: ["F", "C", "Dm"], F: ["G", "C", "Dm"],
  G: ["C", "Em", "Am"], Em: ["Am", "C", "G"], Dm: ["G", "Am", "F"],
  E: ["Am", "F#" , "B"], Gm: ["D#", "F", "A#"],
};

const history = [];
const take = [];
let audioContext = null;
let masterGain = null;
let recording = false;
let recordingStartedAt = 0;
let playingTake = false;
let playTimers = [];
let foldConnected = false;
let oscSocket = null;
let micRecorder = null;
let micStream = null;
let micChunks = [];
let micTimer = null;
let micStartedAt = 0;
let micObjectUrl = null;
let micMimeType = "";

function chordLabelToToken(label) {
  const match = String(label).trim().match(/^([A-G])([#b]?)(m?)$/i);
  if (!match) return null;
  const base = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 }[match[1].toUpperCase()];
  if (base === undefined) return null;
  let root = base;
  if (match[2] === "#") root = (root + 1) % 12;
  if (match[2].toLowerCase() === "b") root = (root + 11) % 12;
  return root * 2 + (match[3].toLowerCase() === "m" ? 1 : 0);
}

function tokenToLabel(token) {
  const root = Math.floor(Number(token) / 2);
  return `${NOTE_NAMES[root] || "?"}${Number(token) % 2 ? "m" : ""}`;
}

function escapeHtml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function bpm() {
  return Number($("tempo").value);
}

function beatDuration() {
  return 60000 / bpm();
}

async function ensureAudio() {
  if (!audioContext) {
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    masterGain = audioContext.createGain();
    masterGain.gain.value = Number($("volume").value) / 100;
    masterGain.connect(audioContext.destination);
  }
  if (audioContext.state === "suspended") await audioContext.resume();
  $("audio-status").textContent = "sound is on";
  $("audio-status").classList.add("on");
  $("audio-start").textContent = "Sound is on";
}

function midiFrequency(midi) {
  return 440 * Math.pow(2, (midi - 69) / 12);
}

async function playSound(label, duration = beatDuration() * 0.92) {
  await ensureAudio();
  const token = chordLabelToToken(label);
  if (token === null) return;
  const root = Math.floor(token / 2);
  const minor = token % 2 === 1;
  const intervals = minor ? [0, 3, 7] : [0, 4, 7];
  const now = audioContext.currentTime;
  const end = now + Math.max(0.18, duration / 1000);
  intervals.forEach((interval, index) => {
    const oscillator = audioContext.createOscillator();
    const voiceGain = audioContext.createGain();
    oscillator.type = index === 0 ? "sine" : "triangle";
    oscillator.frequency.value = midiFrequency(48 + root + interval);
    voiceGain.gain.setValueAtTime(0.0001, now);
    voiceGain.gain.exponentialRampToValueAtTime(index === 0 ? 0.22 : 0.12, now + 0.025);
    voiceGain.gain.exponentialRampToValueAtTime(0.0001, end);
    oscillator.connect(voiceGain);
    voiceGain.connect(masterGain);
    oscillator.start(now);
    oscillator.stop(end + 0.03);
  });
}

function updateNowPlaying(label) {
  $("now-playing").textContent = label;
  $("beat-status").textContent = recording ? "capturing your timing" : "added to your take";
}

function nextBeat() {
  if (recording) {
    const elapsed = performance.now() - recordingStartedAt;
    return Math.max(0, Math.round((elapsed / beatDuration()) * 2) / 2);
  }
  return take.length ? take[take.length - 1].beat + 1 : 0;
}

function addToTake(label) {
  const beat = nextBeat();
  take.push({ chord: label, beat, duration: 1 });
  renderTake();
}

function renderTake() {
  const timeline = $("timeline");
  $("take-count").textContent = `${take.length} chord${take.length === 1 ? "" : "s"}`;
  if (!take.length) {
    timeline.innerHTML = `<p class="empty-state">Your chords will land here. Turn on record if you want to capture the pauses between taps.</p>`;
    return;
  }
  timeline.innerHTML = take.map((item, index) => `
    <button class="timeline-chord" data-index="${index}" title="Play ${escapeHtml(item.chord)}">
      <span class="timeline-number">${String(index + 1).padStart(2, "0")}</span>
      <strong>${escapeHtml(item.chord)}</strong>
      <span class="timeline-beat">beat ${item.beat}</span>
    </button>`).join("");
  timeline.querySelectorAll(".timeline-chord").forEach((button) => {
    button.addEventListener("click", () => playChord(take[Number(button.dataset.index)].chord, false));
  });
}

function renderSuggestions(labels, source = "local ideas") {
  $("prediction-source").textContent = source;
  $("candidates").innerHTML = labels.map((label, index) => `
    <button class="suggestion" data-chord="${escapeHtml(label)}">
      <span class="suggestion-number">0${index + 1}</span>
      <strong>${escapeHtml(label)}</strong>
      <span>play this next</span>
    </button>`).join("");
  $("candidates").querySelectorAll(".suggestion").forEach((button) => {
    button.addEventListener("click", () => playChord(button.dataset.chord, true));
  });
}

function updateLocalSuggestions(label) {
  renderSuggestions(LOCAL_NEXT[label] || ["C", "Am", "F"].filter((item) => item !== label));
}

async function playChord(label, append = true) {
  const token = chordLabelToToken(label);
  if (token === null) {
    logStatus(`could not parse chord: ${label}`, true);
    return;
  }
  const canonical = tokenToLabel(token);
  await playSound(canonical);
  updateNowPlaying(canonical);
  history.push(canonical);
  if (history.length > 8) history.shift();
  if (append) addToTake(canonical);
  updateLocalSuggestions(canonical);
  if (foldConnected) requestPrediction();
}

function stopTakePlayback() {
  playTimers.forEach((timer) => window.clearTimeout(timer));
  playTimers = [];
  playingTake = false;
  $("play-take").textContent = "Play take";
  document.querySelectorAll(".timeline-chord.playing").forEach((item) => item.classList.remove("playing"));
}

function playTake() {
  if (playingTake) {
    stopTakePlayback();
    return;
  }
  if (!take.length) {
    $("beat-status").textContent = "Add a chord first.";
    return;
  }
  stopTakePlayback();
  playingTake = true;
  $("play-take").textContent = "Stop take";
  const firstBeat = take[0].beat;
  take.forEach((item, index) => {
    const delay = Math.max(0, item.beat - firstBeat) * beatDuration();
    playTimers.push(window.setTimeout(() => {
      const button = document.querySelector(`.timeline-chord[data-index="${index}"]`);
      document.querySelectorAll(".timeline-chord.playing").forEach((node) => node.classList.remove("playing"));
      if (button) button.classList.add("playing");
      playChord(item.chord, false);
    }, delay));
  });
  const total = Math.max(...take.map((item) => item.beat - firstBeat + 1)) * beatDuration();
  playTimers.push(window.setTimeout(stopTakePlayback, total + 100));
}

function beginRecording() {
  recording = !recording;
  if (recording) {
    recordingStartedAt = performance.now();
    $("record").textContent = "Stop recording";
    $("record").classList.add("recording");
    $("record-hint").textContent = "Recording timing now. Tap freely, then stop when the idea feels finished.";
    $("beat-status").textContent = "waiting for your first chord";
  } else {
    $("record").textContent = "Record take";
    $("record").classList.remove("recording");
    $("record-hint").textContent = "Take captured. Play it back, export it, or keep adding chords.";
    $("beat-status").textContent = "take ready to play";
  }
}

function exportTake() {
  if (!take.length) {
    $("beat-status").textContent = "Add a chord before exporting.";
    return;
  }
  const payload = {
    format: "fold-music-take-v1",
    tempo: bpm(),
    chords: take,
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "fold-take.json";
  link.click();
  URL.revokeObjectURL(link.href);
  $("beat-status").textContent = "take exported";
}

function supportedRecordingType() {
  if (!window.MediaRecorder) return "";
  const types = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
  return types.find((type) => MediaRecorder.isTypeSupported(type)) || "";
}

function formatDuration(milliseconds) {
  const seconds = Math.floor(milliseconds / 1000);
  return `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
}

function recordingExtension() {
  if (micMimeType.includes("ogg")) return "ogg";
  if (micMimeType.includes("mp4")) return "m4a";
  return "webm";
}

function updateMicTimer() {
  $("mic-timer").textContent = formatDuration(performance.now() - micStartedAt);
}

function setMicError(message) {
  $("mic-status").textContent = message;
  $("mic-status").classList.add("error-text");
}

function finishMicRecording() {
  clearInterval(micTimer);
  micTimer = null;
  updateMicTimer();
  if (micStream) micStream.getTracks().forEach((track) => track.stop());
  micStream = null;
  const blob = new Blob(micChunks, { type: micMimeType || "audio/webm" });
  micChunks = [];
  if (micObjectUrl) URL.revokeObjectURL(micObjectUrl);
  micObjectUrl = URL.createObjectURL(blob);
  const playback = $("mic-playback");
  playback.src = micObjectUrl;
  playback.hidden = false;
  const download = $("mic-download");
  download.href = micObjectUrl;
  download.download = `fold-performance.${recordingExtension()}`;
  download.hidden = false;
  $("mic-record").textContent = "Record again";
  $("mic-record").classList.remove("recording");
  $("mic-status").textContent = `Performance ready as ${recordingExtension().toUpperCase()} audio.`;
  $("mic-status").classList.remove("error-text");
}

async function toggleMicRecording() {
  if (micRecorder && micRecorder.state === "recording") {
    micRecorder.stop();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || !window.MediaRecorder) {
    setMicError("This browser does not provide microphone recording. Chord mode still works.");
    return;
  }
  micMimeType = supportedRecordingType();
  try {
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    micRecorder = new MediaRecorder(micStream, micMimeType ? { mimeType: micMimeType } : undefined);
    micChunks = [];
    micRecorder.addEventListener("dataavailable", (event) => {
      if (event.data.size) micChunks.push(event.data);
    });
    micRecorder.addEventListener("stop", finishMicRecording, { once: true });
    micRecorder.addEventListener("error", () => setMicError("The microphone stopped unexpectedly. Chord mode still works."), { once: true });
    micStartedAt = performance.now();
    micTimer = window.setInterval(updateMicTimer, 250);
    $("mic-record").textContent = "Stop recording";
    $("mic-record").classList.add("recording");
    $("mic-status").textContent = "Listening on this device...";
    $("mic-status").classList.remove("error-text");
    micRecorder.start(250);
  } catch (error) {
    if (micStream) micStream.getTracks().forEach((track) => track.stop());
    micStream = null;
    setMicError(error.name === "NotAllowedError" ? "Microphone permission was declined. Chord mode still works." : `Microphone unavailable: ${error.message}`);
  }
}

function logStatus(line, isError = false) {
  const status = $("server-status");
  status.classList.toggle("error", isError);
  status.textContent = `${new Date().toLocaleTimeString()}  ${line}\n${status.textContent}`;
}

async function sendRequest(op, payload) {
  const base = $("server-url").value.replace(/\/$/, "");
  const response = await fetch(`${base}/`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ op, ...payload }),
  });
  const text = await response.text();
  return JSON.parse(text.trim().split("\n").pop());
}

async function onConnect() {
  logStatus(`ping -> ${$("server-url").value}`);
  try {
    const response = await sendRequest("ping", {});
    foldConnected = true;
    $("prediction-source").textContent = "fold + local ideas";
    logStatus(`pong: ${JSON.stringify(response)}`);
    if (history.length) requestPrediction();
  } catch (error) {
    foldConnected = false;
    logStatus(`unavailable: ${error.message}; local mode stays on`, true);
  }
}

async function requestPrediction() {
  try {
    const context = history.slice(-3).map(chordLabelToToken);
    const response = await sendRequest("predict", { context, k: 3 });
    if (response && response.candidates) {
      renderSuggestions(response.candidates.map((candidate) => candidate.label || tokenToLabel(candidate.root * 2 + (candidate.quality === "m" ? 1 : 0))), "fold + local ideas");
    }
  } catch (error) {
    logStatus(`prediction unavailable: ${error.message}`, true);
  }
}

function connectOsc() {
  const url = $("osc-url").value;
  if (oscSocket) oscSocket.close();
  logStatus(`osc subscribe -> ${url}`);
  try {
    oscSocket = new WebSocket(url);
  } catch (error) {
    logStatus(`osc: ${error.message}`, true);
    return;
  }
  oscSocket.addEventListener("open", () => logStatus("osc: connected"));
  oscSocket.addEventListener("message", (event) => {
    try { renderOscEvent(JSON.parse(event.data)); } catch (_) { /* non-JSON event */ }
  });
  oscSocket.addEventListener("error", () => logStatus("osc: connection error", true));
  oscSocket.addEventListener("close", () => logStatus("osc: disconnected"));
}

function renderOscEvent(message) {
  const list = $("osc-events");
  const address = message.address || "?";
  const args = message.args || [];
  const detail = address === "/fold/tempo" ? `${Number(args[0] || 0).toFixed(1)} BPM` : args.map(String).join(" ");
  list.innerHTML = `<li><strong>${escapeHtml(address)}</strong> ${escapeHtml(detail)}</li>${list.innerHTML}`;
  while (list.children.length > 20) list.removeChild(list.lastElementChild);
}

document.addEventListener("DOMContentLoaded", () => {
  $("audio-start").addEventListener("click", ensureAudio);
  $("mic-record").addEventListener("click", toggleMicRecording);
  $("record").addEventListener("click", beginRecording);
  $("play-take").addEventListener("click", playTake);
  $("export-take").addEventListener("click", exportTake);
  $("clear-take").addEventListener("click", () => {
    stopTakePlayback();
    take.length = 0;
    renderTake();
    $("beat-status").textContent = "Your first idea is one tap away.";
  });
  $("play").addEventListener("click", () => playChord($("chord-text").value));
  $("chord-text").addEventListener("keydown", (event) => {
    if (event.key === "Enter") playChord($("chord-text").value);
  });
  $("connect").addEventListener("click", onConnect);
  $("osc-connect").addEventListener("click", connectOsc);
  $("tempo").addEventListener("input", (event) => { $("tempo-value").textContent = event.target.value; });
  $("volume").addEventListener("input", (event) => {
    $("volume-value").textContent = event.target.value;
    if (masterGain) masterGain.gain.value = Number(event.target.value) / 100;
  });
  document.querySelectorAll(".chord-pad").forEach((pad) => {
    pad.addEventListener("click", () => playChord(pad.dataset.chord));
  });
  document.addEventListener("keydown", (event) => {
    if (event.target.matches("input")) return;
    const label = PAD_KEYS.get(event.key.toLowerCase());
    if (label) playChord(label);
  });
  renderSuggestions(["C", "Am", "F"], "local ideas");
});
