// NeuroLens development viewer.
// - Scrolling EEG traces: each channel keeps the last WINDOW_SECONDS in a ring buffer.
// - Side cards: the decoder test, C3 vs C4 hand-area power, and brain-wave bands.

const WINDOW_SECONDS = 5;
const MOTOR = new Set(["C3", "C4"]);
const $ = (id) => document.getElementById(id);
const canvas = $("scope");
const ctx = canvas.getContext("2d");

let names = [];
let rate = 250;
let buffers = [];   // one Float32Array per channel
let writePos = 0;   // where the next sample goes (shared by all channels)

// ---------- Brain-wave bands ----------
const BANDS = [
  ["delta", "1–4 Hz", "Deep sleep · when awake: mostly blinks and movement", "#7c9cff"],
  ["theta", "4–8 Hz", "Drowsy, daydreaming, memory", "#8fb0ff"],
  ["alpha", "8–13 Hz", "Relaxed, eyes closed", "#6ee7f9"],
  ["beta", "13–30 Hz", "Alert and focused · holding still", "#5ee6a0"],
  ["gamma", "30–45 Hz", "Intense processing · or tense muscles", "#ffd36e"],
];
const bandEls = {};
for (const [name, range, meaning, colour] of BANDS) {
  const el = document.createElement("div");
  el.className = "band";
  const row = document.createElement("div");
  row.className = "row";
  const title = document.createElement("span");
  const b = document.createElement("b");
  b.textContent = name[0].toUpperCase() + name.slice(1);
  const small = document.createElement("small");
  small.textContent = range;
  title.append(b, small);
  const pct = document.createElement("em");
  pct.textContent = "0%";
  row.append(title, pct);
  const track = document.createElement("div");
  track.className = "track";
  const bar = document.createElement("i");
  bar.style.background = colour;
  track.append(bar);
  const p = document.createElement("p");
  p.textContent = meaning;
  el.append(row, track, p);
  $("bands").append(el);
  bandEls[name] = { bar, pct };
}

function showBands(bands) {
  for (const [name, share] of Object.entries(bands)) {
    if (!bandEls[name]) continue;
    const pct = Math.round(share * 100);
    bandEls[name].bar.style.width = `${pct}%`;
    bandEls[name].pct.textContent = `${pct}%`;
  }
}

// ---------- C3 vs C4 ----------
// Smoothed, so the bars glide instead of jittering 4 times a second.
let motor = null;
function showMotor({ C3, C4 }) {
  const k = 0.35;
  motor = motor ? { C3: motor.C3 + k * (C3 - motor.C3), C4: motor.C4 + k * (C4 - motor.C4) } : { C3, C4 };
  const max = Math.max(motor.C3, motor.C4, 1e-6);
  $("c3bar").style.width = `${(motor.C3 / max) * 100}%`;
  $("c4bar").style.width = `${(motor.C4 / max) * 100}%`;
  $("c3val").textContent = `${Math.round(motor.C3)} µV²`;
  $("c4val").textContent = `${Math.round(motor.C4)} µV²`;
  const diff = Math.abs(motor.C3 - motor.C4) / max;
  const q = $("quiet");
  q.replaceChildren();
  if (diff < 0.15) {
    q.textContent = "Both sides about equal.";
  } else {
    const quietC3 = motor.C3 < motor.C4;
    const strong = document.createElement("b");
    strong.className = quietC3 ? "right" : "left";
    strong.textContent = quietC3 ? "right hand" : "left hand";
    q.append(`${quietC3 ? "C3" : "C4"} is quieter: looks like the `, strong, ".");
  }
}

// ---------- Decoder ----------
const LABEL = { rest: "Resting", left: "LEFT hand", right: "RIGHT hand" };
function setLabel(el, label) {
  el.textContent = LABEL[label] ?? label;
  el.className = label;
}

function showTrial(trial, score) {
  // The server sends the last 24 verdicts, so a viewer that joins late still sees the history.
  $("dots").replaceChildren(...score.recent.map((ok) => {
    const dot = document.createElement("i");
    dot.className = ok ? "ok" : "no";
    return dot;
  }));
  $("dots").lastChild.title =
    `Latest: volunteer ${trial.truth} · decoder ${trial.guess} (${Math.round(trial.confidence * 100)}%)`;
  $("score").textContent = `${score.correct}/${score.total}`;
  $("score-pct").textContent = `trials guessed right · ${Math.round((100 * score.correct) / score.total)}%`;
}

async function loadDecoder() {
  const d = await (await fetch("/api/decoder")).json();
  if (!d.enabled) return;
  $("decoder").hidden = false;
  $("model").textContent =
    `${d.method} · trained on runs ${d.train_runs.join(" and ")}, ` +
    `scored ${Math.round(d.test_accuracy * 100)}% on run ${d.test_run}, which it never saw. Chance is 50%.`;
}

// ---------- Stream ----------
async function init() {
  const info = await (await fetch("/api/info")).json();
  names = info.channels;
  rate = info.sampling_rate;
  const synthetic = info.board === "SYNTHETIC_BOARD";
  $("source").textContent = synthetic ? "Synthetic EEG · BrainFlow" : `Real EEG · ${info.board}`;
  $("credit").textContent = synthetic
    ? "Synthetic EEG from BrainFlow"
    : "EEG from the PhysioNet EEG Motor Movement/Imagery Dataset (Schalk et al., 2004)";
  buffers = names.map(() => new Float32Array(rate * WINDOW_SECONDS));
  await loadDecoder();
  connect();
  requestAnimationFrame(draw);
}

function setStatus(text, live) {
  $("status-text").textContent = text;
  $("status").className = live ? "live" : "";
}

function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/eeg`);
  ws.onopen = () => setStatus(`live · ${names.length} channels @ ${rate} Hz`, true);
  ws.onclose = () => { setStatus("disconnected, retrying…", false); setTimeout(connect, 1000); };
  ws.onmessage = (ev) => {
    const f = JSON.parse(ev.data);   // samples[channel][i]; the rest arrives a few times a second
    if (f.bands) showBands(f.bands);
    if (f.motor) showMotor(f.motor);
    if (f.marker) setLabel($("truth"), f.marker);
    if (f.guess) {
      setLabel($("guess"), f.guess.label);
      $("conf").style.width = `${Math.round(f.guess.confidence * 100)}%`;
    }
    if (f.trial) showTrial(f.trial, f.score);
    const n = f.samples[0].length;
    const size = buffers[0].length;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < buffers.length; c++) buffers[c][(writePos + i) % size] = f.samples[c][i];
    }
    writePos = (writePos + n) % size;
  };
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const top = 8, bottom = 22;
  const labelW = 70;
  const plotW = w - labelW - 16;
  const rowH = (h - top - bottom) / Math.max(buffers.length, 1);
  const size = buffers[0]?.length ?? 1;
  const xStep = plotW / size;

  // One faint vertical line per second, labelled underneath.
  ctx.strokeStyle = "rgba(139,155,189,.08)";
  ctx.fillStyle = "#56668a";
  ctx.font = "11px Inter, sans-serif";
  ctx.lineWidth = 1;
  for (let s = 0; s <= WINDOW_SECONDS; s++) {
    const x = labelW + s * rate * xStep;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, h - bottom); ctx.stroke();
    const t = s - WINDOW_SECONDS;
    ctx.fillText(t === 0 ? "now" : `${t}s`, x - (t === 0 ? 24 : 8), h - 6);
  }

  buffers.forEach((buf, c) => {
    // Centre on the average (the server's high-pass filter already removed the DC offset),
    // then auto-scale so the biggest swing in the window fills 80% of half a row.
    let mean = 0;
    for (let i = 0; i < size; i++) mean += buf[i];
    mean /= size;
    let peak = 1e-6;
    for (let i = 0; i < size; i++) peak = Math.max(peak, Math.abs(buf[i] - mean));
    const scale = (rowH * 0.4) / peak;
    const mid = top + rowH * c + rowH / 2;
    const isMotor = MOTOR.has(names[c]);

    if (isMotor) {
      ctx.fillStyle = "rgba(110,231,249,.05)";
      ctx.fillRect(0, mid - rowH / 2, w, rowH);
    }
    ctx.fillStyle = isMotor ? "#6ee7f9" : "#c9d4ee";
    ctx.font = `${isMotor ? 700 : 600} 12px Inter, sans-serif`;
    ctx.fillText(names[c], 14, mid - 1);
    ctx.fillStyle = "#56668a";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.fillText(`±${Math.round(peak)} µV`, 14, mid + 11);

    ctx.strokeStyle = isMotor ? "#6ee7f9" : c % 2 ? "#7c9cff" : "#8fb0ff";
    ctx.globalAlpha = isMotor ? 1 : 0.8;
    ctx.lineWidth = isMotor ? 1.4 : 1;
    ctx.beginPath();
    for (let i = 0; i < size; i++) {
      const v = buf[(writePos + i) % size] - mean;   // oldest sample first, newest on the right
      const x = labelW + i * xStep;
      const y = mid - v * scale;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  });
  requestAnimationFrame(draw);
}

init();
