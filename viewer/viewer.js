// NeuroLens development viewer.
// - Scrolling EEG traces: each channel keeps the last WINDOW_SECONDS in a ring buffer.
// - Side cards: the decoder test, C3 vs C4 hand-area power, and brain-wave bands.

const WINDOW_SECONDS = 5;
// Hand areas get the same colours as everywhere else on the page:
// orange = right hand (C3, left side of the head), purple = left hand (C4, right side).
const MOTOR = { C3: { line: "#ffb86b", tint: "rgba(255,184,107,.07)" }, C4: { line: "#b794ff", tint: "rgba(183,148,255,.08)" } };
const $ = (id) => document.getElementById(id);
const canvas = $("scope");
const ctx = canvas.getContext("2d");

let names = [];
let rate = 250;
let buffers = [];   // one Float32Array per channel (blink-free when blink removal is on)
let rawBuffers = []; // the same, before blink removal
let showBlinks = false;
let writePos = 0;   // where the next sample goes (shared by all channels)

// ---------- Wave scale ----------
// "auto": each row zooms to fit its own wave (shape is easy to see, but quiet and loud look the same).
// A number: every row uses the same ±µV, so a quieter wave really LOOKS smaller.
let fixedScale = null;
const ZOOM_HELP = {
  auto: "Auto zoom: every row fills its space, so the ±µV label tells you the real size.",
  fixed: (uv) => `Fixed ±${uv} µV on every row: quieter waves look smaller, and anything bigger is cut off at the edge.`,
};
for (const btn of document.querySelectorAll(".zoom:not(.blinks) button")) {
  btn.addEventListener("click", () => {
    const v = btn.dataset.scale;
    fixedScale = v === "auto" ? null : Number(v);
    for (const b of document.querySelectorAll(".zoom:not(.blinks) button")) b.setAttribute("aria-pressed", String(b === btn));
    $("zoom-help").textContent = fixedScale ? ZOOM_HELP.fixed(fixedScale) : ZOOM_HELP.auto;
    try { localStorage.setItem("neurolens.scale", v); } catch {}
  });
}
try {
  const saved = localStorage.getItem("neurolens.scale");
  document.querySelector(`.zoom:not(.blinks) button[data-scale="${saved}"]`)?.click();
} catch {}

// ---------- Blinks ----------
// The server removes blinks with ICA and also sends the signal before removal, so this switch
// just picks which copy to draw. Try "Show blinks" and watch Fz, at the top: blinks are the big slow bumps.
const BLINK_HELP = {
  removed: (m) => `Blinks removed with ICA, calibrated on this volunteer's other recordings (match with the forehead electrodes: ${m}).`,
  shown: () => "Showing blinks: the big slow bumps, biggest at the front of the head (Fz, FC3, FCz, FC4).",
};
let blinkMatch = "";
for (const btn of document.querySelectorAll(".zoom.blinks button")) {
  btn.addEventListener("click", () => {
    showBlinks = btn.dataset.blinks === "shown";
    for (const b of document.querySelectorAll(".zoom.blinks button")) b.setAttribute("aria-pressed", String(b === btn));
    $("blink-help").textContent = BLINK_HELP[btn.dataset.blinks](blinkMatch);
  });
}

async function loadBlinks() {
  const b = await (await fetch("/api/blinks")).json();
  if (!b.enabled) return;
  blinkMatch = `${Math.round(b.match * 100)}%`;
  $("blink-tools").hidden = false;
  $("blink-help").hidden = false;
  $("blink-help").textContent = BLINK_HELP.removed(blinkMatch);
}

let flashTimer;
function showBlinkCount(count, isNew) {
  $("blink-flash").textContent = `${count} blink${count === 1 ? "" : "s"} spotted`;
  if (!isNew) return;
  $("blink-flash").classList.add("on");
  clearTimeout(flashTimer);
  flashTimer = setTimeout(() => $("blink-flash").classList.remove("on"), 500);
}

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
// Smoothed (each update moves only 15% of the way), so the bars drift calmly
// instead of jumping 4 times a second.
const SMOOTH = 0.15;
let motor = null;
const ease = (old, now) => (old === undefined ? now : old + SMOOTH * (now - old));
const pct = (v) => `${v > 0 ? "+" : v < 0 ? "−" : ""}${Math.abs(Math.round(v))}%`;

function drawChangeBar(bar, track, change) {
  // Grows left from the centre line when quieter than rest, right when louder.
  const v = Math.max(-100, Math.min(100, change));
  track.classList.remove("absolute");
  bar.style.width = `${Math.abs(v) / 2}%`;
  bar.style.left = v < 0 ? `${50 - Math.abs(v) / 2}%` : "50%";
}

function drawAbsoluteBar(bar, track, power, max) {
  track.classList.add("absolute");
  bar.style.left = "0";
  bar.style.width = `${(power / max) * 100}%`;
}

function showMotor(m) {
  const prev = motor ?? {};
  motor = { C3: ease(prev.C3, m.C3), C4: ease(prev.C4, m.C4) };
  const q = $("quiet");
  q.replaceChildren();

  if (!m.change) {
    // Live/synthetic data has no rest periods to compare with: show raw power instead.
    const max = Math.max(motor.C3, motor.C4, 1e-6);
    drawAbsoluteBar($("c3bar"), $("c3track"), motor.C3, max);
    drawAbsoluteBar($("c4bar"), $("c4track"), motor.C4, max);
    $("c3val").textContent = `${Math.round(motor.C3)}`;
    $("c4val").textContent = `${Math.round(motor.C4)}`;
    $("scale").hidden = true;
    q.textContent = "Raw power in µV². Change from rest needs labelled rest periods (recordings only).";
    return;
  }

  $("scale").hidden = false;
  motor.d3 = ease(prev.d3, m.change.C3);
  motor.d4 = ease(prev.d4, m.change.C4);
  drawChangeBar($("c3bar"), $("c3track"), motor.d3);
  drawChangeBar($("c4bar"), $("c4track"), motor.d4);
  $("c3val").textContent = pct(motor.d3);
  $("c4val").textContent = pct(motor.d4);

  const gap = motor.d3 - motor.d4;   // negative: C3 dropped more
  if (Math.abs(gap) < 6) {
    q.textContent = "Both sides about the same right now.";
  } else {
    const c3More = gap < 0;
    const strong = document.createElement("b");
    strong.className = c3More ? "right" : "left";
    strong.textContent = c3More ? "right hand" : "left hand";
    q.append(`${c3More ? "C3" : "C4"} dropped ${Math.abs(Math.round(gap))} points more: points to the `, strong, ".");
  }
  showAverages(m.averages ?? {});
}

function showAverages(avg) {
  if (!avg.left && !avg.right) return;
  $("avg").hidden = false;
  for (const [hand, n3, n4, nEl] of [["left", "l3", "l4", "nl"], ["right", "r3", "r4", "nr"]]) {
    const a = avg[hand];
    if (!a) continue;
    $(n3).textContent = pct(a.C3);
    $(n4).textContent = pct(a.C4);
    $(n3).className = a.C3 < a.C4 ? "more" : "";
    $(n4).className = a.C4 < a.C3 ? "more" : "";
    $(nEl).textContent = `(${a.n})`;
  }
}

// ---------- Electrode close-up ----------
// Pick one electrode (on the head map, or by its name on the traces) to see its own spectrum.
const SVG = "http://www.w3.org/2000/svg";
let selected = null;
let positions = {};
const spec = $("spectrum");
const sctx = spec.getContext("2d");
const BAND_COLOUR = Object.fromEntries(BANDS.map(([name, , , colour]) => [name, colour]));
const SIDE = { left: "left side of the head", right: "right side of the head", midline: "middle of the head" };

function svgEl(tag, attrs) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

function dotColour(name) {
  if (name === selected) return "#6ee7f9";
  return MOTOR[name]?.line ?? "#56668a";
}

function buildHeadMap() {
  const map = $("headmap");
  map.replaceChildren(
    svgEl("path", { d: "M -0.16 -1.06 L 0 -1.3 L 0.16 -1.06", fill: "none", stroke: "#1a2643", "stroke-width": 0.05 }),  // nose
    svgEl("circle", { cx: 0, cy: 0, r: 1.08, fill: "rgba(255,255,255,.02)", stroke: "#1a2643", "stroke-width": 0.05 }),
  );
  for (const name of names) {
    const p = positions[name];
    if (!p) continue;
    const [x, y] = [p[0], -p[1]];          // SVG's y grows downwards; the nose is at the top
    const dot = svgEl("circle", { class: "dot", cx: x, cy: y, r: 0.13, tabindex: 0, role: "button", "aria-label": name });
    dot.dataset.name = name;
    dot.addEventListener("click", () => selectElectrode(name));
    dot.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectElectrode(name); } });
    const title = svgEl("title", {});
    title.textContent = name;
    dot.append(title);
    map.append(dot);
  }
  const label = svgEl("text", { id: "headmap-label", "font-size": 0.2, "text-anchor": "middle" });
  map.append(label);
  paintHeadMap();
}

function paintHeadMap() {
  for (const dot of $("headmap").querySelectorAll("circle.dot")) {
    const on = dot.dataset.name === selected;
    dot.setAttribute("fill", dotColour(dot.dataset.name));
    dot.setAttribute("r", on ? 0.17 : 0.13);
    dot.setAttribute("aria-pressed", String(on));
  }
  const p = positions[selected];
  const label = $("headmap-label");
  if (p && label) {
    label.textContent = selected;
    label.setAttribute("x", p[0]);
    label.setAttribute("y", -p[1] - 0.24);
  }
}

function selectElectrode(name) {
  if (!names.includes(name)) return;
  selected = name;
  try { localStorage.setItem("neurolens.electrode", name); } catch {}
  $("el-name").textContent = name;
  $("el-name").style.color = MOTOR[name]?.line ?? "";
  paintHeadMap();
  pollElectrode();
}

let pollTimer;
async function pollElectrode() {
  clearTimeout(pollTimer);
  const asked = selected;
  try {
    const d = await (await fetch(`/api/electrode/${encodeURIComponent(asked)}`)).json();
    if (asked === selected) showElectrode(d);
  } catch {}
  pollTimer = setTimeout(pollElectrode, 600);
}

function showElectrode(d) {
  $("el-side").textContent = SIDE[d.side] ? `· ${SIDE[d.side]}` : "";
  $("el-area").textContent = d.area[0].toUpperCase() + d.area.slice(1) + ".";
  if (!d.ready) { $("el-facts").textContent = "Collecting 2 seconds of signal…"; return; }
  const top = Object.entries(d.bands).sort((a, b) => b[1] - a[1])[0];
  const peakBand = Object.entries(d.band_edges).find(([, [lo, hi]]) => d.peak_hz >= lo && d.peak_hz < hi)?.[0];
  const fact = (label, value) => {
    const span = document.createElement("span");
    const b = document.createElement("b");
    b.textContent = value;
    span.append(`${label} `, b);
    return span;
  };
  $("el-facts").replaceChildren(
    fact("Rhythm peak", d.peak_hz ? `${Math.round(d.peak_hz)} Hz${peakBand ? ` (${peakBand})` : ""}` : "none clear"),
    fact("Strongest band", `${top[0]} ${Math.round(top[1] * 100)}%`),
    fact("Size", `${d.rms_uv} µV rms`),
  );
  drawSpectrum(d);
}

function drawSpectrum(d) {
  const dpr = window.devicePixelRatio || 1;
  const w = spec.clientWidth, h = spec.clientHeight;
  if (spec.width !== Math.round(w * dpr) || spec.height !== Math.round(h * dpr)) {
    spec.width = Math.round(w * dpr);
    spec.height = Math.round(h * dpr);
  }
  sctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  sctx.clearRect(0, 0, w, h);
  const left = 6, right = w - 6, top = 16, bottom = h - 18;
  const fMin = d.freqs[0], fMax = d.freqs[d.freqs.length - 1];
  const x = (f) => left + ((f - fMin) / (fMax - fMin)) * (right - left);
  const logs = d.psd.map((v) => Math.log10(Math.max(v, 1e-6)));
  const lo = Math.min(...logs), hi = Math.max(...logs);
  const y = (l) => bottom - ((l - lo) / (hi - lo || 1)) * (bottom - top);

  // Band backgrounds, labelled with their Greek-letter initials.
  sctx.font = "600 10px Inter, sans-serif";
  for (const [name, [f0, f1]] of Object.entries(d.band_edges)) {
    const a = x(Math.max(f0, fMin)), b = x(Math.min(f1, fMax));
    sctx.globalAlpha = 0.1;
    sctx.fillStyle = BAND_COLOUR[name];
    sctx.fillRect(a, top - 14, b - a, bottom - top + 14);
    sctx.globalAlpha = 0.9;
    sctx.fillText(name[0].toUpperCase() + name.slice(1, b - a > 44 ? undefined : 1), a + 3, top - 3);
  }
  sctx.globalAlpha = 1;

  // Frequency axis.
  sctx.fillStyle = "#56668a";
  sctx.font = "10px JetBrains Mono, monospace";
  for (const f of [1, 4, 8, 13, 20, 30, 45]) {
    if (f < fMin || f > fMax) continue;
    sctx.fillText(`${f}`, Math.min(x(f) - 4, right - 14), h - 4);
  }

  // The spectrum itself, filled underneath.
  sctx.beginPath();
  d.freqs.forEach((f, i) => (i ? sctx.lineTo(x(f), y(logs[i])) : sctx.moveTo(x(f), y(logs[i]))));
  sctx.strokeStyle = MOTOR[d.name]?.line ?? "#6ee7f9";
  sctx.lineWidth = 1.8;
  sctx.stroke();
  sctx.lineTo(x(fMax), bottom);
  sctx.lineTo(x(fMin), bottom);
  sctx.closePath();
  sctx.globalAlpha = 0.12;
  sctx.fillStyle = sctx.strokeStyle;
  sctx.fill();
  sctx.globalAlpha = 1;

  // Peak marker.
  const i = d.peak_hz ? d.freqs.indexOf(d.peak_hz) : -1;
  if (i >= 0) {
    sctx.fillStyle = "#eaf0fb";
    sctx.beginPath();
    sctx.arc(x(d.peak_hz), y(logs[i]), 3, 0, 2 * Math.PI);
    sctx.fill();
  }
}

// Clicking an electrode's name on the traces selects it too.
let rowLayout = { top: 0, rowH: 1, labelW: 70 };
canvas.addEventListener("click", (e) => {
  const r = canvas.getBoundingClientRect();
  const px = e.clientX - r.left, py = e.clientY - r.top;
  if (px > rowLayout.labelW) return;
  const row = Math.floor((py - rowLayout.top) / rowLayout.rowH);
  if (row >= 0 && row < names.length) selectElectrode(names[row]);
});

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
  showBenchmark(d);
}

// The live volunteer next to the average one, so a strong volunteer isn't mistaken for a typical one.
function showBenchmark(d) {
  if (!d.benchmark) return;
  const pct = (x) => Math.round(x * 100);
  const [first, last] = d.benchmark.volunteers;
  $("cmp-this-label").textContent = `Volunteer ${d.subject} (this demo)`;
  $("cmp-this-val").textContent = `${pct(d.test_accuracy)}%`;
  $("cmp-this").style.width = `${pct(d.test_accuracy)}%`;
  $("cmp-avg-label").textContent = `Average, volunteers ${first}–${last}`;
  $("cmp-avg-val").textContent = `${pct(d.benchmark.mean_test_accuracy)}%`;
  $("cmp-avg").style.width = `${pct(d.benchmark.mean_test_accuracy)}%`;
  $("cmp-note").textContent =
    "Both on the unseen run; the line marks chance (50%). Some people's brain waves show " +
    "the left/right difference clearly and some barely at all, so one volunteer is not the whole story.";
  $("compare").hidden = false;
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
  positions = info.positions ?? {};
  buildHeadMap();
  let saved = null;
  try { saved = localStorage.getItem("neurolens.electrode"); } catch {}
  selectElectrode(names.includes(saved) ? saved : names.includes("C3") ? "C3" : names[0]);
  buffers = names.map(() => new Float32Array(rate * WINDOW_SECONDS));
  rawBuffers = names.map(() => new Float32Array(rate * WINDOW_SECONDS));
  await Promise.all([loadDecoder(), loadBlinks()]);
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
    if (f.blinks !== undefined) showBlinkCount(f.blinks, Boolean(f.blink));
    const n = f.samples[0].length;
    const size = buffers[0].length;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < buffers.length; c++) {
        buffers[c][(writePos + i) % size] = f.samples[c][i];
        rawBuffers[c][(writePos + i) % size] = (f.raw ?? f.samples)[c][i];
      }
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
  rowLayout = { top, rowH, labelW };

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

  (showBlinks ? rawBuffers : buffers).forEach((buf, c) => {
    // Centre on the average (the server's high-pass filter already removed the DC offset),
    // then auto-scale so the biggest swing in the window fills 80% of half a row.
    let mean = 0;
    for (let i = 0; i < size; i++) mean += buf[i];
    mean /= size;
    let peak = 1e-6;
    for (let i = 0; i < size; i++) peak = Math.max(peak, Math.abs(buf[i] - mean));
    // Auto: the biggest swing fills 80% of half a row. Fixed: ±fixedScale µV fills the whole half row.
    const scale = fixedScale ? (rowH * 0.5) / fixedScale : (rowH * 0.4) / peak;
    const mid = top + rowH * c + rowH / 2;
    const motorStyle = MOTOR[names[c]];
    const isMotor = Boolean(motorStyle);

    if (isMotor) {
      ctx.fillStyle = motorStyle.tint;
      ctx.fillRect(0, mid - rowH / 2, w, rowH);
    }
    if (names[c] === selected) {           // the electrode in the close-up card
      ctx.fillStyle = "rgba(110,231,249,.06)";
      ctx.fillRect(0, mid - rowH / 2, w, rowH);
      ctx.fillStyle = "#6ee7f9";
      ctx.fillRect(0, mid - rowH / 2, 3, rowH);
    }
    ctx.fillStyle = isMotor ? motorStyle.line : "#c9d4ee";
    ctx.font = `${isMotor ? 700 : 600} 12px Inter, sans-serif`;
    ctx.fillText(names[c], 14, mid - 1);
    ctx.fillStyle = "#56668a";
    ctx.font = "10px JetBrains Mono, monospace";
    ctx.fillText(`±${Math.round(peak)} µV`, 14, mid + 11);

    ctx.strokeStyle = isMotor ? motorStyle.line : c % 2 ? "#7c9cff" : "#8fb0ff";
    ctx.globalAlpha = isMotor ? 1 : 0.8;
    ctx.lineWidth = isMotor ? 1.4 : 1;
    ctx.save();
    ctx.beginPath();
    ctx.rect(labelW, mid - rowH / 2, plotW, rowH);   // keep big waves inside their own row
    ctx.clip();
    ctx.beginPath();
    for (let i = 0; i < size; i++) {
      const v = buf[(writePos + i) % size] - mean;   // oldest sample first, newest on the right
      const x = labelW + i * xStep;
      const y = mid - v * scale;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
    ctx.globalAlpha = 1;
  });
  requestAnimationFrame(draw);
}

init();
