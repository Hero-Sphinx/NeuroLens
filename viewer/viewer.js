// NeuroLens development viewer: draws every EEG channel as a scrolling trace.
// Each channel keeps the last WINDOW_SECONDS of samples in a fixed-size ring buffer.

const WINDOW_SECONDS = 5;
const canvas = document.getElementById("scope");
const ctx = canvas.getContext("2d");
const statusEl = document.getElementById("status");

let names = [];
let rate = 250;
let buffers = [];   // one Float32Array per channel
let writePos = 0;   // where the next sample goes (shared by all channels)

async function init() {
  const info = await (await fetch("/api/info")).json();
  names = info.channels;
  rate = info.sampling_rate;
  const size = rate * WINDOW_SECONDS;
  buffers = names.map(() => new Float32Array(size));
  connect();
  requestAnimationFrame(draw);
}

function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/eeg`);
  ws.onopen = () => { statusEl.textContent = `live · ${names.length} channels @ ${rate} Hz`; statusEl.className = "live"; };
  ws.onclose = () => { statusEl.textContent = "disconnected, retrying…"; statusEl.className = ""; setTimeout(connect, 1000); };
  ws.onmessage = (ev) => {
    const { samples } = JSON.parse(ev.data);      // samples[channel][i]
    const n = samples[0].length;
    const size = buffers[0].length;
    for (let i = 0; i < n; i++) {
      for (let c = 0; c < buffers.length; c++) buffers[c][(writePos + i) % size] = samples[c][i];
    }
    writePos = (writePos + n) % size;
  };
}

function draw() {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const labelW = 64;
  const rowH = h / Math.max(buffers.length, 1);
  const size = buffers[0]?.length ?? 1;
  const xStep = (w - labelW - 8) / size;
  buffers.forEach((buf, c) => {
    // 1) Remove the DC offset: draw each channel around its own average, not around zero.
    let mean = 0;
    for (let i = 0; i < size; i++) mean += buf[i];
    mean /= size;
    // 2) Auto-scale: the biggest swing in the window fills 80% of half a row.
    let peak = 1e-6;
    for (let i = 0; i < size; i++) peak = Math.max(peak, Math.abs(buf[i] - mean));
    const scale = (rowH * 0.4) / peak;

    const mid = rowH * c + rowH / 2;
    ctx.fillStyle = "#8fa3c7";
    ctx.font = "12px Segoe UI, sans-serif";
    ctx.fillText(names[c], 8, mid - 2);
    ctx.font = "10px Segoe UI, sans-serif";
    ctx.fillText(`±${Math.round(peak)} µV`, 8, mid + 11);   // so the scale is never hidden
    ctx.strokeStyle = c % 2 ? "#5b8cff" : "#7fd8ff";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 0; i < size; i++) {
      const v = buf[(writePos + i) % size] - mean;  // oldest sample first, newest on the right
      const x = labelW + i * xStep;
      const y = mid - v * scale;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.stroke();
  });
  requestAnimationFrame(draw);
}

init();
