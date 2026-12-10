import * as ort from './vendor/ort/ort.wasm.min.mjs';
import { INPUT_SIZE, toBlob, postprocess } from './yolo.js';

const MODEL_URL = './models/yolov7-tiny.onnx';
const NMS_THRESHOLD = 0.4;

ort.env.wasm.wasmPaths = new URL('./vendor/ort/', import.meta.url).href;
// Several threads need a cross-origin-isolated page (vercel.json sends the headers).
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

const $ = (id) => document.getElementById(id);
const canvas = $('canvas');
const ctx = canvas.getContext('2d');
const video = $('video');
const prep = document.createElement('canvas');
prep.width = prep.height = INPUT_SIZE;
const prepCtx = prep.getContext('2d', { willReadFrequently: true });

let session = null;
let classNames = [];
let mode = null;          // 'webcam' | 'video' | 'image' | null
let stream = null;
let busy = false;
let lastImage = null;     // { source, output } so the slider can re-filter a still image
let timing = [];

// ---------- loading ----------
async function fetchWithProgress(url, onProgress) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
  const total = Number(res.headers.get('Content-Length')) || 0;
  if (!res.body || !total) return new Uint8Array(await res.arrayBuffer());
  const reader = res.body.getReader();
  const buf = new Uint8Array(total);
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf.set(value, got); got += value.length;
    onProgress(got / total);
  }
  return buf;
}

async function init() {
  try {
    classNames = (await (await fetch('./coco.names')).text()).split('\n').map((s) => s.trim()).filter(Boolean);
    const model = await fetchWithProgress(MODEL_URL, (f) => {
      $('bar').style.width = `${Math.round(f * 100)}%`;
      $('loadMsg').textContent = `Loading model… ${Math.round(f * 100)}%`;
    });
    $('loadMsg').textContent = 'Starting detector…';
    session = await ort.InferenceSession.create(model, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    // Warm-up run so the first real frame is not slow
    await session.run({ images: new ort.Tensor('float32', new Float32Array(3 * INPUT_SIZE * INPUT_SIZE), [1, 3, INPUT_SIZE, INPUT_SIZE]) });
    $('loadMsg').textContent = 'Choose a source';
    document.querySelector('.progress').classList.add('hidden');
    $('sources').hidden = false;
  } catch (err) {
    console.error(err);
    $('loadMsg').textContent = `Could not load the detector: ${err.message || err}`;
  }
}

// ---------- detection ----------
function sourceSize(src) {
  return src.videoWidth ? [src.videoWidth, src.videoHeight] : [src.naturalWidth || src.width, src.naturalHeight || src.height];
}

function drawSource(target, src, w, h) {
  const g = target.getContext('2d');
  const mirror = mode === 'webcam' && $('mirror').checked;
  g.save();
  if (mirror) { g.translate(w, 0); g.scale(-1, 1); }
  g.drawImage(src, 0, 0, w, h);
  g.restore();
}

async function detect(src) {
  const [w, h] = sourceSize(src);
  drawSource(prep, src, INPUT_SIZE, INPUT_SIZE);
  const blob = toBlob(prepCtx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE).data);
  const t0 = performance.now();
  const { detections } = await session.run({ images: new ort.Tensor('float32', blob, [1, 3, INPUT_SIZE, INPUT_SIZE]) });
  const ms = performance.now() - t0;
  return { output: detections.data, w, h, ms };
}

function render(src, output, w, h) {
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  drawSource(canvas, src, w, h);
  const conf = parseFloat($('conf').value);
  const found = postprocess(output, classNames.length, w, h, conf, NMS_THRESHOLD);

  const lw = Math.max(2, Math.round(w / 320));
  const font = Math.max(13, Math.round(w / 45));
  ctx.lineWidth = lw;
  ctx.font = `600 ${font}px system-ui, sans-serif`;
  ctx.textBaseline = 'bottom';
  for (const { box: [x, y, bw, bh], confidence, classId } of found) {
    const label = `${classNames[classId] ?? classId} ${Math.round(confidence * 10000) / 100}%`;
    ctx.strokeStyle = 'rgb(0,255,0)';
    ctx.strokeRect(x, y, bw, bh);
    const tw = ctx.measureText(label).width + 8;
    const ty = y - font - 6 < 0 ? y + font + 6 : y;
    ctx.fillStyle = 'rgba(0,0,0,0.6)';
    ctx.fillRect(x - lw / 2, ty - font - 6, tw, font + 6);
    ctx.fillStyle = 'rgb(0,255,0)';
    ctx.fillText(label, x + 4, ty - 3);
  }
  updateList(found);
}

function updateList(found) {
  const counts = new Map();
  for (const f of found) {
    const n = classNames[f.classId] ?? String(f.classId);
    counts.set(n, (counts.get(n) || 0) + 1);
  }
  const list = $('list');
  list.innerHTML = '';
  if (!counts.size) { list.innerHTML = '<li class="empty">Nothing detected</li>'; return; }
  [...counts.entries()].sort((a, b) => b[1] - a[1]).forEach(([n, c]) => {
    const li = document.createElement('li');
    li.innerHTML = `<span></span><span class="count">${c}</span>`;
    li.firstChild.textContent = n;
    list.appendChild(li);
  });
}

function showStats(ms) {
  const now = performance.now();
  timing.push(now);
  while (timing.length && now - timing[0] > 1000) timing.shift();
  $('stats').textContent = mode === 'image'
    ? `${ms.toFixed(0)} ms`
    : `${timing.length} fps · ${ms.toFixed(0)} ms per frame`;
}

async function loop() {
  if (mode !== 'webcam' && mode !== 'video') return;
  if (!busy && video.readyState >= 2 && !video.paused) {
    busy = true;
    try {
      const { output, w, h, ms } = await detect(video);
      if (mode === 'webcam' || mode === 'video') { render(video, output, w, h); showStats(ms); }
    } finally { busy = false; }
  }
  requestAnimationFrame(loop);
}

// ---------- sources ----------
function stopAll() {
  mode = null;
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.pause();
  if (video.src) { URL.revokeObjectURL(video.src); video.removeAttribute('src'); }
  video.srcObject = null;
  $('stopBtn').disabled = true;
  $('stats').textContent = '';
}

async function startWebcam() {
  if (!session) return;
  stopAll();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
  } catch (err) {
    $('placeholder').classList.remove('hidden');
    $('loadMsg').textContent = err.name === 'NotAllowedError'
      ? 'Camera permission was denied. Allow camera access in your browser, or open a file instead.'
      : `Could not open the camera: ${err.message}`;
    return;
  }
  video.srcObject = stream;
  video.loop = false;
  await video.play();
  mode = 'webcam';
  lastImage = null;
  $('placeholder').classList.add('hidden');
  $('stopBtn').disabled = false;
  requestAnimationFrame(loop);
}

async function openFile(file) {
  if (!file || !session) return;
  stopAll();
  const url = URL.createObjectURL(file);
  $('placeholder').classList.add('hidden');
  if (file.type.startsWith('video/')) {
    video.src = url;
    video.loop = true;
    await video.play();
    mode = 'video';
    lastImage = null;
    $('stopBtn').disabled = false;
    requestAnimationFrame(loop);
  } else {
    const img = new Image();
    img.src = url;
    await img.decode();
    mode = 'image';
    const { output, w, h, ms } = await detect(img);
    lastImage = { img, output, w, h };
    render(img, output, w, h);
    showStats(ms);
  }
}

$('camBtn').addEventListener('click', startWebcam);
$('camBtn2').addEventListener('click', startWebcam);
$('stopBtn').addEventListener('click', stopAll);
for (const id of ['fileInput', 'fileInput2']) {
  $(id).addEventListener('change', (e) => { openFile(e.target.files[0]); e.target.value = ''; });
}
$('conf').addEventListener('input', () => {
  $('confOut').textContent = `${Math.round(parseFloat($('conf').value) * 100)}%`;
  if (mode === 'image' && lastImage) render(lastImage.img, lastImage.output, lastImage.w, lastImage.h);
});

init();
