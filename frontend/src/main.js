import './style.css';
import {
  ARCHS,
  CLASSES,
  NAMES,
  LABELS,
  validateFile,
  validatePrediction,
  jsonRequest,
} from './contract.js';
import { createScene, heatCanvas } from './scene.js';
import { applyIcons } from './icons.js';

const $ = (id) => document.getElementById(id);
applyIcons();
const plot = createScene($('scene'));
// Track the active control as text, viewport and fullscreen dimensions change.
for (const group of document.querySelectorAll('.view-mode,.view-select')) {
  const align = () => {
    const button = group.querySelector('.active');
    group.style.setProperty('--left', button.offsetLeft + 'px');
    group.style.setProperty('--width', button.offsetWidth + 'px');
  };
  new ResizeObserver(align).observe(group);
  new MutationObserver(align).observe(group, { subtree: true, attributeFilter: ['class'] });
  align();
}
let ready = false,
  selected = null,
  source = null,
  url = null,
  busy = false,
  requestId = 0,
  controller = null,
  mode = 'specimen',
  heatEnabled = false,
  latest = [],
  checkId = 0,
  release = null;
const metric = '—';
const pct = (v) => (Number.isFinite(v) ? (100 * v).toFixed(2) + '%' : metric);
const human = (v, digits = 2) =>
  Number.isFinite(v) ? v.toLocaleString('en-US', { maximumFractionDigits: digits }) : metric;
const esc = (str) =>
  String(str).replace(
    /[&<>"']/g,
    (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[ch],
  );
function icon(name) {
  return `<i data-lucide="${name}"></i>`;
}
function message(text, kind = '') {
  const el = $('message');
  el.textContent = text;
  el.className = 'message ' + kind;
}
function pill(id, text, kind = '', glyph = 'clock-3') {
  const el = $(id);
  el.className = 'state-pill ' + kind;
  el.innerHTML = icon(glyph) + ' ' + esc(text);
  applyIcons();
}
function buttons() {
  const btn = $('analyze');
  btn.disabled = !(ready && source && selected && !busy);
  btn.classList.toggle('loading', busy);
  btn.innerHTML =
    `<span class="button-label">${busy ? 'Analyzing both models…' : 'Analyze specimen'}</span>` +
    icon(busy ? 'loader-circle' : 'arrow-right');
  btn.setAttribute('aria-busy', String(busy));
  $('explain').disabled = busy;
  $('heat-toggle').disabled = !plot || mode !== 'specimen' || !latest.some((m) => m.heatmap) || busy;
  $('heat-toggle').setAttribute('aria-pressed', String(heatEnabled));
  applyIcons();
}
function renderResults(models = [], loading = false) {
  const host = $('results');
  host.replaceChildren();
  ARCHS.forEach((arch, i) => {
    const m = models[i];
    const card = document.createElement('article');
    card.className = 'panel result-card ' + arch;
    card.innerHTML = `<div class="result-title"><div class="result-ident"><div class="model-chip">${i ? 'B' : 'A'}</div><div><h3></h3><p class="result-sub"></p></div></div><span class="confidence-value"></span></div><div class="prediction"></div><div class="result-meta"><span></span><span></span></div><div class="scores"></div>`;
    card.querySelector('h3').textContent = NAMES[arch];
    card.querySelector('.result-sub').textContent = i
      ? 'Dual-branch lightweight attention'
      : 'Residual feature extraction';
    card.querySelector('.confidence-value').textContent = m ? pct(m.confidence) : metric;
    const pred = card.querySelector('.prediction');
    pred.textContent = m ? LABELS[m.predicted] : loading ? 'Analyzing specimen…' : 'Awaiting prediction';
    pred.classList.toggle('placeholder', !m);
    const meta = card.querySelectorAll('.result-meta span');
    meta[0].innerHTML = icon('scan-line') + ' ' + (m ? 'Class confidence' : 'Confidence —');
    meta[1].innerHTML =
      icon('clock-3') + ' ' + (m ? human(m.prediction_ms) + ' ms prediction' : 'Prediction time —');
    CLASSES.forEach((key) => {
      const score = document.createElement('div');
      score.className = 'score' + (m?.predicted === key ? ' predicted' : '');
      const name = document.createElement('span');
      name.textContent = LABELS[key];
      const track = document.createElement('div');
      track.className = 'track';
      const fill = document.createElement('div');
      fill.className = 'fill';
      track.append(fill);
      const out = document.createElement('output');
      out.textContent = m ? pct(m.probabilities[key]) : metric;
      score.append(name, track, out);
      card.querySelector('.scores').append(score);
      if (m)
        requestAnimationFrame(() => {
          fill.style.width = `${100 * m.probabilities[key]}%`;
        });
    });
    if (m?.heatmap && source) {
      const row = document.createElement('div');
      row.className = 'cam';
      const heat = heatCanvas(source, m.heatmap);
      heat.setAttribute('role', 'img');
      heat.setAttribute('aria-label', NAMES[arch] + ' Grad-CAM overlay');
      const caption = document.createElement('div');
      caption.innerHTML =
        '<strong>Class attribution · Grad-CAM</strong><p></p><div class="heat-legend">Low <span></span> High</div>';
      caption.querySelector('p').textContent =
        'Warmer areas correspond to higher activation. ' + human(m.explanation_ms) + ' ms explanation.';
      row.append(heat, caption);
      card.append(row);
    }
    host.append(card);
  });
  applyIcons();
}

async function refresh() {
  const id = ++checkId,
    status = $('status');
  status.className = 'status checking';
  status.querySelector('span:nth-child(2)').textContent = 'Checking models';
  try {
    const data = await jsonRequest('/api/v1/models', { signal: AbortSignal.timeout(15000) });
    if (id !== checkId) return;
    ready = data.ready === true;
    release = ready ? data.release : null;
    status.className = 'status ' + (ready ? 'ready' : 'error');
    status.querySelector('span:nth-child(2)').textContent = ready
      ? 'Models ready'
      : 'Models awaiting release';
    if (!busy) {
      if (!ready) message('Verified trained models have not been deployed yet.');
      else if (!selected) message('Upload an image to compare both classifiers.');
      else if (source) message('Specimen ready to analyze.');
    }
  } catch {
    if (id !== checkId) return;
    ready = false;
    release = null;
    status.className = 'status error';
    status.querySelector('span:nth-child(2)').textContent = 'API unavailable';
    if (!busy) message('Cannot connect to the API. Select the status button to retry.', 'error');
  }
  buttons();
}
const steps = [
  [
    'Input',
    'Both networks take a 224 × 224 RGB image. A subtracts ImageNet channel means in BGR order. B maps intensities to [−1, 1].',
  ],
  [
    'Feature extraction',
    'A adds a shortcut to a bottleneck of three convolutions. B separates spatial filtering from channel mixing.',
  ],
  [
    'Feature selection',
    'A flattens 7 × 7 × 2,048 features. B weights channels separately at 28 × 28 × 32 and 7 × 7 × 1,280, then pools and joins them.',
  ],
  [
    'Classification',
    'A uses 256 hidden units. B uses 512 then 256. Each classifier converts four logits to probabilities with softmax.',
  ],
];
let step = 0;
function explainStep(offset) {
  step = (step + offset + steps.length) % steps.length;
  $('stage').textContent = step + 1 + ' / ' + steps.length + '   ·   ' + steps[step][0];
  $('paths').textContent = steps[step][1];
  plot?.setMode('architecture');
}
$('next-step').onclick = () => explainStep(1);
$('back-step').onclick = () => explainStep(-1);
function setMode(next) {
  mode = next;
  $('scene-body').dataset.visualization = next;
  document.querySelectorAll('.mode-btn').forEach((b) => {
    const active = b.dataset.mode === next;
    b.classList.toggle('active', active);
    b.setAttribute('aria-pressed', String(active));
  });
  $('walk').hidden = next !== 'architecture';
  if (next === 'architecture') explainStep(0);
  else plot?.setMode(next);
  $('scene-mode-hint').textContent =
    next === 'specimen' ? 'Specimen view' : 'Architecture schematic · not to scale';
  buttons();
}
function clear() {
  requestId++;
  controller?.abort();
  busy = false;
  selected = null;
  source = null;
  latest = [];
  heatEnabled = false;
  if (url) URL.revokeObjectURL(url);
  url = null;
  $('file').value = '';
  $('preview').hidden = true;
  $('preview').removeAttribute('src');
  $('preview-label').hidden = true;
  $('upload-empty').hidden = false;
  $('filename').innerHTML = icon('file-image') + ' No image selected';
  $('clear').hidden = true;
  pill('agreement', 'Awaiting image');
  renderResults();
  plot?.set(null);
  message(
    ready
      ? 'Upload an image to compare both classifiers.'
      : 'Verified trained models have not been deployed yet.',
  );
  buttons();
}
async function choose(file) {
  clear();
  if (!file) return;
  const id = requestId;
  try {
    validateFile(file);
    selected = file;
    url = URL.createObjectURL(file);
    const img = new Image();
    img.src = url;
    await img.decode();
    if (id !== requestId) return;
    if (
      img.naturalWidth * img.naturalHeight > 20e6 ||
      Math.max(img.naturalWidth, img.naturalHeight) > 8192
    )
      throw Error('Image exceeds the resolution limit.');
    source = img;
    $('preview').src = url;
    $('preview').hidden = false;
    $('preview-label').hidden = false;
    $('upload-empty').hidden = true;
    $('filename').innerHTML = icon('file-image') + ' ' + esc(file.name);
    $('clear').hidden = false;
    plot?.set(source);
    setMode('specimen');
    message(
      ready ? 'Specimen ready to analyze.' : 'Image selected. Waiting for the verified model release.',
      ready ? 'success' : '',
    );
    buttons();
  } catch (e) {
    if (id === requestId) {
      clear();
      message(e.message, 'error');
    }
  }
}
async function analyze() {
  if (!ready || !selected || !source || busy) return;
  const id = ++requestId;
  busy = true;
  latest = [];
  heatEnabled = false;
  controller = new AbortController();
  const aborter = controller;
  const timer = setTimeout(() => aborter.abort(), 120000);
  buttons();
  message('Running both classifiers on the uploaded image…', 'loading');
  renderResults([], true);
  plot?.set(source);
  pill('agreement', 'Analyzing specimen', 'loading', 'loader-circle');
  try {
    const form = new FormData();
    form.append('image', selected);
    form.append('explain', String($('explain').checked));
    const data = validatePrediction(
      await jsonRequest('/api/v1/predict', { method: 'POST', body: form, signal: controller.signal }),
    );
    if (id !== requestId) return;
    // Do not mix predictions from a different release with the displayed benchmark.
    if (release && data.source_revision !== release.source_revision)
      throw Error('Model release changed. Refresh the status and try again.');
    latest = data.models;
    heatEnabled = latest.some((m) => m.heatmap);
    renderResults(latest);
    plot?.set(source, latest, heatEnabled);
    setMode('specimen');
    pill(
      'agreement',
      data.agree ? 'Models agree' : 'Models disagree',
      data.agree ? 'agree' : 'disagree',
      data.agree ? 'check-circle-2' : 'alert-circle',
    );
    message('Analysis complete. Explore the 3D view and results.', 'success');
  } catch (e) {
    if (id !== requestId) return;
    pill('agreement', 'Analysis unavailable', 'disagree', 'alert-circle');
    message(e.name === 'AbortError' ? 'Request timed out. Try again.' : e.message, 'error');
    renderResults();
  } finally {
    clearTimeout(timer);
    if (id === requestId) {
      busy = false;
      buttons();
    }
  }
}

$('file').addEventListener('change', (e) => choose(e.target.files[0]));
$('clear').addEventListener('click', clear);
$('analyze').addEventListener('click', analyze);
$('status').addEventListener('click', refresh);
const drop = $('drop-zone');
let dragDepth = 0;
drop.addEventListener('dragenter', (e) => {
  e.preventDefault();
  dragDepth++;
  drop.classList.add('drag');
});
drop.addEventListener('dragover', (e) => e.preventDefault());
drop.addEventListener('dragleave', (e) => {
  e.preventDefault();
  if (--dragDepth <= 0) {
    dragDepth = 0;
    drop.classList.remove('drag');
  }
});
drop.addEventListener('drop', (e) => {
  e.preventDefault();
  dragDepth = 0;
  drop.classList.remove('drag');
  choose(e.dataTransfer.files[0]);
});
for (const b of document.querySelectorAll('.mode-btn'))
  b.addEventListener('click', () => setMode(b.dataset.mode));
for (const b of document.querySelectorAll('.focus-btn'))
  b.addEventListener('click', () => {
    document.querySelectorAll('.focus-btn').forEach((other) => {
      const selected = other === b;
      other.classList.toggle('active', selected);
      other.setAttribute('aria-pressed', String(selected));
    });
    plot?.setFocus(b.dataset.focus);
  });
$('heat-toggle').addEventListener('click', () => {
  heatEnabled = !heatEnabled;
  plot?.setHeatmap(heatEnabled);
  buttons();
});
$('reset-view').addEventListener('click', () => plot?.reset());
$('rotate-left').addEventListener('click', () => plot?.rotate(-20));
$('rotate-right').addEventListener('click', () => plot?.rotate(20));
$('zoom-in').addEventListener('click', () => plot?.zoom(0.85));
$('zoom-out').addEventListener('click', () => plot?.zoom(1.17));
const scenePanel = $('scene-panel'),
  expand = $('expand');
function syncFullscreen() {
  const isFull = document.fullscreenElement === scenePanel || scenePanel.classList.contains('expanded');
  expand.innerHTML = icon(isFull ? 'minimize' : 'maximize');
  expand.setAttribute('aria-label', isFull ? 'Exit expanded scene' : 'Expand scene');
  expand.title = isFull ? 'Exit expanded scene' : 'Expand scene';
  applyIcons();
  plot?.resize();
}
expand.addEventListener('click', async () => {
  if (document.fullscreenElement === scenePanel) {
    await document.exitFullscreen();
  } else if (scenePanel.classList.contains('expanded')) {
    scenePanel.classList.remove('expanded');
    document.body.style.overflow = '';
  } else {
    try {
      await scenePanel.requestFullscreen();
    } catch {
      scenePanel.classList.add('expanded');
      document.body.style.overflow = 'hidden';
    }
  }
  syncFullscreen();
});
document.addEventListener('fullscreenchange', syncFullscreen);
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && scenePanel.classList.contains('expanded')) {
    scenePanel.classList.remove('expanded');
    document.body.style.overflow = '';
    syncFullscreen();
  }
});
if (!plot) {
  for (const elem of document.querySelectorAll(
    '.mode-btn,.focus-btn,#reset-view,#rotate-left,#rotate-right,#zoom-in,#zoom-out,#heat-toggle,#expand',
  ))
    elem.disabled = true;
}
renderResults();
refresh();
if (location.hash === '#architecture') setMode('architecture');
$('command').textContent =
  'curl -F image=@leaf.jpg -F explain=true ' + location.origin + '/api/v1/predict';
