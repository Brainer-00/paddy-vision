import data from '../../results/benchmark-v2/benchmark.json';
import a from '../../results/benchmark-v2/resnet50/metrics.json';
import b from '../../results/benchmark-v2/dbla/metrics.json';
import { ARCHS, CLASSES, LABELS, NAMES } from './contract.js';
const $ = (id) => document.getElementById(id);
const percent = (n) => (n * 100).toFixed(2) + '%';
const fmt = {
  accuracy: ['Accuracy', percent],
  macro_f1: ['Macro F1', percent],
  macro_precision: ['Macro precision', percent],
  macro_recall: ['Macro recall', percent],
  macro_ovr_auc: ['Macro ROC AUC'],
  log_loss: ['Log loss'],
  multiclass_brier: ['Brier score'],
  ece_15_bins: ['Calibration error · 15 bins'],
  parameters: ['Parameters', (n) => n.toLocaleString('en-US')],
  estimated_conv_dense_flops: ['Conv / dense FLOPs', (n) => (n / 1e9).toFixed(3) + ' B'],
  model_file_bytes: ['Inference file', (n) => (n / 1e6).toFixed(2) + ' MB'],
  median_cpu_ms: ['Median CPU time', (n) => n.toFixed(2) + ' ms'],
  p95_cpu_ms: ['P95 CPU time', (n) => n.toFixed(2) + ' ms'],
};
const models = [a, b].map((m) => ({ ...m, ...data.models[m.architecture].benchmark }));
for (const [key, [title, display = (n) => n.toFixed(4)]] of Object.entries(fmt)) {
  $('benchmark-rows').insertAdjacentHTML(
    'beforeend',
    `<tr><th>${title}</th>${models.map((m) => '<td>' + display(m[key]) + '</td>').join('')}</tr>`,
  );
}
function graph(key) {
  const higher = ['accuracy', 'macro_f1'].includes(key),
    max = higher ? 1 : Math.max(...models.map((m) => m[key]));
  for (const button of $('metrics').children)
    button.setAttribute('aria-pressed', button.dataset.key === key);
  const previous = Array.from($('bars').querySelectorAll('.fill'), (el) => el.style.width);
  $('bars').innerHTML = models
    .map(
      (m) =>
        `<div class="${m.architecture}"><b>${NAMES[m.architecture]}</b><strong>${fmt[key][1](m[key])}</strong><div class="track"><div class="fill" style="width:${(m[key] / max) * 100}%"></div></div></div>`,
    )
    .join('');
  if (previous.length && !matchMedia('(prefers-reduced-motion: reduce)').matches)
    $('bars')
      .querySelectorAll('.fill')
      .forEach((el, i) => {
        el.style.animation = 'none';
        el.animate([{ width: previous[i] }, { width: el.style.width }], {
          duration: 550,
          easing: 'cubic-bezier(.22,.72,.22,1)',
        });
      });
  $('meaning').textContent = higher
    ? 'Higher is better. Scale from 0 to 100%.'
    : 'Lower is better. Scale from zero to the larger value.';
}
for (const button of $('metrics').children) button.onclick = () => graph(button.dataset.key);
graph('accuracy');
for (const c of CLASSES) {
  const cells = models.map((m) =>
    ['precision', 'recall', 'f1-score'].map((k) => m.class_report[c][k].toFixed(3)).join(' / '),
  );
  $('classes').insertAdjacentHTML(
    'beforeend',
    `<tr><th>${LABELS[c]}</th><td>${a.class_report[c].support}</td><td>${cells[0]}</td><td>${cells[1]}</td></tr>`,
  );
}
function matrices(normalized) {
  $('matrices').replaceChildren();
  models.forEach((m, i) => {
    const el = document.createElement('div');
    el.innerHTML = `<h3>${NAMES[ARCHS[i]]}</h3><div class="matrix"><span>Actual ↓</span>${['Spot', 'Healthy', 'Blast', 'Tungro'].map((s) => '<span>' + s + '</span>').join('')}</div>`;
    m.confusion_matrix.forEach((row, j) => {
      const label = LABELS[CLASSES[j]],
        total = row.reduce((x, y) => x + y);
      el.lastChild.insertAdjacentHTML('beforeend', '<span>' + label + '</span>');
      row.forEach((n, k) => {
        const button = document.createElement('button');
        button.classList.toggle('high', n / total > 0.8);
        button.style.setProperty('--level', Math.round(10 + (65 * n) / total) + '%');
        button.textContent = normalized ? ((n / total) * 100).toFixed(1) + '%' : n;
        const description =
          NAMES[ARCHS[i]] +
          ' classified ' +
          n +
          ' of ' +
          total +
          ' ' +
          label.toLowerCase() +
          ' images as ' +
          LABELS[CLASSES[k]].toLowerCase() +
          ' (' +
          percent(n / total) +
          ').';
        button.setAttribute('aria-label', description);
        button.onclick =
          button.onfocus =
          button.onpointerenter =
            () => ($('detail').textContent = description);
        el.lastChild.append(button);
      });
    });
    $('matrices').append(el);
  });
}
matrices(false);
$('normalize').onclick = function () {
  const active = this.getAttribute('aria-pressed') !== 'true';
  this.setAttribute('aria-pressed', active);
  this.textContent = active ? 'Show counts' : 'Show row percentages';
  matrices(active);
};

// Numeric training logs are committed aggregates. Epochs restart at zero in each file.
import headA from '../../results/benchmark-v2/resnet50/head.csv?raw';
import tuneA from '../../results/benchmark-v2/resnet50/finetune.csv?raw';
import headB from '../../results/benchmark-v2/dbla/head.csv?raw';
import tuneB from '../../results/benchmark-v2/dbla/finetune.csv?raw';
function series(csv) {
  const [keys, ...rows] = csv.trim().split(/\r?\n/);
  const col = keys.split(',').indexOf('val_cross_entropy');
  return rows.map((r) => Number(r.split(',')[col]));
}
const history = [
  [headA, tuneA],
  [headB, tuneB],
].map((phases) => phases.flatMap(series));
const limit = Math.ceil(Math.max(...history.flat()) * 2) / 2;
const x = (i) => 44 + 24 * i,
  y = (value) => 200 - (180 * value) / limit;
const graphEl = $('learning');
graphEl.innerHTML =
  [0, 0.5, 1]
    .map(
      (f) =>
        `<text x="0" y="${y(limit * f) + 4}">${(limit * f).toFixed(2)}</text><path d="M44 ${y(limit * f)}H620" stroke="var(--border)"/>`,
    )
    .join('') +
  `<path d="M272 10V200" stroke="currentColor" stroke-dasharray="5 5"/>` +
  [0, 4, 9, 14, 19, 24]
    .map((i) => `<text text-anchor="middle" x="${x(i)}" y="225">${i + 1}</text>`)
    .join('') +
  history
    .map(
      (values, k) =>
        `<polyline fill="none" stroke="var(--${k ? 'b' : 'a'})" stroke-width="3" points="${values.map((n, i) => x(i) + ',' + y(n)).join(' ')}"/>`,
    )
    .join('') +
  '<g id="cursor"><path stroke="currentColor" d="M0 10V200"/><circle r="6" fill="var(--a)"/><circle r="6" fill="var(--b)"/></g>';
function inspectEpoch() {
  const n = Number($('epoch').value);
  $('cursor').setAttribute('transform', 'translate(' + x(n - 1) + ' 0)');
  history.forEach((values, k) => $('cursor').children[k + 1].setAttribute('cy', y(values[n - 1])));
  $('reading').innerHTML =
    `<strong>${n > 10 ? 'Fine-tune epoch ' + (n - 10) : 'Head epoch ' + n}</strong><span>A · ResNet50 &nbsp; ${history[0][n - 1].toFixed(4)}</span><span>B · DBLA &nbsp; ${history[1][n - 1].toFixed(4)}</span>`;
}
$('epoch').oninput = inspectEpoch;
inspectEpoch();
