// Measure only indivisible groups after line wrapping and font loading.
// Resizing the window, changing browser zoom or swapping fonts rechecks the fit.
const notes = document.querySelector('.notes');
const groups = Array.from(notes.querySelectorAll('.katex > .katex-html > .katex-base'));
function fit() {
  for (const group of groups) group.style.removeProperty('font-size');
  const wide = [];
  for (const group of groups) {
    const max =
      group.closest('.formula')?.querySelector('.katex-display').clientWidth || notes.clientWidth;
    const width = group.getBoundingClientRect().width;
    if (width > max - 3) wide.push([group, (max - 4) / width]);
  }
  for (const [group, scale] of wide) group.style.fontSize = scale + 'em';
}
let lastWidth = 0;
new ResizeObserver(([entry]) => {
  if (lastWidth === entry.contentRect.width) return;
  lastWidth = entry.contentRect.width;
  fit();
}).observe(notes);
document.fonts.ready.then(fit);
