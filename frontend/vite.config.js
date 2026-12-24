import { defineConfig } from 'vite';
import { readFileSync } from 'node:fs';
import katex from 'katex';

const pages = {
  '/': 'Overview',
  '/lab/': 'Live lab',
  '/research/': 'Papers',
  '/methods/': 'Models & math',
  '/results/': 'Results',
};
const repo = 'https://github.com/Brainer-00/paddy-vision';
const site = 'https://brainer-00-paddy-vision.hf.space';
const shareDescription = 'Compare two IEEE rice leaf classifiers using a live 3D lab, Grad-CAM explanations and an audited shared benchmark.';
const shareImage = site + '/social-preview.png';
const shareImageAlt = 'Paddy Vision: two rice leaf classifiers, live 3D lab, ResNet50 96.37% and DBLA-MobileNetV2 90.56% held-out accuracy.';
const read = (path) => readFileSync(path, 'utf8');

// Compile only the trusted project notes. Rendering here keeps KaTeX JS out of the browser.
function equations() {
  const chapters = read('../docs/mathematics.md')
    .replaceAll('\r', '')
    .split(/^## /m)
    .slice(1)
    .filter((c) => /^\d/.test(c));
  const toc = [],
    sections = [];
  for (const chapter of chapters) {
    const [title, ...body] = chapter.trim().split('\n');
    const id = 'part-' + title.split('.')[0];
    toc.push(
      `<a href="#${id}">${title.replace('Additional evaluation quantities (audited protocol v2)', 'Calibration & uncertainty').replace('Additional implementation-specific details', 'Training details')}</a>`,
    );
    const blocks = body
      .join('\n')
      .trim()
      .split(/\n\n+/)
      .map((block) => {
        if (block.startsWith('### ')) return '<h3>' + block.slice(4) + '</h3>';
        const formatted = block
          .replaceAll('&', '&amp;')
          .replaceAll('<', '&lt;')
          .replace(/`([^`]+)`/g, '<code>$1</code>')
          .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
          .replace(/(\$\$?)([^$]+)\1/g, (_, delim, expr) => {
            const displayMode = delim.length === 2;
            const math = katex.renderToString(expr.replaceAll('&amp;', '&').replaceAll('&lt;', '<'), {
              displayMode,
              throwOnError: true,
            });
            return displayMode ? '<div class="formula">' + math + '</div>' : math;
          });
        return block.startsWith('$$') ? formatted : '<p>' + formatted + '</p>';
      });
    sections.push(`<section id="${id}"><h2>${title}</h2>${blocks.join('')}</section>`);
  }
  return (
    '<aside class="contents">' +
    toc.join('') +
    '</aside><article class="notes">' +
    sections.join('') +
    '</article>'
  );
}

export default defineConfig({
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:7860',
      '/docs': 'http://127.0.0.1:7860',
      '/openapi.json': 'http://127.0.0.1:7860',
    },
  },
  build: {
    chunkSizeWarningLimit: 550,
    rollupOptions: { input: Object.keys(pages).map((path) => path.slice(1) + 'index.html') },
  },
  plugins: [
    {
      name: 'study-layout',
      transformIndexHtml: {
        order: 'pre',
        handler(content, ctx) {
          const path = ctx.path.replace(/index\.html$/, '');
          const shareTitle = path === '/' ? 'Paddy Vision — One leaf. Two models.' : `${pages[path].replace('&', '&amp;')} · Paddy Vision`;
          const nav = Object.entries(pages)
            .map(
              ([url, name]) =>
                `<a href="${url}" ${path === url ? 'aria-current="page"' : ''}>${name}</a>`,
            )
            .join('');
          const brand =
            '<a class="brand" href="/"><img width="44" height="44" alt="" src="/paddy-mark.svg">Paddy Vision</a>';
          return `<!doctype html><html lang="en"><head><meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <meta name="description" content="Compare ResNet50 and DBLA-MobileNetV2 on rice leaf photographs. Inspect the papers, equations and measured trade-offs.">
  <title>${pages[path]} · Paddy Vision</title><link rel="icon" href="/paddy-mark.svg">
  <link rel="canonical" href="${site}${path}">
  <meta property="og:type" content="website">
  <meta property="og:site_name" content="Paddy Vision">
  <meta property="og:title" content="${shareTitle}">
  <meta property="og:description" content="${shareDescription}">
  <meta property="og:url" content="${site}${path}">
  <meta property="og:image" content="${shareImage}">
  <meta property="og:image:secure_url" content="${shareImage}">
  <meta property="og:image:type" content="image/png">
  <meta property="og:image:width" content="1280">
  <meta property="og:image:height" content="640">
  <meta property="og:image:alt" content="${shareImageAlt}">
  <meta name="twitter:card" content="summary_large_image">
  <meta name="twitter:title" content="${shareTitle}">
  <meta name="twitter:description" content="${shareDescription}">
  <meta name="twitter:image" content="${shareImage}">
  <meta name="twitter:image:alt" content="${shareImageAlt}">
  <script>try{document.documentElement.dataset.theme=localStorage.getItem('paddy-theme')||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light')}catch{}</script>
  <link href="/src/base.css" rel="stylesheet"></head>
  <body id="top"><a class="skip" href="#content">Skip to content</a>
  <header><div class="wrap">${brand}<nav id="pages" aria-label="Main">${nav}</nav>
  <div class="tools"><button id="theme" aria-label="Switch color theme"><i data-lucide="moon"></i><i data-lucide="sun"></i></button>
  <a aria-label="GitHub repository" href="${repo}" data-brand="github"></a><button id="menu" aria-label="Navigation" aria-controls="pages" aria-expanded="false"><i data-lucide="menu"></i></button></div></div></header>
  <main class="wrap" id="content">${path === '/methods/' ? content.replace('<!--equations-->', equations) : content}</main>
  <footer class="wrap">${brand}<a href="/research/#references">References</a><a href="/docs">API docs <i data-lucide="arrow-up-right"></i></a><a href="#top">Back to top ↑</a></footer>
  <script type="module" src="/src/site.js"></script></body></html>`;
        },
      },
    },
  ],
});

