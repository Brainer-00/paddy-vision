import '@fontsource-variable/manrope';
import '@fontsource/instrument-serif/latin-400.css';
import '@fontsource/instrument-serif/latin-400-italic.css';
import { applyIcons } from './icons.js';
applyIcons();
const root = document.documentElement;
const theme = document.querySelector('#theme');
function label() {
  const dark = root.dataset.theme === 'dark';
  theme.title = dark ? 'Use light mode' : 'Use dark mode';
  theme.setAttribute('aria-label', theme.title);
}
label();
theme.onclick = () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  label();
  try {
    localStorage.setItem('paddy-theme', root.dataset.theme);
  } catch {}
};
const menu = document.querySelector('#menu');
function toggle(open) {
  menu.setAttribute('aria-expanded', String(open));
  document.querySelector('nav').classList.toggle('open', open);
}
menu.onclick = () => toggle(menu.getAttribute('aria-expanded') === 'false');
document.addEventListener('click', (e) => {
  if (!menu.contains(e.target)) toggle(false);
});
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
    toggle(false);
    menu.focus();
  }
});
const observer = new IntersectionObserver(
  (items) => {
    for (const item of items)
      if (item.isIntersecting) {
        item.target.classList.add('entered');
        observer.unobserve(item.target);
      }
  },
  { rootMargin: '80px' },
);
for (const el of document.querySelectorAll('main>section,.notes section,.row,.feature')) {
  if (el.getBoundingClientRect().top > innerHeight && !location.hash) el.classList.add('reveal');
  observer.observe(el);
}
const links = [...document.querySelectorAll('.contents a')];
function progress() {
  const y = scrollY / (root.scrollHeight - innerHeight || 1);
  root.style.setProperty('--progress', Math.min(1, y));
  if (links.length) {
    const active =
      links.filter((a) => document.querySelector(a.hash).getBoundingClientRect().top < 160).at(-1) ||
      links[0];
    links.forEach((a) => a.classList.toggle('current', a === active));
  }
}
window.addEventListener('scroll', progress, { passive: true });
progress();
