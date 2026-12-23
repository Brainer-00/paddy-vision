import {
  createIcons,
  ArrowRight,
  ArrowUpRight,
  Box,
  Boxes,
  CheckCircle2,
  Clock3,
  Columns2,
  Moon,
  Sun,
  Menu,
  ArrowDown,
  Pause,
  Play,
  FileImage,
  Focus,
  Image,
  ImagePlus,
  Info,
  Layers3,
  LoaderCircle,
  Maximize,
  Minimize,
  MousePointer2,
  Move3d,
  RefreshCw,
  RotateCcw,
  RotateCw,
  ScanLine,
  UploadCloud,
  X,
  ZoomIn,
  ZoomOut,
  AlertCircle,
} from 'lucide';
import { siGithub, siThreedotjs, siIeee } from 'simple-icons';

const icons = {
  ArrowRight,
  ArrowUpRight,
  Box,
  Boxes,
  CheckCircle2,
  Clock3,
  Columns2,
  Moon,
  Sun,
  Menu,
  ArrowDown,
  Pause,
  Play,
  FileImage,
  Focus,
  Image,
  ImagePlus,
  Info,
  Layers3,
  LoaderCircle,
  Maximize,
  Minimize,
  MousePointer2,
  Move3d,
  RefreshCw,
  RotateCcw,
  RotateCw,
  ScanLine,
  UploadCloud,
  X,
  ZoomIn,
  ZoomOut,
  AlertCircle,
};
const brands = { github: siGithub, three: siThreedotjs, ieee: siIeee };
export function applyIcons() {
  createIcons({ icons, attrs: { 'stroke-width': 1.7, 'aria-hidden': 'true' } });
  document.querySelectorAll('[data-brand]:not([data-rendered])').forEach((el) => {
    const icon = brands[el.dataset.brand];
    if (!icon) return;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('fill', 'currentColor');
    svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', icon.path);
    svg.append(path);
    el.append(svg);
    el.dataset.rendered = 'true';
  });
}
