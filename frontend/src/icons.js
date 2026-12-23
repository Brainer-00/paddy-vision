import {createIcons,ArrowRight,ArrowUpRight,BookOpen,Box,Boxes,ChartNoAxesCombined,CheckCircle2,Clock3,Code2,Columns2,FileImage,FileText,Focus,Image,ImagePlus,Info,Layers3,LoaderCircle,Maximize,Minimize,MousePointer2,Move3d,RefreshCw,RotateCcw,RotateCw,ScanLine,ShieldCheck,UploadCloud,X,ZoomIn,ZoomOut,AlertCircle,Check,PanelTop} from 'lucide';
import {siGithub,siHuggingface,siThreedotjs,siIeee,siTensorflow} from 'simple-icons';

const icons={ArrowRight,ArrowUpRight,BookOpen,Box,Boxes,ChartNoAxesCombined,CheckCircle2,Clock3,Code2,Columns2,FileImage,FileText,Focus,Image,ImagePlus,Info,Layers3,LoaderCircle,Maximize,Minimize,MousePointer2,Move3d,RefreshCw,RotateCcw,RotateCw,ScanLine,ShieldCheck,UploadCloud,X,ZoomIn,ZoomOut,AlertCircle,Check,PanelTop};
const brands={github:siGithub,huggingface:siHuggingface,three:siThreedotjs,ieee:siIeee,tensorflow:siTensorflow};
export function applyIcons(){
  createIcons({icons,attrs:{'stroke-width':1.7,'aria-hidden':'true'}});
  document.querySelectorAll('[data-brand]:not([data-rendered])').forEach(el=>{
    const icon=brands[el.dataset.brand];if(!icon)return;
    const svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('fill','currentColor');svg.setAttribute('aria-hidden','true');
    const path=document.createElementNS('http://www.w3.org/2000/svg','path');path.setAttribute('d',icon.path);svg.append(path);el.append(svg);el.dataset.rendered='true';
  });
}
