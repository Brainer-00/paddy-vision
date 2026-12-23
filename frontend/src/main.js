import '@fontsource-variable/manrope';
import '@fontsource/instrument-serif/latin-400.css';
import '@fontsource/instrument-serif/latin-400-italic.css';
import './style.css';
import {ARCHS,CLASSES,NAMES,LABELS,validateFile,validatePrediction,jsonRequest} from './contract.js';
import {createScene,heatCanvas} from './scene.js';
import {applyIcons} from './icons.js';

const $=id=>document.getElementById(id);
applyIcons();
const plot=createScene($('scene'));
let ready=false,selected=null,source=null,url=null,busy=false,requestId=0,controller=null,mode='specimen',heatEnabled=false,latest=[],checkId=0,release=null;
const metric='—';
const pct=v=>Number.isFinite(v)?(100*v).toFixed(2)+'%':metric;
const human=(v,digits=2)=>Number.isFinite(v)?v.toLocaleString('en-US',{maximumFractionDigits:digits}):metric;
const esc=(str)=>String(str).replace(/[&<>"']/g,ch=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));
function icon(name){return `<i data-lucide="${name}"></i>`;}
function message(text,kind=''){const el=$('message');el.textContent=text;el.className='message '+kind;}
function pill(id,text,kind='',glyph='clock-3'){const el=$(id);el.className='state-pill '+kind;el.innerHTML=icon(glyph)+' '+esc(text);applyIcons();}
function buttons(){
  const btn=$('analyze');
  btn.disabled=!(ready&&source&&selected&&!busy);
  btn.classList.toggle('loading',busy);
  btn.innerHTML=`<span class="button-label">${busy?'Analyzing both models…':'Analyze specimen'}</span>`+icon(busy?'loader-circle':'arrow-right');
  btn.setAttribute('aria-busy',String(busy));
  $('explain').disabled=busy;
  $('heat-toggle').disabled=!plot||mode!=='specimen'||!latest.some(m=>m.heatmap)||busy;
  $('heat-toggle').setAttribute('aria-pressed',String(heatEnabled));
  applyIcons();
}
function renderResults(models=[],loading=false){
  const host=$('results');host.replaceChildren();
  ARCHS.forEach((arch,i)=>{
    const m=models[i];const card=document.createElement('article');card.className='panel result-card '+arch;
    card.innerHTML=`<div class="result-title"><div class="result-ident"><div class="model-chip">${i?'B':'A'}</div><div><h3></h3><p class="result-sub"></p></div></div><span class="confidence-value"></span></div><div class="prediction"></div><div class="result-meta"><span></span><span></span></div><div class="scores"></div>`;
    card.querySelector('h3').textContent=NAMES[arch];card.querySelector('.result-sub').textContent=i?'Dual-branch lightweight attention':'Residual feature extraction';
    card.querySelector('.confidence-value').textContent=m?pct(m.confidence):metric;
    const pred=card.querySelector('.prediction');pred.textContent=m?LABELS[m.predicted]:loading?'Analyzing specimen…':'Awaiting prediction';pred.classList.toggle('placeholder',!m);
    const meta=card.querySelectorAll('.result-meta span');meta[0].innerHTML=icon('scan-line')+' '+(m?'Class confidence':'Confidence —');meta[1].innerHTML=icon('clock-3')+' '+(m?human(m.prediction_ms)+' ms prediction':'Prediction time —');
    CLASSES.forEach(key=>{
      const score=document.createElement('div');score.className='score'+(m?.predicted===key?' predicted':'');const name=document.createElement('span');name.textContent=LABELS[key];
      const track=document.createElement('div');track.className='track';const fill=document.createElement('div');fill.className='fill';track.append(fill);
      const out=document.createElement('output');out.textContent=m?pct(m.probabilities[key]):metric;score.append(name,track,out);card.querySelector('.scores').append(score);
      if(m)requestAnimationFrame(()=>{fill.style.width=`${100*m.probabilities[key]}%`;});
    });
    if(m?.heatmap&&source){
      const row=document.createElement('div');row.className='cam';const heat=heatCanvas(source,m.heatmap);heat.setAttribute('role','img');heat.setAttribute('aria-label',NAMES[arch]+' Grad-CAM overlay');
      const caption=document.createElement('div');caption.innerHTML='<strong>Class attribution · Grad-CAM</strong><p></p><div class="heat-legend">Low <span></span> High</div>';
      caption.querySelector('p').textContent='Warmer areas correspond to higher activation. '+human(m.explanation_ms)+' ms explanation.';
      row.append(heat,caption);card.append(row);
    }
    host.append(card);
  });applyIcons();
}

const benchmarkMetrics=[
  ['Accuracy','accuracy',m=>pct(m.accuracy),'high'],
  ['Macro F1','macro_f1',m=>pct(m.macro_f1),'high'],
  ['Macro precision','macro_precision',m=>pct(m.macro_precision),'high'],
  ['Macro recall','macro_recall',m=>pct(m.macro_recall),'high'],
  ['Parameters','parameters',m=>human(m.parameters),'low'],
  ['Estimated Conv/Dense FLOPs','estimated_conv_dense_flops',m=>human(m.estimated_conv_dense_flops/1e9)+' B','low'],
  ['Inference model size','model_file_bytes',m=>human(m.model_file_bytes/1e6)+' MB','low'],
  ['Median CPU forward latency','median_cpu_ms',m=>human(m.median_cpu_ms)+' ms','low'],
  ['P95 CPU forward latency','p95_cpu_ms',m=>human(m.p95_cpu_ms)+' ms','low']
];
function renderBenchmark(data,archived=false){
  const body=$('benchmark-rows');body.replaceChildren();
  for(const [name,key,formatter,direction] of benchmarkMetrics){
    const tr=document.createElement('tr'),heading=document.createElement('th');heading.scope='row';heading.textContent=name;tr.append(heading);
    const values=data?ARCHS.map(arch=>data.models[arch].benchmark[key]):[];
    const best=data?(direction==='high'?Math.max(...values):Math.min(...values)):null;
    ARCHS.forEach((arch,i)=>{const cell=document.createElement('td');cell.textContent=data?formatter(data.models[arch].benchmark):metric;if(data&&values[i]===best&&values[0]!==values[1])cell.className='best';tr.append(cell);});body.append(tr);
  }
  const highlights=$('benchmark-highlights');highlights.replaceChildren();highlights.hidden=!data;
  if(data){
    const a=data.models.resnet50.benchmark,b=data.models.dbla.benchmark;
    const better=(key,high,suffix)=>a[key]===b[key]?'Equal measured values':((high?a[key]>b[key]:a[key]<b[key])?'ResNet50':'DBLA-MobileNetV2')+' '+suffix;
    const delta=[['Test accuracy gap',human(Math.abs(a.accuracy-b.accuracy)*100)+' pp',better('accuracy',true,'higher')],
      ['Parameter ratio',human(Math.max(a.parameters,b.parameters)/Math.min(a.parameters,b.parameters))+'×',better('parameters',false,'fewer')],
      ['Median CPU speed ratio',human(Math.max(a.median_cpu_ms,b.median_cpu_ms)/Math.min(a.median_cpu_ms,b.median_cpu_ms))+'×',better('median_cpu_ms',false,'faster')]];
    delta.forEach(([label,value,note])=>{const item=document.createElement('div');item.className='metric-highlight';const top=document.createElement('span');top.textContent=label;const strong=document.createElement('strong');strong.textContent=value;const sub=document.createElement('small');sub.textContent=note;item.append(top,strong,sub);highlights.append(item);});
    pill('benchmark-tag',data.models.resnet50.benchmark.n_test+' held-out images','agree','shield-check');
    $('benchmark-note').textContent=(archived?'Archived audited benchmark · models offline · ':'Frozen held-out benchmark · ')+data.source_revision.slice(0,7)+' · CPU forward-pass timing (batch 1; excludes decoding and preprocessing). Not live request latency.';
  }else{
    pill('benchmark-tag','Verified release pending','','shield-check');
    $('benchmark-note').textContent='Final benchmark results will appear once the trained models and their held-out evaluation are verified.';
  }
}
async function refresh(){
  const id=++checkId,status=$('status');status.className='status checking';status.querySelector('span:nth-child(2)').textContent='Checking models';
  try{
    const data=await jsonRequest('/api/v1/models',{signal:AbortSignal.timeout(15000)});if(id!==checkId)return;
    ready=data.ready===true;release=ready?data.release:null;
    status.className='status '+(ready?'ready':'error');status.querySelector('span:nth-child(2)').textContent=ready?'Models ready':'Models awaiting release';
    renderBenchmark(release||data.benchmark,!ready);
    if(!busy){
      if(!ready)message('Verified trained models have not been deployed yet.');
      else if(!selected)message('Upload an image to compare both classifiers.');
      else if(source)message('Specimen ready to analyze.');
    }
  }catch{
    if(id!==checkId)return;ready=false;release=null;status.className='status error';status.querySelector('span:nth-child(2)').textContent='API unavailable';
    renderBenchmark(null);if(!busy)message('Cannot connect to the inference service. Click the status to retry.','error');
  }buttons();
}
function setMode(next){
  mode=next;$('scene-body').dataset.visualization=next;document.querySelectorAll('.mode-btn').forEach(b=>{const active=b.dataset.mode===next;b.classList.toggle('active',active);b.setAttribute('aria-pressed',String(active));});
  plot?.setMode(next);$('scene-mode-hint').textContent=next==='specimen'?'Specimen view':'Architecture schematic · not to scale';buttons();
}
function clear(){
  requestId++;controller?.abort();busy=false;selected=null;source=null;latest=[];heatEnabled=false;
  if(url)URL.revokeObjectURL(url);url=null;$('file').value='';$('preview').hidden=true;$('preview').removeAttribute('src');$('preview-label').hidden=true;$('upload-empty').hidden=false;
  $('filename').innerHTML=icon('file-image')+' No image selected';$('clear').hidden=true;
  pill('agreement','Awaiting image');renderResults();plot?.set(null);plot?.setHeatmap(false);message(ready?'Upload an image to compare both classifiers.':'Verified trained models have not been deployed yet.');buttons();
}
async function choose(file){
  clear();if(!file)return;const id=requestId;
  try{
    validateFile(file);selected=file;url=URL.createObjectURL(file);
    const img=new Image();img.src=url;await img.decode();if(id!==requestId)return;
    if(img.naturalWidth*img.naturalHeight>20e6||Math.max(img.naturalWidth,img.naturalHeight)>8192)throw Error('Image exceeds the resolution limit.');
    source=img;$('preview').src=url;$('preview').hidden=false;$('preview-label').hidden=false;$('upload-empty').hidden=true;
    $('filename').innerHTML=icon('file-image')+' '+esc(file.name);$('clear').hidden=false;plot?.set(source);setMode('specimen');message(ready?'Specimen ready to analyze.':'Image selected. Waiting for the verified model release.',ready?'success':'');buttons();
  }catch(e){if(id===requestId){clear();message(e.message,'error');}}
}
async function analyze(){
  if(!ready||!selected||!source||busy)return;
  const id=++requestId;busy=true;latest=[];heatEnabled=false;controller=new AbortController();const aborter=controller;
  const timer=setTimeout(()=>aborter.abort(),120000);
  buttons();message('Running both classifiers on the uploaded image…','loading');renderResults([],true);plot?.set(source);plot?.setHeatmap(false);pill('agreement','Analyzing specimen','loading','loader-circle');
  try{
    const form=new FormData();form.append('image',selected);form.append('explain',String($('explain').checked));
    const data=validatePrediction(await jsonRequest('/api/v1/predict',{method:'POST',body:form,signal:controller.signal}));
    if(id!==requestId)return;
    // Do not mix predictions from a different release with the displayed benchmark.
    if(release&&data.source_revision!==release.source_revision)throw Error('Model release changed. Refresh the status and try again.');
    latest=data.models;heatEnabled=latest.some(m=>m.heatmap);
    renderResults(latest);plot?.set(source,latest);plot?.setHeatmap(heatEnabled);setMode('specimen');
    pill('agreement',data.agree?'Models agree':'Models disagree',data.agree?'agree':'disagree',data.agree?'check-circle-2':'alert-circle');
    message('Analysis complete. Explore the 3D view and results.','success');
  }catch(e){if(id!==requestId)return;pill('agreement','Analysis unavailable','disagree','alert-circle');message(e.name==='AbortError'?'Request timed out. Try again.':e.message,'error');renderResults();}
  finally{clearTimeout(timer);if(id===requestId){busy=false;buttons();}}
}

$('file').addEventListener('change',e=>choose(e.target.files[0]));$('clear').addEventListener('click',clear);$('analyze').addEventListener('click',analyze);$('status').addEventListener('click',refresh);
const drop=$('drop-zone');let dragDepth=0;
drop.addEventListener('dragenter',e=>{e.preventDefault();dragDepth++;drop.classList.add('drag');});
drop.addEventListener('dragover',e=>e.preventDefault());
drop.addEventListener('dragleave',e=>{e.preventDefault();if(--dragDepth<=0){dragDepth=0;drop.classList.remove('drag');}});
drop.addEventListener('drop',e=>{e.preventDefault();dragDepth=0;drop.classList.remove('drag');choose(e.dataTransfer.files[0]);});
for(const b of document.querySelectorAll('.mode-btn'))b.addEventListener('click',()=>setMode(b.dataset.mode));
for(const b of document.querySelectorAll('.focus-btn'))b.addEventListener('click',()=>{document.querySelectorAll('.focus-btn').forEach(other=>{const selected=other===b;other.classList.toggle('active',selected);other.setAttribute('aria-pressed',String(selected));});plot?.setFocus(b.dataset.focus);});
$('heat-toggle').addEventListener('click',()=>{heatEnabled=!heatEnabled;plot?.setHeatmap(heatEnabled);buttons();});
$('reset-view').addEventListener('click',()=>plot?.reset());$('rotate-left').addEventListener('click',()=>plot?.rotate(-20));$('rotate-right').addEventListener('click',()=>plot?.rotate(20));$('zoom-in').addEventListener('click',()=>plot?.zoom(.85));$('zoom-out').addEventListener('click',()=>plot?.zoom(1.17));
const scenePanel=$('scene-panel'),expand=$('expand');
function syncFullscreen(){const isFull=document.fullscreenElement===scenePanel||scenePanel.classList.contains('expanded');expand.innerHTML=icon(isFull?'minimize':'maximize');expand.setAttribute('aria-label',isFull?'Exit expanded scene':'Expand scene');expand.title=isFull?'Exit expanded scene':'Expand scene';applyIcons();plot?.resize();}
expand.addEventListener('click',async()=>{if(document.fullscreenElement===scenePanel){await document.exitFullscreen();}else if(scenePanel.classList.contains('expanded')){scenePanel.classList.remove('expanded');document.body.style.overflow='';}else{try{await scenePanel.requestFullscreen();}catch{scenePanel.classList.add('expanded');document.body.style.overflow='hidden';}}syncFullscreen();});
document.addEventListener('fullscreenchange',syncFullscreen);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&scenePanel.classList.contains('expanded')){scenePanel.classList.remove('expanded');document.body.style.overflow='';syncFullscreen();}});
if(!plot){for(const elem of document.querySelectorAll('.mode-btn,.focus-btn,#reset-view,#rotate-left,#rotate-right,#zoom-in,#zoom-out,#heat-toggle,#expand'))elem.disabled=true;}
const navLinks=[...document.querySelectorAll('.topbar nav a')];
const navObserver=new IntersectionObserver(entries=>{const visible=entries.filter(e=>e.isIntersecting).sort((a,b)=>b.intersectionRatio-a.intersectionRatio)[0];if(visible)navLinks.forEach(a=>a.classList.toggle('nav-current',a.hash==='#'+visible.target.id));},{rootMargin:'-15% 0px -60% 0px'});
for(const a of navLinks){const section=document.querySelector(a.hash);if(section)navObserver.observe(section);}
renderResults();renderBenchmark(null);refresh();
