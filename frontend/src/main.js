import './style.css';
import {ARCHS,CLASSES,NAMES,LABELS,validateFile,validatePrediction,jsonRequest} from './contract.js';
import {createScene,heatCanvas} from './scene.js';
const $=id=>document.getElementById(id);
const plot=createScene($('scene'));
let ready=false,selected=null,source=null,url=null,busy=false,requestId=0,controller=null;
const metric='—';
const pct=v=>Number.isFinite(v)?(100*v).toFixed(2)+'%':metric;
const human=v=>Number.isFinite(v)?v.toLocaleString('en-US',{maximumFractionDigits:2}):metric;
function message(text,kind=''){const el=$('message');el.textContent=text;el.className='message '+kind;}
function buttons(){$('analyze').disabled=!(ready&&source&&selected&&!busy);$('analyze').firstChild.textContent=busy?'Analyzing… ':'Analyze leaf ';}
function renderResults(models=[]){
  const host=$('results');host.replaceChildren();
  ARCHS.forEach((arch,i)=>{
    const m=models[i];const card=document.createElement('article');card.className='panel result-card '+arch;
    card.innerHTML='<div class="result-title"><h3></h3><span class="tag"></span></div><div class="prediction"></div><div class="result-meta"><span></span><span></span></div><div class="scores"></div>';
    card.querySelector('h3').textContent=NAMES[arch];card.querySelector('.tag').textContent=i?'LIGHTWEIGHT ATTENTION':'RESIDUAL NETWORK';
    card.querySelector('.prediction').textContent=m?LABELS[m.predicted]:'Awaiting prediction';
    const meta=card.querySelectorAll('.result-meta span');meta[0].textContent=m?'Confidence '+pct(m.confidence):'Confidence —';meta[1].textContent=m?'Prediction '+human(m.prediction_ms)+' ms':'Prediction time —';
    CLASSES.forEach(key=>{const score=document.createElement('div');score.className='score';const name=document.createElement('span');name.textContent=LABELS[key];const track=document.createElement('div');track.className='track';const fill=document.createElement('div');fill.className='fill';fill.style.width=m?`${100*m.probabilities[key]}%`:'0%';track.append(fill);const out=document.createElement('output');out.textContent=m?pct(m.probabilities[key]):metric;score.append(name,track,out);card.querySelector('.scores').append(score);});
    if(m?.heatmap&&source){const row=document.createElement('div');row.className='cam';const heat=heatCanvas(source,m.heatmap);heat.setAttribute('role','img');heat.setAttribute('aria-label',NAMES[arch]+' Grad-CAM overlay');const note=document.createElement('p');note.textContent='Grad-CAM · Higher activation shown in warmer colors. Explanation '+human(m.explanation_ms)+' ms.';row.append(heat,note);card.append(row);}
    host.append(card);
  });
}
const benchmarkMetrics=[['Accuracy',m=>pct(m.accuracy)],['Macro F1',m=>pct(m.macro_f1)],['Macro precision',m=>pct(m.macro_precision)],['Macro recall',m=>pct(m.macro_recall)],['Parameters',m=>human(m.parameters)],['Estimated Conv/Dense FLOPs',m=>human(m.estimated_conv_dense_flops/1e9)+' B'],['Inference model size',m=>human(m.model_file_bytes/1e6)+' MB'],['Median CPU forward latency',m=>human(m.median_cpu_ms)+' ms'],['P95 CPU forward latency',m=>human(m.p95_cpu_ms)+' ms']];
function renderBenchmark(release){
  const body=$('benchmark-rows');body.replaceChildren();for(const [name,formatter] of benchmarkMetrics){const tr=document.createElement('tr');[name,...ARCHS.map(arch=>release?formatter(release.models[arch].benchmark):metric)].forEach((v,i)=>{const cell=document.createElement(i?'td':'th');if(!i)cell.scope='row';cell.textContent=v;tr.append(cell);});body.append(tr);}
  if(release){$('benchmark-tag').textContent=release.models.resnet50.benchmark.n_test+' test images';$('benchmark-note').textContent='Frozen held-out benchmark · '+release.source_revision.slice(0,7)+' · CPU forward-pass timing (batch 1; excludes decoding and preprocessing). Not live request latency.';}
}
async function refresh(){
  try{const data=await jsonRequest('/api/v1/models',{signal:AbortSignal.timeout(15000)});ready=data.ready===true;const status=$('status');status.className='status '+(ready?'ready':'error');status.lastElementChild.textContent=ready?'Models ready':'Models awaiting release';renderBenchmark(ready?data.release:null);if(!ready)message('The verified models have not been deployed yet.');else if(!selected)message('Upload an image to compare both classifiers.');}
  catch{ready=false;$('status').className='status error';$('status').lastElementChild.textContent='API unavailable';message('Cannot connect to the inference service. Retry after the Space starts.','error');}
  buttons();
}
function clear(){
  requestId++;controller?.abort();busy=false;selected=null;source=null;if(url)URL.revokeObjectURL(url);url=null;$('file').value='';$('preview').hidden=true;$('preview').removeAttribute('src');$('upload-empty').hidden=false;$('filename').textContent='No image selected';$('clear').hidden=true;$('agreement').textContent='Awaiting image';renderResults();plot?.set(null);message(ready?'Upload an image to compare both classifiers.':'The verified models have not been deployed yet.');buttons();
}
async function choose(file){
  clear();if(!file)return;const id=requestId;
  try{validateFile(file);selected=file;url=URL.createObjectURL(file);
    const img=new Image();img.src=url;await img.decode();if(id!==requestId)return;
    if(img.naturalWidth*img.naturalHeight>20e6||Math.max(img.naturalWidth,img.naturalHeight)>8192)throw Error('Image exceeds the resolution limit.');
    source=img;$('preview').src=url;$('preview').hidden=false;$('upload-empty').hidden=true;$('filename').textContent=file.name;$('clear').hidden=false;plot?.set(source);message(ready?'Ready to analyze.':'Image selected. Waiting for the verified model release.');buttons();
  }catch(e){if(id===requestId){clear();message(e.message,'error');}}
}
async function analyze(){
  if(!ready||!selected||!source||busy)return;
  const id=++requestId;busy=true;controller=new AbortController();const timer=setTimeout(()=>controller.abort(),120000);buttons();message('Analyzing the leaf with both models…','loading');renderResults();plot?.set(source);$('agreement').textContent='Analyzing';
  try{const form=new FormData();form.append('image',selected);form.append('explain',String($('explain').checked));const data=validatePrediction(await jsonRequest('/api/v1/predict',{method:'POST',body:form,signal:controller.signal}));if(id!==requestId)return;
    renderResults(data.models);plot?.set(source,data.models);$('agreement').textContent=data.agree?'Models agree':'Models disagree';message('Analysis complete.');
  }catch(e){if(id!==requestId)return;$('agreement').textContent='Analysis unavailable';message(e.name==='AbortError'?'Request timed out. Try again.':e.message,'error');}
  finally{clearTimeout(timer);if(id===requestId){busy=false;buttons();}}
}
$('file').addEventListener('change',e=>choose(e.target.files[0]));$('clear').addEventListener('click',clear);$('analyze').addEventListener('click',analyze);
const drop=$('drop-zone');for(const type of ['dragover','dragenter'])drop.addEventListener(type,e=>{e.preventDefault();drop.classList.add('drag');});for(const type of ['dragleave','drop'])drop.addEventListener(type,e=>{e.preventDefault();drop.classList.remove('drag');});drop.addEventListener('drop',e=>choose(e.dataTransfer.files[0]));
$('reset-view').addEventListener('click',()=>plot?.reset());$('rotate-left').addEventListener('click',()=>plot?.rotate(-20));$('rotate-right').addEventListener('click',()=>plot?.rotate(20));$('zoom-in').addEventListener('click',()=>plot?.zoom(.85));$('zoom-out').addEventListener('click',()=>plot?.zoom(1.17));
if(!plot)for(const id of ['reset-view','rotate-left','rotate-right','zoom-in','zoom-out'])$(id).disabled=true;
renderResults();renderBenchmark(null);refresh();
