export const CLASSES = ['brown_spot','healthy','leaf_blast','tungro'];
export const ARCHS = ['resnet50','dbla'];
export const NAMES = {resnet50:'ResNet50',dbla:'DBLA-MobileNetV2'};
export const LABELS = {brown_spot:'Brown spot',healthy:'Healthy',leaf_blast:'Leaf blast',tungro:'Tungro'};
export function validatePrediction(data) {
  if (!Array.isArray(data?.models) || data.models.length !== 2 || typeof data.agree !== 'boolean') throw Error('Unexpected API response.');
  const models = data.models;
  for (let i=0;i<2;i++) {
    const m = models[i], p = m?.probabilities;
    if (!m || m.architecture!==ARCHS[i] || !CLASSES.includes(m.predicted) || !p || Object.keys(p).length!==4 ||
        CLASSES.some(k=>!Number.isFinite(p[k]) || p[k]<0 || p[k]>1) ||
        Math.abs(CLASSES.reduce((sum,k)=>sum+p[k],0)-1)>0.001 ||
        !Number.isFinite(m.confidence) || m.confidence<0 || m.confidence>1 || Math.abs(m.confidence-p[m.predicted])>0.001 ||
        CLASSES.some(k=>p[k]>m.confidence+0.001) || !Number.isFinite(m.prediction_ms) || m.prediction_ms<0) throw Error('Invalid prediction payload.');
    if (m.heatmap !== null && (!Array.isArray(m.heatmap) || !m.heatmap.length || !Array.isArray(m.heatmap[0]) || !m.heatmap[0].length ||
       m.heatmap.length*m.heatmap[0].length>4096 || m.heatmap.some(row=>!Array.isArray(row)||row.length!==m.heatmap[0].length||row.some(v=>!Number.isFinite(v)||v<0||v>1)))) throw Error('Invalid explanation payload.');
    if (m.heatmap === null ? m.explanation_ms !== null :
        !Number.isFinite(m.explanation_ms) || m.explanation_ms<0) throw Error('Invalid explanation timing.');
  }
  if (data.agree !== (models[0].predicted===models[1].predicted)) throw Error('Prediction agreement mismatch.');
  return data;
}
export function validateFile(file) {
  if (!file || !['image/jpeg','image/png','image/webp'].includes(file.type)) throw Error('Choose a JPEG, PNG or WebP image.');
  if (file.size===0 || file.size>10*1024*1024) throw Error('Choose an image between 1 byte and 10 MiB.');
  return file;
}
export async function jsonRequest(url,options={}) {
  const response=await fetch(url,{...options,signal:options.signal||AbortSignal.timeout(90000)});
  const data=await response.json().catch(()=>({}));
  if(!response.ok) throw Error(typeof data.detail==='string'?data.detail:`Request failed (${response.status}). Try again.`);
  return data;
}
