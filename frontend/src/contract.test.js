import test from 'node:test';
import assert from 'node:assert/strict';
import {validateFile,validatePrediction} from './contract.js';
const fixture=()=>({agree:true,models:['resnet50','dbla'].map(architecture=>({architecture,predicted:'healthy',confidence:.7,probabilities:{brown_spot:.1,healthy:.7,leaf_blast:.1,tungro:.1},prediction_ms:12,heatmap:[[.1,.2],[.9,1]]}))});
test('valid dual prediction',()=>assert.equal(validatePrediction(fixture()).models.length,2));
test('invalid probabilities and architecture rejected',()=>{const data=fixture();data.models[0].probabilities.healthy=.99;assert.throws(()=>validatePrediction(data));const other=fixture();other.models.reverse();assert.throws(()=>validatePrediction(other));});
test('invalid explanation rejected',()=>{const data=fixture();data.models[1].heatmap=[[2]];assert.throws(()=>validatePrediction(data));});
test('image input checks',()=>{assert.equal(validateFile({type:'image/png',size:5}).size,5);assert.throws(()=>validateFile({type:'application/pdf',size:5}));assert.throws(()=>validateFile({type:'image/jpeg',size:11*1024*1024}));});
