import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {CLASSES,LABELS,NAMES} from './contract.js';
const palette=[0xa36d4e,0x86ba75,0xa5a0d1,0xdab66a];
const accents=[0x77bca4,0xd6b572];
const canvasTexture=(canvas)=>{const t=new THREE.CanvasTexture(canvas);t.colorSpace=THREE.SRGBColorSpace;return t};
function textTexture(main,sub,accent='#d8e7d8'){
  const c=document.createElement('canvas');c.width=768;c.height=192;const g=c.getContext('2d');
  g.clearRect(0,0,c.width,c.height);g.textAlign='center';g.fillStyle=accent;g.font='600 50px system-ui';g.fillText(main,384,70);g.fillStyle='#b2c3b5';g.font='29px system-ui';g.fillText(sub,384,125);return canvasTexture(c);
}
function label(main,sub,width=3.3,accent){
  const m=new THREE.SpriteMaterial({map:textTexture(main,sub,accent),transparent:true,depthTest:false});
  const sprite=new THREE.Sprite(m);sprite.scale.set(width,width/4,1);sprite.renderOrder=5;return sprite;
}
function leafGeometry(){
  const pos=[],uv=[],idx=[];const n=44,m=14;
  for(let i=0;i<=n;i++){const v=i/n;const w=.82*Math.pow(Math.sin(Math.PI*v),.85)+.015;
    for(let j=0;j<=m;j++){const u=j/m;const x=(u*2-1)*w;pos.push(x,(v-.5)*2.95,.24*Math.sin(v*Math.PI)*(1-Math.abs(u*2-1))+.13*Math.sin(v*Math.PI*2));uv.push(u,v);}
  }
  for(let i=0;i<n;i++)for(let j=0;j<m;j++){const a=i*(m+1)+j,b=a+m+1;idx.push(a,a+1,b,a+1,b+1,b);}
  const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));g.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));g.setIndex(idx);g.computeVertexNormals();return g;
}
function leafTexture(){
  const c=document.createElement('canvas');c.width=256;c.height=512;const x=c.getContext('2d');
  const grad=x.createLinearGradient(0,0,256,0);grad.addColorStop(0,'#47744b');grad.addColorStop(.49,'#9ac579');grad.addColorStop(.52,'#759e56');grad.addColorStop(1,'#3c6440');x.fillStyle=grad;x.fillRect(0,0,256,512);x.strokeStyle='#d3dba4';x.lineWidth=2;x.beginPath();x.moveTo(128,0);x.lineTo(128,512);x.stroke();
  for(let y=25;y<512;y+=19){x.beginPath();x.moveTo(128,y);x.lineTo(0,y-70);x.moveTo(128,y);x.lineTo(256,y-70);x.strokeStyle='rgba(216,229,181,.30)';x.stroke();}
  return canvasTexture(c);
}
export function heatCanvas(image,heat,size=224){
  const canvas=document.createElement('canvas');canvas.width=canvas.height=size;const ctx=canvas.getContext('2d');
  ctx.drawImage(image,0,0,size,size);
  if(heat){
    const h=document.createElement('canvas');h.width=heat[0].length;h.height=heat.length;const hc=h.getContext('2d'),im=hc.createImageData(h.width,h.height);
    heat.flat().forEach((v,i)=>{im.data[i*4]=255;im.data[i*4+1]=Math.round(225*(1-v));im.data[i*4+2]=35;im.data[i*4+3]=Math.round(170*v);});hc.putImageData(im,0,0);ctx.imageSmoothingEnabled=true;ctx.drawImage(h,0,0,size,size);
  }return canvas;
}
export function createScene(container){
  let renderer;
  try{renderer=new THREE.WebGLRenderer({antialias:true,alpha:false,powerPreference:'high-performance'});}catch{document.getElementById('scene-fallback').hidden=false;return null;}
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.8));renderer.setClearColor(0x172c24);renderer.outputColorSpace=THREE.SRGBColorSpace;container.prepend(renderer.domElement);
  const scene=new THREE.Scene();scene.fog=new THREE.Fog(0x172c24,14,30);
  const camera=new THREE.PerspectiveCamera(37,1,.1,60);const controls=new OrbitControls(camera,renderer.domElement);
  controls.enableDamping=true;controls.enablePan=false;controls.minDistance=7;controls.maxDistance=20;controls.maxPolarAngle=Math.PI*.49;
  const home=()=>{camera.position.set(6.1,6.9,12.6);controls.target.set(0,1.25,0);controls.update();};home();
  scene.add(new THREE.HemisphereLight(0xecf3da,0x23382e,2.3));const key=new THREE.DirectionalLight(0xf8edc9,3.0);key.position.set(-4,7,6);scene.add(key);
  const fill=new THREE.DirectionalLight(0xb5e0c7,1.1);fill.position.set(5,4,-4);scene.add(fill);
  const ground=new THREE.Mesh(new THREE.PlaneGeometry(80,80),new THREE.MeshStandardMaterial({color:0x172c24,roughness:1}));ground.rotation.x=-Math.PI/2;ground.position.y=-.17;scene.add(ground);
  const grid=new THREE.GridHelper(30,30,0x405847,0x2d4538);grid.material.opacity=.38;grid.material.transparent=true;grid.position.y=-.15;scene.add(grid);
  const rayTargets=[];const models=['resnet50','dbla'];const groups=[];
  for(let i=0;i<2;i++){
    const group=new THREE.Group();group.position.x=i?2.41:-2.41;scene.add(group);
    const pedestal=new THREE.Mesh(new THREE.BoxGeometry(4.25,.2,3.7),new THREE.MeshStandardMaterial({color:0x344f40,metalness:.12,roughness:.7}));pedestal.position.y=0;group.add(pedestal);
    const edge=new THREE.LineSegments(new THREE.EdgesGeometry(pedestal.geometry),new THREE.LineBasicMaterial({color:accents[i],transparent:true,opacity:.6}));edge.position.copy(pedestal.position);group.add(edge);
    const specimen=new THREE.Mesh(leafGeometry(),new THREE.MeshStandardMaterial({map:leafTexture(),side:THREE.DoubleSide,roughness:.62}));specimen.position.set(-.63,1.95,-.42);specimen.rotation.z=-.16;group.add(specimen);
    const frame=new THREE.Mesh(new THREE.BoxGeometry(2.31,2.31,.1),new THREE.MeshStandardMaterial({color:accents[i],roughness:.75}));frame.position.set(-.52,1.84,-.47);frame.visible=false;group.add(frame);
    const photo=new THREE.Mesh(new THREE.PlaneGeometry(2.14,2.14),new THREE.MeshBasicMaterial({color:0xffffff,side:THREE.DoubleSide}));photo.position.set(-.52,1.84,-.405);photo.visible=false;group.add(photo);
    const name=label(NAMES[models[i]],'Awaiting prediction',3.7,i?'#e9c986':'#a3d8c6');name.position.set(0,3.88,-.32);group.add(name);
    const bars=[];for(let j=0;j<4;j++){const bar=new THREE.Mesh(new THREE.BoxGeometry(.28,1,.33),new THREE.MeshStandardMaterial({color:palette[j],roughness:.55}));bar.scale.y=.04;bar.position.set(.87+(j%2)*.48,.23, -.04+Math.floor(j/2)*.55);bar.userData={title:LABELS[CLASSES[j]],model:NAMES[models[i]],value:null};group.add(bar);rayTargets.push(bar);bars.push(bar);}
    
    groups.push({specimen,frame,photo,name,bars,arch:models[i],color:i?'#e9c986':'#a3d8c6'});
  }
  const tip=document.getElementById('scene-tip'),ray=new THREE.Raycaster(),mouse=new THREE.Vector2();
  renderer.domElement.addEventListener('pointermove',e=>{const r=renderer.domElement.getBoundingClientRect();mouse.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);ray.setFromCamera(mouse,camera);const h=ray.intersectObjects(rayTargets)[0];const d=h?.object.userData;tip.textContent=d?`${d.model} · ${d.title}: ${d.value===null?'not measured':(d.value*100).toFixed(1)+'%'}`:'';});
  renderer.domElement.addEventListener('pointerleave',()=>{tip.textContent='';});
  let frameId;function resize(){const w=container.clientWidth,h=container.clientHeight;if(!w||!h)return;renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();}
  const observer=new ResizeObserver(resize);observer.observe(container);resize();
  const animate=()=>{frameId=requestAnimationFrame(animate);controls.update();renderer.render(scene,camera);};animate();
  function set(image,predictions=[]){
    groups.forEach((g,i)=>{const m=predictions[i];g.specimen.visible=!image;g.frame.visible=g.photo.visible=!!image;
      if(g.photo.material.map){g.photo.material.map.dispose();g.photo.material.map=null;}
      if(image){g.photo.material.map=canvasTexture(heatCanvas(image,m?.heatmap));g.photo.material.needsUpdate=true;}
      g.name.material.map.dispose();g.name.material.map=textTexture(NAMES[g.arch],m?`${LABELS[m.predicted]} · ${(100*m.confidence).toFixed(1)}%`:'Awaiting prediction',g.color);
      g.bars.forEach((b,j)=>{const v=m?.probabilities[CLASSES[j]]??null;b.userData.value=v;b.scale.y=v===null?.04:Math.max(.025,2.05*v);b.position.y=.12+b.scale.y/2;});
    });
  }
  function rotate(degrees){const offset=camera.position.clone().sub(controls.target);offset.applyAxisAngle(new THREE.Vector3(0,1,0),THREE.MathUtils.degToRad(degrees));camera.position.copy(controls.target).add(offset);controls.update();}
  function zoom(factor){const offset=camera.position.clone().sub(controls.target);offset.setLength(THREE.MathUtils.clamp(offset.length()*factor,controls.minDistance,controls.maxDistance));camera.position.copy(controls.target).add(offset);controls.update();}
  return {set,reset:home,rotate,zoom,dispose(){cancelAnimationFrame(frameId);observer.disconnect();controls.dispose();renderer.dispose();}};
}
