import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {CSS2DRenderer,CSS2DObject} from 'three/addons/renderers/CSS2DRenderer.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {RoundedBoxGeometry} from 'three/addons/geometries/RoundedBoxGeometry.js';
import {CLASSES,LABELS,NAMES} from './contract.js';

const palette=[0xb88768,0x86c69a,0xb1a5d9,0xe3bd73];
const accents=[0x8dbca0,0xd1ac6e];
const archs=['resnet50','dbla'];
const reduceMotion=matchMedia('(prefers-reduced-motion: reduce)').matches;
const colorTexture=(canvas)=>{
  const texture=new THREE.CanvasTexture(canvas);
  texture.colorSpace=THREE.SRGBColorSpace;
  texture.anisotropy=4;
  return texture;
};
const mat=(color,metalness=.05,roughness=.65)=>new THREE.MeshStandardMaterial({color,metalness,roughness});

function box(w,h,d,material,r=.06){
  const mesh=new THREE.Mesh(new RoundedBoxGeometry(w,h,d,3,Math.min(r,w/2,h/2,d/2)),material);
  mesh.castShadow=true;mesh.receiveShadow=true;return mesh;
}
function panel(w,h,material){
  const mesh=new THREE.Mesh(new THREE.PlaneGeometry(w,h),material);mesh.receiveShadow=true;return mesh;
}
function tag(main,sub,arch,kind='model'){
  const div=document.createElement('div');
  div.className=(kind==='model'?'model-label':'arch-label')+' '+arch;
  if(kind==='model'){
    const strong=document.createElement('strong');strong.textContent=main;
    const detail=document.createElement('span');detail.textContent=sub;div.append(strong,detail);
  }else div.textContent=main;
  return new CSS2DObject(div);
}
function line3(points,color,opacity=1){
  const geometry=new THREE.BufferGeometry().setFromPoints(points.map(p=>new THREE.Vector3(...p)));
  return new THREE.Line(geometry,new THREE.LineBasicMaterial({color,transparent:opacity<1,opacity}));
}
function tube(points,color,r=.022){
  const curve=new THREE.CatmullRomCurve3(points.map(p=>new THREE.Vector3(...p)));
  return new THREE.Mesh(new THREE.TubeGeometry(curve,24,r,5,false),new THREE.MeshStandardMaterial({color,emissive:color,emissiveIntensity:.12,roughness:.42,metalness:.15}));
}
// Long, lanceolate rice leaves rather than broad generic leaves. The geometry is
// a botanical illustration, not dataset evidence. Parallel veins follow the blade.
function riceBlade(length=2.25,width=.26,curve=.42,droop=.17){
  const pos=[],uv=[],idx=[],n=56,m=12;
  for(let i=0;i<=n;i++){
    const v=i/n,half=width*(.025+.975*Math.pow(Math.sin(Math.PI*v),.72))*.5;
    for(let j=0;j<=m;j++){
      const u=j/m,x=(u*2-1)*half;
      const bend=curve*Math.pow(v,2.15);
      pos.push(x+bend,(v-.5)*length,.05*Math.sin(Math.PI*v)*(1-Math.abs(u*2-1))+droop*v*v+.04*x);
      uv.push(u,v);
    }
  }
  for(let i=0;i<n;i++)for(let j=0;j<m;j++){const a=i*(m+1)+j,b=a+m+1;idx.push(a,a+1,b,a+1,b+1,b);}
  const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(pos,3));geometry.setAttribute('uv',new THREE.Float32BufferAttribute(uv,2));geometry.setIndex(idx);geometry.computeVertexNormals();return geometry;
}
function riceSurface(){
  const canvas=document.createElement('canvas');canvas.width=256;canvas.height=1024;
  const g=canvas.getContext('2d');
  const gradient=g.createLinearGradient(0,0,256,0);
  for(const [p,c] of [[0,'#436b35'],[.14,'#638a42'],[.39,'#7ca355'],[.495,'#b8c878'],[.51,'#d2db91'],[.56,'#709749'],[.82,'#53783c'],[1,'#446731']])gradient.addColorStop(p,c);
  g.fillStyle=gradient;g.fillRect(0,0,256,1024);
  const shade=g.createLinearGradient(0,0,0,1024);shade.addColorStop(0,'rgba(206,205,121,.15)');shade.addColorStop(.6,'rgba(10,40,19,.02)');shade.addColorStop(1,'rgba(28,72,31,.28)');g.fillStyle=shade;g.fillRect(0,0,256,1024);
  for(let i=0;i<36;i++){
    const x=(i+.5)*256/36;
    g.beginPath();g.moveTo(x,0);g.bezierCurveTo(x+Math.sin(i)*2,280,x-Math.sin(i)*2,720,x,1024);
    g.strokeStyle=i===17?'rgba(231,240,167,.63)':i%2?'rgba(219,230,156,.23)':'rgba(35,68,28,.20)';g.lineWidth=i===17?2.7:1.1;g.stroke();
  }
  // Small deterministic streaks provide surface grain, without inventing lesions.
  let seed=982451653;
  const rand=()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296);
  for(let i=0;i<3400;i++){
    const x=rand()*256,y=rand()*1024;
    g.fillStyle=i%2?'rgba(226,233,165,.065)':'rgba(27,53,26,.061)';
    g.fillRect(x,y,.5+rand(),2+rand()*8);
  }
  return colorTexture(canvas);
}

const HEAT_STOPS=[[0,[54,43,99]],[.35,[134,76,160]],[.68,[238,94,70]],[1,[253,215,104]]];
function heatColor(v){
  for(let i=1;i<HEAT_STOPS.length;i++){
    if(v<=HEAT_STOPS[i][0]){const [a,c]=HEAT_STOPS[i-1],[b,d]=HEAT_STOPS[i],p=(v-a)/(b-a);return c.map((n,j)=>Math.round(n+(d[j]-n)*p));}
  }return HEAT_STOPS.at(-1)[1];
}
export function heatCanvas(image,heat,size=448){
  const canvas=document.createElement('canvas');canvas.width=canvas.height=size;const ctx=canvas.getContext('2d');
  // The model sees a square resize; the displayed overlay shares these coordinates.
  ctx.drawImage(image,0,0,size,size);
  if(heat){
    const h=document.createElement('canvas');h.width=heat[0].length;h.height=heat.length;
    const hc=h.getContext('2d'),im=hc.createImageData(h.width,h.height);
    heat.flat().forEach((v,i)=>{
      const c=heatColor(v);im.data[i*4]=c[0];im.data[i*4+1]=c[1];im.data[i*4+2]=c[2];im.data[i*4+3]=Math.round(186*Math.pow(v,.76));
    });
    hc.putImageData(im,0,0);ctx.imageSmoothingEnabled=true;ctx.imageSmoothingQuality='high';ctx.drawImage(h,0,0,size,size);
  }return canvas;
}

function shadowTexture(){
  const c=document.createElement('canvas');c.width=c.height=128;const g=c.getContext('2d');
  const grad=g.createRadialGradient(64,64,1,64,64,63);grad.addColorStop(0,'rgba(0,0,0,0.62)');grad.addColorStop(.56,'rgba(0,0,0,0.21)');grad.addColorStop(1,'rgba(0,0,0,0)');g.fillStyle=grad;g.fillRect(0,0,128,128);return new THREE.CanvasTexture(c);
}

export function createScene(container){
  let renderer;
  try{
    renderer=new THREE.WebGLRenderer({antialias:true,powerPreference:'high-performance',alpha:false});
  }catch{
    document.getElementById('scene-fallback').hidden=false;return null;
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio,1.65));renderer.outputColorSpace=THREE.SRGBColorSpace;
  renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1.15;
  renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
  renderer.domElement.setAttribute('aria-label','Interactive Three.js scene of the two model specimens and class score bars');
  renderer.domElement.setAttribute('role','img');container.prepend(renderer.domElement);
  const labels=new CSS2DRenderer();labels.domElement.className='three-label-layer';container.append(labels.domElement);
  const scene=new THREE.Scene();scene.background=new THREE.Color(0x10261e);scene.fog=new THREE.Fog(0x10261e,17,33);
  const pmrem=new THREE.PMREMGenerator(renderer),room=new RoomEnvironment();
  const env=pmrem.fromScene(room,.07);scene.environment=env.texture;scene.environmentIntensity=.56;room.dispose();pmrem.dispose();
  const camera=new THREE.PerspectiveCamera(34,1,.1,60),controls=new OrbitControls(camera,renderer.domElement);
  controls.enableDamping=!reduceMotion;controls.dampingFactor=.075;controls.enablePan=false;controls.minDistance=5.0;controls.maxDistance=26;
  controls.minPolarAngle=.24;controls.maxPolarAngle=Math.PI*.49;controls.rotateSpeed=.62;controls.zoomSpeed=.78;
  scene.add(new THREE.HemisphereLight(0xdcebd4,0x1b3527,1.55));
  const key=new THREE.DirectionalLight(0xffedcc,2.35);key.position.set(-4,8,5);key.castShadow=true;key.shadow.mapSize.set(1024,1024);key.shadow.camera.left=-9;key.shadow.camera.right=9;key.shadow.camera.top=7;key.shadow.camera.bottom=-7;key.shadow.normalBias=.035;key.shadow.bias=-.0002;scene.add(key);
  const edgeLight=new THREE.DirectionalLight(0xb2e1c6,1.8);edgeLight.position.set(3,6,-6);scene.add(edgeLight);
  const soft=new THREE.DirectionalLight(0xe8f1e7,.3);soft.position.set(1,1,7);scene.add(soft);
  const floor=new THREE.Mesh(new THREE.PlaneGeometry(80,80),mat(0x152b22,0,.96));floor.rotation.x=-Math.PI/2;floor.position.y=-.25;floor.receiveShadow=true;scene.add(floor);
  const grid=new THREE.GridHelper(24,48,0x385a43,0x284332);grid.material.transparent=true;grid.material.opacity=.30;grid.position.y=-.245;scene.add(grid);
  const contact=shadowTexture(),surface=riceSurface();
  const standMat=mat(0x31483d,.43,.4),baseMat=mat(0x1e372d,.62,.32),screenMat=mat(0x263d32,.5,.28),screwMat=mat(0x789287,.7,.26);
  const groups=[],hits=[];
  function addHit(mesh,content){mesh.userData.tip=content;hits.push(mesh);}
  function buildArchitecture(parent,arch,accent){
    const root=new THREE.Group();root.visible=false;parent.add(root);
    const neutral=mat(0x547261,.2,.5),accentMat=mat(accent,.24,.44),dark=mat(0x294438,.2,.5),texts=[];
    const text=(value,position)=>{const label=tag(value,'',arch,'arch');label.position.set(...position);root.add(label);texts.push(label);};
    const stack=(x,y,z,n,color,width=.6)=>{
      const geom=new RoundedBoxGeometry(width,.7,.11,2,.035),mesh=new THREE.InstancedMesh(geom,color,n),matrix=new THREE.Matrix4();
      for(let i=0;i<n;i++){matrix.makeTranslation(x+i*.11,y,z-i*.045);mesh.setMatrixAt(i,matrix);}
      mesh.castShadow=true;mesh.receiveShadow=true;root.add(mesh);return mesh;
    };
    const block=(x,y,z,w,h,d,material,description)=>{
      const m=box(w,h,d,material,.07);m.position.set(x,y,z);root.add(m);addHit(m,()=>description);return m;
    };
    if(arch==='resnet50'){
      const s=stack(-1.62,1.15,-.05,3,neutral,.52);addHit(s,()=> 'Input and initial convolution · schematic');
      const a=stack(-.82,1.15,-.05,4,accentMat,.58);addHit(a,()=> 'Residual blocks learn feature transformations');
      const b=stack(.10,1.15,-.05,4,neutral,.64);addHit(b,()=> 'Deeper residual features');
      block(1.14,1.15,-.04,.50,.72,.30,dark,'Flatten and dense classification head');
      block(1.78,1.15,-.04,.28,.58,.27,accentMat,'Four-class softmax probabilities');
      for(const [x1,x2] of [[-1.35,-.83],[-.44,.1],[.43,.88],[1.4,1.62]])root.add(tube([[x1,1.15,-.08],[(x1+x2)/2,1.15,-.08],[x2,1.15,-.08]],accent,.018));
      root.add(tube([[-.90,1.48,-.03],[-.74,1.96,-.03],[.35,1.96,-.03],[.63,1.48,-.03]],accent,.025));
      text('Residual skip connection',[.0,2.13,-.02]);text('Feature extraction',[-.71,.63,.36]);text('Dense / softmax',[1.43,.63,.3]);
    }else{
      const stem=stack(-1.65,1.29,0,4,neutral,.47);addHit(stem,()=> 'MobileNetV2 shared backbone');
      const shallow=stack(-.57,2.02,-.04,3,accentMat,.50);addHit(shallow,()=> 'Shallow feature branch');
      const deep=stack(-.57,.79,-.04,3,neutral,.55);addHit(deep,()=> 'Deep feature branch');
      block(.35,2.02,-.04,.44,.49,.28,accentMat,'Squeeze-and-excitation channel attention, shallow branch');
      block(.35,.79,-.04,.44,.49,.28,accentMat,'Squeeze-and-excitation channel attention, deep branch');
      block(1.12,1.4,-.04,.51,.68,.34,dark,'Concatenation and dense classification');
      block(1.85,1.4,-.04,.25,.55,.27,accentMat,'Four-class softmax probabilities');
      for(const y of [2.02,.79]){
        root.add(tube([[-1.36,1.29,0],[-1.02,y,0],[-.65,y,0]],accent,.023));
        root.add(tube([[-.27,y,0],[.01,y,0],[.13,y,0]],accent,.018));
        root.add(tube([[.57,y,0],[.86,1.4,0],[.92,1.4,0]],accent,.021));
      }
      root.add(tube([[1.39,1.4,0],[1.64,1.4,0],[1.73,1.4,0]],accent,.018));
      text('Shallow + SE',[0,2.43,.05]);text('Deep + SE',[0,.42,.37]);text('Fusion',[1.16,1.91,.20]);text('Softmax',[1.86,1.03,.27]);
    }
    return {root,texts};
  }
  for(let i=0;i<2;i++){
    const arch=archs[i],accent=accents[i],group=new THREE.Group();group.position.x=i?2.62:-2.62;scene.add(group);
    const shadow=new THREE.Mesh(new THREE.PlaneGeometry(6.2,5.0),new THREE.MeshBasicMaterial({map:contact,transparent:true,depthWrite:false}));shadow.rotation.x=-Math.PI/2;shadow.position.y=-.237;group.add(shadow);
    const plinth=box(4.79,.25,3.63,baseMat,.14);plinth.position.y=-.105;group.add(plinth);
    const deck=box(4.56,.20,3.43,standMat,.12);deck.position.y=.075;group.add(deck);
    const trim=box(4.47,.026,3.33,mat(accent,.62,.42),.01);trim.position.y=.186;group.add(trim);
    const top=box(4.36,.035,3.22,screenMat,.016);top.position.y=.209;group.add(top);
    // Four visible fasteners ground the visual as a physical specimen station.
    for(const x of [-2.03,2.03])for(const z of [-1.46,1.46]){
      const bolt=new THREE.Mesh(new THREE.CylinderGeometry(.056,.056,.025,12),screwMat);bolt.position.set(x,.24,z);group.add(bolt);
    }
    const stand=new THREE.Group();group.add(stand);
    const upright=box(.34,1.05,.42,standMat,.08);upright.position.set(-.72,.74,-.87);stand.add(upright);
    const dock=box(2.77,.16,.59,baseMat,.08);dock.position.set(-.69,.35,-.36);stand.add(dock);
    const plateGroup=new THREE.Group();plateGroup.position.set(-.70,1.78,-.28);plateGroup.rotation.x=-.24;stand.add(plateGroup);
    const rim=box(2.76,2.76,.13,mat(accent,.64,.34),.12);plateGroup.add(rim);
    const bezel=box(2.66,2.66,.14,mat(0x1d3229,.55,.33),.10);bezel.position.z=.047;plateGroup.add(bezel);
    const backdrop=panel(2.48,2.48,new THREE.MeshStandardMaterial({color:0xdbe3c9,roughness:.92,side:THREE.DoubleSide}));backdrop.position.z=.126;plateGroup.add(backdrop);
    const sample=new THREE.Group();sample.position.z=.137;plateGroup.add(sample);
    for(let l=0;l<3;l++){
      const leaf=new THREE.Mesh(riceBlade(2.08+l*.10,.20+l*.04,l===0?-.42:l===1?.27:.42,.09),
        new THREE.MeshPhysicalMaterial({map:surface,side:THREE.DoubleSide,roughness:.48,metalness:0,clearcoat:.12,clearcoatRoughness:.6}));
      leaf.position.set(-.28+l*.17,-.05+l*.015,.02+l*.016);leaf.rotation.z=[.38,.04,-.36][l];leaf.castShadow=true;sample.add(leaf);
    }
    // Small scale on the reference plate: no pixel-level measurement is claimed.
    const scale=new THREE.Group();for(let t=0;t<=8;t++){const tick=line3([[1.07,-1.13+t*.12,.145],[1.07+(t%4===0?.09:.04),-1.13+t*.12,.145]],0x637a5d,.67);scale.add(tick);}plateGroup.add(scale);
    const photo=panel(2.48,2.48,new THREE.MeshBasicMaterial({color:0xffffff,side:THREE.DoubleSide}));photo.position.z=.166;photo.visible=false;plateGroup.add(photo);addHit(photo,()=> 'Uploaded image · resized RGB model input');
    // Vertical score ruler and four independently animated class columns.
    const graph=new THREE.Group();graph.position.set(1.39,.24,.51);stand.add(graph);
    const chartBack=box(1.50,1.94,.07,mat(0x263f32,.3,.58),.055);chartBack.position.set(0,.98,-.33);graph.add(chartBack);
    for(let k=0;k<=4;k++){
      const y=.03+k*.46;graph.add(line3([[-.70,y,-.277],[.70,y,-.277]],0x91b49a,.30));
    }
    const chartBase=box(1.5,.07,.56,mat(0x365344,.3,.4),.03);chartBase.position.set(0,.04,0);graph.add(chartBase);
    const bars=[];
    for(let j=0;j<4;j++){
      const material=mat(palette[j],.04,.42),bar=box(.24,1,.29,material,.045);
      bar.position.set(-.54+j*.36,.083,.08);bar.scale.y=.025;bar.userData.value=null;bar.userData.goal=.025;bars.push(bar);graph.add(bar);
      addHit(bar,()=>NAMES[arch]+' · '+LABELS[CLASSES[j]]+': '+(bar.userData.value===null?'awaiting prediction':(bar.userData.value*100).toFixed(1)+'%'));
      const led=box(.13,.026,.13,new THREE.MeshStandardMaterial({color:palette[j],emissive:palette[j],emissiveIntensity:.1,roughness:.55}),.012);led.position.set(-.54+j*.36,.09,.43);graph.add(led);
    }
    const label=tag(NAMES[arch],'Awaiting specimen',arch);label.position.set(0,3.49,-.1);group.add(label);
    const architecture=buildArchitecture(group,arch,accent);
    groups.push({arch,group,stand,sample,photo,scale,bars,label,architecture});
  }
  const tip=document.getElementById('scene-tip'),raycaster=new THREE.Raycaster(),mouse=new THREE.Vector2();
  let focus='both',mode='specimen',currentImage=null,currentPredictions=[],showHeat=false,move=null,dirty=true,frameId=0,last=0,visible=true,disposed=false;
  function isVisible(obj){for(let o=obj;o;o=o.parent)if(!o.visible)return false;return true;}
  function hit(e){
    const bounds=renderer.domElement.getBoundingClientRect();mouse.set((e.clientX-bounds.left)/bounds.width*2-1,-(e.clientY-bounds.top)/bounds.height*2+1);
    raycaster.setFromCamera(mouse,camera);
    const h=raycaster.intersectObjects(hits.filter(isVisible),false)[0],message=h?.object.userData.tip;
    tip.textContent=message?message():'';renderer.domElement.style.cursor=message?'help':'grab';dirty=true;
  }
  renderer.domElement.addEventListener('pointermove',hit);renderer.domElement.addEventListener('pointerdown',hit);renderer.domElement.addEventListener('pointerleave',()=>{tip.textContent='';renderer.domElement.style.cursor='grab';});
  function cameraGoal(nextFocus=focus){
    const aspect=camera.aspect || 1;
    const dist=nextFocus==='both'?Math.max(12.1,18.4/Math.max(.70,aspect)):8.0;
    const target=new THREE.Vector3(nextFocus==='both'?0:groups.find(g=>g.arch===nextFocus).group.position.x,1.46,0);
    const direction=new THREE.Vector3(nextFocus==='both'?(aspect<1.1?.12:.23):.16,.34,1).normalize();
    return {position:target.clone().addScaledVector(direction,dist),target};
  }
  function transition(position,target,instant=false){
    move={from:camera.position.clone(),to:position.clone(),startTarget:controls.target.clone(),target:target.clone(),elapsed:0,duration:reduceMotion||instant?0:.62};dirty=true;
    if(!move.duration){camera.position.copy(position);controls.target.copy(target);controls.update();move=null;}
  }
  function frame(now){
    if(disposed)return;frameId=requestAnimationFrame(frame);
    const dt=Math.min(.045,(now-(last||now))/1000);last=now;
    if(!visible||document.hidden)return;
    let animated=false;
    if(move){
      move.elapsed+=dt;const t=Math.min(1,move.elapsed/move.duration),v=1-Math.pow(1-t,3);
      camera.position.lerpVectors(move.from,move.to,v);controls.target.lerpVectors(move.startTarget,move.target,v);camera.lookAt(controls.target);animated=true;
      if(t>=1)move=null;
    }
    groups.forEach(g=>g.bars.forEach(bar=>{
      const goal=bar.userData.goal,delta=goal-bar.scale.y;
      if(Math.abs(delta)>.002){bar.scale.y+=delta*(reduceMotion?1:Math.min(1,dt*9));bar.position.y=.07+bar.scale.y*.5;animated=true;}
      else if(delta!==0){bar.scale.y=goal;bar.position.y=.07+goal*.5;animated=true;}
    }));
    const changed=controls.update();
    if(dirty||animated||changed){renderer.render(scene,camera);labels.render(scene,camera);dirty=false;}
  }
  controls.addEventListener('change',()=>{dirty=true;});controls.addEventListener('start',()=>{move=null;});
  const intersection=new IntersectionObserver(entries=>{visible=entries[0]?.isIntersecting??true;if(visible)dirty=true;});intersection.observe(container);
  const onVisibility=()=>{dirty=true;last=0;};document.addEventListener('visibilitychange',onVisibility);
  function resize(){
    const w=container.clientWidth,h=container.clientHeight;if(!w||!h)return;
    const before=camera.aspect;camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false);labels.setSize(w,h);
    if(Math.abs(before-camera.aspect)>.35||!last){const goal=cameraGoal();transition(goal.position,goal.target,true);}
    dirty=true;
  }
  const observer=new ResizeObserver(resize);observer.observe(container);resize();const first=cameraGoal();transition(first.position,first.target,true);frameId=requestAnimationFrame(frame);
  function updateTextures(){
    groups.forEach((g,i)=>{
      const prediction=currentPredictions[i];g.sample.visible=!currentImage;g.scale.visible=!currentImage;g.photo.visible=!!currentImage;
      if(g.photo.material.map){g.photo.material.map.dispose();g.photo.material.map=null;}
      if(currentImage){g.photo.material.map=colorTexture(heatCanvas(currentImage,showHeat?prediction?.heatmap:null));g.photo.material.needsUpdate=true;}
      const detail=g.label.element.querySelector('span');detail.textContent=mode==='architecture'?'Schematic architecture':prediction?`${LABELS[prediction.predicted]} · ${(100*prediction.confidence).toFixed(1)}%`:currentImage?'Specimen loaded':'Awaiting specimen';
      g.bars.forEach((bar,j)=>{const v=prediction?.probabilities[CLASSES[j]]??null;bar.userData.value=v;bar.userData.goal=v===null?.025:Math.max(.025,1.83*v);});
    });dirty=true;
  }
  function set(image,predictions=[]){
    currentImage=image;currentPredictions=predictions;if(!predictions.some(m=>m.heatmap))showHeat=false;updateTextures();
  }
  function setHeatmap(enabled){showHeat=enabled&&currentPredictions.some(m=>m.heatmap);updateTextures();}
  function setMode(next){mode=next;groups.forEach(g=>{g.stand.visible=next==='specimen';g.architecture.root.visible=next==='architecture';});tip.textContent='';updateTextures();}
  function setFocus(next){focus=next;const goal=cameraGoal(next);transition(goal.position,goal.target);dirty=true;}
  function reset(){const goal=cameraGoal();transition(goal.position,goal.target);}
  function rotate(deg){const offset=camera.position.clone().sub(controls.target);offset.applyAxisAngle(new THREE.Vector3(0,1,0),THREE.MathUtils.degToRad(deg));transition(controls.target.clone().add(offset),controls.target);}
  function zoom(factor){const offset=camera.position.clone().sub(controls.target);offset.setLength(THREE.MathUtils.clamp(offset.length()*factor,controls.minDistance,controls.maxDistance));transition(controls.target.clone().add(offset),controls.target);}
  return {set,setMode,setFocus,setHeatmap,reset,rotate,zoom,resize,dispose(){disposed=true;cancelAnimationFrame(frameId);observer.disconnect();intersection.disconnect();document.removeEventListener('visibilitychange',onVisibility);controls.dispose();const geos=new Set(),materials=new Set(),textures=new Set([env.texture,contact,surface]);scene.traverse(o=>{if(o.geometry)geos.add(o.geometry);for(const m of Array.isArray(o.material)?o.material:o.material?[o.material]:[]){materials.add(m);if(m.map)textures.add(m.map);}});geos.forEach(g=>g.dispose());materials.forEach(m=>m.dispose());textures.forEach(t=>t.dispose());env.dispose();renderer.dispose();renderer.domElement.remove();labels.domElement.remove();}};
}
