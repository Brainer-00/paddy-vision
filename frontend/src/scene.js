import { rice } from './plant.js';
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { CLASSES, LABELS, NAMES } from './contract.js';

const palette = [0xb88768, 0x86c69a, 0xb1a5d9, 0xe3bd73];
const accents = [0x86e9b3, 0xf6c375];
const archs = ['resnet50', 'dbla'];
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const colorTexture = (canvas) => {
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
};
const mat = (color, metalness = 0.05, roughness = 0.65) =>
  new THREE.MeshStandardMaterial({ color, metalness, roughness });

function box(w, h, d, material, r = 0.06) {
  const mesh = new THREE.Mesh(
    new RoundedBoxGeometry(w, h, d, 3, Math.min(r, w / 2, h / 2, d / 2)),
    material,
  );
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}
function panel(w, h, material) {
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(w, h), material);
  mesh.receiveShadow = true;
  return mesh;
}
function tag(main, sub, arch, kind = 'model') {
  const div = document.createElement('div');
  div.className = (kind === 'model' ? 'model-label' : 'arch-label') + ' ' + arch;
  if (kind === 'model') {
    const strong = document.createElement('strong');
    strong.textContent = main;
    const detail = document.createElement('span');
    detail.textContent = sub;
    div.append(strong, detail);
  } else div.textContent = main;
  return new CSS2DObject(div);
}
function line3(points, color, opacity = 1) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points.map((p) => new THREE.Vector3(...p)));
  return new THREE.Line(
    geometry,
    new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity }),
  );
}
function tube(points, color, r = 0.022) {
  const curve = new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p)));
  return new THREE.Mesh(
    new THREE.TubeGeometry(curve, 24, r, 5, false),
    new THREE.MeshStandardMaterial({
      color,
      emissive: color,
      emissiveIntensity: 0.12,
      roughness: 0.42,
      metalness: 0.15,
    }),
  );
}
const HEAT_STOPS = [
  [0, [54, 43, 99]],
  [0.35, [134, 76, 160]],
  [0.68, [238, 94, 70]],
  [1, [253, 215, 104]],
];
function heatColor(v) {
  for (let i = 1; i < HEAT_STOPS.length; i++) {
    if (v <= HEAT_STOPS[i][0]) {
      const [a, c] = HEAT_STOPS[i - 1],
        [b, d] = HEAT_STOPS[i],
        p = (v - a) / (b - a);
      return c.map((n, j) => Math.round(n + (d[j] - n) * p));
    }
  }
  return HEAT_STOPS.at(-1)[1];
}
export function heatCanvas(image, heat, size = 448) {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  // The model sees a square resize; the displayed overlay shares these coordinates.
  ctx.drawImage(image, 0, 0, size, size);
  if (heat) {
    const h = document.createElement('canvas');
    h.width = heat[0].length;
    h.height = heat.length;
    const hc = h.getContext('2d'),
      im = hc.createImageData(h.width, h.height);
    heat.flat().forEach((v, i) => {
      const c = heatColor(v);
      im.data[i * 4] = c[0];
      im.data[i * 4 + 1] = c[1];
      im.data[i * 4 + 2] = c[2];
      im.data[i * 4 + 3] = Math.round(186 * Math.pow(v, 0.76));
    });
    hc.putImageData(im, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(h, 0, 0, size, size);
  }
  return canvas;
}

function shadowTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(64, 64, 1, 64, 64, 63);
  grad.addColorStop(0, 'rgba(0,0,0,0.62)');
  grad.addColorStop(0.56, 'rgba(0,0,0,0.21)');
  grad.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

export function createScene(container) {
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
      alpha: false,
    });
  } catch {
    document.getElementById('scene-fallback').hidden = false;
    return null;
  }
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.65));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.15;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.domElement.setAttribute(
    'aria-label',
    'Interactive Three.js scene of the two model specimens and class score bars',
  );
  renderer.domElement.setAttribute('role', 'img');
  container.prepend(renderer.domElement);
  const labels = new CSS2DRenderer();
  labels.domElement.className = 'three-label-layer';
  container.append(labels.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x091915);
  scene.fog = new THREE.Fog(0x091915, 17, 33);
  const pmrem = new THREE.PMREMGenerator(renderer),
    room = new RoomEnvironment();
  const env = pmrem.fromScene(room, 0.07);
  scene.environment = env.texture;
  scene.environmentIntensity = 0.56;
  room.dispose();
  pmrem.dispose();
  const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 60),
    controls = new OrbitControls(camera, renderer.domElement);
  controls.enableZoom = false;
  controls.enableDamping = !reduceMotion;
  controls.dampingFactor = 0.075;
  controls.enablePan = false;
  controls.minDistance = 5.0;
  controls.maxDistance = 36;
  controls.minPolarAngle = 0.24;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.rotateSpeed = 0.62;
  controls.zoomSpeed = 0.78;
  scene.add(new THREE.HemisphereLight(0xdcebd4, 0x1b3527, 1.55));
  const key = new THREE.DirectionalLight(0xffedcc, 2.35);
  key.position.set(-4, 8, 5);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  key.shadow.camera.left = -9;
  key.shadow.camera.right = 9;
  key.shadow.camera.top = 7;
  key.shadow.camera.bottom = -7;
  key.shadow.normalBias = 0.035;
  key.shadow.bias = -0.0002;
  scene.add(key);
  const edgeLight = new THREE.DirectionalLight(0xb2e1c6, 1.8);
  edgeLight.position.set(3, 6, -6);
  scene.add(edgeLight);
  const soft = new THREE.DirectionalLight(0xe8f1e7, 0.3);
  soft.position.set(1, 1, 7);
  scene.add(soft);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(80, 80), mat(0x081714, 0, 0.96));
  floor.rotation.x = -Math.PI / 2;
  floor.position.y = -0.25;
  floor.receiveShadow = true;
  scene.add(floor);
  const grid = new THREE.GridHelper(24, 48, 0x385a43, 0x284332);
  grid.material.transparent = true;
  grid.material.opacity = 0.16;
  grid.position.y = -0.245;
  scene.add(grid);
  const contact = shadowTexture(),
    specimen = rice();
  const baseMat = mat(0x122924, 0.51, 0.32),
    screenMat = mat(0x17312b, 0.36, 0.47);
  const disc = new THREE.CylinderGeometry(1, 1, 1, 96);
  function podium(parent, material, r, y, h) {
    const m = new THREE.Mesh(disc, material);
    m.scale.set(r, h, r * 0.72);
    m.position.y = y;
    m.castShadow = m.receiveShadow = true;
    parent.add(m);
  }
  const groups = [],
    hits = [];
  function addHit(mesh, content) {
    mesh.userData.tip = content;
    hits.push(mesh);
  }
  function buildArchitecture(parent, arch, accent) {
    const root = new THREE.Group();
    root.visible = false;
    parent.add(root);
    const neutral = mat(0x547261, 0.2, 0.5),
      accentMat = mat(accent, 0.24, 0.44),
      dark = mat(0x294438, 0.2, 0.5),
      texts = [];
    const text = (value, position) => {
      const label = tag(value, '', arch, 'arch');
      label.position.set(...position);
      root.add(label);
      texts.push(label);
    };
    const decks = [];
    const stack = (x, y, z, n, color, width = 0.6) => {
      const geom = new RoundedBoxGeometry(width, 0.7, 0.11, 2, 0.035),
        mesh = new THREE.InstancedMesh(geom, color, n),
        matrix = new THREE.Matrix4();
      for (let i = 0; i < n; i++) {
        matrix.makeTranslation(x + i * 0.11, y, z - i * 0.045);
        mesh.setMatrixAt(i, matrix);
      }
      decks.push(mesh);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      root.add(mesh);
      return mesh;
    };
    const block = (x, y, z, w, h, d, material, description) => {
      const m = box(w, h, d, material, 0.07);
      m.position.set(x, y, z);
      root.add(m);
      addHit(m, () => description);
      return m;
    };
    if (arch === 'resnet50') {
      const s = stack(-1.62, 1.15, -0.05, 3, neutral, 0.52);
      addHit(s, () => 'Input and initial convolution · schematic');
      const a = stack(-0.82, 1.15, -0.05, 4, accentMat, 0.58);
      addHit(a, () => 'Residual blocks learn feature transformations');
      const b = stack(0.1, 1.15, -0.05, 4, neutral, 0.64);
      addHit(b, () => 'Deeper residual features');
      block(1.14, 1.15, -0.04, 0.5, 0.72, 0.3, dark, 'Flatten and dense classification head');
      block(1.78, 1.15, -0.04, 0.28, 0.58, 0.27, accentMat, 'Four-class softmax probabilities');
      for (const [x1, x2] of [
        [-1.35, -0.83],
        [-0.44, 0.1],
        [0.43, 0.88],
        [1.4, 1.62],
      ])
        root.add(
          tube(
            [
              [x1, 1.15, -0.08],
              [(x1 + x2) / 2, 1.15, -0.08],
              [x2, 1.15, -0.08],
            ],
            accent,
            0.018,
          ),
        );
      root.add(
        tube(
          [
            [-0.9, 1.48, -0.03],
            [-0.74, 1.96, -0.03],
            [0.35, 1.96, -0.03],
            [0.63, 1.48, -0.03],
          ],
          accent,
          0.025,
        ),
      );
      text('Residual skip connection', [0.0, 2.13, -0.02]);
      text('Feature extraction', [-0.71, 0.63, 0.36]);
      text('Dense / softmax', [1.43, 0.63, 0.3]);
    } else {
      const stem = stack(-1.65, 1.29, 0, 4, neutral, 0.47);
      addHit(stem, () => 'MobileNetV2 shared backbone');
      const shallow = stack(-0.57, 2.02, -0.04, 3, accentMat, 0.5);
      addHit(shallow, () => 'Shallow feature branch');
      const deep = stack(-0.57, 0.79, -0.04, 3, neutral, 0.55);
      addHit(deep, () => 'Deep feature branch');
      block(
        0.35,
        2.02,
        -0.04,
        0.44,
        0.49,
        0.28,
        accentMat,
        'Squeeze-and-excitation channel attention, shallow branch',
      );
      block(
        0.35,
        0.79,
        -0.04,
        0.44,
        0.49,
        0.28,
        accentMat,
        'Squeeze-and-excitation channel attention, deep branch',
      );
      block(1.12, 1.4, -0.04, 0.51, 0.68, 0.34, dark, 'Concatenation and dense classification');
      block(1.85, 1.4, -0.04, 0.25, 0.55, 0.27, accentMat, 'Four-class softmax probabilities');
      for (const y of [2.02, 0.79]) {
        root.add(
          tube(
            [
              [-1.36, 1.29, 0],
              [-1.02, y, 0],
              [-0.65, y, 0],
            ],
            accent,
            0.023,
          ),
        );
        root.add(
          tube(
            [
              [-0.27, y, 0],
              [0.01, y, 0],
              [0.13, y, 0],
            ],
            accent,
            0.018,
          ),
        );
        root.add(
          tube(
            [
              [0.57, y, 0],
              [0.86, 1.4, 0],
              [0.92, 1.4, 0],
            ],
            accent,
            0.021,
          ),
        );
      }
      root.add(
        tube(
          [
            [1.39, 1.4, 0],
            [1.64, 1.4, 0],
            [1.73, 1.4, 0],
          ],
          accent,
          0.018,
        ),
      );
      text('Shallow + SE', [0, 2.43, 0.05]);
      text('Deep + SE', [0, 0.42, 0.37]);
      text('Fusion', [1.16, 1.91, 0.2]);
      text('Softmax', [1.86, 1.03, 0.27]);
    }
    // The dots illustrate information flow. They never encode activation magnitudes.
    const flows = [];
    const bead = new THREE.SphereGeometry(0.047, 12, 8);
    const glow = new THREE.MeshBasicMaterial({ color: accent });
    for (const edge of root.children.filter((o) => o.geometry?.type === 'TubeGeometry')) {
      const dot = new THREE.Mesh(bead, glow);
      dot.visible = false;
      root.add(dot);
      flows.push({ dot, path: edge.geometry.parameters.path });
    }
    return { root, texts, flows, decks };
  }
  for (let i = 0; i < 2; i++) {
    const arch = archs[i],
      accent = accents[i],
      group = new THREE.Group();
    group.position.x = i ? 2.62 : -2.62;
    scene.add(group);
    const shadow = new THREE.Mesh(
      new THREE.PlaneGeometry(6.2, 5.0),
      new THREE.MeshBasicMaterial({ map: contact, transparent: true, depthWrite: false }),
    );
    shadow.rotation.x = -Math.PI / 2;
    shadow.position.y = -0.237;
    group.add(shadow);
    const light = new THREE.MeshBasicMaterial({ color: accent });
    podium(group, baseMat, 2.48, -0.09, 0.23);
    podium(group, light, 2.38, 0.05, 0.026);
    podium(group, screenMat, 2.33, 0.145, 0.16);
    for (const radius of [2.01, 2.23]) {
      const halo = new THREE.Mesh(new THREE.RingGeometry(radius - 0.01, radius, 96), light);
      halo.rotation.x = -Math.PI / 2;
      halo.scale.y = 0.72;
      halo.position.y = 0.23;
      group.add(halo);
    }
    const stand = new THREE.Group();
    group.add(stand);
    const plateGroup = new THREE.Group();
    plateGroup.position.set(-0.7, 1.78, -0.28);
    plateGroup.rotation.x = -0.24;
    stand.add(plateGroup);
    const sample = specimen.clone();
    sample.scale.setScalar(0.47);
    sample.position.set(-0.33, 1.96, 0);
    stand.add(sample);
    const mount = new THREE.Group();
    plateGroup.add(mount);
    const rim = box(2.64, 2.64, 0.075, light, 0.05);
    mount.add(rim);
    const bezel = box(2.6, 2.6, 0.08, baseMat, 0.04);
    bezel.position.z = 0.047;
    mount.add(bezel);
    const photo = panel(
      2.48,
      2.48,
      new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide }),
    );
    photo.position.z = 0.166;
    mount.visible = false;
    mount.add(photo);
    addHit(photo, () => 'Uploaded image · resized RGB model input');
    // Vertical score ruler and four independently animated class columns.
    const graph = new THREE.Group();
    graph.position.set(1.39, 0.24, 0.24);
    stand.add(graph);
    const chartBack = box(
      1.5,
      1.94,
      0.07,
      new THREE.MeshStandardMaterial({ color: 0x27493e, transparent: true, opacity: 0.42 }),
      0.055,
    );
    chartBack.position.set(0, 0.98, -0.33);
    graph.add(chartBack);
    addHit(chartBack, () => 'Class probabilities · left to right: spot, healthy, blast, tungro');
    for (let k = 0; k <= 4; k++) {
      const y = 0.03 + k * 0.46;
      graph.add(
        line3(
          [
            [-0.7, y, -0.277],
            [0.7, y, -0.277],
          ],
          0x91b49a,
          0.3,
        ),
      );
    }
    const chartBase = box(1.5, 0.07, 0.56, mat(0x365344, 0.3, 0.4), 0.03);
    chartBase.position.set(0, 0.04, 0);
    graph.add(chartBase);
    const bars = [];
    for (let j = 0; j < 4; j++) {
      const material = mat(palette[j], 0.04, 0.42),
        bar = box(0.24, 1, 0.29, material, 0.045);
      bar.position.set(-0.54 + j * 0.36, 0.083, 0.08);
      bar.scale.y = 0.025;
      bar.userData.value = null;
      bar.userData.goal = 0.025;
      bars.push(bar);
      graph.add(bar);
      addHit(
        bar,
        () =>
          NAMES[arch] +
          ' · ' +
          LABELS[CLASSES[j]] +
          ': ' +
          (bar.userData.value === null
            ? 'awaiting prediction'
            : (bar.userData.value * 100).toFixed(1) + '%'),
      );
      const led = box(
        0.13,
        0.026,
        0.13,
        new THREE.MeshStandardMaterial({
          color: palette[j],
          emissive: palette[j],
          emissiveIntensity: 0.1,
          roughness: 0.55,
        }),
        0.012,
      );
      led.position.set(-0.54 + j * 0.36, 0.09, 0.43);
      graph.add(led);
    }
    const label = tag(NAMES[arch], 'Awaiting specimen', arch);
    label.position.set(0, 3.87, -0.1);
    group.add(label);
    const architecture = buildArchitecture(group, arch, accent);
    groups.push({ arch, group, stand, sample, photo, mount, bars, label, architecture });
  }
  const tip = document.getElementById('scene-tip'),
    raycaster = new THREE.Raycaster(),
    mouse = new THREE.Vector2();
  let flowEnd = 0;
  let focus = 'both',
    mode = 'specimen',
    currentImage = null,
    currentPredictions = [],
    showHeat = false,
    move = null,
    dirty = true,
    frameId = 0,
    last = 0,
    visible = true,
    disposed = false;
  function isVisible(obj) {
    for (let o = obj; o; o = o.parent) if (!o.visible) return false;
    return true;
  }
  function hit(e) {
    const bounds = renderer.domElement.getBoundingClientRect();
    mouse.set(
      ((e.clientX - bounds.left) / bounds.width) * 2 - 1,
      (-(e.clientY - bounds.top) / bounds.height) * 2 + 1,
    );
    raycaster.setFromCamera(mouse, camera);
    const h = raycaster.intersectObjects(hits.filter(isVisible), false)[0],
      message = h?.object.userData.tip;
    for (const g of groups)
      for (const bar of g.bars) {
        bar.material.emissive.setHex(h?.object === bar ? 0x53655a : 0);
      }
    tip.textContent = message ? message() : '';
    renderer.domElement.style.cursor = message ? 'help' : 'grab';
    dirty = true;
  }
  renderer.domElement.addEventListener('pointermove', hit);
  renderer.domElement.addEventListener('pointerdown', hit);
  renderer.domElement.addEventListener('pointerleave', () => {
    tip.textContent = '';
    for (const g of groups) for (const bar of g.bars) bar.material.emissive.setHex(0);
    dirty = true;
    renderer.domElement.style.cursor = 'grab';
  });
  function cameraGoal(nextFocus = focus) {
    const aspect = camera.aspect || 1;
    const dist =
      nextFocus === 'both'
        ? Math.max(12.1, 18.4 / Math.max(0.58, aspect))
        : Math.max(10.1, 9.8 / aspect);
    const target = new THREE.Vector3(
      nextFocus === 'both' ? 0 : groups.find((g) => g.arch === nextFocus).group.position.x,
      1.75,
      0,
    );
    const direction = new THREE.Vector3(
      nextFocus === 'both' ? (aspect < 1.1 ? 0.12 : 0.23) : 0.16,
      0.34,
      1,
    ).normalize();
    return { position: target.clone().addScaledVector(direction, dist), target };
  }
  function transition(position, target, instant = false) {
    move = {
      from: camera.position.clone(),
      to: position.clone(),
      startTarget: controls.target.clone(),
      target: target.clone(),
      elapsed: 0,
      duration: reduceMotion || instant ? 0 : 0.62,
    };
    dirty = true;
    if (!move.duration) {
      camera.position.copy(position);
      controls.target.copy(target);
      controls.update();
      move = null;
    }
  }
  function frame(now) {
    if (disposed) return;
    frameId = requestAnimationFrame(frame);
    const dt = Math.min(0.045, (now - (last || now)) / 1000);
    last = now;
    if (!visible || document.hidden) return;
    let animated = false;
    if (mode === 'architecture' && !reduceMotion && now < flowEnd) {
      // The current frame timestamp can precede a click in the same frame.
      const t = Math.max(0, 1 - (flowEnd - now) / 3600);
      for (const g of groups)
        for (const { dot, path } of g.architecture.flows) {
          path.getPointAt((t * 3) % 1, dot.position);
          dot.position.z += 0.09;
          dot.visible = true;
        }
      animated = true;
    } else if (flowEnd) {
      for (const g of groups) for (const { dot } of g.architecture.flows) dot.visible = false;
      flowEnd = 0;
      animated = true;
    }
    if (move) {
      move.elapsed += dt;
      const t = Math.min(1, move.elapsed / move.duration),
        v = 1 - Math.pow(1 - t, 3);
      camera.position.lerpVectors(move.from, move.to, v);
      controls.target.lerpVectors(move.startTarget, move.target, v);
      camera.lookAt(controls.target);
      animated = true;
      if (t >= 1) move = null;
    }
    groups.forEach((g) =>
      g.bars.forEach((bar) => {
        const goal = bar.userData.goal,
          delta = goal - bar.scale.y;
        if (Math.abs(delta) > 0.002) {
          bar.scale.y += delta * (reduceMotion ? 1 : Math.min(1, dt * 9));
          bar.position.y = 0.07 + bar.scale.y * 0.5;
          animated = true;
        } else if (delta !== 0) {
          bar.scale.y = goal;
          bar.position.y = 0.07 + goal * 0.5;
          animated = true;
        }
      }),
    );
    for (const g of groups) {
      const target = mode === 'architecture' ? g.architecture.root : g.stand;
      if (target.userData.entry < 1) {
        target.userData.entry = Math.min(1, target.userData.entry + dt * 1.72);
        const distance = (1 - target.userData.entry) ** 3;
        target.position.y = -0.22 * distance;
        target.rotation.y = (g.arch === 'dbla' ? 1 : -1) * distance * 0.4;
        for (const [i, deck] of g.architecture.decks.entries())
          deck.position.z = (i + 1) * distance * 0.32;
        animated = true;
      }
      if (!dirty && !animated) continue;
      const focused = focus === g.arch || focus === 'both';
      g.label.element.style.visibility = focused ? 'visible' : 'hidden';
      for (const label of g.architecture.texts)
        label.element.style.visibility = focused ? 'visible' : 'hidden';
    }
    const changed = controls.update();
    if (dirty || animated || changed) {
      renderer.render(scene, camera);
      labels.render(scene, camera);
      dirty = false;
    }
  }
  controls.addEventListener('change', () => {
    dirty = true;
  });
  controls.addEventListener('start', () => {
    move = null;
  });
  const intersection = new IntersectionObserver((entries) => {
    visible = entries[0]?.isIntersecting ?? true;
    if (visible) dirty = true;
  });
  intersection.observe(container);
  const onVisibility = () => {
    dirty = true;
    last = 0;
  };
  document.addEventListener('visibilitychange', onVisibility);
  function resize() {
    const w = container.clientWidth,
      h = container.clientHeight;
    if (!w || !h) return;
    const before = camera.aspect;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
    labels.setSize(w, h);
    if (Math.abs(before - camera.aspect) > 0.35 || !last) {
      const goal = cameraGoal();
      transition(goal.position, goal.target, true);
    }
    dirty = true;
  }
  const observer = new ResizeObserver(resize);
  observer.observe(container);
  resize();
  const first = cameraGoal();
  transition(first.position, first.target, true);
  frameId = requestAnimationFrame(frame);
  function updateTextures(refresh = true) {
    groups.forEach((g, i) => {
      const prediction = currentPredictions[i];
      g.sample.visible = !currentImage;
      g.mount.visible = !!currentImage;
      if (refresh && g.photo.material.map) {
        g.photo.material.map.dispose();
        g.photo.material.map = null;
      }
      if (refresh && currentImage) {
        g.photo.material.map = colorTexture(
          heatCanvas(currentImage, showHeat ? prediction?.heatmap : null),
        );
        g.photo.material.needsUpdate = true;
      }
      const detail = g.label.element.querySelector('span');
      detail.textContent =
        mode === 'architecture'
          ? 'Schematic architecture'
          : prediction
            ? `${LABELS[prediction.predicted]} · ${(100 * prediction.confidence).toFixed(1)}%`
            : currentImage
              ? 'Specimen loaded'
              : 'Awaiting specimen';
      g.bars.forEach((bar, j) => {
        const v = prediction?.probabilities[CLASSES[j]] ?? null;
        bar.userData.value = v;
        bar.userData.goal = v === null ? 0.025 : Math.max(0.025, 1.83 * v);
      });
    });
    dirty = true;
  }
  function set(image, predictions = [], heat = false) {
    currentImage = image;
    currentPredictions = predictions;
    showHeat = heat && predictions.some((m) => m.heatmap);
    updateTextures();
  }
  function setHeatmap(enabled) {
    const next = enabled && currentPredictions.some((m) => m.heatmap);
    if (showHeat === next) return;
    showHeat = next;
    updateTextures();
  }
  function setMode(next) {
    if (next === 'architecture' && !reduceMotion) flowEnd = performance.now() + 3600;
    if (mode === next) return;
    mode = next;
    groups.forEach((g) => {
      g.stand.visible = next === 'specimen';
      g.architecture.root.visible = next === 'architecture';
      if (!reduceMotion) (g.stand.visible ? g.stand : g.architecture.root).userData.entry = 0;
    });
    tip.textContent = '';
    updateTextures(false);
  }
  function setFocus(next) {
    if (mode === 'architecture' && !reduceMotion) flowEnd = performance.now() + 3600;
    focus = next;
    const goal = cameraGoal(next);
    transition(goal.position, goal.target);
    dirty = true;
  }
  function reset() {
    const goal = cameraGoal();
    transition(goal.position, goal.target);
  }
  function rotate(deg) {
    const offset = camera.position.clone().sub(controls.target);
    offset.applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(deg));
    transition(controls.target.clone().add(offset), controls.target);
  }
  function zoom(factor) {
    const offset = camera.position.clone().sub(controls.target);
    offset.setLength(
      THREE.MathUtils.clamp(offset.length() * factor, controls.minDistance, controls.maxDistance),
    );
    transition(controls.target.clone().add(offset), controls.target);
  }
  return {
    set,
    setMode,
    setFocus,
    setHeatmap,
    reset,
    rotate,
    zoom,
    resize,
    dispose() {
      disposed = true;
      cancelAnimationFrame(frameId);
      observer.disconnect();
      intersection.disconnect();
      document.removeEventListener('visibilitychange', onVisibility);
      controls.dispose();
      const geos = new Set(),
        materials = new Set(),
        textures = new Set([env.texture, contact]);
      scene.traverse((o) => {
        if (o.geometry) geos.add(o.geometry);
        for (const m of Array.isArray(o.material) ? o.material : o.material ? [o.material] : []) {
          materials.add(m);
          if (m.map) textures.add(m.map);
        }
      });
      geos.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      textures.forEach((t) => t.dispose());
      env.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      labels.domElement.remove();
    },
  };
}
