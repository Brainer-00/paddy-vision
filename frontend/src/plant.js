import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { applyIcons } from './icons.js';

const fig = document.querySelector('#plant');
const v = (...xyz) => new T.Vector3(...xyz);
// One draw call for the grains, one for stems and one for folded leaf ribbons.
export function rice() {
  const root = new T.Group(),
    stems = [],
    blades = [],
    grains = [];
  let seed = 813;
  const random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
  function stalk(points, r) {
    const curve = new T.CatmullRomCurve3(points);
    stems.push(new T.TubeGeometry(curve, points.length * 3, r, 6, false));
    return curve;
  }
  function leaf(start, delta, bow, w, tilt) {
    const pos = [],
      colors = [],
      index = [];
    const normal = v(delta.y, -delta.x, 0).normalize();
    const tint = new T.Color().setHSL(0.215 + random() * 0.037, 0.56, 0.21 + random() * 0.09);
    const stripes = 20;
    for (let i = 0; i <= 60; i++) {
      const t = i / 60;
      const p = start
        .clone()
        .addScaledVector(delta, t)
        .addScaledVector(bow, 4 * t * (1 - t));
      const width = w * (0.23 + 0.77 * Math.sin(Math.PI * t) ** 0.7) * (1 - t ** 4);
      for (let j = 0; j <= stripes; j++) {
        const u = (2 * j) / stripes - 1,
          angle = tilt * t;
        const point = p.clone().addScaledVector(normal, width * u * Math.cos(angle));
        point.z += width * (u * Math.sin(angle) - Math.abs(u) * 0.38);
        pos.push(...point.toArray());
        const shade = tint.clone().multiplyScalar((0.52 + t) * (j === 10 ? 2.6 : j % 2 ? 1 : 0.76));
        colors.push(...shade.toArray());
        if (i && j) {
          const b = i * (stripes + 1) + j,
            a = b - stripes - 1;
          index.push(a - 1, b - 1, b, a - 1, b, a);
        }
      }
    }
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.Float32BufferAttribute(pos, 3));
    geo.setAttribute('color', new T.Float32BufferAttribute(colors, 3));
    geo.setIndex(index);
    geo.computeVertexNormals();
    blades.push(geo);
  }
  const base = v(-0.46, -3.65, 0);
  leaf(base, v(-2, 4.55, -0.46), v(0.55, 0.76, 0), 0.16, -1.8);
  leaf(base, v(2.93, 3.43, -0.8), v(-0.39, 0.96, 0.22), 0.17, 1.9);
  leaf(base, v(-0.63, 6.51, -0.55), v(0.57, 0.3, 0.34), 0.142, -1.4);
  leaf(base, v(3.22, 2.45, 0.6), v(-0.17, 0.98, 0.27), 0.154, -1.5);
  leaf(base, v(-2.34, 2.98, 0.43), v(0.44, 1.14, -0.1), 0.21, 1.6);
  leaf(base, v(0.83, 4.16, 1), v(-0.38, 0.3, 0.16), 0.17, 0.96);
  function ear(sign, height, scale, depth) {
    const coord = (x, y, z) => v(x * scale * sign, y * scale + height, z + depth);
    stalk([base, coord(-0.14, -1.55, 0), coord(0, 0, 0)], 0.032);
    const spine = stalk(
      [
        coord(0, 0, 0),
        coord(0.36, 1.04, 0),
        coord(1.17, 1.53, 0.06),
        coord(2, 1.3, 0.15),
        coord(2.54, 0.54, 0.22),
      ],
      0.017,
    );
    for (let i = 0; i < 17; i++) {
      const t = 0.08 + i * 0.055,
        start = spine.getPointAt(t),
        side = i % 2 ? -1 : 1;
      const len = scale * (1.22 - 0.63 * t) * (0.75 + random() * 0.45),
        dz = (random() - 0.5) * 0.96;
      const mid = start
        .clone()
        .add(v(sign * len * 0.52, len * (0.56 - t * 0.65 + side * 0.21), dz * 0.45));
      const end = start
        .clone()
        .add(v(sign * len * (0.72 - 0.39 * t), -len * (0.29 + t * 0.64 - side * 0.24), dz));
      const branch = stalk([start, mid, end], 0.009);
      for (let j = 0; j < 10; j++) {
        const u = 0.15 + j * 0.092,
          p = branch.getPointAt(u),
          q = branch.getTangentAt(u);
        q.x += sign * (j % 2 ? -0.62 : 0.51);
        q.z += (random() - 0.5) * 1.3;
        q.y -= 0.37;
        q.normalize();
        const length = scale * (0.18 + random() * 0.09);
        const obj = new T.Object3D();
        obj.position.copy(p).addScaledVector(q, length * 0.43);
        obj.quaternion.setFromUnitVectors(v(0, 1, 0), q);
        obj.scale.set(length * 0.185, length * 0.55, length * 0.148);
        obj.updateMatrix();
        grains.push([
          obj.matrix,
          new T.Color().setHSL(0.097 + random() * 0.038, 0.58 + random() * 0.22, 0.42 + random() * 0.3),
        ]);
      }
    }
  }
  ear(1, 0.84, 0.92, 0);
  ear(-1, 0.06, 0.73, -0.38);
  const seedGeo = new T.SphereGeometry(1, 14, 12),
    points = seedGeo.attributes.position;
  for (let i = 0; i < points.count; i++) {
    const y = points.getY(i),
      s = 1 - 0.24 * y * y + 0.046 * Math.cos(7 * Math.atan2(points.getX(i), points.getZ(i)));
    points.setXYZ(i, points.getX(i) * s, y, points.getZ(i) * s);
  }
  seedGeo.computeVertexNormals();
  const batch = new T.InstancedMesh(
    seedGeo,
    new T.MeshStandardMaterial({ roughness: 0.53 }),
    grains.length,
  );
  grains.forEach(([m, c], i) => {
    batch.setMatrixAt(i, m);
    batch.setColorAt(i, c);
  });
  root.add(
    batch,
    new T.Mesh(mergeGeometries(stems), new T.MeshStandardMaterial({ color: 0xa9a653 })),
    new T.Mesh(
      mergeGeometries(blades),
      new T.MeshStandardMaterial({ vertexColors: true, side: T.DoubleSide }),
    ),
  );
  return root;
}
function mount() {
  const renderer = new T.WebGLRenderer({ alpha: true, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.7));
  const scene = new T.Scene(),
    camera = new T.OrthographicCamera(-3.4, 3.4, 3.4, -3.4, 0.1, 30);
  camera.position.z = 9;
  const model = rice();
  model.position.y = 0.34;
  const sun = new T.DirectionalLight(0xffedc8, 2.25);
  sun.position.set(-3, 5, 3);
  const rim = new T.DirectionalLight(0xffedb0, 2.3);
  rim.position.set(1, 3, -2);
  scene.add(model, sun, rim, new T.HemisphereLight(0xfffbe9, 0x567764, 1.54));
  const canvas = renderer.domElement;
  fig.prepend(canvas);
  fig.classList.add('ready');
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  let paused = reduced,
    x = 0,
    y = 0,
    spin = 0,
    detail = false,
    magnification = 0,
    drag = null,
    active = false,
    id,
    last = 0,
    time = 0;
  function frame(now) {
    id = 0;
    if (!active || document.hidden) return;
    const dt = Math.min(50, now - last);
    last = now;
    if (!paused) time += dt;
    const target =
      spin +
      (paused
        ? 0
        : x * 0.36 + Math.sin(time * 0.00054) * 0.075 + Math.min(1, scrollY / innerHeight) * 0.86);
    const ease = reduced ? 1 : 1 - Math.exp(-dt * 0.007);
    const goal = Number(detail);
    magnification += (goal - magnification) * ease;
    if (Math.abs(goal - magnification) < 0.001) magnification = goal;
    camera.zoom = 1 + 1.13 * magnification;
    camera.position.y = 1.77 * magnification;
    camera.position.x = 1.12 * magnification * Math.cos(model.rotation.y);
    camera.updateProjectionMatrix();
    model.rotation.y += (target - model.rotation.y) * ease;
    model.rotation.z = paused ? 0 : Math.sin(time * 0.0008) * 0.018;
    model.rotation.x += ((paused ? 0 : y * 0.16) - model.rotation.x) * ease;
    renderer.render(scene, camera);
    if (
      magnification !== goal ||
      !paused ||
      Math.abs(target - model.rotation.y) > 0.001 ||
      Math.abs(model.rotation.x) > 0.001
    )
      wake();
  }
  function wake() {
    if (!id) id = requestAnimationFrame(frame);
  }
  new IntersectionObserver(([e]) => {
    active = e.isIntersecting;
    wake();
  }).observe(fig);
  new ResizeObserver(() => {
    renderer.setSize(fig.clientWidth, fig.clientHeight, false);
    wake();
  }).observe(fig);
  document.addEventListener('visibilitychange', wake);
  canvas.onpointerdown = (e) => {
    drag = e.clientX;
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onlostpointercapture = () => (drag = null);
  canvas.onpointermove = (e) => {
    if (drag !== null) {
      spin += (e.clientX - drag) * 0.009;
      drag = e.clientX;
      wake();
    } else {
      x = e.offsetX / fig.clientWidth - 0.5;
      y = e.offsetY / fig.clientHeight - 0.5;
    }
  };
  canvas.onpointerleave = () => {
    x = y = 0;
  };
  document.querySelector('#turn').onclick = () => {
    spin += Math.PI / 2;
    wake();
  };
  const macro = document.querySelector('#macro');
  macro.onclick = () => {
    detail = !detail;
    macro.title = detail ? 'Show whole plant' : 'Inspect rice grains';
    macro.setAttribute('aria-label', macro.title);
    macro.setAttribute('aria-pressed', String(detail));
    macro.innerHTML = detail ? '<i data-lucide="zoom-out"></i>' : '<i data-lucide="zoom-in"></i>';
    fig.classList.toggle('closeup', detail);
    fig.querySelector('figcaption span').textContent = detail ? 'Rice grains' : 'Oryza sativa';
    applyIcons();
    wake();
  };
  const pause = document.querySelector('#pause');
  function sync() {
    pause.innerHTML = paused ? '<i data-lucide="play"></i>' : '<i data-lucide="pause"></i>';
    pause.title = paused ? 'Play motion' : 'Pause motion';
    pause.setAttribute('aria-label', pause.title);
    applyIcons();
  }
  pause.onclick = () => {
    paused = !paused;
    sync();
    wake();
  };
  sync();
}
if (fig) {
  try {
    mount();
  } catch {
    fig.querySelector('figcaption').hidden = true;
    fig.querySelector('.pin').hidden = true;
  }
}
