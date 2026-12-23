# Frontend design and interaction

Paddy Vision's interface uses a restrained laboratory-inspired visual language: a warm paper background, evergreen instrument panel, light green for ResNet50 and muted brass for DBLA-MobileNetV2. The original vector rice-blade logo and favicon identify the project without implying endorsement by any third party.

## Interactive 3D

- The specimen view uses Three.js standard and physical materials, RoomEnvironment/PMREM lighting, rounded box geometry, shadows, a subtle floor grid and a custom rice-leaf mesh with narrow, tapered blades and parallel veins. The empty blade illustration is not a real dataset image and does not represent a diagnosis.
- Uploaded leaf images replace the illustrations, in square model-input coordinates; optional per-model Grad-CAM heatmaps overlay the true API maps. Class columns rise to the API's actual probabilities. Hover/touch a column for its exact score.
- The architecture view is an intentionally schematic, not-to-scale representation of residual feature extraction/skip connections and the MobileNetV2 shared backbone with shallow/deep attention branches and fusion. It is not a layer-by-layer activation trace.
- OrbitControls, camera focus presets, smooth rotation/zoom/reset, CSS2D labels, fullscreen controls and Raycaster interaction provide meaningful inspection. Visibility detection skips background rendering; reduced-motion settings disable camera easing. Text results are accessible without WebGL.
- No placeholder numerical predictions or performance metrics are used in production. Analysis is disabled until verified trained models are ready.

## Assets and credits

- [Three.js](https://threejs.org/) — 3D rendering, OrbitControls, CSS2DRenderer, RoomEnvironment, RoundedBoxGeometry (MIT).
- [Lucide](https://lucide.dev/) — consistent SVG interface icons (ISC).
- [Simple Icons](https://simpleicons.org/) — GitHub, IEEE, Hugging Face, TensorFlow and Three.js marks for attribution/navigation. Brand marks remain subject to their owners' trademark policies.
- [Manrope](https://fontsource.org/fonts/manrope) and [Instrument Serif](https://fontsource.org/fonts/instrument-serif) — self-hosted via Fontsource (SIL Open Font License).
- Rice specimen geometry, deterministic leaf surface texture, application branding and UI are original project assets. No training dataset photos, third-party stock imagery or synthetic research outputs are bundled.

## Validation

Run `npm ci && npm test && npm run build` in `frontend/`. With optional Playwright/Chromium installed, run `python -m deployment_tests.browser_smoke` from the root. It uses synthetic HTTP fixtures only in the test harness; the production frontend uses the real API. Test desktop/mobile widths, modes, focus, fullscreen, upload, live result rendering, heatmap toggling, camera controls, error, and clear/reset.

## Final trained-weight validation

The independently audited final v2 weights were staged locally and served
by FastAPI. Browser checks at 1440px and 390px used real held-out images and
the actual API with no intercepted responses. Prediction labels and confidence
vectors matched saved Colab evidence, Grad-CAM was rendered, scene controls
worked and the page showed the actual 96.37% / 90.56% benchmark. See
[the integration test](../deployment_tests/trained_release.py) and its
[recorded result](../results/benchmark-v2/integration.json). Public Space
testing remains a separate deployment gate.
