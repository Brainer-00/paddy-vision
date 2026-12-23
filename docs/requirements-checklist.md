# Assignment completeness checklist

Source: instructor's *Research Paper Comparison with a Deployed AI Model and
a 3D Web Frontend* (3-page assignment). Both papers were approved by the
instructor, as confirmed by the student; the extra IEEE journal, open-access
and 2024–2026 filters also hold.

| Task and points | Evidence | Status |
|---|---|---|
| 1–2. Approved papers on same problem; methods, motivation, original datasets/metrics, costs, strengths & limitations (20) | [Paper comparison](papers.md), [model math](mathematics.md), [critical comparison](final-results.md) | Complete |
| 3. Both paper-derived models, same data/preprocessing/metrics, accuracy, timing, size, compare to paper claims (20) | [Protocol](protocol.md), [training](../paddy/train.py), [results](../results/benchmark-v2/README.md), [audit](../deployment/audit.py) | Complete; frozen benchmark audited |
| 4. Hub model(s), public Space, API returning both outputs, no secrets (20) | [API](../deployment/api.py), [release validation](../deployment/release.py), [deployment guide](deployment.md) | Local real-model validation; publication and live URL pending |
| 5. Interactive Three.js scene, live API input/output, loading/errors, metrics, rotate/zoom/hover (20) | [Frontend](../frontend/), [design](frontend-design.md), [tests](../deployment_tests/) | Implemented and locally tested; public Space validation pending |
| 6a. Documentation/code quality and 6–10 page PDF report (10) | README, [report draft](report.md), [credits](credits.md) | Technical content ready; final PDF awaits public links |
| 6b. 2–3 minute demo video and 10-minute slides (10) | [Presentation/demo plan](report-outline.md) | Pending live demo, final slides and recording |

The optional creative 3D bonus (up to five points) is subject to instructor
judgment. No grade or perfect generalization is promised.

## Final submission gates

- [x] Both approved IEEE papers and public reference implementations cited.
- [x] Proper mathematical formulation and project deviations documented.
- [x] Both trained on the same split; final metrics, costs and uncertainty recorded.
- [x] Private archive checksum and actual exported models independently audited.
- [x] User-facing UI and same-origin dual-model API implemented.
- [ ] Resolve dataset/public model release terms; authenticate Hugging Face account.
- [ ] Publish model artifacts to Hub and pin both revisions.
- [ ] Publish public Docker Space, check health, real inference, desktop/mobile and API errors.
- [ ] Record verified live URLs in README and final report.
- [ ] Render 6–10 page PDF, prepare final 10-minute slides, record 2–3 minute MP4.
- [ ] Every team member understands math, architecture, data, evidence and limitations.
- [ ] Submit code, public links, report, slides and recorded demo.
