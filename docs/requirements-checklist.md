# Assignment completeness checklist

Source: instructor's *Research Paper Comparison with a Deployed AI Model and
a 3D Web Frontend* (3-page assignment). Both papers were approved by the
instructor, as confirmed by the student; the extra IEEE journal, open-access
and 2024–2026 filters also hold.

| Task and points | Evidence | Status |
|---|---|---|
| 1–2. Approved papers on same problem; methods, motivation, original datasets/metrics, costs, strengths & limitations (20) | [Paper comparison](papers.md), [model math](mathematics.md), [critical comparison](final-results.md) | Complete |
| 3. Both paper-derived models, same data/preprocessing/metrics, accuracy, timing, size, compare to paper claims (20) | [Protocol](protocol.md), [training](../training/train.py), [results](../results/benchmark-v2/README.md), [audit](../deployment/audit.py) | Complete; frozen benchmark audited |
| 4. Hub model(s), public Space, API returning both outputs, no secrets (20) | [API](../deployment/api.py), [release validation](../deployment/release.py), [deployment guide](deployment.md) | Local real-model validation; publication and live URL pending |
| 5. Interactive Three.js scene, live API input/output, loading/errors, metrics, rotate/zoom/hover (20) | [Frontend](../frontend/), [design](frontend-design.md), [tests](../deployment_tests/) | Implemented and locally tested; public Space validation pending |
| 6a. Documentation/code quality and 6–10 page PDF report (10) | README, [report draft](report.md), [credits](credits.md) | Technical content ready; final PDF awaits public links |
| 6b. 2–3 minute demo video and 10-minute slides (10) | [Presentation/demo plan](report-outline.md) | Pending live demo, final slides and recording |

The optional creative 3D bonus (up to five points) is subject to instructor
judgment. No grade or perfect generalization is promised.

The [final local validation](final-validation.md) confirms the implementation
and sample predictions. Local success is not a public deployment.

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

## Walkthrough for the class

1. Open **Papers** to compare the motivation, architecture, source images, evaluation, costs, strengths and limitations of the two approved studies. Explain why their accuracy figures cannot be directly ranked.
2. Open **Models & math**. Chapters 4 and 5 show the different network paths. Chapter 6 defines the training objective, and chapters 7 and 10 explain the measurements and uncertainty.
3. In **Results**, switch between accuracy, macro F1, latency and size. Inspect epoch 20 and epoch 23 on the validation chart, then select brown spot in each confusion matrix. Explain the differences from the papers.
4. In **Live lab**, check readiness. Use Architecture to walk through the four stages. Upload a rice leaf, run both classifiers, compare their live scores and toggle the Grad-CAM overlay. Use the API docs to demonstrate an independent multipart request.
5. Repeat the live checks on the published Space before submission. Local tests cannot establish public availability.

For a code walkthrough start with `paddy/models.py`, `paddy/preprocessing.py` and
`paddy/inference.py`. The request enters `deployment/api.py` and runs both
predictors through `deployment/service.py`. The Space staging script excludes
offline experiment code, datasets, tests and private archives.
