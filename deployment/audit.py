"""Independent post-training audit of the frozen primary experiment.

Checks archive receipt, inventory, source/data/config identity, complete histories,
all recorded held-out predictions and metrics. Optional full CPU replay compares
every test prediction from the exported inference-only models with Colab evidence.
No training, test-set tuning, or publishing is performed.
"""
import argparse
import csv
import io
import json
import math
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             log_loss, balanced_accuracy_score, roc_auc_score)
from paddy import CLASSES
from training.compare import cluster_bootstrap
from training.data import read_manifest
from training.evaluate import calibration, estimate_macs
from .release import ARCHS, file_sha, read_json, stage_bundle, write_json

ROOT = Path(__file__).resolve().parents[1]
FROZEN_REVISION = "8e34a6ea756197d773797dd819b48ff260478742"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(a, b, message, atol=1e-7):
    require(np.allclose(a, b, rtol=1e-6, atol=atol), message)


def audit(bundle, receipt, data_root, output, replay=False):
    bundle, output = Path(bundle), Path(output)
    receipt = read_json(receipt)
    require(receipt["file"] == bundle.name and receipt["bytes"] == bundle.stat().st_size
            and receipt["sha256"] == file_sha(bundle), "Outer receipt mismatch")
    config = read_json(ROOT/"configs/benchmark.json")
    with tempfile.TemporaryDirectory() as scratch, zipfile.ZipFile(bundle) as z:
        tmp = Path(scratch)
        release = stage_bundle(bundle, tmp/"release")
        require(release["source_revision"] == FROZEN_REVISION, "Wrong training revision")
        def j(name):
            return json.loads(z.read(name))
        def table(name):
            return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8"), newline="")))
        manifest = tmp/"manifest.csv"
        manifest.write_bytes(z.read("evidence/manifest.csv"))
        rows = read_manifest(data_root, manifest, verify=True)
        require(Counter(r["split"] for r in rows) == {"train":3856,"val":826,"test":826}, "Wrong split counts")
        test = [r for r in rows if r["split"] == "test"]
        preflight = j("evidence/preflight.json")
        require(preflight["gpu_operation_verified"], "Missing GPU confirmation")
        comp = j("evidence/comparison/comparison.json")
        require(comp["a"]["benchmark"] == comp["b"]["benchmark"], "Different benchmark environments")
        require(comp["a"]["benchmark"]["device"] == "CPU:0", "Incorrect timing device")
        summary = {"archive_sha256":receipt["sha256"],"archive_bytes":receipt["bytes"],
                   "source_revision":release["source_revision"],"manifest_sha256":release["manifest_sha256"],
                   "archive_members":len(z.namelist()),"split_counts":dict(Counter(r["split"] for r in rows)),
                   "test_groups":len({r["group"] for r in test}),"preflight":preflight,"models":{}}
        all_pred = []
        for i, arch in enumerate(ARCHS):
            print(f"Auditing {arch}", flush=True)
            prefix = f"evidence/{arch}/"
            m = j(prefix+"metrics.json")
            meta = j(f"models/{arch}/metadata.json")
            state = j(prefix+"training-state.json")
            require(m == comp["ab"[i]] and meta["config"] == m["config"] == config, "Config or comparison mismatch")
            require(meta["selection_metric"] == "val_cross_entropy" and meta["state_schema"] == 2, "Wrong checkpoint protocol")
            require(state["finished_phases"] == ["head","finetune"], "Missing training phase")
            hist = state["history"]
            for phase, cap in (("head",config["head_epochs"]),("finetune",config["fine_tune_epochs"])):
                h = [r for r in hist if r["phase"] == phase]
                require(0 < len(h) <= cap and [r["epoch"] for r in h] == list(range(len(h))), "Invalid epoch sequence")
                csv_history = table(prefix+phase+".csv")
                require(len(h) == len(csv_history), "Training CSV length mismatch")
                for row, saved in zip(h, csv_history):
                    require(row["phase"] == saved["phase"] and set(row) == set(saved), "Training CSV schema mismatch")
                    for k in set(row)-{"phase"}:
                        require(math.isfinite(float(row[k])), "Nonfinite history metric")
                        close(float(row[k]),float(saved[k]),"Training CSV differs")
                if len(h) < cap:
                    best_idx = min(range(len(h)),key=lambda n:h[n]["val_cross_entropy"])
                    require(len(h)-1-best_idx >= config["patience"], "Premature training stop")
            best = min(hist,key=lambda r:r["val_cross_entropy"])
            require(state["best"] == m["best_validation"] and best["phase"] == state["best"]["phase"]
                    and best["epoch"]+1 == state["best"]["epoch"], "Incorrect checkpoint selection")
            close(best["val_cross_entropy"],state["best"]["val_cross_entropy"],"Wrong best validation loss")
            close(sum(r["seconds"] for r in hist),m["training_seconds"],"Training time mismatch")
            pred = table(prefix+"predictions.csv")
            require([(p["path"],p["group"],p["true"]) for p in pred] ==
                    [(r["path"],r["group"],r["label"]) for r in test], "Test predictions differ from manifest")
            all_pred.append(pred)
            y = np.array([CLASSES.index(p["true"]) for p in pred])
            # The evaluation used float32 model outputs; preserve that dtype for log loss.
            probs = np.array([[float(p[c]) for c in CLASSES] for p in pred], dtype=np.float32)
            require(np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all(), "Invalid probabilities")
            close(probs.sum(axis=1), 1, "Probabilities do not sum to one", atol=1e-5)
            yh = probs.argmax(axis=1)
            require([CLASSES[n] for n in yh] == [p["predicted"] for p in pred], "Argmax mismatch")
            report = classification_report(y,yh,labels=list(range(4)),target_names=CLASSES,output_dict=True,zero_division=0)
            ece, bins = calibration(y,probs)
            metrics = {"accuracy":accuracy_score(y,yh),"balanced_accuracy":balanced_accuracy_score(y,yh),
                       "macro_f1":report["macro avg"]["f1-score"],"macro_precision":report["macro avg"]["precision"],
                       "macro_recall":report["macro avg"]["recall"],"log_loss":log_loss(y,probs,labels=list(range(4))),
                       "macro_ovr_auc":roc_auc_score(y,probs,multi_class="ovr",average="macro"),
                       "multiclass_brier":np.mean(np.sum((probs-np.eye(4)[y])**2,axis=1)),"ece_15_bins":ece}
            for key,value in metrics.items():
                close(value,m[key],f"{arch} {key} mismatch",atol=2e-6)
            require(np.array_equal(confusion_matrix(y,yh,labels=list(range(4))),m["confusion_matrix"]), "Confusion matrix mismatch")
            for label,r in report.items():
                if isinstance(r,dict):
                    for key,v in r.items():close(v,m["class_report"][label][key],"Class report mismatch")
            require(len(bins)==len(m["calibration_bins"]), "Calibration bins absent")
            for a,b in zip(bins,m["calibration_bins"]):
                for key,v in a.items():
                    if v is None:require(b[key] is None,"Calibration bin mismatch")
                    else:close(v,b[key],"Calibration bin mismatch")
            times = np.asarray(m["latency_ms"]["samples"])
            require(len(times)==m["latency_ms"]["repeats"]==50 and np.isfinite(times).all() and (times>0).all(),"Invalid timing samples")
            close(np.median(times),m["latency_ms"]["median"],"Median timing mismatch")
            close(np.percentile(times,95),m["latency_ms"]["p95"],"P95 timing mismatch")
            info = {"history_epochs":dict(Counter(r["phase"] for r in hist)),
                    "best_validation":state["best"],"correct":int((y==yh).sum()),"metrics_recomputed":True,
                    "model_sha256":m["checkpoint_sha256"],"predictions_sha256":m["predictions_sha256"]}
            # Even without replay, inspect the serialized Keras archive for optimizer slots.
            model_path = tmp/"release"/"models"/arch/"model.keras"
            with zipfile.ZipFile(model_path) as kz:
                require(kz.testzip() is None, "Corrupt Keras archive")
                kconfig = json.loads(kz.read("config.json"))
                require(not kconfig.get("compile_config"), "Optimizer-inclusive model")
            if replay:
                import tensorflow as tf
                from training.pipeline import dataset
                from paddy.models import CAM_LAYERS, build
                from paddy.inference import gradcam
                with tf.device("/CPU:0"):
                    model = tf.keras.models.load_model(model_path,compile=False)
                    require(model.count_params()==m["parameters"] and 2*estimate_macs(model)==m["estimated_conv_dense_flops"],"Architecture cost mismatch")
                    ref = build(arch,weights=None,size=224)
                    require([(l.name,type(l).__name__,l.count_params()) for l in model.layers] ==
                            [(l.name,type(l).__name__,l.count_params()) for l in ref.layers],"Architecture graph mismatch")
                    del ref
                    out = []
                    for x,_ in dataset(rows,data_root,"test",config,arch):
                        if not out:
                            heat = gradcam(model,x[:1],CAM_LAYERS[arch],int(yh[0]))
                            require(heat.shape==(7,7) and np.isfinite(heat).all() and (heat>=0).all() and (heat<=1).all(),"Invalid Grad-CAM")
                        out.extend(model(x,training=False).numpy())
                    out = np.asarray(out)
                    require(out.shape == probs.shape and np.isfinite(out).all(),"Invalid replay outputs")
                    max_diff=float(np.max(np.abs(out-probs)))
                    matches=int((out.argmax(axis=1)==yh).sum())
                    require(matches==len(y) and max_diff<0.002,"Replay differs materially from Colab")
                    info.update(replayed_images=len(y),replay_prediction_matches=matches,replay_max_probability_delta=max_diff,
                                gradcam_shape=list(heat.shape),replay_tensorflow=tf.__version__)
                    del model
                    tf.keras.backend.clear_session()
            summary["models"][arch] = info
        a,b=all_pred
        ca=np.array([p["true"]==p["predicted"] for p in a]); cb=np.array([p["true"]==p["predicted"] for p in b])
        ao,bo=int((ca&~cb).sum()),int((cb&~ca).sum())
        paired=comp["paired"]
        require((ao,bo)==(paired["a_only_correct"],paired["b_only_correct"]),"Paired counts mismatch")
        close(ca.mean()-cb.mean(),paired["accuracy_difference_a_minus_b"],"Accuracy difference mismatch")
        close(binomtest(ao,ao+bo,.5).pvalue if ao+bo else 1.,paired["mcnemar_exact_p_exploratory"],"McNemar mismatch")
        require(cluster_bootstrap(a,b,2000,2026)==paired["cluster_bootstrap"], "Bootstrap mismatch")
        summary["paired_metrics_recomputed"]=True
        summary["status"]="passed"
        output.parent.mkdir(parents=True,exist_ok=True)
        write_json(output,summary)
        return summary


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle");p.add_argument("receipt");p.add_argument("--data-root",required=True)
    p.add_argument("--output",required=True);p.add_argument("--replay",action="store_true")
    a=p.parse_args()
    print(json.dumps(audit(a.bundle,a.receipt,a.data_root,a.output,a.replay),indent=2))
