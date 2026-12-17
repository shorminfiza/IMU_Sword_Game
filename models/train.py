"""Cut windows, test on held-out data, then refit on everything and save."""
import time

import numpy as np

import config
from data_collection import dataset_manager as dm
from data_collection import preprocessing as pp
from models import evaluate, model_registry

SPLITS = {"trials": "Hold out repetitions (one recording is enough)",
          "recordings": "Hold out whole recordings (honest, needs 2+)"}


class Cancelled(Exception):
    pass


def train(dataset, model_names, params=None, prep=None, include_rest=True, split="trials", test_share=0.2,
          seed=42, balanced=True, run_name="run", paths=None, progress=None, cancel=None):
    """Returns [(model_path, artifact)].

    ``paths`` picks recordings (default: all of ``dataset``). ``progress(fraction, text)`` is optional.
    Setting the ``cancel`` event stops before the next model; finished models are kept.
    """
    prep = prep or pp.PrepConfig()
    report = progress or (lambda fraction, text: None)
    report(0.0, "Cutting windows")
    paths = list(paths) if paths is not None else [r["path"] for r in dm.list_recordings(dataset)]
    windows, y, trials, files, channels, info = dm.build_windows(
        paths, prep, include_rest, progress=lambda f: report(0.25 * f, "Cutting windows"))
    X = np.array([pp.features(w) for w in windows])
    classes = dm.order_labels(str(v) for v in y)
    if len(classes) < 2:
        raise ValueError("at least 2 classes are needed: record more gestures or include REST")

    note = ""
    splits = None
    if split == "recordings":
        splits = evaluate.recording_folds(y, files, seed=seed)
        if splits is None:
            note = ("Whole recordings could not be held out (every gesture must appear in 2 or more recordings), "
                    "so repetitions were held out instead. ")
    if splits is None:
        split = "trials"
        splits = evaluate.trial_split(y, trials, test_share, seed)
    validation = (f"{len(splits)}-fold, whole recordings held out" if split == "recordings"
                  else f"{int(round(test_share * 100))}% of repetitions held out")
    missing = [g for g in config.GESTURES if g not in classes]

    smallest = lambda labels: int(np.unique(labels, return_counts=True)[1].min())
    total = len(model_names) * (len(splits) + 1)
    done = 0
    results = []
    for name in model_names:
        if cancel is not None and cancel.is_set():
            break
        truth, predictions = [], []
        for train_idx, test_idx in splits:
            report(0.25 + 0.75 * done / total, f"{name}: testing")
            model, used = model_registry.build(name, (params or {}).get(name), smallest(y[train_idx]), balanced)
            model.fit(X[train_idx], y[train_idx])
            truth += list(y[test_idx])
            predictions += list(model.predict(X[test_idx]).astype(str))
            done += 1
        score = evaluate.metrics(truth, predictions, classes)
        report(0.25 + 0.75 * done / total, f"{name}: fitting final model")
        start = time.monotonic()
        model, used = model_registry.build(name, (params or {}).get(name), smallest(y), balanced)
        model.fit(X, y)
        train_seconds = time.monotonic() - start
        times = []
        for _ in range(5):                                      # one live prediction, features included
            start = time.perf_counter()
            model.predict_proba(pp.features(windows[0])[None, :])
            times.append(time.perf_counter() - start)
        done += 1

        counts = {c: int((y == c).sum()) for c in classes}
        lines = [f"{name}: accuracy {score['accuracy']:.1%}, balanced {score['balanced_accuracy']:.1%}, "
                 f"macro F1 {score['f1']:.1%}",
                 f"Test: {validation}. {info['sessions']} recording(s), {info['trials']} trials.",
                 "Windows: " + ", ".join(f"{k} {v}" for k, v in counts.items()),
                 "The saved model was refitted on all the data."]
        if note:
            lines.append(note.strip())
        if split == "trials":
            lines.append("Repetitions of one sitting are alike: expect lower accuracy after re-fitting the band.")
        if missing:
            lines.append(f"No data for {', '.join(missing)}: the game cannot move that way.")
        if info["simulated"]:
            lines.append("SIMULATED DATA: these scores say nothing about your real movements.")
        artifact = {
            "app": "BioWave_IMU", "model_name": name, "params": used, "model": model,
            "classes": classes, "channels": channels, "prep": prep.to_dict(),
            "feature_names": pp.feature_names(channels), "dataset": dataset, "metrics": score,
            "validation": validation, "split": split, "windows": counts, "sessions": info["sessions"],
            "recordings": paths, "simulated": info["simulated"], "train_seconds": train_seconds,
            "latency_ms": float(np.median(times) * 1000.0), "summary_text": "\n".join(lines),
            "report": evaluate.report_text(truth, predictions, classes),
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        results.append((model_registry.save(artifact, run_name), artifact))
    if not results:
        raise Cancelled("training was stopped before any model finished")
    report(1.0, "Done")
    return results
