"""Available algorithms, their tunable parameters, and the saved model files.

Models are saved as  trained_models/<model folder>/<run name>_<time>/model.joblib
next to summary.json and report.txt.
"""
import json
import os
import re
import time
from dataclasses import dataclass

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    default: object
    minimum: float = 0
    maximum: float = 100000
    step: float = 1
    choices: tuple = ()
    tooltip: str = ""


@dataclass(frozen=True)
class Spec:
    params: tuple
    factory: object            # (params, class_weight, calibration_folds) -> estimator
    summary: str


TREES = Param("n_estimators", "Trees", 120, 10, 2000, 10)
DEPTH = Param("max_depth", "Max depth", 0, 0, 100, tooltip="0 means unlimited")
C = Param("C", "C (regularisation)", 10.0, 0.001, 1000.0, 0.5)


def _svm(kernel):
    return lambda p, w, folds: CalibratedClassifierCV(SVC(C=p["C"], kernel=kernel, class_weight=w),
                                                      ensemble=False, cv=folds)


MODELS = {
    "Random Forest": Spec((TREES, DEPTH), lambda p, w, f: RandomForestClassifier(
        n_estimators=p["n_estimators"], max_depth=p["max_depth"] or None, class_weight=w, random_state=42),
        "Many decision trees voting. A dependable first choice."),
    "Extra Trees": Spec((TREES, DEPTH), lambda p, w, f: ExtraTreesClassifier(
        n_estimators=p["n_estimators"], max_depth=p["max_depth"] or None, class_weight=w, random_state=42),
        "Like Random Forest with more randomness; trains quickly."),
    "SVM": Spec((C,), _svm("rbf"), "Support vector machine with a curved (RBF) boundary."),
    "SVM (linear)": Spec((Param("C", "C (regularisation)", 1.0, 0.001, 1000.0, 0.5),), _svm("linear"),
                         "Support vector machine with straight boundaries."),
    "KNN": Spec((Param("n_neighbors", "Neighbours", 7, 1, 200),
                 Param("weights", "Weights", "distance", choices=("distance", "uniform"))),
                lambda p, w, f: KNeighborsClassifier(n_neighbors=p["n_neighbors"], weights=p["weights"]),
                "Picks the label of the most similar recorded windows."),
    "Decision Tree": Spec((Param("max_depth", "Max depth", 8, 0, 100, tooltip="0 means unlimited"),),
                          lambda p, w, f: DecisionTreeClassifier(max_depth=p["max_depth"] or None, class_weight=w,
                                                                 random_state=42),
                          "A single readable tree; usually the weakest."),
    "Logistic Regression": Spec((Param("C", "C (regularisation)", 1.0, 0.001, 1000.0, 0.5),),
                                lambda p, w, f: LogisticRegression(C=p["C"], class_weight=w, max_iter=3000),
                                "Linear model; very fast."),
    "LDA": Spec((), lambda p, w, f: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
                "Linear discriminant analysis; very fast, no settings."),
    "Gradient Boosting": Spec((Param("max_iter", "Boosting rounds", 100, 10, 2000, 10),
                               Param("learning_rate", "Learning rate", 0.1, 0.01, 1.0, 0.05)),
                              lambda p, w, f: HistGradientBoostingClassifier(
                                  max_iter=p["max_iter"], learning_rate=p["learning_rate"], class_weight=w,
                                  random_state=42),
                              "Trees built one after another, each fixing the last one's mistakes."),
    "Neural Network (MLP)": Spec((Param("units", "Hidden units", 64, 4, 1024, 8),
                                  Param("max_iter", "Max iterations", 500, 50, 5000, 50)),
                                 lambda p, w, f: MLPClassifier(hidden_layer_sizes=(p["units"],),
                                                               max_iter=p["max_iter"], random_state=42),
                                 "Small fully connected network."),
}


def defaults(name):
    return {p.key: p.default for p in MODELS[name].params}


def build(name, params=None, smallest_class=3, balanced=True):
    """(pipeline, parameters used). ``smallest_class`` limits SVM probability calibration."""
    merged = {**defaults(name), **(params or {})}
    if name.startswith("SVM") and smallest_class < 2:
        raise ValueError("SVM needs at least 2 windows of every class: record more repetitions")
    folds = max(2, min(3, smallest_class))
    estimator = MODELS[name].factory(merged, "balanced" if balanced else None, folds)
    return make_pipeline(StandardScaler(), estimator), merged


def folder_name(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def save(artifact, run_name="run"):
    base = os.path.join(config.MODELS_DIR, folder_name(artifact["model_name"]))
    stem = f"{re.sub(r'[^A-Za-z0-9_-]+', '_', run_name) or 'run'}_{time.strftime('%Y%m%d_%H%M%S')}"
    folder, n = os.path.join(base, stem), 1
    while os.path.exists(folder):
        n += 1
        folder = os.path.join(base, f"{stem}_{n}")
    os.makedirs(folder)
    path = os.path.join(folder, "model.joblib")
    joblib.dump(artifact, path)
    summary = {k: artifact[k] for k in ("model_name", "params", "dataset", "classes", "channels", "prep",
                                        "simulated", "created", "validation", "recordings")}
    summary["accuracy"] = artifact["metrics"]["accuracy"]
    summary["f1"] = artifact["metrics"]["f1"]
    with open(os.path.join(folder, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(os.path.join(folder, "report.txt"), "w", encoding="utf-8") as fh:
        fh.write(artifact["summary_text"] + "\n\n" + artifact["report"])
    return path


def list_models():
    """[(path, summary)], newest first."""
    out = []
    for folder, _, files in os.walk(config.MODELS_DIR):
        for file in files:
            if not file.endswith(".joblib"):
                continue
            path = os.path.join(folder, file)
            summary = os.path.join(folder, "summary.json") if file == "model.joblib" else path[:-7] + ".json"
            try:
                with open(summary, encoding="utf-8") as fh:
                    out.append((path, json.load(fh)))
            except (OSError, ValueError):
                continue
    return sorted(out, key=lambda x: x[1].get("created", ""), reverse=True)


def load(path):
    """Loads a model saved by this application. joblib files run code: only open your own."""
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or artifact.get("app") != "BioWave_IMU":
        raise ValueError("not a BioWave IMU model")
    return artifact
