import hashlib
import json
import os
from dataclasses import dataclass
from tempfile import NamedTemporaryFile
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline

from config.settings import ARTIFACTS, MODELS, SEED
from core.preprocessing import make_preprocessor, split_rows


@dataclass
class Trained:
    id: str
    dataset: object
    model: str
    pipeline: Pipeline
    protocol: dict
    parameters: dict
    rows: dict
    metrics: dict

    def matrix(self, partition):
        return self.pipeline[:-1].transform(self.dataset.features.iloc[self.rows[partition]])

    def predict(self, standardized):
        return self.pipeline[-1].predict_proba(np.atleast_2d(standardized))


def train(dataset, model=MODELS[0], *, parameters=None, test_size=.2, calibration_size=.2, seed=SEED):
    if not .1 <= test_size <= .4 or not .1 <= calibration_size <= .3:
        raise ValueError("Test fraction must be 0.10–0.40 and calibration fraction 0.10–0.30.")
    train_rows, cal_rows, test_rows = split_rows(
        dataset, test_size=test_size, calibration_size=calibration_size, seed=seed)
    if dataset.features.iloc[train_rows].notna().sum().eq(0).any():
        raise ValueError("At least one selected feature has no observed value in the training split.")
    if model == MODELS[0]:
        params = {"C": 1.0, "max_iter": 3000, "random_state": seed} | (parameters or {})
        estimator = LogisticRegression(**params)
    elif model == MODELS[1]:
        params = {"n_estimators": 100, "max_depth": 6, "n_jobs": 1, "random_state": seed} | (parameters or {})
        estimator = RandomForestClassifier(**params)
    elif model == MODELS[2]:
        from xgboost import XGBClassifier

        params = {"n_estimators": 100, "max_depth": 3, "learning_rate": .1, "n_jobs": 1,
                  "random_state": seed, "tree_method": "hist"} | (parameters or {})
        estimator = XGBClassifier(**params)
    else:
        raise ValueError(f"Unknown model: {model}")
    preprocessing = make_preprocessor()
    pipeline = Pipeline([*preprocessing.steps, ("classifier", estimator)])
    started = perf_counter()
    pipeline.fit(dataset.features.iloc[train_rows], dataset.labels[train_rows])
    training_time = perf_counter() - started
    started = perf_counter()
    probabilities = pipeline.predict_proba(dataset.features.iloc[test_rows])
    prediction_time = perf_counter() - started
    actual = dataset.labels[test_rows]
    predicted = probabilities.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="macro", zero_division=0)
    binary = len(dataset.classes) == 2
    auc = roc_auc_score(actual, probabilities[:, 1]) if binary else roc_auc_score(
        actual, probabilities, multi_class="ovr", average="macro")
    curves = {}
    for i, label in enumerate(dataset.classes):
        fpr, tpr, _ = roc_curve(actual == i, probabilities[:, i])
        curves[label] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    metrics = dict(accuracy=float(accuracy_score(actual, predicted)), precision=float(precision),
                   recall=float(recall), f1=float(f1), roc_auc=float(auc),
                   confusion=confusion_matrix(actual, predicted).tolist(),
                   training_seconds=training_time, prediction_seconds=prediction_time, roc=curves)
    protocol = dict(seed=seed, test_size=test_size, calibration_size=calibration_size)
    identity = json.dumps([dataset.fingerprint, model, params, protocol], sort_keys=True)
    model_id = hashlib.sha256(identity.encode()).hexdigest()[:24]
    return Trained(model_id, dataset, model, pipeline, protocol, params,
                   {"train": train_rows, "calibration": cal_rows, "test": test_rows}, metrics)


def persist(trained, directory=ARTIFACTS):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{trained.id}.joblib"
    with NamedTemporaryFile(dir=directory, delete=False) as temporary:
        temporary_path = temporary.name
    try:
        joblib.dump({"pipeline": trained.pipeline, "classes": trained.dataset.classes,
                     "features": list(trained.dataset.features), "protocol": trained.protocol,
                     "parameters": trained.parameters, "dataset": trained.dataset.fingerprint}, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return path
