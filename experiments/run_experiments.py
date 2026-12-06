"""Benchmark model and explanation methods with independent threshold calibration."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from config.settings import COMPONENTS, DATASETS, METHODS, MODELS, PROTOCOL_VERSION, SEED
from core.data_loader import benchmark, prepare_dataset
from core.explanations import Explainers
from core.integrity_engine import Protocol, evaluate
from core.model_trainer import train
from core.scoring import DEFAULT_THRESHOLDS, DEFAULT_WEIGHTS, aggregate, classify
from experiments.calibrate_thresholds import investigate
from utils.export import csv_export, flat

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def sample_indexes(trained, partition, count, seed):
    rows = trained.rows[partition]
    labels = trained.dataset.labels[rows]
    rng = np.random.default_rng(seed)
    class_samples = [list(rng.permutation(np.flatnonzero(labels == label))) for label in np.unique(labels)]
    picked = []
    for index in range(max(map(len, class_samples))):
        for group in class_samples:
            if index < len(group):
                picked.append(group[index])
                if len(picked) == count:
                    return picked
    return picked


def evaluate_partition(trained, engine, partition, count, seed):
    matrix = trained.matrix(partition)
    results = []
    for index in sample_indexes(trained, partition, count, seed):
        row = int(trained.rows[partition][index])
        target = int(trained.dataset.labels[row])
        for method in METHODS:
            for control in (False, True):
                results.append(evaluate(engine, matrix[index], method, sample_id=str(row), target=target,
                                        config=Protocol(seed=seed), control=control, partition=partition))
    return results


def write_summary(records, directory):
    frame = pd.DataFrame(map(flat, records))
    group = ["partition", "model", "method", "control"]
    measure = ["accuracy", "eis", "seconds", "explainer_seconds", *[f"{name} score" for name in COMPONENTS]]
    summary = frame.groupby(group)[measure].agg(["count", "mean", "std"])
    summary.columns = [f"{a} {b}" for a, b in summary.columns]
    summary.to_csv(directory / "summary.csv")
    pd.crosstab([frame[key] for key in group], frame["category"]).to_csv(directory / "category_counts.csv")
    complete = frame[frame["eis"].notna()]
    paired = complete.pivot(index=["partition", "model", "method", "sample", "target"], columns="control", values="eis")
    if {"genuine", "shuffled attributions"}.issubset(paired):
        paired["genuine minus shuffle"] = paired["genuine"] - paired["shuffled attributions"]
    paired.to_csv(directory / "paired_controls.csv")
    curves = []
    for result in records:
        for point in result["metrics"]["Robustness"]["diagnostics"]["curve"]:
            curves.append({**{key: result[key] for key in [*group, "sample", "target"]}, **point})
    curve_frame = pd.DataFrame(curves)
    curve_frame.to_csv(directory / "robustness_curves.csv", index=False)
    return frame, curve_frame


def sensitivity(records, directory, calibration):
    rows = []
    cuts = {"provisional": DEFAULT_THRESHOLDS, "lower": (55, 75), "higher": (65, 85)}
    if calibration["trust"] is not None:
        cuts["calibration proposal"] = (calibration["verify"], calibration["trust"])
    weights = {"equal": DEFAULT_WEIGHTS, **{
        f"emphasize {name}": tuple(.4 if i == j else .15 for j in range(len(COMPONENTS)))
        for i, name in enumerate(COMPONENTS)
    }}
    for record in records:
        if record["partition"] != "test":
            continue
        source = {key: record[key] for key in ("model", "method", "sample", "control", "target")}
        scores = {key: value["score"] for key, value in record["metrics"].items()}
        for name, weight in weights.items():
            eis, category = aggregate(scores, weight)
            rows.append({**source, "scenario": name, "verify": 60, "trust": 80, "eis": eis, "category": category})
        for name, (verify, trust) in cuts.items():
            eis = record["eis"]
            rows.append({**source, "scenario": name, "verify": verify, "trust": trust, "eis": eis,
                         "category": classify(eis, (verify, trust))})
    pd.DataFrame(rows).to_csv(directory / "sensitivity.csv", index=False)


def plots(frame, curves, directory):
    test = frame[frame["partition"] == "test"]
    fig, (dist, response) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    colors = {"genuine": "#087F8C", "shuffled attributions": "#B45309"}
    for control, color in colors.items():
        group = test[test["control"] == control]
        dist.hist(group["eis"].dropna(), bins=np.arange(0, 105, 5), color=color, alpha=.64, label=control)
        test_curve = curves[(curves["partition"] == "test") & (curves["control"] == control)]
        avg = test_curve.groupby("scale")["similarity"].mean()
        response.plot(avg.index, avg.values, "o-", label=control, color=color)
    dist.set(xlabel="Explanation Integrity Score", ylabel="Complete assessments", xlim=(0, 100))
    response.set(xlabel="Noise bound (training SD)", ylabel="Mean signed similarity", ylim=(0, 1.03))
    for axis in (dist, response):
        axis.grid(alpha=.18)
        axis.legend(frameon=False)
    fig.savefig(directory / "test_summary.png", dpi=160)
    plt.close(fig)


def run(name, models, count, seed, directory):
    directory.mkdir(parents=True, exist_ok=True)
    source = benchmark(name)
    dataset = prepare_dataset(name, source, "target", list(source.columns[:-1]))
    trained_models = [train(dataset, model, seed=seed) for model in models]
    engines = [Explainers(model, seed=seed) for model in trained_models]
    records = []
    for trained, engine in zip(trained_models, engines):
        print(f"Calibration: {name}, {trained.model}", flush=True)
        records.extend(evaluate_partition(trained, engine, "calibration", count, seed))
    calibration = investigate(records)
    for trained, engine in zip(trained_models, engines):
        print(f"Test: {name}, {trained.model}", flush=True)
        records.extend(evaluate_partition(trained, engine, "test", count, seed))
    (directory / "per_sample.csv").write_text(csv_export(records), encoding="utf-8")
    (directory / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
    frame, curves = write_summary(records, directory)
    sensitivity(records, directory, calibration)
    plots(frame, curves, directory)
    metadata = {
        "dataset": name, "fingerprint": dataset.fingerprint, "protocol_version": PROTOCOL_VERSION,
        "requested_samples_per_partition": count, "seed": seed, "python": platform.python_version(),
        "versions": {module: version(module) for module in
                     ("scikit-learn", "shap", "lime", "xgboost", "numpy", "scipy", "pandas", "matplotlib")},
        "rows": {key: len(value) for key, value in trained_models[0].rows.items()},
        "models": {model.model: {"parameters": model.parameters, "prediction_metrics": model.metrics}
                   for model in trained_models},
        "experiments": len(records),
    }
    (directory / "manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} evaluations to {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--samples", type=int, default=6, help="Requested samples per partition per model")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=Path("artifacts/benchmark"))
    args = parser.parse_args()
    if not 2 <= args.samples <= 50 or not 0 <= args.seed < 2**32:
        parser.error("Use 2 to 50 samples and a nonnegative 32-bit seed.")
    if len(set(args.models)) != len(args.models):
        parser.error("Select each model once.")
    run(args.dataset, args.models, args.samples, args.seed, args.output)


if __name__ == "__main__":
    main()
