import joblib
import numpy as np
import pandas as pd
import pytest

from config.settings import DATASETS, MODELS
from core.data_loader import benchmark, prepare_dataset, read_csv
from core.model_trainer import persist, train
from core.prediction import manual_instance, original_units


@pytest.mark.parametrize("name, classes", list(zip(DATASETS, (2, 3))))
def test_benchmarks(name, classes):
    source = benchmark(name)
    data = prepare_dataset(name, source, "target", list(source.columns[:-1]))
    assert len(data.classes) == classes
    assert data.fingerprint == prepare_dataset(name, source.copy(), "target", list(source.columns[:-1])).fingerprint


def test_csv_validation():
    with pytest.raises(ValueError, match="unique"):
        read_csv(b"x,x,y\n0,1,2\n")
    with pytest.raises(ValueError, match="wrong number"):
        read_csv(b"x,y,target\n0,1,2,3\n")
    data = read_csv(b"x,y,target\n1,2,A\n3,4,B\n")
    assert data.shape == (2, 3)
    with pytest.raises(ValueError, match="40"):
        prepare_dataset("tiny", data, "target", ["x", "y"])
    data = pd.DataFrame({"x": range(60), "y": ["text"] * 60, "target": ["A", "B"] * 30})
    with pytest.raises(ValueError, match="numeric"):
        prepare_dataset("text", data, "target", ["x", "y"])


def test_no_leakage(dataset, trained):
    ids = trained.rows
    assert len(set(np.concatenate(list(ids.values())))) == len(dataset.features)
    fit = dataset.features.iloc[ids["train"]]
    imputer = trained.pipeline.named_steps["impute"]
    scale = trained.pipeline.named_steps["scale"]
    np.testing.assert_allclose(imputer.statistics_, fit.median())
    np.testing.assert_allclose(scale.mean_, fit.fillna(fit.median()).mean())
    assert not np.allclose(scale.mean_, dataset.features.mean())
    copied = dataset.features.copy()
    copied.loc[ids["test"], copied.columns[0]] += 500
    changed = prepare_dataset("changed", copied.assign(
        target=np.asarray(dataset.classes)[dataset.labels]), "target", list(copied))
    refit = train(changed)
    np.testing.assert_allclose(refit.pipeline.named_steps["scale"].mean_, scale.mean_)


def test_missing_features_and_duplicates():
    source = benchmark(DATASETS[0])
    source.iloc[0, 0] = np.nan
    source = pd.concat([source, source.iloc[[0]]], ignore_index=True)
    data = prepare_dataset("missing", source, "target", list(source.columns[:-1]))
    assert data.duplicates_removed == 1
    run = train(data)
    assert np.isfinite(run.matrix("train")).all()
    assert np.isfinite(run.matrix("test")).all()


@pytest.mark.parametrize("model", MODELS)
def test_training_prediction_and_persistence(dataset, model, tmp_path):
    result = train(dataset, model, parameters={"n_estimators": 20} if model != MODELS[0] else {})
    test = result.matrix("test")
    proba = result.predict(test)
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
    assert np.mean(proba.argmax(axis=1) == dataset.labels[result.rows["test"]]) == result.metrics["accuracy"]
    assert np.asarray(result.metrics["confusion"]).sum() == len(test)
    saved = joblib.load(persist(result, tmp_path))
    assert saved["classes"] == dataset.classes
    actual = saved["pipeline"].predict_proba(dataset.features.iloc[result.rows["test"]])
    np.testing.assert_allclose(actual, proba, atol=1e-6)
    row = dataset.features.iloc[result.rows["test"][0]]
    np.testing.assert_allclose(manual_instance(result, row.tolist()), test[0])
    np.testing.assert_allclose(original_units(result, test[0])[0], row)
