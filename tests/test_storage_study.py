import csv
import io
import json

from experiments.calibrate_thresholds import investigate
from utils.comparison import study_key, summary, variants
from utils.export import csv_export, json_export
from utils.storage import history, save


def test_storage_and_export(assessment, tmp_path):
    file = tmp_path / "db.sqlite3"
    assert history(file) == []
    save([assessment], file)
    rows = history(file)
    assert len(rows) == 1
    assert rows[0]["eis"] == assessment["eis"]
    assert rows[0]["timestamp"].endswith("+00:00")
    parsed = json.loads(json_export(rows))[0]
    assert parsed["metrics"]["Stability"]["diagnostics"]["trials"]
    exported = list(csv.DictReader(io.StringIO(csv_export(rows))))
    assert float(exported[0]["Fidelity score"]) == assessment["metrics"]["Fidelity"]["score"]
    safe = csv_export([{**assessment, "dataset": "=1+1"}])
    assert list(csv.DictReader(io.StringIO(safe)))[0]["dataset"] == "'=1+1"


def test_calibration_ignores_test_and_incomplete():
    records = []
    for i in range(8):
        for control, score in (("genuine", 80 + i), ("shuffled attributions", 40 + i)):
            records.append(dict(partition="calibration", eis=score, model_id="model", target="positive",
                                method="SHAP", sample=str(i), control=control))
    first = investigate(records)
    assert first["paired"] == 8
    assert first["verify"] is not None and first["trust"] > first["verify"]
    assert investigate([*records, *[{**r, "partition": "test", "eis": 99 if r["eis"] < 60 else 5}
                                    for r in records]]) == first


def test_comparison_excludes_different_protocols_and_targets(assessment):
    other = {**assessment, "model_id": "another", "model": "alternate"}
    assert study_key(assessment) == study_key(other)
    assert study_key(assessment) != study_key({**other, "weights": [.4, .15, .15, .15, .15]})
    grouped = variants([assessment, {**other, "target": "different"}])
    assert summary(grouped, list(grouped))[2] == 0
    grouped = variants([assessment, other])
    scores, categories, n = summary(grouped, list(grouped))
    assert n == 1 and len(scores) == 2 and categories["Count"].sum() == 2
