import csv
import io
import json
import re

from config.settings import COMPONENTS


def flat(result):
    columns = ("id", "timestamp", "dataset", "fingerprint", "model", "model_id", "protocol_version",
               "partition", "method", "sample", "target", "control", "prediction", "probability",
               "confidence", "accuracy", "eis", "category", "seconds")
    row = {key: result.get(key) for key in columns}
    row["explainer_seconds"] = result["explanation"]["seconds"]
    for name in COMPONENTS:
        for field in ("raw", "score", "valid_trials", "seconds"):
            row[f"{name} {field}"] = result["metrics"][name][field]
    for field in ("weights", "thresholds", "split", "protocol", "parameters", "warnings"):
        row[field] = json.dumps(result[field], ensure_ascii=False)
    row["explainer_settings"] = json.dumps(result["explanation"]["settings"])
    return row


def json_export(results):
    return json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2)


def csv_export(results):
    lines = [flat(result) for result in results]
    if not lines:
        return ""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, lines[0].keys(), lineterminator="\n")
    writer.writeheader()
    for row in lines:
        writer.writerow({key: "'" + value if isinstance(value, str) and re.match(r"^[\s]*[=+@-]|^[\t\r\n]", value)
                         else value for key, value in row.items()})
    return buffer.getvalue()
