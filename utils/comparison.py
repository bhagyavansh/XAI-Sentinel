import hashlib
import json

import pandas as pd

from config.settings import COMPONENTS


def study_key(result):
    fields = ("protocol_version", "fingerprint", "partition", "split", "control",
              "protocol", "weights", "thresholds")
    data = {field: result[field] for field in fields}
    # Explainers have different method-specific settings. The shared seed must match,
    # and method-specific configurations remain distinct within each comparison.
    data["explainer_seed"] = result["explanation"]["settings"]["seed"]
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]


def variants(records):
    groups = {}
    for row in records:
        settings = json.dumps(row["explanation"]["settings"], sort_keys=True)
        key = (row["model_id"], row["method"], settings)
        subject = (row["sample"], row["target"], tuple(row["input"]))
        groups.setdefault(key, {}).setdefault(subject, row)
    return groups


def summary(groups, keys):
    if not keys:
        return pd.DataFrame(), pd.DataFrame(), 0
    common = set.intersection(*(set(groups[key]) for key in keys))
    if not common:
        return pd.DataFrame(), pd.DataFrame(), 0
    scores, categories = [], []
    for key in keys:
        rows = [groups[key][subject] for subject in sorted(common)]
        sample = rows[0]
        label = f"{sample['model']} / {sample['method']} / {key[0][:6]} / {hashlib.sha256(key[2].encode()).hexdigest()[:5]}"
        complete = [row["eis"] for row in rows if row["eis"] is not None]
        means = {
            name: pd.Series([row["metrics"][name]["score"] for row in rows], dtype=float).mean()
            for name in COMPONENTS
        }
        scores.append({"Variant": label, "Accuracy %": 100 * sample["accuracy"],
                       "Mean EIS": pd.Series(complete, dtype=float).mean(), "Complete EIS": len(complete),
                       "Explainer ms": 1000 * sum(row["explanation"]["seconds"] for row in rows) / len(rows),
                       **means})
        counts = pd.Series([row["category"] for row in rows]).value_counts()
        for status in ("TRUST", "VERIFY", "UNRELIABLE", "INCOMPLETE"):
            categories.append({"Variant": label, "Category": status, "Count": int(counts.get(status, 0))})
    return pd.DataFrame(scores), pd.DataFrame(categories), len(common)
