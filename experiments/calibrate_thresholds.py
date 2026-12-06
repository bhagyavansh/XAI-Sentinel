"""Investigate thresholds using only paired calibration rows and synthetic controls."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def investigate(rows, false_trust_limit=.10):
    eligible = [row for row in rows if row["partition"] == "calibration" and row["eis"] is not None]
    pairs = {}
    for row in eligible:
        subject = (row["model_id"], row["method"], row["sample"], row["target"])
        pairs.setdefault(subject, {})[row["control"]] = row["eis"]
    paired = [p for p in pairs.values() if "genuine" in p and "shuffled attributions" in p]
    report = {"paired": len(paired), "false_trust_limit": false_trust_limit,
              "verify": None, "trust": None, "table": []}
    if not 0 <= false_trust_limit <= 1:
        raise ValueError("False trust limit must be between 0 and 1.")
    if len(paired) < 6:
        return {**report, "status": "Insufficient paired calibration scores (minimum 6)."}
    genuine = np.array([p["genuine"] for p in paired])
    degraded = np.array([p["shuffled attributions"] for p in paired])
    ordered = np.unique(np.concatenate([genuine, degraded]))
    candidates = sorted({0, 100, *((a + b) / 2 for a, b in zip(ordered, ordered[1:]))})
    table = []
    for cut in candidates:
        detection = float((genuine >= cut).mean())
        false_alarm = float((degraded >= cut).mean())
        table.append({"cut": float(cut), "genuine_pass_rate": detection, "shuffled_pass_rate": false_alarm,
                      "balanced_accuracy": (detection + 1 - false_alarm) / 2})
    best = max(table, key=lambda r: (r["balanced_accuracy"], -abs(r["cut"] - 60)))
    report["table"] = table
    if best["balanced_accuracy"] <= .5:
        return {**report, "status": "Calibration controls did not separate at a candidate threshold."}
    report["verify"] = best["cut"]
    acceptable = [r for r in table if r["cut"] > best["cut"] and 0 < r["genuine_pass_rate"]
                  and r["shuffled_pass_rate"] <= false_trust_limit]
    if not acceptable:
        return {**report, "status": "No distinct TRUST cutoff reached the configured false-trust limit."}
    upper = min(acceptable, key=lambda r: r["cut"])
    return {**report, "trust": upper["cut"], "status": "Exploratory paired-control cutoffs"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Per-sample CSV from run_experiments")
    parser.add_argument("--false-trust-limit", type=float, default=.10)
    args = parser.parse_args()
    frame = pd.read_csv(args.csv, dtype={"sample": str, "target": str}, keep_default_na=False)
    frame["eis"] = frame["eis"].map(lambda value: float(value) if value != "" else None)
    rows = frame.astype(object).where(pd.notna(frame), None).to_dict("records")
    print(json.dumps(investigate(rows, args.false_trust_limit), indent=2))


if __name__ == "__main__":
    main()
