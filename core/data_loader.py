import csv
import hashlib
import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_wine

from config.settings import DATASETS


@dataclass
class Dataset:
    name: str
    features: pd.DataFrame
    labels: np.ndarray
    classes: tuple
    fingerprint: str
    target: str
    duplicates_removed: int


def benchmark(name):
    loaders = dict(zip(DATASETS, (load_breast_cancer, load_wine)))
    bundle = loaders[name](as_frame=True)
    return bundle.frame.assign(target=bundle.target.map(dict(enumerate(bundle.target_names))))


def read_csv(contents):
    if len(contents) > 10_000_000:
        raise ValueError("CSV uploads are limited to 10 MB.")
    source = contents.decode("utf-8-sig")
    rows = csv.reader(io.StringIO(source), strict=True)
    try:
        header = next(rows, [])
        if not header or len(set(header)) != len(header) or any(not col.strip() for col in header):
            raise ValueError("Supply a CSV with unique, nonempty column names.")
        for count, row in enumerate((row for row in rows if row), start=1):
            if count > 50_000:
                raise ValueError("CSV uploads are limited to 50,000 rows.")
            if len(row) != len(header):
                raise ValueError(f"CSV row ending at line {rows.line_num} has the wrong number of fields.")
    except csv.Error as error:
        raise ValueError(f"Invalid CSV near line {rows.line_num}: {error}") from error
    return pd.read_csv(io.StringIO(source), index_col=False)


def prepare_dataset(name, frame, target, features):
    if not 40 <= len(frame) <= 50_000:
        raise ValueError("Use 40 to 50,000 rows.")
    if target not in frame or target in features or not 2 <= len(features) <= 40:
        raise ValueError("Select a target and 2 to 40 separate numerical features.")
    if len(set(features)) != len(features):
        raise ValueError("Select each feature once.")
    if frame[target].isna().any():
        raise ValueError("The target column contains missing labels.")
    values = frame.loc[:, features]
    if any(not pd.api.types.is_numeric_dtype(dtype) for dtype in values.dtypes):
        raise ValueError("Selected features must be numeric. Exclude categorical or text columns.")
    values = values.astype(float)
    if np.isinf(values.to_numpy()).any() or (values.abs() > 1e12).any().any():
        raise ValueError("Features must be finite and within ±1 trillion.")
    unique = values.assign(**{target: frame[target].astype(str)}).drop_duplicates()
    if unique.duplicated(subset=features).any():
        raise ValueError("Identical feature rows have conflicting labels. Resolve them before training.")
    counts = unique[target].value_counts()
    if not 2 <= len(counts) <= 10 or counts.min() < 12:
        raise ValueError("Use 2 to 10 classes with at least 12 distinct examples per class.")
    classes = tuple(sorted(counts.index))
    fingerprint = hashlib.sha256(unique.to_csv(index=False, float_format="%.17g").encode()).hexdigest()
    labels = unique[target].map({label: i for i, label in enumerate(classes)}).to_numpy()
    return Dataset(name, unique[features].reset_index(drop=True), labels, classes, fingerprint,
                   target, len(frame) - len(unique))
