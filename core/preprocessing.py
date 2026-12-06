from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import SEED


def split_rows(dataset, *, test_size=0.2, calibration_size=0.2, seed=SEED):
    train_cal, test = train_test_split(
        dataset.features.index.to_numpy(), test_size=test_size, random_state=seed,
        stratify=dataset.labels,
    )
    train, calibration = train_test_split(
        train_cal, test_size=calibration_size / (1 - test_size), random_state=seed,
        stratify=dataset.labels[train_cal],
    )
    expected = set(dataset.labels)
    if any(set(dataset.labels[rows]) != expected for rows in (train, calibration, test)):
        raise ValueError("Each partition needs all classes. Adjust split sizes or add examples.")
    return train, calibration, test


def make_preprocessor():
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
