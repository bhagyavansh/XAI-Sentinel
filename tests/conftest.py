import pytest

from config.settings import DATASETS
from core.data_loader import benchmark, prepare_dataset
from core.explanations import Explainers
from core.model_trainer import train


@pytest.fixture(scope="session")
def dataset():
    source = benchmark(DATASETS[0])
    return prepare_dataset(DATASETS[0], source, "target", list(source.columns[:-1]))


@pytest.fixture(scope="session")
def trained(dataset):
    return train(dataset)


@pytest.fixture(scope="session")
def engine(trained):
    return Explainers(trained)


@pytest.fixture(scope="session")
def assessment(engine, trained):
    from core.integrity_engine import evaluate

    return evaluate(engine, trained.matrix("test")[0], "SHAP", sample_id=str(trained.rows["test"][0]))
