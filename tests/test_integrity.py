from dataclasses import replace

import numpy as np
import pytest

from config.settings import COMPONENTS, METHODS
from core.explanations import Explainers
from core.integrity_engine import Evaluation, Protocol, evaluate
from core.metrics import consistency, fidelity, manipulation, robustness, stability
from core.metrics.common import similarity
from core.perturbations import perturb
from core.scoring import aggregate, classify


@pytest.mark.parametrize("method", METHODS)
def test_explanation_alignment_and_reproducibility(trained, engine, method):
    row = trained.matrix("test")[0]
    one = engine.explain(row, 1, method)
    zero = engine.explain(row, 0, method)
    repeat = Explainers(trained).explain(row, 1, method)
    assert one.features == tuple(trained.dataset.features)
    assert one.target_class == trained.dataset.classes[1]
    assert one.model_id == trained.id
    assert len(one.attribution) == len(one.features)
    np.testing.assert_allclose(one.attribution, repeat.attribution, atol=1e-10)
    np.testing.assert_allclose(np.array(one.attribution) + zero.attribution, 0, atol=1e-8)
    if method == "SHAP":
        assert one.baseline + sum(one.attribution) == pytest.approx(trained.predict(row)[0, 1], abs=1e-8)
    else:
        assert one.local_r2 is not None and one.local_prediction is not None


def test_similarity():
    assert similarity([1, -2, 3], [1, -2, 3]) == 1
    assert similarity([1, -2, 3], [2, -4, 6]) == 1
    assert similarity([1, -2, 3], [-1, 2, -3]) == pytest.approx(0)
    assert similarity([1, 0], [0, 1]) == 0
    assert similarity([0, 0], [0, 0]) is None
    assert similarity([1], [1, 2]) is None
    assert similarity([np.nan], [1]) is None


def test_perturbation_bounds():
    train = np.array([[0., 1, 3], [2, 1, 5]])
    x = np.array([-1., 1, 4.9])
    rows = perturb(x, train, .3, np.array([[-1, 1, 1], [1, -1, -1]]))
    assert np.max(abs(rows - x)) <= .3 + 1e-12
    np.testing.assert_allclose(rows, [[-1, 1, 5], [-.7, 1, 4.6]])


def test_individual_metrics(engine, trained):
    row = trained.matrix("test")[0]
    ctx = Evaluation(engine, row, 1, "SHAP", Protocol(), "example")
    f = fidelity.evaluate(ctx)
    assert f.score == pytest.approx((f.raw + 1) / 2)
    assert f.valid_trials == row.size
    assert -1 <= f.diagnostics["random_order_mean_rho"] <= 1
    s = stability.evaluate(ctx)
    assert s.valid_trials == ctx.config.stability_trials
    assert s.raw == pytest.approx(np.mean([t["similarity"] for t in s.diagnostics["trials"]]))
    c = consistency.evaluate(ctx)
    assert c.valid_trials >= 2
    assert all(n["training_row"] in trained.rows["train"] and not n["changed_class"] and
               n["delta"] <= ctx.config.neighbor_tolerance for n in c.diagnostics["neighbors"])
    r = robustness.evaluate(ctx)
    assert [p["scale"] for p in r.diagnostics["curve"]] == list(ctx.config.robustness_scales)
    assert r.score == pytest.approx(np.mean([p["similarity"] for p in r.diagnostics["curve"]]))
    m = manipulation.evaluate(ctx)
    assert m.score == pytest.approx(1 - m.raw)
    assert m.raw == pytest.approx(m.diagnostics["suspicious"] / m.valid_trials)
    assert all(not t["changed_class"] and t["delta"] <= ctx.config.probability_tolerance
               for t in m.diagnostics["trials"] if t["eligible"])


def test_undefined_metrics_and_incomplete(engine, trained):
    row = trained.matrix("test")[0]
    config = replace(Protocol(), neighbor_max_distance=1e-10, probability_tolerance=0)
    ctx = Evaluation(engine, row, 1, "SHAP", config, "edge")
    ctx.original = np.ones(row.size)
    assert fidelity.evaluate(ctx).score is None
    assert consistency.evaluate(ctx).score is None
    assert manipulation.evaluate(ctx).score is None
    result = evaluate(engine, row, "SHAP", target=1, config=config)
    assert result["category"] == "INCOMPLETE"
    assert result["eis"] is None


@pytest.mark.parametrize("score, expected", [(80, "TRUST"), (60, "VERIFY"), (79.99, "VERIFY"),
                                              (59.99, "UNRELIABLE"), (0, "UNRELIABLE"), (None, "INCOMPLETE")])
def test_thresholds(score, expected):
    assert classify(score) == expected


def test_scoring():
    scores = dict(zip(COMPONENTS, (.8, .4, .6, 1., 0.)))
    score, category = aggregate(scores, (.4, .2, .2, .1, .1))
    assert score == pytest.approx(62)
    assert category == "VERIFY"
    with pytest.raises(ValueError, match="sum"):
        aggregate(scores, (.1,) * 5)
    with pytest.raises(ValueError, match="nonnegative"):
        aggregate(scores, (-.2, .2, .2, .4, .4))
    with pytest.raises(ValueError, match="Thresholds"):
        aggregate(scores, thresholds=(80, 60))
    with pytest.raises(ValueError, match="between"):
        aggregate({**scores, COMPONENTS[-1]: 1.1})


def test_end_to_end_and_control(assessment, engine, trained):
    row = trained.matrix("test")[0]
    repeated = evaluate(Explainers(trained), row, "SHAP")
    assert assessment["eis"] == pytest.approx(repeated["eis"])
    assert assessment["eis"] > 0
    for method in METHODS:
        genuine = evaluate(engine, row, method)
        shuffled = evaluate(engine, row, method, control=True)
        assert shuffled["probability"] == genuine["probability"]
        assert sorted(shuffled["explanation"]["attribution"]) == sorted(genuine["explanation"]["attribution"])
        assert shuffled["metrics"]["Stability"]["score"] < genuine["metrics"]["Stability"]["score"]
        assert shuffled["control"] == "shuffled attributions"
