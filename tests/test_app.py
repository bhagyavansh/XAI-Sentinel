from streamlit.testing.v1 import AppTest

from core.model_trainer import persist
from utils.storage import history
from views import training


def test_streamlit_benchmark_workflow(monkeypatch, tmp_path):
    db = tmp_path / "history.sqlite3"
    monkeypatch.setenv("XAI_SENTINEL_DB", str(db))
    monkeypatch.setattr(training, "persist", lambda trained: persist(trained, tmp_path))
    app = AppTest.from_file("app.py", default_timeout=120)
    app.run()
    assert not app.exception
    assert "Explanation reliability" in [title.value for title in app.title]

    def page(name):
        app.sidebar.radio[0].set_value(name).run()
        assert not app.exception

    def click(label):
        next(button for button in app.button if button.label == label).click().run()
        assert not app.exception
        assert all(error.value.startswith("UNRELIABLE ·") for error in app.error), [
            error.value for error in app.error]

    page("Dataset Explorer")
    click("Use this dataset")
    page("Model Training")
    click("Train model")
    page("Explainability Studio")
    click("Generate SHAP and LIME")
    click("Compute SHAP summary")
    page("Integrity Analysis")
    click("Evaluate integrity")
    assert len(history(db)) == 2
    assert all(row["eis"] is not None for row in history(db))
    page("Manipulation Lab")
    click("Run controlled experiment")
    assert len(history(db)) == 4
    page("Model and Explainer Comparison")
    click("Evaluate matching rows")
    assert len(history(db)) == 10
    page("Experiment History")
    assert len(app.get("download_button")) == 2
    page("Research and Methodology")
    page("Overview")


def test_cloud_sessions_do_not_share_history(monkeypatch, tmp_path, assessment):
    from pathlib import Path

    from utils.storage import save

    db = tmp_path / "local.sqlite3"
    monkeypatch.setenv("XAI_SENTINEL_DB", str(db))
    save([assessment], db)
    first = AppTest.from_file("cloud_app.py").run()
    second = AppTest.from_file("cloud_app.py").run()
    assert not first.exception and not second.exception
    first_dir = Path(first.session_state["cloud_workspace"].name)
    second_dir = Path(second.session_state["cloud_workspace"].name)
    assert first_dir != second_dir
    save([assessment], first_dir / "history.sqlite3")
    assert history(second_dir / "history.sqlite3") == []
    for app, expected_downloads in ((first, 2), (second, 0)):
        app.sidebar.radio[0].set_value("Experiment History").run()
        assert not app.exception
        assert len(app.get("download_button")) == expected_downloads
