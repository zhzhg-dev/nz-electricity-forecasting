from streamlit.testing.v1 import AppTest
from src.config import PATHS


def test_studies_runs_all_offline_views():
    app = AppTest.from_file(str(PATHS.root / "app/streamlit_app.py"), default_timeout=45).run()
    app.radio[0].set_value("Research").run()
    app.radio[1].set_value("Field studies").run()
    assert "Winter peak" == app.selectbox[0].value
    for panel in app.selectbox[0].options:
        app.selectbox[0].set_value(panel).run()
        assert not app.exception and len(app.get("plotly_chart")) == 1
        assert len(app.dataframe[0].value) >= 3
        if panel in ("Delay-aware forecasts", "Chronos-2", "Peak warnings"):
            app.selectbox[1].set_value(24).run()
            app.selectbox[2].set_value("Nov 2026" if panel == "Delay-aware forecasts" else 0).run()
            assert not app.exception and len(app.get("plotly_chart")) == 1
        if panel == "Archived weather":
            app.selectbox[1].set_value(24).run()
            app.selectbox[2].set_value(12).run()
            assert not app.exception
        if panel == "Three price nodes":
            app.selectbox[1].set_value("HAY2201").run()
            app.selectbox[2].set_value("winter").run()
            assert not app.exception


def test_new_studies_open_at_public_links():
    app = AppTest.from_file(str(PATHS.root / "app/streamlit_app.py"), default_timeout=45).run()
    app.radio[0].set_value("Research").run()
    for slug, name in [("v4", "Delay-aware forecasts"), ("v4_chronos", "Chronos-2"),
                       ("v4_events", "Peak warnings")]:
        assert any(f"?view=studies&study={slug})" in line.value for line in app.markdown)
        linked = AppTest.from_file(str(PATHS.root / "app/streamlit_app.py"), default_timeout=45)
        linked.query_params.update(view="studies", study=slug)
        linked.run()
        assert not linked.exception and linked.selectbox[0].value == name
        assert len(linked.get("plotly_chart")) == 1 and len(linked.dataframe) == 1
