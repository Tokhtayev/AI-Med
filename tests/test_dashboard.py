from aimed.releases import ROOT

from streamlit.testing.v1 import AppTest


def start():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=20).run()
    assert not app.exception
    return app


def open_module(app, module):
    app.button(key=f"open_{module}").click().run()
    assert not app.exception


def select_section(app, module, index):
    app.radio(key=f"section_{module}").set_value(index).run()
    assert not app.exception, [item.message for item in app.exception]


def test_breast_exploration_comparison_and_assessment():
    app = start()
    assert app.header[0].value == "Breast Cancer"
    select_section(app, "breast", 1)
    assert [item.value for item in app.metric] == ["285", "170"]
    assert app.get("vega_lite_chart")
    select_section(app, "breast", 2)
    assert any(item.label == "ROC-AUC" and item.value == "0.996" for item in app.metric)
    select_section(app, "breast", 3)
    app.button(key="FormSubmitter:assessment_breast-Show model class").click().run()
    assert not app.exception
    assert any("Estimated dataset class" in item.value for item in app.info)


def test_missing_sources_disable_models_but_obesity_bmi_remains_ready():
    app = start()
    for module in ("diabetes", "heart", "obesity"):
        open_module(app, module)
        select_section(app, module, 3)
        assert any("no verified model release" in item.value for item in app.info)
        assert not any(item.label == "Show model class" for item in app.button)
    app.button(key="FormSubmitter:bmi-Calculate BMI").click().run()
    assert not app.exception
    assert any(item.label == "BMI (kg/m²)" and item.value == "24.2" for item in app.metric)


def test_uzbek_and_dark_with_active_module():
    app = start()
    app.sidebar.radio(key="appearance").set_value("dark").run()
    assert not app.exception
    app.sidebar.radio(key="language").set_value(1).run()
    assert not app.exception
    assert app.header[0].value == "Ko'krak bezi saratoni"
    assert "color-scheme: dark" in app.markdown[0].value
    select_section(app, "breast", 2)
    assert any(item.label == "Sezgirlik" for item in app.metric)
