"""Check the no-key README demo through the same Streamlit entry point."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from metaextract import cockpit_cache, reviewstore


def test_demo_highlights_and_saves_only_in_its_session():
    app = AppTest.from_string("from app.cockpit import run_demo\nrun_demo()").run(timeout=60)
    assert not app.exception
    workspace = Path(app.session_state["demo_workspace"].name)
    doc, located = cockpit_cache.load(workspace, "Soil-demo")
    block = doc.block(located.regions[0].citation.block_id)
    assert {"12.4", "18.7"} <= {w.text for w in block.words}
    assert next(b for b in app.button if b.label == "Extract this region with AI").disabled

    fields = {widget.label: widget for widget in app.text_input}
    assert fields["Control n"].value == fields["Treatment n"].value == "6"
    fields["Treatment mean"].set_value("18.9").run()
    assert any("Not found on page" in warning.value for warning in app.warning)
    fields = {widget.label: widget for widget in app.text_input}
    for label, value in {
        "Control group": "Bare soil", "Treatment group": "Revegetated",
        "Control mean": "12.4", "Treatment mean": "18.7",
    }.items():
        fields[label].set_value(value)
    next(b for b in app.button if "Add record" in b.label).click().run()
    assert not app.exception
    assert Path(app.session_state["demo_workspace"].name) == workspace
    row, = reviewstore.load_draft(workspace, "Soil-demo")["records"]
    assert row["review_status"] == "needs_review"
    for role in ("mean_c", "mean_t"):
        assert row["evidence"][role]["block_id"] == block.block_id
        assert row["evidence"][role]["exact"]


def test_new_checkout_points_to_offline_demo(tmp_path):
    app = AppTest.from_string(
        "from pathlib import Path\nfrom app.cockpit import main\n"
        f"main(Path({str(tmp_path)!r}))"
    ).run()
    assert not app.exception
    assert any("-- --demo" in code.value for code in app.code)
    assert not (tmp_path / "data" / "sample_papers").exists()
