"""Check the no-key README demo through the same Streamlit entry point."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from metaextract import cockpit_cache, reviewstore


def test_demo_highlights_and_saves_only_in_its_session():
    app = AppTest.from_string("from app.cockpit import run_demo\nrun_demo()").run(timeout=60)
    assert not app.exception
    workspace = Path(app.session_state["demo_workspace"].name)
    doc, located = cockpit_cache.load(workspace, "Malawi-Table3")
    assert [r.variable_name for r in located.regions] == ["C:N Ratio", "C-Light (%)", "Heavy POM (%)"]
    blocks = [doc.block(r.citation.block_id) for r in located.regions]
    assert blocks[0].bbox.y1 < blocks[1].bbox.y0 < blocks[2].bbox.y0
    block = blocks[1]
    assert "C-Light (%) 18.7 19.5 16.5 17.8" in block.text
    assert next(b for b in app.button if b.label == "Extract this region with AI").disabled
    choose = next(w for w in app.radio if w.label == "Located regions")
    choose.set_value(1).run()
    assert not app.exception
    assert any(heading.value == "C-Light (%)" for heading in app.subheader)
    fields = {widget.label: widget for widget in app.text_input}
    fields["Treatment mean"].set_value("18.9").run()
    assert any("Not found on page" in warning.value for warning in app.warning)
    fields = {widget.label: widget for widget in app.text_input}
    for label, value in {
        "Control group": "Conventional", "Treatment group": "CA",
        "Control mean": "19.5", "Treatment mean": "18.7",
    }.items():
        fields[label].set_value(value)
    next(b for b in app.button if "Add record" in b.label).click().run()
    assert not app.exception
    assert not any("Not found on page" in w.value for w in app.warning)
    assert Path(app.session_state["demo_workspace"].name) == workspace
    row, = reviewstore.load_draft(workspace, "Malawi-Table3")["records"]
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
