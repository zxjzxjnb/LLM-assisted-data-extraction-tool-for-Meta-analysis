"""Check the recorded locator input, reply and the README verification interaction."""

import gzip
import hashlib
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest

from metaextract import cockpit_cache, reviewstore
from metaextract.demo_paper import RUN, STUDY, load_capture
from metaextract.locate import _system_instruction, build_payload
from metaextract.retrieval import excerpts, paper_passages
from metaextract.sourcedoc import SourceDoc


def test_recorded_request_rebuilds_from_the_archived_paper_and_single_metric():
    spec, reply, receipt = load_capture()
    doc = SourceDoc.model_validate_json(gzip.decompress(RUN.joinpath("blocks.json.gz").read_bytes()))
    body = RUN.joinpath("request.json").read_bytes()
    assert hashlib.sha256(body).hexdigest() == receipt["request_sha256"]
    request = json.loads(body)
    assert len(spec.target_variables) == 1 and not spec.target_variables[0].aliases
    assert request["messages"][0]["content"] == _system_instruction(spec) + "\nReturn only a JSON object."
    assert request["messages"][1]["content"] == build_payload(doc, excerpts(paper_passages(doc.blocks)))
    assert len(doc.blocks) == receipt["parsed_blocks"] and doc.n_pages == receipt["input_pages"]
    assert [r.block_id for r in reply.regions] == ["p9.b11", "p10.b15"]


def test_demo_builds_provider_regions_and_records_the_review():
    app = AppTest.from_string("from app.cockpit import run_demo\nrun_demo()").run(timeout=60)
    assert not app.exception and "demo_workspace" not in app.session_state
    next(b for b in app.button if b.label == "Show recorded reply").click().run()
    assert app.code[0].value.splitlines() == ["p9.b11", "p10.b15"]
    next(b for b in app.button if b.label == "Build Located regions").click().run(timeout=60)
    assert not app.exception
    workspace = Path(app.session_state["demo_workspace"].name)
    doc, located = cockpit_cache.load(workspace, STUDY)
    assert any(e.label == "Target coverage · 1/1 located" for e in app.expander)
    assert not any("missing target" in w.value for w in app.warning)
    assert not located.problems
    assert [r.citation.block_id for r in located.regions] == [r.block_id for r in load_capture()[1].regions]
    blocks = [doc.block(r.citation.block_id) for r in located.regions]
    assert "C-Light (%) 17.6 18.7" in blocks[0].text
    assert "C-Light (%) 18.7 19.5 16.5 17.8" in blocks[1].text
    next(w for w in app.radio if w.label == "Located regions").set_value(1).run()
    fields = {w.label: w for w in app.text_input}
    fields["Treatment mean"].set_value("18.9").run()
    assert any("Not found on page 10" in warning.value for warning in app.warning)
    fields = {w.label: w for w in app.text_input}
    for label, value in {
        "Control group": "Conventional", "Treatment group": "CA",
        "Control mean": "19.5", "Treatment mean": "18.7",
    }.items():
        fields[label].set_value(value)
    next(b for b in app.button if "Add record" in b.label).click().run()
    assert not app.exception and not any("Not found on page" in w.value for w in app.warning)
    assert Path(app.session_state["demo_workspace"].name) == workspace
    row, = reviewstore.load_draft(workspace, STUDY, stamp=located.task_stamp)["records"]
    assert row["review_status"] == "needs_review"
    for role in ("mean_c", "mean_t"):
        assert row["evidence"][role]["block_id"] == blocks[1].block_id
        assert row["evidence"][role]["exact"]


def test_new_checkout_points_to_offline_demo(tmp_path):
    app = AppTest.from_string(
        "from pathlib import Path\nfrom app.cockpit import main\n"
        f"main(Path({str(tmp_path)!r}))"
    ).run()
    assert not app.exception
    assert any("-- --demo" in code.value for code in app.code)
    assert not (tmp_path / "data" / "sample_papers").exists()
