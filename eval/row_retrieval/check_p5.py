"""Rebuild P5's visible row and verify it against all three saved production calls."""
import json
from pathlib import Path

from metaextract.ingest import ingest_pdf
from metaextract.locate import TaskSpec, _short_hash, _system_instruction, build_payload
from metaextract.retrieval import Passage, excerpts, paper_passages, rank_passages, snippet

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TARGET = "Soil Moisture content"


def audit():
    doc = ingest_pdf(ROOT / "data/sample_papers/P5.pdf")
    spec = TaskSpec.from_yaml(ROOT / "data/taskpacks/soil_C_fractions.yaml")
    queries = [" ".join([v.name, *v.aliases]) for v in spec.target_variables]
    queries += [*spec.moderators, "replicate replicates replicated triplicate duplicate n"]
    passages = paper_passages(doc.blocks)
    swc = next(i for i, p in enumerate(passages) if (p.block_id, p.row) == ("p3.b8", "SWC / %"))
    result = dict(paper_sha256=doc.source_sha256, page=3, source_block="p3.b8",
                  passage=passages[swc].visible, arms={}, lexical_ablation={})
    old = [Passage(b.block_id, snippet(b)) for b in doc.blocks]
    expanded = next(q for q in queries if q.startswith(TARGET + " "))
    for representation, entries in [("prefix", old), ("rows", passages)]:
        for query in (TARGET, expanded):
            order = rank_passages(entries, [query])[0]
            idx = swc if representation == "rows" else next(i for i, p in enumerate(old) if p.block_id == "p3.b8")
            result["lexical_ablation"][f"{representation} / {query}"] = order.index(idx) + 1 if idx in order else None
    for arm in ("bm25", "hybrid", "full"):
        orders = rank_passages(passages, queries, mode=arm) if arm != "full" else []
        selected = {i for order in orders for i in order[:10]} if orders else set(range(len(passages)))
        visible = excerpts(p for i, p in enumerate(passages) if i in selected)
        view = doc.model_copy(update={"blocks": [b for b in doc.blocks if b.block_id in visible]})
        saved = json.loads((HERE / "p5" / f"{arm}.json").read_text())
        call, = saved["locate_calls"]
        fingerprint = _short_hash({"system": _system_instruction(spec), "payload": build_payload(view, visible)})
        assert swc in selected and saved["source_sha256"] == doc.source_sha256
        assert call["context"] == arm and call["response_id"] and fingerprint == call["prompt_hash"]
        assert any(r["variable_name"] == TARGET and r["citation"]["block_id"] == "p3.b8" for r in saved["regions"])
        result["arms"][arm] = dict(prompt_hash=fingerprint, queries_retrieving_row=[
            q for q, order in zip(queries, orders) if swc in order[:10]])
    return result


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, ensure_ascii=False))
