"""Rank fresh PDF passages per query. Save both lists, reference ranks and hashes."""
import argparse
import csv
import json
import platform
import subprocess
import tempfile
from pathlib import Path

from metaextract.ingest import ingest_pdf
from metaextract.locate import TaskSpec
from metaextract.retrieval import paper_passages, rank_passages

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read_rows(path, delimiter="\t"):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def questions():
    items = [dict(paper=q["paper"], panel="fixed", id=q["id"], query=q["query"],
                  gold=q["gold"], row="") for q in read_rows(HERE.parent / "retrieval_ablation/questions.tsv")]
    spec = TaskSpec.from_yaml(ROOT / "data/taskpacks/soil_C_fractions.yaml")
    by_name = {v.name: " ".join([v.name, *v.aliases]) for v in spec.target_variables}
    for q in read_rows(HERE.parent / "near_full_routing/soil_anchors.tsv"):
        items.append(dict(paper=q["paper"], panel="anchors", id=q["target"], query=by_name[q["target"]],
                          gold=q["accepted_blocks"], row=""))
    return items + read_rows(HERE / "extra.tsv")


def matched(p, q):
    if p.block_id not in q["gold"].split():
        return False
    if q["row"]:
        return p.row == q["row"]
    # P5 has multiple rows in one accepted block. An unrelated row is not a hit.
    if q["panel"] == "anchors" and q["paper"] == "P5" and p.row:
        label = {"BD": "SBD", "Clay": "Clay"}[q["id"]]
        return p.row.startswith(label)
    return True


def main(out):
    items = questions()
    result = []
    manifest = {}
    old_hashes = {r["paper"]: r["pdf_sha256"] for r in
                  read_rows(HERE.parent / "retrieval_ablation/ranks.csv", ",")}
    with tempfile.TemporaryDirectory() as tmp:
        encoder = Path(tmp) / "embed"
        subprocess.run(["swiftc", "-O", ROOT / "src/metaextract/embed.swift", "-o", encoder], check=True)
        for n in range(1, 13):
            paper = f"P{n}"
            doc = ingest_pdf(ROOT / f"data/sample_papers/{paper}.pdf")
            assert doc.source_sha256 == old_hashes[paper]
            entries = paper_passages(doc.blocks)
            qs = [q for q in items if q["paper"] == paper]
            query = [q["query"] for q in qs]
            ranks = {m: rank_passages(entries, query, mode=m, encoder=encoder) for m in ("bm25", "hybrid")}
            manifest[paper] = dict(sha256=doc.source_sha256, blocks=len(doc.blocks), passages=len(entries))
            for j, q in enumerate(qs):
                gold = set(q["gold"].split()) - {"-"}
                assert all(doc.block(b) for b in gold)
                if q["row"]:
                    assert any(matched(p, q) for p in entries)
                row = dict(q)
                for arm in ranks:
                    order = ranks[arm][j]
                    row[arm] = {
                        "rank": next((i for i, idx in enumerate(order, 1) if matched(entries[idx], q)), None),
                        "top10": [dict(block=entries[i].block_id, row=entries[i].row,
                                       text=entries[i].visible, match=matched(entries[i], q)) for i in order[:10]]
                    }
                result.append(row)
            print(paper, len(qs), "queries", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "rankings.json").write_text(json.dumps(dict(macos=platform.mac_ver()[0], papers=manifest,
                                                       results=result), indent=2, ensure_ascii=False) + "\n")
    with (out / "ranks.tsv").open("w") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["paper", "panel", "id", "query", "gold", "row", "bm25_rank", "hybrid_rank"])
        for q in result:
            writer.writerow([q[k] for k in ("paper", "panel", "id", "query", "gold", "row")]
                            + [q[a]["rank"] for a in ("bm25", "hybrid")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE)
    main(p.parse_args().out)
