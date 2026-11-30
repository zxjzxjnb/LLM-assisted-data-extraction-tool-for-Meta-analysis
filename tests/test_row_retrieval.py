from metaextract.retrieval import excerpts, hybrid_ranks, paper_passages, rank_passages
from metaextract.sourcedoc import BBox, SourceBlock, Word


def make_block(index, rows, *, page=1):
    words = [Word(text=label, bbox=BBox(x0=x, y0=y, x1=x+10, y1=y+6))
             for y, row in rows for x, label in row]
    return SourceBlock(block_id=f"p{page}.b{index}", kind="paragraph", page=page,
                       text=" ".join(w.text for w in words), words=words,
                       bbox=BBox.union([w.bbox for w in words]))


def test_retrieval_preserves_late_row_and_header_with_original_block_id():
    caption = make_block(0, [(2, [(1, "Table 1. Measurements")])])
    header = make_block(1, [(14, [(1, "Sites"), (51, "Farm"), (101, "Forest")])])
    rows = [(24 + 10*i, [(1, "Conductivity"), (51, "23.47"), (101, "39.5")]) for i in range(20)]
    rows.append((224, [(1, "SWC / %"), (51, "9.34"), (101, "22.12")]))
    body = make_block(2, rows)
    assert "SWC" not in body.text[:320]
    passages = paper_passages([caption, header, body])
    winner = passages[rank_passages(passages, ["SWC"])[0][0]]
    assert winner.block_id == body.block_id and winner.row == "SWC / %"
    text = excerpts([winner])[body.block_id]
    assert "Sites | Farm | Forest" in text and "SWC / % | 9.34 | 22.12" in text

    header.page = 2
    assert all(not p.row for p in paper_passages([caption, header, body]))


def test_hybrid_fuses_real_ranks_and_skips_missing_vectors(tmp_path):
    encoder = tmp_path / "encode"
    encoder.write_text("#!/bin/sh\nprintf '%s\\n' '[1,0]' '[0,1]' '[0,0]' '[0,1]' '[0,0]'\n")
    encoder.chmod(0o755)
    assert hybrid_ranks(["a", "b", "c"], ["q", "empty"], [[0], [2]], encoder) == [[0, 1], [2]]
