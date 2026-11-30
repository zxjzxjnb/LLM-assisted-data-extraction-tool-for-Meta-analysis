"""Paper-local retrieval with addressable snippets and geometry-backed table rows."""

from __future__ import annotations

import json
import re
import subprocess
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log1p
from pathlib import Path

from .sourcedoc import SourceBlock

_STOP = frozenset(
    "a an and are as at be by do does for from how in into is its of on or the their "
    "them to under where which with used find gives give specify specifies comparing "
    "across passage block caption".split()
)


def snippet(block: SourceBlock) -> str:
    text = block.text[:320].replace("\n", " ").strip()
    return text or ("(figure / image region)" if block.kind == "figure" else "")


@dataclass(frozen=True)
class Passage:
    block_id: str
    text: str
    row: str = ""
    header: str = ""
    caption: str = ""

    @property
    def visible(self) -> str:
        if self.row:
            return f"{self.caption}\nColumns: {self.header}\nRow: {self.text}"
        return self.text


def _lines(block):
    """Cluster words on one printed line; y centres handle mixed font heights."""
    rows = []
    baseline = None
    for word in sorted(block.words, key=lambda w: (w.bbox.y0 + w.bbox.y1, w.bbox.x0)):
        y = (word.bbox.y0 + word.bbox.y1) / 2
        if baseline is None or y - baseline > 3:
            rows.append([])
            baseline = y
        rows[-1].append(word)
    return [sorted(row, key=lambda w: w.bbox.x0) for row in rows]


def _cells(words):
    cells = []
    for i, word in enumerate(words):
        if i == 0 or word.bbox.x0 - words[i-1].bbox.x1 > 12:
            cells.append([])
        cells[-1].append(word)
    return cells


def _row_passages(caption, header, block):
    # Only use a header from the same contiguous table on the same page.
    if not (caption.page == header.page == block.page
            and re.match(r"^Table\s+\d+\b", caption.text, re.I)
            and 0 <= header.bbox.y0 - caption.bbox.y1 <= 24
            and 0 <= block.bbox.y0 - header.bbox.y1 <= 18
            and abs(header.bbox.x0 - block.bbox.x0) <= 12):
        return []
    head_lines = _lines(header)
    if len(head_lines) != 1:
        return []
    heads = _cells(head_lines[0])
    if len(heads) < 3:
        return []
    labels = [" ".join(w.text for w in cell) for cell in heads]
    starts = [cell[0].bbox.x0 for cell in heads]
    result = []
    for line in _lines(block):
        cells = _cells(line)
        # Do not pair values and headers if the geometry is ambiguous.
        if len(cells) != len(heads) or any(
            abs(cell[0].bbox.x0 - x) > 16 for cell, x in zip(cells, starts)
        ):
            return []
        values = [" ".join(w.text for w in cell) for cell in cells]
        result.append(Passage(block.block_id, " | ".join(values), values[0],
                              " | ".join(labels), caption.text))
    return result


def paper_passages(blocks: list[SourceBlock]) -> list[Passage]:
    passages = []
    for i, block in enumerate(blocks):
        rows = _row_passages(blocks[i-2], blocks[i-1], block) if i >= 2 else []
        passages.extend(rows or [Passage(block.block_id, snippet(block))])
    return passages


def excerpts(passages):
    """Render selected rows in printed order with each shared header shown once."""
    grouped = defaultdict(list)
    for passage in passages:
        grouped[passage.block_id].append(passage)
    output = {}
    for key, group in grouped.items():
        first = group[0]
        output[key] = "\n".join([first.visible, *("Row: " + p.text for p in group[1:])])
    return output


def _terms(text: str) -> list[str]:
    return [
        w for w in re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text.casefold()))
        if w not in _STOP
    ]


def lexical_ranks(texts, queries):
    counts = [Counter(_terms(t)) for t in texts]
    lengths = [sum(c.values()) for c in counts]
    avg = sum(lengths) / max(len(counts), 1) or 1
    df = Counter(word for count in counts for word in count)
    orders = []
    for query in queries:
        words = sorted(set(_terms(query)).intersection(df))
        weights = {w: log1p((len(counts) - df[w] + 0.5) / (df[w] + 0.5)) for w in words}
        scores = []
        for i, count in enumerate(counts):
            norm = 1.2 * (0.25 + 0.75 * lengths[i] / avg)
            score = sum(weights[w] * 2.2 * count[w] / (count[w] + norm) for w in words if w in count)
            if score > 0:
                scores.append((i, score))
        scores.sort(key=lambda pair: -pair[1])
        orders.append([i for i, _ in scores])
    return orders


def bm25_blocks(blocks: list[SourceBlock], queries: list[str], k: int) -> list[SourceBlock]:
    """Original prefix-only baseline retained for replay of archived experiments."""
    orders = lexical_ranks([snippet(b) for b in blocks], queries)
    selected = {i for ranking in orders for i in ranking[:k]}
    return [b for i, b in enumerate(blocks) if i in selected]


def hybrid_ranks(texts, queries, lexical, encoder=None):
    """Equal-weight reciprocal rank fusion of BM25 and English sentence embeddings."""
    import numpy as np

    if not texts or not queries:
        return lexical
    command = [encoder] if encoder else ["swift", str(Path(__file__).with_name("embed.swift"))]
    try:
        result = subprocess.run(command, input=json.dumps([*texts, *queries]), text=True,
                                capture_output=True, check=True, timeout=180)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Hybrid retrieval requires the macOS Swift English sentence encoder "
                           "or a compatible --embedding-executable.") from exc
    vectors = np.array([json.loads(line) for line in result.stdout.splitlines()], dtype=float)
    if (vectors.ndim != 2 or vectors.shape[0] != len(texts) + len(queries)
            or not vectors.shape[1] or not np.isfinite(vectors).all()):
        raise ValueError("Encoder returned invalid sentence vectors")
    norms = np.linalg.norm(vectors, axis=1)
    vectors /= np.where(norms > 0, norms, 1)[:, None]
    result = []
    for offset, sparse in enumerate(lexical, len(texts)):
        if not norms[offset]:
            result.append(sparse)
            continue
        similarities = vectors[:len(texts)] @ vectors[offset]
        dense = [int(i) for i in np.argsort(-similarities, kind="stable") if norms[i]]
        fusion = Counter()
        for ranking in (sparse, dense):
            for rank, idx in enumerate(ranking, 1):
                fusion[idx] += 1 / (60 + rank)
        result.append(sorted(fusion, key=lambda idx: (-fusion[idx], idx)))
    return result


def rank_passages(passages, queries, *, mode="bm25", encoder=None):
    texts = [p.visible for p in passages]
    lexical = lexical_ranks(texts, queries)
    if mode == "bm25":
        return lexical
    if mode == "hybrid":
        return hybrid_ranks(texts, queries, lexical, encoder)
    raise ValueError(f"Unknown retrieval mode: {mode}")
