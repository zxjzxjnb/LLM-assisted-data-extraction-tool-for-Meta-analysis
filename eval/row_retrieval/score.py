"""Score the saved reader calls and candidate lists without network access."""
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("bm25", "hybrid")


def summary(root):
    data = json.loads((root / "rankings.json").read_text())
    panels = defaultdict(Counter)
    different = []
    exclusive_hits = []
    equal_counts = Counter()
    response_ids = set()
    unequal = 0
    for paper in data["papers"]:
        items = [q for q in data["results"] if q["paper"] == paper]
        calls = {}
        for mode in ARMS:
            call = json.loads((root / "reader" / f"{paper}-{mode}.json").read_text())
            assert call["response_id"] not in response_ids and len(call["scores"]) == len(items)
            response_ids.add(call["response_id"])
            calls[mode] = call["scores"]
        for i, q in enumerate(items):
            panel = panels["negative" if q["gold"] == "-" else q["panel"]]
            panel["questions"] += 1
            sizes = [len(q[mode]["top10"]) for mode in ARMS]
            unequal += int(sizes[0] != sizes[1])
            found = []
            matches = {}
            for mode in ARMS:
                hit = calls[mode][i]
                assert (hit["panel"], hit["id"]) == (q["panel"], q["id"]) and hit["valid"]
                visible = q[mode]["top10"]
                expected = {(v["block"], v["row"]) for v in visible if v["match"]}
                matches[mode] = expected
                correct = (hit["answer"] is None if q["gold"] == "-"
                           else (hit["block"], hit["row"]) in expected)
                assert correct == hit["correct"]
                panel[f"{mode}_reader"] += int(correct)
                available = (q[mode]["rank"] or float("inf")) <= 10
                assert available == bool(expected)
                panel[f"{mode}_top10"] += int(available)
                found.append(available)
                equal_counts[mode] += int(any(v["match"] for v in visible[:min(sizes)]))
            if found[0] != found[1]:
                different.append(dict(paper=paper, panel=q["panel"], id=q["id"],
                                      ranks=[q[a]["rank"] for a in ARMS]))
            for block, row in matches["hybrid"] - matches["bm25"]:
                exclusive_hits.append(dict(paper=paper, panel=q["panel"], id=q["id"], block=block, row=row))
    return dict(papers=len(data["papers"]), reader_calls=len(response_ids), panels=panels,
                different_top10=different, hybrid_exclusive_reference_passages=exclusive_hits,
                unequal_candidate_counts=unequal, hits_at_equal_candidate_counts=equal_counts)


if __name__ == "__main__":
    print(json.dumps(summary(HERE), indent=2, ensure_ascii=False))
