"""Blind, paper-paired reader check with a private candidate list per question."""
import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI
from scripts._gt import load_env

HERE = Path(__file__).resolve().parent
SYSTEM = """For each independent question use ONLY its own candidate list.
Return a JSON object keyed by question ID. The value is the ID of the single best supplied passage, or null when no supplied passage answers the question. For figure or table caption requests choose the caption. For a soil measurement seek an original result row, table or figure reporting that quantity across groups. A method, bibliography entry, section title, definition, or association alone does not supply group measurements. For study design or climate choose text that gives the detail asked. Never infer an answer from a nearby unseen passage."""


def natural(block):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", block)]


def read_case(out, paper, arm, rows):
    path = out / f"{paper}-{arm}.json"
    payload = {}
    candidates = {}
    for i, q in enumerate(rows, 1):
        key = f"Q{i}"
        pool = sorted(q[arm]["top10"], key=lambda p: (natural(p["block"]), p["row"]))
        lookup = {f"E{j}": p for j, p in enumerate(pool, 1)}
        candidates[key] = lookup
        payload[key] = dict(question=q["query"], candidates={k: p["text"] for k, p in lookup.items()})
    request = dict(model="deepseek-flash", temperature=0, response_format={"type": "json_object"},
                   messages=[dict(role="system", content=SYSTEM),
                             dict(role="user", content=json.dumps(payload, ensure_ascii=False))])
    fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
    if path.exists():
        record = json.loads(path.read_text())
        if record["request_sha256"] != fingerprint:
            raise ValueError(f"Different request at {path}; use a fresh output directory")
        return
    with OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com",
                timeout=100, max_retries=2) as client:
        response = client.chat.completions.create(**request)
    choice = response.choices[0]
    answers = json.loads(choice.message.content)
    if choice.finish_reason != "stop" or answers.keys() != payload.keys():
        raise ValueError("Incomplete reader response")
    scores = []
    for i, q in enumerate(rows, 1):
        key = f"Q{i}"
        answer = answers[key]
        p = candidates[key].get(answer)
        scores.append(dict(panel=q["panel"], id=q["id"], answer=answer, block=p["block"] if p else None,
                           row=p["row"] if p else None, valid=answer is None or p is not None,
                           correct=(answer is None if q["gold"] == "-" else bool(p and p["match"]))))
    record = dict(request_sha256=fingerprint, response_id=response.id, model=response.model,
                  usage=response.usage.model_dump(), content=choice.message.content, scores=scores)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)
    print(paper, arm, sum(x["correct"] for x in scores), "/", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "rankings.json")
    parser.add_argument("--out", type=Path, default=HERE / "reader")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    load_env()
    results = json.loads(args.input.read_text())["results"]
    jobs = [(args.out, paper, arm, [q for q in results if q["paper"] == paper])
            for paper in dict.fromkeys(q["paper"] for q in results) for arm in ("bm25", "hybrid")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda args: read_case(*args), jobs))
