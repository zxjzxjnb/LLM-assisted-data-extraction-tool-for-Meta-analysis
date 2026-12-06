"""Offline replay of a recorded provider reply against its original paper blocks."""

import gzip
import hashlib
import json
from importlib.resources import files
from pathlib import Path

import yaml

from metaextract import cockpit_cache
from metaextract.locate import LocateCall, LocatorResponse, TaskSpec, resolve_locator_response
from metaextract.sourcedoc import SourceDoc

STUDY = "Malawi"
ASSETS = files("metaextract").joinpath("demo_assets")
RUN = ASSETS.joinpath("locator-run")


def load_capture():
    receipt = json.loads(RUN.joinpath("receipt.json").read_bytes())
    raw = RUN.joinpath("response.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt["response_sha256"]:
        raise ValueError("Recorded locator reply has changed.")
    spec = TaskSpec.model_validate(yaml.safe_load(RUN.joinpath("metric.yaml").read_bytes()))
    return spec, LocatorResponse.model_validate_json(raw), receipt


def prepare_demo(root: Path) -> None:
    spec, raw, receipt = load_capture()
    pdf = root / "data" / "sample_papers" / f"{STUDY}.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    source = ASSETS.joinpath("Malawi.pdf").read_bytes()
    doc = SourceDoc.model_validate_json(gzip.decompress(RUN.joinpath("blocks.json.gz").read_bytes()))
    if not (hashlib.sha256(source).hexdigest() == doc.source_sha256 == receipt["source_sha256"]):
        raise ValueError("Demo PDF does not match the recorded input.")
    pdf.write_bytes(source)
    # Use the same resolver as a fresh provider call. It drops unknown block IDs.
    out = resolve_locator_response(doc, spec, raw)
    out.model = receipt["model"]
    out.provider = receipt["transport"]
    out.response_mode = receipt["response_mode"]
    out.prompt_hash = receipt["prompt_hash"]
    out.schema_hash = receipt["schema_hash"]
    out.locate_calls = [LocateCall(
        context=receipt["context"], block_count=receipt["parsed_blocks"], prompt_hash=out.prompt_hash,
        response_model=out.model, input_tokens=receipt["input_tokens"], output_tokens=receipt["output_tokens"],
    )]
    cockpit_cache.save(root, STUDY, doc, out)
