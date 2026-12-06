"""Prepare three selectable Table 3 rows from the attributed offline paper excerpt."""

from importlib.resources import files
from pathlib import Path

from metaextract import cockpit_cache
from metaextract.ingest import ingest_pdf
from metaextract.locate import LocateOutput
from metaextract.records import Citation, LocatedRegion, ScreeningResult

STUDY = "Malawi-Table3"
ROW_LABELS = ("C:N Ratio", "C-Light (%)", "Heavy POM (%)")


def prepare_demo(root: Path) -> None:
    pdf = root / "data" / "sample_papers" / f"{STUDY}.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.write_bytes(files("metaextract").joinpath("demo_assets", "malawi-table3.pdf").read_bytes())
    doc = ingest_pdf(pdf)
    regions = []
    for label in ROW_LABELS:
        # This fixture uses the printed label, never a target number or hard-coded bbox.
        # Each of these three rows occupies one text block in the supplied PDF.
        row, = (b for b in doc.blocks if b.kind == "paragraph" and b.text.startswith(label + " "))
        regions.append(LocatedRegion(
            region_id=f"{STUDY}:{row.block_id}", paper_id=STUDY, variable_name=label,
            citation=Citation(block_id=row.block_id, page=row.page, bbox=row.bbox, kind=row.kind),
        ))
    out = LocateOutput(
        screening=ScreeningResult(paper_id=STUDY, include=True, target_variables_present=list(ROW_LABELS)),
        regions=regions, target_variables=list(ROW_LABELS), source_sha256=doc.source_sha256,
    )
    cockpit_cache.save(root, STUDY, doc, out)
