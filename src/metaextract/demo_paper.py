"""Build the cockpit's fictional, offline soil study in a fresh demo workspace."""

from pathlib import Path

import fitz

from metaextract import cockpit_cache
from metaextract.ingest import ingest_pdf
from metaextract.locate import LocateOutput
from metaextract.records import Citation, LocatedRegion, ScreeningResult


def prepare_demo(root: Path) -> None:
    study = "Soil-demo"
    pdf = root / "data" / "sample_papers" / f"{study}.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    with fitz.open() as paper:
        page = paper.new_page(width=438, height=320)
        ink, accent, muted = (.09, .16, .18), (.04, .32, .30), (.28, .35, .36)

        def label(x, y, text, size=11, font="helv", color=ink):
            page.insert_text((x, y), text, fontsize=size, fontname=font, color=color)

        page.draw_rect((0, 0, 438, 37), color=None, fill=accent)
        label(24, 23, "FIELD METHODS   /   SOIL ECOLOGY", 9, "hebo", (1, 1, 1))
        label(326, 23, "SYNTHETIC STUDY", 9, "hebo", (1, 1, 1))
        label(24, 77, "Soil carbon after revegetation", 25, "tibo")
        label(24, 101, "Paired plots at North Field, sampled after one growing season.", 12, "tiro")
        label(24, 142, "TABLE 1", 9, "hebo", accent)
        label(24, 164, "Topsoil carbon concentration (g/kg)", 15, "tibo")
        page.draw_rect((24, 181, 414, 205), color=None, fill=(.92, .95, .94))
        for x, text in [(32, "Variable"), (190, "Bare soil"), (302, "Revegetated")]:
            label(x, 197, text, 10, "hebo")
        for x, text in [(32, "Organic carbon"), (190, "12.4 +/- 1.1"), (302, "18.7 +/- 1.6")]:
            label(x, 227, text, 12)
        page.draw_line((24, 244), (414, 244), color=muted, width=.5)
        label(24, 264, "Mean +/- SD. Each group contained 6 field replicates.", 10, color=muted)
        label(24, 302, "Fictional measurements for software demonstration only.", 9, "heit", muted)
        paper.save(pdf)

    doc = ingest_pdf(pdf)
    block = next(b for b in doc.blocks if "12.4" in b.text and "18.7" in b.text)
    variable = "Soil organic carbon"
    # Hand-select the known row for this fixture. No provider is called.
    region = LocatedRegion(
        region_id=f"{study}:{block.block_id}:soc", paper_id=study, variable_name=variable,
        citation=Citation(block_id=block.block_id, page=block.page, bbox=block.bbox, kind=block.kind),
    )
    out = LocateOutput(
        screening=ScreeningResult(paper_id=study, include=True, target_variables_present=[variable]),
        regions=[region], target_variables=[variable], source_sha256=doc.source_sha256,
    )
    cockpit_cache.save(root, study, doc, out)
