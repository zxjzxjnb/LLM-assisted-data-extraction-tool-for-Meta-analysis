"""Tier 1 screen + Tier 2 locate (Architecture v3.1 §2, §7).

The locator is handed the *already-addressed* blocks of a :class:`SourceDoc` and
asked to do two cheap, low-error-cost jobs:

1. **Screen** the paper — include/exclude, which target variables and moderators
   are present (paper level only; never bound to a record, v3.1 §2).
2. **Locate** — for each target variable, name the ``block_id`` that contains it.
   It returns NO numbers and does NO treatment/control pairing.

The critical-path invariant (C1): the model may only *choose a block_id that
already exists*; all geometry (page, bbox) is attached afterwards from the
SourceDoc by :func:`resolve_regions`. A block_id the model invents is dropped and
reported, never given fabricated coordinates. ``build_payload`` and
``resolve_regions`` are pure and unit-tested without the API; :func:`locate` is a
thin provider wrapper around them. Gemini remains the default, while named
profiles can use any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

from .families import DEFAULT_FAMILY, RESERVED_RECORD_KEYS, get_family
from .model_profiles import ModelProfile
from .records import Citation, ExtractedModerator, LocatedRegion, SampleSize, ScreeningResult
from .retrieval import excerpts, paper_passages, rank_passages, snippet
from .sourcedoc import SourceDoc

LOCATE_SCHEMA_VERSION = 2
DEFAULT_FULL_RATIO = 0.8


class TargetVar(BaseModel):
    """One target metric the researcher wants located.

    ``name`` is the canonical name (used for the located region, export columns,
    and cross-paper alignment). ``aliases`` are the synonyms papers actually use
    (e.g. SOC / TOC / "organic carbon") — the locator normalizes any of them back
    to ``name``. A bare string is accepted anywhere a ``TargetVar`` is expected
    and becomes ``TargetVar(name=...)`` with no aliases.
    """

    name: str
    label: Optional[str] = None
    aliases: list[str] = Field(default_factory=list)
    unit_hint: Optional[str] = None

    @field_validator("name")
    @classmethod
    def _name_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("target variable name must not be blank")
        return value

    @field_validator("aliases")
    @classmethod
    def _clean_aliases(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for alias in value:
            alias = alias.strip()
            if not alias:
                continue
            key = alias.casefold()
            if key not in seen:
                seen.add(key)
                out.append(alias)
        return out

    def as_prompt_line(self) -> str:
        """Canonical name + synonyms + optional unit, as one LLM-prompt bullet.

        Shared by the locator and the extractor so the alias/unit wording (and
        the "report under the canonical name" convention) lives in one place.
        """
        line = self.name
        if self.aliases:
            line += f" (also written as: {', '.join(self.aliases)})"
        if self.unit_hint:
            line += f" [typical unit: {self.unit_hint}]"
        return line


class TaskSpec(BaseModel):
    """The domain knob: which metrics to locate and which moderators to note.

    Edit this as a YAML "task pack" (see ``data/taskpacks/*.yaml`` and
    :meth:`from_yaml`) — researchers swap target metrics by editing that file, no
    code change. ``target_variables`` accepts either rich ``TargetVar`` entries or
    bare strings (kept for backward compatibility with the GT-derived specs).
    """

    domain: str
    target_variables: list[TargetVar]
    moderators: list[str] = Field(default_factory=list)
    # Which meta-analysis design this pack collects (see families.py). Decides the
    # per-record field set / cockpit form. Defaults to the only family validated on
    # real papers; others are experimental.
    analysis_family: str = DEFAULT_FAMILY
    # Per-record covariates the cockpit captures as free-text fields and exports as
    # their own columns (e.g. soil depth, fraction). Unlike ``moderators`` — which
    # are paper-level and broadcast to every record — these vary *row to row*, so a
    # nested table (one variable measured at several depths) keeps each depth on its
    # own record instead of jamming it into the group name. The pack declares the
    # field names; the human fills the value per record (locate never guesses them).
    record_covariates: list[str] = Field(default_factory=list)
    # Stable row identity keys.  The cockpit uses these to keep repeated sites,
    # outcomes, timepoints, and arms separate instead of silently collapsing them.
    identity_fields: list[str] = Field(default_factory=list)
    # Input quality and source-format policy are declarative task-pack settings;
    # the locator can surface them in its cache without inventing extraction data.
    source_policy: dict[str, bool] = Field(default_factory=dict)

    @field_validator("target_variables", mode="before")
    @classmethod
    def _coerce_target_variables(cls, value):
        if not isinstance(value, list):
            return value
        return [{"name": v} if isinstance(v, str) else v for v in value]

    @model_validator(mode="after")
    def _validate_pack(self) -> "TaskSpec":
        self.domain = self.domain.strip()
        if not self.domain:
            raise ValueError("task pack domain must not be blank")
        if not self.target_variables:
            raise ValueError("task pack must define at least one target variable")

        # Fail loudly on a typo'd family rather than silently collecting the wrong
        # shape; get_family raises KeyError listing the known names.
        family = get_family(self.analysis_family)

        seen: set[str] = set()
        for tv in self.target_variables:
            key = tv.name.casefold()
            if key in seen:
                raise ValueError(f"duplicate target variable name: {tv.name!r}")
            seen.add(key)

        # Record covariates become CSV columns, so a blank/duplicate name or one
        # that collides with a structural key, a family value field, or a moderator
        # would silently overwrite real data on export — reject it here instead.
        self.record_covariates = [c.strip() for c in self.record_covariates]
        self.identity_fields = [f.strip() for f in self.identity_fields]
        if any(not f for f in self.identity_fields):
            raise ValueError("identity_fields entries must not be blank")
        if len({f.casefold() for f in self.identity_fields}) != len(self.identity_fields):
            raise ValueError("identity_fields must be unique")
        allowed_policy = {
            "allow_text",
            "allow_table",
            "allow_figure_digitization",
            "require_ocr_review",
        }
        unknown_policy = set(self.source_policy) - allowed_policy
        if unknown_policy:
            raise ValueError(
                "unknown source_policy key(s): " + ", ".join(sorted(unknown_policy))
            )
        taken = (
            {k.casefold() for k in RESERVED_RECORD_KEYS}
            | {r.casefold() for r in family.roles}
            | {m.casefold() for m in self.moderators}
        )
        cov_seen: set[str] = set()
        for cov in self.record_covariates:
            if not cov:
                raise ValueError("record_covariates entries must not be blank")
            key = cov.casefold()
            if key in cov_seen:
                raise ValueError(f"duplicate record covariate: {cov!r}")
            cov_seen.add(key)
            if key in taken:
                raise ValueError(
                    f"record covariate {cov!r} collides with a reserved column, a "
                    f"{self.analysis_family} value field, or a moderator name"
                )
        return self

    @property
    def variable_names(self) -> list[str]:
        """Canonical names only — for eval/benchmark code that compares to GT."""
        return [tv.name for tv in self.target_variables]

    def digest(self) -> str:
        """Stable short hash of the whole pack. Identifies the vocabulary that
        produced a cache / draft, so changing target metrics keys to a different
        file instead of mixing records across vocabularies."""
        data = self.model_dump(mode="json")
        # Keep the default family out of the digest so existing continuous packs
        # (written before analysis_family existed) keep their cache stamp and their
        # saved cockpit drafts. A non-default family does change the stamp, which is
        # what we want — binary and continuous records must not mix.
        if data.get("analysis_family") == DEFAULT_FAMILY:
            data.pop("analysis_family", None)
        # Same reasoning for record_covariates: an empty list is "no change", so it
        # stays out of the digest and existing packs keep their stamp; declaring
        # covariates does change the stamp (records gain columns — don't mix them).
        if not data.get("record_covariates"):
            data.pop("record_covariates", None)
        if not data.get("identity_fields"):
            data.pop("identity_fields", None)
        if not data.get("source_policy"):
            data.pop("source_policy", None)
        payload = json.dumps(data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]

    @property
    def cache_stamp(self) -> str:
        """``{domain}.{digest}`` infix shared by the extract cache and the review
        draft/log filenames, so both isolate by task pack the same way."""
        slug = re.sub(r"[^a-z0-9]+", "_", self.domain.lower()).strip("_") or "taskpack"
        return f"{slug}.{self.digest()}"

    @classmethod
    def from_dict(cls, data: dict) -> "TaskSpec":
        return cls.model_validate(data)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "TaskSpec":
        """Load a task pack from a YAML file the researcher edits."""
        import yaml

        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        import yaml

        return yaml.safe_dump(
            self.model_dump(exclude_none=True),
            sort_keys=False,
            allow_unicode=True,
        )


# Built-in fallback used when no task pack file is supplied. The real vocabulary
# lives in data/taskpacks/*.yaml; this just keeps locate() runnable out of the box.
SOIL_AGRI_SPEC = TaskSpec(
    domain="soil_agri_n2o",
    target_variables=[
        TargetVar(name="soil organic carbon", aliases=["SOC", "TOC", "organic carbon"], unit_hint="g/kg"),
        TargetVar(name="N2O emission", aliases=["N2O flux", "nitrous oxide emission"]),
        "grain yield", "N uptake", "CH4 flux", "CO2 flux", "soil mineral nitrogen",
    ],
    moderators=[
        "site/location", "mean annual temperature", "mean annual precipitation",
        "soil type", "soil texture", "initial pH", "experiment duration",
    ],
)


# --- what we ask the locator to return (no geometry, just block_id choices) ---
class RawRegion(BaseModel):
    block_id: str
    variable_name: str
    candidate_structure: Optional[str] = None
    ambiguous: bool = False


class RawModerator(BaseModel):
    field: str
    value: str
    block_id: Optional[str] = None


class RawSampleSize(BaseModel):
    value: Optional[str] = None
    n_control: Optional[str] = None
    n_treatment: Optional[str] = None
    note: Optional[str] = None
    block_id: Optional[str] = None


class LocatorResponse(BaseModel):
    include: bool
    reason: Optional[str] = None
    target_variables_present: list[str] = Field(default_factory=list)
    moderators_present: list[str] = Field(default_factory=list)
    regions: list[RawRegion] = Field(default_factory=list)
    moderators: list[RawModerator] = Field(default_factory=list)
    sample_size: Optional[RawSampleSize] = None


class LocateCall(BaseModel):
    context: Literal["full", "bm25", "hybrid"]
    block_count: int
    prompt_hash: str
    response_id: Optional[str] = None
    response_model: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None


class ReducedContextReview(BaseModel):
    """Validated first-pass evidence retained when a later full pass replaces it."""
    screening: ScreeningResult
    regions: list[LocatedRegion]
    moderators: list[ExtractedModerator]
    sample_size: Optional[SampleSize]
    problems: list[str]


class LocateOutput(BaseModel):
    screening: ScreeningResult
    regions: list[LocatedRegion]
    # Full task vocabulary, retained so the cockpit can show missing variables
    # even when the model omitted them from both screening and locate output.
    target_variables: list[str] = Field(default_factory=list)
    moderators: list[ExtractedModerator] = Field(default_factory=list)
    moderator_fields: list[str] = Field(default_factory=list)  # full set, for the cockpit panel
    sample_size: Optional[SampleSize] = None
    problems: list[str] = Field(default_factory=list)
    # Which analysis family this paper was located for; the cockpit builds its
    # input form from it. Defaults to continuous so caches written before families
    # existed render exactly as before.
    analysis_family: str = DEFAULT_FAMILY
    # Per-record covariate field names from the task pack (see TaskSpec); the
    # cockpit renders one input per name and exports each as its own column.
    # Empty on caches written before covariates existed -> the form is unchanged.
    record_covariates: list[str] = Field(default_factory=list)
    identity_fields: list[str] = Field(default_factory=list)
    source_policy: dict[str, bool] = Field(default_factory=dict)
    # Stamp of the task pack that produced this output; the cockpit keys review
    # progress by it so changing target metrics doesn't mix records. None on
    # caches written before stamping existed.
    task_stamp: Optional[str] = None
    source_sha256: Optional[str] = None
    # Provider metadata is persisted with the locate cache so a result can be
    # reproduced and audited after a fallback or a model change.
    profile: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    endpoint: Optional[str] = None
    response_mode: Optional[str] = None
    schema_hash: Optional[str] = None
    prompt_hash: Optional[str] = None
    fallback_used: bool = False
    fallback_reasons: list[str] = Field(default_factory=list)
    fallback_reason: Optional[str] = None
    context_mode: Literal["full", "bm25", "hybrid"] = "full"
    context_fallback_reason: Optional[str] = None
    context_top_k: Optional[int] = None
    context_full_ratio: Optional[float] = None
    candidate_block_count: Optional[int] = None
    document_block_count: Optional[int] = None
    estimated_request_ratio: Optional[float] = None
    direct_full_reason: Optional[str] = None
    reduced_review: Optional[ReducedContextReview] = None
    locate_calls: list[LocateCall] = Field(default_factory=list)
    schema_version: int = LOCATE_SCHEMA_VERSION


def build_payload(doc: SourceDoc, visible: dict[str, str] | None = None) -> str:
    """Serialize blocks into a compact, addressable listing for the model."""
    lines = [
        "Addressable blocks (choose block_id values from this list only):",
        "",
    ]
    for b in doc.blocks:
        lines.append(f"[{b.block_id}] p{b.page} {b.kind}: {visible[b.block_id] if visible is not None else snippet(b)}")
    return "\n".join(lines)


def _system_instruction(spec: TaskSpec) -> str:
    family = get_family(spec.analysis_family)
    field_lines = "\n  - ".join(
        f"{field.role}: {field.label} ({field.arm} arm)"
        for field in family.fields
    )
    sample_size_instruction = (
        "4. SAMPLE SIZE: find the replicate count n behind the reported means. Look "
        "ONLY for a phrase that literally contains 'replicate', 'n = ', or "
        "'triplicate'/'duplicate'; the number attached to that word is n (e.g. "
        "'... x 3 replicates' -> n=3). Ignore counts of sites, sub-samples, plots, "
        "or total samples. Put the exact phrase in note, the integer in value, the "
        "block_id, and n_control/n_treatment if they differ. If no such phrase "
        "exists, leave sample_size null.\n"
    )
    if not family.has_sample_size:
        sample_size_instruction = (
            "4. SAMPLE SIZE: leave sample_size null. This family reads its totals "
            "from the located data table rather than from a separate replicate-count "
            "statement.\n"
        )

    return (
        "You are screening and locating data for a meta-analysis in the domain: "
        f"{spec.domain}.\n\n"
        "Analysis family for this task:\n"
        f"- {family.name}: {family.label}\n"
        "- A completed record in the cockpit will ask the human for these fields:\n  - "
        + field_lines
        + "\n\n"
        "Target response variables to look for (report each under its CANONICAL "
        "name, the bold name before any parentheses, even if the paper uses a "
        "synonym):\n  - "
        + "\n  - ".join(tv.as_prompt_line() for tv in spec.target_variables)
        + "\n\nModerator variables to note (paper level only):\n  - "
        + "\n  - ".join(spec.moderators)
        + "\n\nRecord identity fields (do not bind automatically):\n  - "
        + "\n  - ".join(spec.identity_fields or family.identity_fields)
        + "\n\nSource policy:\n  - "
        + "\n  - ".join(f"{key}={value}" for key, value in spec.source_policy.items())
        + "\n\nYour job has two parts and STRICT limits:\n"
        "1. SCREEN: decide include/exclude, and list which target variables and "
        "moderators are present in the paper.\n"
        "2. LOCATE: for each target variable you find, output the block_id of the "
        "block that contains its data (prefer tables over figures).\n"
        "3. MODERATORS: read each moderator field's paper/site-level value as "
        "printed (e.g. site name, MAP/MAT, soil type/texture, elevation, sampling "
        "depth, study years, climate), with the block_id where you read it. These "
        "are paper-level context, NOT per-row values — report each once.\n"
        + sample_size_instruction
        + "\n"
        "HARD RULES:\n"
        "- Only use block_id values that appear in the provided block list. Never "
        "invent a block_id or describe a location in prose.\n"
        "- Do NOT report any response-variable numbers. Do NOT pair treatment vs "
        "control. Only locate where the variable's data lives.\n"
        "- Prefer a block that contains enough information for the family fields "
        "listed above (for example, binary two-arm records need events and totals "
        "for both arms).\n"
        "- Moderator values ARE allowed (they are single stated facts); copy them "
        "verbatim and cite the block_id. Omit a moderator you cannot find.\n"
        "- If you are unsure a block really contains the variable, set "
        "ambiguous=true rather than omitting it.\n"
        "- In `variable_name`, return the canonical target name from the list "
        "above, NOT the paper's wording, so the same metric aligns across papers.\n"
        "- candidate_structure is an optional free-text hint about layout (e.g. "
        "'rows=treatments, cols=mean/sd/n'); it is a hint, not a commitment."
    )


def resolve_regions(
    doc: SourceDoc,
    raw: LocatorResponse,
    paper_id: str,
    allowed_variables: dict[str, str] | None = None,
) -> tuple[list[LocatedRegion], list[str]]:
    """Attach real geometry to model-chosen block_ids; drop+report invented ones.

    Pure and deterministic — this is the C1 guard, testable without the API.
    """
    regions: list[LocatedRegion] = []
    problems: list[str] = []
    seen: set[str] = set()

    for r in raw.regions:
        block = doc.block(r.block_id)
        if block is None:
            problems.append(
                f"unknown block_id {r.block_id!r} for variable "
                f"{r.variable_name!r} (dropped — model may have invented it)"
            )
            continue
        variable_name = r.variable_name.strip()
        if allowed_variables is not None:
            canonical = allowed_variables.get(variable_name.casefold())
            if canonical is None:
                problems.append(
                    f"unknown target variable {r.variable_name!r} in block "
                    f"{r.block_id!r} (dropped)"
                )
                continue
            variable_name = canonical
        region_id = f"{paper_id}:{block.block_id}:{_slug(variable_name)}"
        if region_id in seen:
            continue
        seen.add(region_id)
        regions.append(
            LocatedRegion(
                region_id=region_id,
                paper_id=paper_id,
                variable_name=variable_name,
                citation=Citation(
                    block_id=block.block_id,
                    page=block.page,
                    bbox=block.bbox,
                    kind=block.kind,
                ),
                candidate_structure=r.candidate_structure,
                ambiguous=r.ambiguous,
            )
        )
    return regions, problems


def resolve_moderators(
    doc: SourceDoc,
    raw: LocatorResponse,
    allowed_fields: dict[str, str] | None = None,
) -> list[ExtractedModerator]:
    """Keep each moderator value; attach a citation when its block_id is real."""
    mods: list[ExtractedModerator] = []
    seen: set[str] = set()
    for m in raw.moderators:
        field = m.field.strip()
        if allowed_fields is not None:
            field = allowed_fields.get(field.casefold(), "")
        if not m.value or not field or _slug(field) in seen:
            continue
        seen.add(_slug(field))
        block = doc.block(m.block_id) if m.block_id else None
        citation = (
            Citation(block_id=block.block_id, page=block.page, bbox=block.bbox, kind=block.kind)
            if block is not None
            else None
        )
        mods.append(ExtractedModerator(field=field, value=m.value, citation=citation))
    return mods


def resolve_sample_size(doc: SourceDoc, raw: LocatorResponse) -> Optional[SampleSize]:
    """Keep the model's n statement; attach a citation when its block_id is real."""
    rs = raw.sample_size
    if rs is None or not (rs.value or rs.n_control or rs.n_treatment):
        return None
    block = doc.block(rs.block_id) if rs.block_id else None
    citation = (
        Citation(block_id=block.block_id, page=block.page, bbox=block.bbox, kind=block.kind)
        if block is not None
        else None
    )
    return SampleSize(
        value=rs.value, n_control=rs.n_control, n_treatment=rs.n_treatment,
        note=rs.note, citation=citation,
    )


def locate(
    doc: SourceDoc,
    spec: TaskSpec = SOIL_AGRI_SPEC,
    model: Optional[str] = None,
    client=None,
    profile: ModelProfile | dict[str, Any] | None = None,
    profile_name: str | None = None,
    *,
    context_mode: Literal["full", "bm25", "hybrid"] = "full",
    embedding_executable: str | None = None,
    top_k: int = 10,
    full_ratio: float = DEFAULT_FULL_RATIO,
) -> LocateOutput:
    """Screen and locate. A reduced context gets at most one full-context retry."""
    if context_mode not in {"full", "bm25", "hybrid"} or top_k < 1:
        raise ValueError("select full, bm25, or hybrid with a positive top_k")
    calls: list[LocateCall] = []
    def run(view, mode, visible=None):
        return _locate_once(view, spec, model, client, profile, profile_name, mode, calls, visible)

    if not 0 < full_ratio <= 1:
        raise ValueError("full_ratio must be in (0, 1]")
    passages = paper_passages(doc.blocks)
    all_visible = excerpts(passages)
    if context_mode == "full":
        return run(doc, "full", all_visible)

    queries = [" ".join([v.name, *v.aliases]) for v in spec.target_variables]
    queries.extend(spec.moderators)
    if get_family(spec.analysis_family).has_sample_size:
        queries.append("replicate replicates replicated triplicate duplicate n")
    orders = rank_passages(passages, queries, mode=context_mode, encoder=embedding_executable)
    selected = {i for order in orders for i in order[:top_k]}
    visible = excerpts(p for i, p in enumerate(passages) if i in selected)
    blocks = [b for b in doc.blocks if b.block_id in visible]
    view = doc.model_copy(update={"blocks": blocks})
    # Provider-independent estimate. Compare both prompts with the same fixed
    # instructions and response schema; provider usage is recorded separately.
    fixed = len(_system_instruction(spec)) + len(json.dumps(_response_schema(), separators=(",", ":")))
    ratio = (fixed + len(build_payload(view, visible))) / (fixed + len(build_payload(doc, all_visible)))
    direct_reason = None
    if not blocks:
        direct_reason = "no lexical candidates"
    elif len(blocks) >= full_ratio * len(doc.blocks):
        direct_reason = "candidate block count reached threshold"
    elif ratio >= full_ratio:
        direct_reason = "estimated request length reached threshold"

    if direct_reason:
        out = run(doc, "full", all_visible)
        if not blocks:
            out.context_fallback_reason = direct_reason  # existing cache convention
    else:
        out = run(view, context_mode, visible)
        retry = _context_retry_reason(out, spec)
        if retry:
            reduced = ReducedContextReview(**out.model_dump(include=set(ReducedContextReview.model_fields)))
            out = run(doc, "full", all_visible)
            out.reduced_review = reduced
            out.context_fallback_reason = retry
    out.context_mode = context_mode
    out.context_top_k = top_k
    out.context_full_ratio = full_ratio
    out.candidate_block_count = len(blocks)
    out.document_block_count = len(doc.blocks)
    out.estimated_request_ratio = ratio
    out.direct_full_reason = direct_reason
    return out

def _context_retry_reason(out: LocateOutput, spec: TaskSpec) -> str | None:
    if not out.screening.include:
        return "screened out with reduced context"
    if not out.regions or all(r.ambiguous for r in out.regions):
        return "no unambiguous target region in reduced context"
    if out.problems or any(m.citation is None for m in out.moderators) or (
        out.sample_size is not None and out.sample_size.citation is None
    ):
        return "unresolved evidence in reduced context"
    canonical = {name.casefold(): v.name for v in spec.target_variables for name in [v.name, *v.aliases]}
    located = {r.variable_name for r in out.regions}
    if any(canonical.get(v.casefold(), v) not in located for v in out.screening.target_variables_present):
        return "reported target has no located region"
    return None


def _locate_once(doc, spec, model, client, profile, profile_name, context, calls, visible=None) -> LocateOutput:
    """Run Tier 1 + Tier 2 over an ingested SourceDoc.

    With no ``profile`` this keeps the original Gemini client behavior.  A
    profile with ``transport: openai_compatible`` uses one-shot chat completion
    with the selected JSON response mode, so hosted and local compatible APIs
    share the same locator validation and region resolution.
    """
    if isinstance(profile, dict):
        profile = ModelProfile.model_validate(profile)

    active_model = model or (profile.model if profile else None)
    provider = profile.transport if profile else "gemini"
    endpoint = profile.resolved_endpoint if profile else None
    requested_response_mode = profile.response_mode if profile else "auto"
    actual_response_mode = requested_response_mode

    system = _system_instruction(spec)
    payload = build_payload(doc, visible)
    schema = _response_schema()
    prompt_hash = _short_hash({"system": system, "payload": payload})

    def record_response(response):
        usage = getattr(response, "usage", None)
        meta = getattr(response, "usage_metadata", None)
        calls.append(LocateCall(
            context=context, block_count=len(doc.blocks), prompt_hash=prompt_hash,
            response_id=getattr(response, "id", None) or getattr(response, "response_id", None),
            response_model=getattr(response, "model", None) or getattr(response, "model_version", None),
            input_tokens=getattr(usage, "prompt_tokens", None) if usage else getattr(meta, "prompt_token_count", None),
            output_tokens=getattr(usage, "completion_tokens", None) if usage else getattr(meta, "candidates_token_count", None),
        ))

    if profile and profile.transport == "openai_compatible":
        parsed, actual_response_mode = _openai_locator_call(
            profile,
            system=system,
            payload=payload,
            schema=schema,
            client=client,
            model=active_model,
            record_response=record_response,
        )
        raw = LocatorResponse.model_validate(parsed)
    else:
        from google.genai import types

        from .extractor import DEFAULT_MODEL, _build_client

        if client is None:
            if profile and (profile.api_key or (
                profile.api_key_value() and profile.resolved_api_key_env != "GOOGLE_API_KEY"
            )):
                from google import genai

                client = genai.Client(api_key=profile.api_key_value())
            else:
                client = _build_client()
        active_model = active_model or DEFAULT_MODEL
        config_kwargs: dict[str, Any] = {
            "system_instruction": system,
            "temperature": 0.0,
            "response_mime_type": "application/json",
        }
        if requested_response_mode in {"auto", "json_schema"}:
            config_kwargs["response_schema"] = schema
        response = client.models.generate_content(
            model=active_model or DEFAULT_MODEL,
            contents=[payload],
            config=types.GenerateContentConfig(**config_kwargs),
        )
        record_response(response)
        parsed = getattr(response, "parsed", None)
        raw = (
            LocatorResponse.model_validate(parsed)
            if parsed is not None
            else LocatorResponse.model_validate_json(response.text)
        )

    out = resolve_locator_response(doc, spec, raw)
    out.profile = profile_name
    out.provider = provider
    out.model = active_model
    out.endpoint = endpoint
    out.response_mode = actual_response_mode
    out.schema_hash = _short_hash(schema)
    out.prompt_hash = prompt_hash
    out.locate_calls = calls
    return out


def resolve_locator_response(doc: SourceDoc, spec: TaskSpec, raw: LocatorResponse) -> LocateOutput:
    """Validate a provider reply and attach geometry from the ingested paper."""
    regions, problems = resolve_regions(
        doc,
        raw,
        doc.doc_id,
        allowed_variables={
            name.casefold(): tv.name
            for tv in spec.target_variables
            for name in [tv.name, *tv.aliases]
        },
    )
    screening = ScreeningResult(
        paper_id=doc.doc_id,
        include=raw.include,
        reason=raw.reason,
        target_variables_present=raw.target_variables_present,
        moderators_present=raw.moderators_present,
    )
    return LocateOutput(
        screening=screening,
        regions=regions,
        target_variables=spec.variable_names,
        moderators=resolve_moderators(
            doc,
            raw,
            allowed_fields={field.casefold(): field for field in spec.moderators},
        ),
        moderator_fields=spec.moderators,
        sample_size=resolve_sample_size(doc, raw),
        problems=problems,
        task_stamp=spec.cache_stamp,
        analysis_family=spec.analysis_family,
        record_covariates=spec.record_covariates,
        identity_fields=spec.identity_fields or get_family(spec.analysis_family).identity_fields,
        source_policy=spec.source_policy,
        schema_version=LOCATE_SCHEMA_VERSION,
        source_sha256=doc.source_sha256,
    )


def _short_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _response_text(response: Any) -> str:
    """Extract assistant text from OpenAI SDK objects and simple test doubles."""
    choices = getattr(response, "choices", None) or []
    if not choices:
        raise RuntimeError("compatible model returned no choices")
    message = getattr(choices[0], "message", None)
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
            else:
                text = getattr(item, "text", None)
            if text:
                parts.append(str(text))
        if parts:
            return "".join(parts)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    raise RuntimeError("compatible model returned an empty message")


def _parse_json_response(text: str) -> LocatorResponse:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError("compatible locator returned a JSON value instead of an object")

    # Some compatible models preserve the semantic shape but rename a field or
    # wrap screening metadata in a nested object. Normalize only those transport
    # aliases before the strict Pydantic contract runs; block IDs and all other
    # locator fields still go through the normal validation path.
    screening = payload.get("screening")
    if isinstance(screening, dict):
        decision = screening.get("decision")
        if "include" not in payload and isinstance(decision, (bool, str)):
            if isinstance(decision, bool):
                payload["include"] = decision
            else:
                payload["include"] = decision.strip().casefold() in {
                    "include",
                    "included",
                    "yes",
                    "true",
                }
        if "reason" not in payload and screening.get("reason") is not None:
            payload["reason"] = screening["reason"]
    decision = payload.get("decision")
    if "include" not in payload and isinstance(decision, (bool, str)):
        if isinstance(decision, bool):
            payload["include"] = decision
        else:
            payload["include"] = decision.strip().casefold() in {
                "include",
                "included",
                "yes",
                "true",
            }
    screen = payload.get("screen")
    if isinstance(screen, dict):
        if "include" not in payload and isinstance(screen.get("include"), bool):
            payload["include"] = screen["include"]
        if "reason" not in payload and screen.get("reason") is not None:
            payload["reason"] = screen["reason"]
        for field in ("target_variables_present", "moderators_present"):
            if field not in payload and field in screen:
                payload[field] = screen[field]
    if "reason" not in payload:
        for key in ("screen_notes", "exclusion_reason"):
            if payload.get(key) is not None:
                payload["reason"] = payload[key]
                break
    # DeepSeek-style locator responses call located regions
    # ``target_variables`` and use ``variable_name`` inside each item. Convert
    # that equivalent shape into the canonical response contract.
    target_variables = payload.get("target_variables")
    if isinstance(target_variables, list) and "regions" not in payload:
        regions = []
        present = []
        candidate_structure = payload.get("candidate_structure")
        for item in target_variables:
            if not isinstance(item, dict):
                continue
            variable_name = item.get("variable_name") or item.get("name")
            block_id = item.get("block_id")
            if variable_name is None or block_id is None:
                continue
            present.append(variable_name)
            region = {
                "block_id": block_id,
                "variable_name": variable_name,
                "ambiguous": bool(item.get("ambiguous", False)),
            }
            if item.get("candidate_structure") is not None:
                region["candidate_structure"] = item["candidate_structure"]
            elif candidate_structure is not None:
                region["candidate_structure"] = candidate_structure
            regions.append(region)
        payload["regions"] = regions
        payload.setdefault("target_variables_present", present)
    moderators = payload.get("moderators")
    if isinstance(moderators, list):
        for moderator in moderators:
            if isinstance(moderator, dict) and "field" not in moderator:
                alias = moderator.get("moderator") or moderator.get("name")
                if alias is not None:
                    moderator["field"] = alias
    return LocatorResponse.model_validate(payload)


def _openai_locator_call(
    profile: ModelProfile,
    *,
    system: str,
    payload: str,
    schema: dict[str, Any],
    client=None,
    model: str | None,
    record_response,
) -> tuple[LocatorResponse, str]:
    """Call an OpenAI-compatible endpoint and validate its structured output.

    ``auto`` first asks for JSON Schema and retries once with JSON Object when an
    endpoint rejects that response format.  This is a protocol compatibility
    retry, not a model fallback; fallback profiles are orchestrated by
    ``prepare_paper`` and are therefore still opt-in.
    """
    if not model:
        raise ValueError("an OpenAI-compatible locator profile requires a model id")
    if client is None:
        api_key = profile.api_key_value()
        if not api_key:
            raise RuntimeError(f"set {profile.resolved_api_key_env} before using this profile")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("install project dependencies before using an OpenAI-compatible profile") from exc
        kwargs: dict[str, Any] = {"api_key": api_key}
        if profile.resolved_endpoint:
            kwargs["base_url"] = profile.resolved_endpoint
        client = OpenAI(**kwargs)

    modes = ["json_schema", "json_object"] if profile.response_mode == "auto" else [profile.response_mode]
    strict_schema = _strict_openai_schema(schema)
    last_error: Exception | None = None
    for mode in modes:
        request: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system + "\nReturn only a JSON object."},
                {"role": "user", "content": payload},
            ],
            "temperature": 0.0,
        }
        if mode == "json_schema":
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "locator_response", "strict": True, "schema": strict_schema},
            }
        else:
            request["response_format"] = {"type": "json_object"}
            request["messages"][0]["content"] += "\nUse this JSON schema:\n" + json.dumps(schema, separators=(",", ":"))
        try:
            response = client.chat.completions.create(**request)
            record_response(response)
            return _parse_json_response(_response_text(response)), mode
        except Exception as exc:
            last_error = exc
            if profile.response_mode != "auto":
                break
    raise RuntimeError(f"compatible locator request failed for profile model {model!r}: {last_error}") from last_error


def _strict_openai_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Make the Pydantic schema acceptable to strict OpenAI-style APIs.

    Strict response formats require every object property to be listed in
    ``required`` and reject additional keys. Optional Pydantic fields already
    carry a nullable branch where needed; defaults such as ``ambiguous`` are
    simply emitted by the model when the field is required.
    """
    if isinstance(schema, list):
        return [_strict_openai_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    # ``default`` and ``title`` are useful documentation in Pydantic's schema
    # but are outside the portable strict-response subset used by many hosted
    # compatible APIs.
    result = {
        key: _strict_openai_schema(value)
        for key, value in schema.items()
        if key not in {"default", "title"}
    }
    if result.get("type") == "object" or "properties" in result:
        properties = result.get("properties", {})
        result["required"] = list(properties)
        result["additionalProperties"] = False
    return result


def _response_schema() -> dict:
    """Inline $defs/$ref for providers that require a flat JSON schema."""
    schema = LocatorResponse.model_json_schema()
    defs = schema.pop("$defs", {})

    def _inline(node):
        if isinstance(node, dict):
            if "$ref" in node:
                ref = node.pop("$ref").split("/")[-1]
                node.update(_inline(defs[ref]))
            return {k: _inline(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_inline(v) for v in node]
        return node

    return _inline(schema)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
