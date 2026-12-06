# MetaExtract

MetaExtract helps researchers collect treatment and control measurements for meta-analysis.
AI locates candidate evidence in a paper. In the local **verification cockpit**, a reviewer
checks each value against the PDF before adding it to a record.

[Try the offline demo](#try-the-offline-demo) · [Evaluation status](#evaluation-status) · [中文指南](使用说明.md)

## Can the locator find the row from a metric alone?

We gave DeepSeek one target, **carbon concentration in the light particulate organic matter fraction**.
MetaExtract parsed the full 13-page paper and sent numbered text excerpts from all 278 PDF blocks.
The task supplied no table number, printed row label, target values or candidate list beyond the paper itself.

<picture>
  <source media="(prefers-reduced-motion: reduce) and (max-width: 600px)" srcset="docs/images/ai-locator-mobile.png">
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/ai-locator.png">
  <source media="(max-width: 600px)" srcset="docs/images/ai-locator-mobile.gif">
  <img src="docs/images/ai-locator.gif" alt="Replay of a real DeepSeek call. One metric produces two PDF block IDs. Selecting each opens its C-Light row with the column headers visible. On page 10, changing 18.7 to 18.9 removes its highlight and raises a warning.">
</picture>

The model returned two block IDs in one call. MetaExtract looked up each ID’s page and coordinates
in the PDF index and built **Located regions** from the reply. The GIF replays that saved reply
and shows the actual cockpit. Blue outlines the selected block. Red marks numbers found on the page.

| Returned block | What the original column headers say |
| --- | --- |
| `p9.b11` · Table 2 | Under **Tillage effect**, CA is **17.6%** and Conventional is **18.7%**. |
| `p10.b15` · Table 3 | At **0–10 cm**, CA is **18.7%** and Conventional is **19.5%**. |

Both rows are labeled **C-Light (%)**. Finding `18.7` alone cannot tell you which group it belongs to.
This run shows the locator found these two rows in one paper. A reviewer still needs to check
the group and depth before recording a value.

[Metric](src/metaextract/demo_assets/locator-run/metric.yaml) ·
[Exact request body](src/metaextract/demo_assets/locator-run/request.json) ·
[Original model reply](src/metaextract/demo_assets/locator-run/response.json) ·
[Run details and fresh-run instructions](src/metaextract/demo_assets/locator-run/README.md)

Tables from [Manzeke-Kangara et al. (2025)](https://doi.org/10.3389/fsoil.2024.1481275),
*Frontiers in Soil Science*, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
[Original PDF](src/metaextract/demo_assets/Malawi.pdf) · [Full cockpit screenshot](docs/images/ai-locator-cockpit.png) ·
[Source and attribution](src/metaextract/demo_assets/SOURCE.md)

## Try the offline demo

From a checkout of this repository, run the following in a Python 3.10+ environment.

```bash
python -m pip install -e ".[app]"
python -m streamlit run app/cockpit.py -- --demo
```

1. Click **Show recorded reply**, then **Build Located regions**. This replays the saved response using the same block resolver as an online call. No API key is needed.
2. Open **Page 9 · p9.b11** and **Page 10 · p10.b15**. Read the blue-outlined row against the headers on each page.
3. On page 10, enter **Conventional** as the control group and **CA** as the treatment group. Enter `19.5` for **Control mean** and `18.7` for **Treatment mean**, pressing Enter after each value.

### When a value is missing

Change the treatment mean to `18.9` and press Enter. The cockpit keeps your entry and displays
**“Not found on page 10 (typo?): Xe”**. Here, `Xe` means *treatment mean*. Its red outline disappears
while the control value `19.5` stays marked. Restore `18.7` and the warning clears.
A page match checks whether a number occurs on that page. Check the row and column before accepting it.

## Why This Project Exists

Meta-analysis depends on careful manual extraction of treatment-control values:
means, standard deviations, sample sizes, experimental context, and source
provenance. Those values are often buried in tables, figure panels, captions, or
methods sections, and a silent transcription error can directly affect the
computed effect size.

This project asks a narrower engineering question:

> Can AI make the extraction workflow faster while keeping every value auditable
> against the source paper?

The current design therefore prioritizes evidence, review, and measurement over
full automation.

## Current Implementation

The repository includes a batch extractor, an interactive review cockpit and an optional agent.

### 1. Package and CLI baseline

The original `metaextract` package supports:

- Gemini PDF input with Pydantic structured output
- typed extraction models for study metadata and treatment-control rows
- validation rules that emit `qa_flags` instead of silently dropping rows
- flattening into a tidy CSV format
- batch processing with optional JSON caching
- an evaluator for comparing predicted rows with hand-extracted ground truth

Key modules:

```text
src/metaextract/
  cli.py          Command-line interface
  extractor.py    Gemini PDF call and structured response parsing
  schema.py       Pydantic models for extraction results
  validator.py    Data-quality checks and QA flag generation
  flatten.py      Conversion from nested results to tidy CSV rows
  pipeline.py     Batch processing, retry logic, caching, and run summaries
  evaluate.py     Comparison against hand-extracted ground truth
```

### 2. Verification cockpit prototype

The newer direction is a local-first verification cockpit. Instead of trusting
the model to silently transcribe every number, the workflow emphasizes:

- deterministic PDF ingest with page, block, and word-level bounding boxes
- AI-assisted screening and location of relevant table or figure regions
- click-to-evidence review, where selected regions are rendered next to the PDF
- human-filled or human-confirmed values with source provenance
- geometry-assisted table parsing for simple table layouts
- deterministic sample-size candidate detection for common `n` statements
- cached paper runs for repeatable offline review
- **automatic progress saving** so a review can be paused and resumed across
  sessions (see below)

Records assembled in the cockpit are autosaved per paper, so closing the tab or
restarting the server does not lose work — reopening the same paper restores the
records and the bound moderators. Two files are written under `data/reviews/`
(git-ignored, local-only):

- `{study}.json` — the current draft (records + bound moderators), rewritten on
  every change and reloaded on open.
- `{study}.log.csv` — an append-only audit trail (add / accept / delete, each
  with a UTC timestamp) for review history.

Related files:

```text
app/cockpit.py                 Streamlit verification cockpit
src/metaextract/ingest.py       PDF -> SourceDoc with geometry
src/metaextract/sourcedoc.py    addressable source-document model
src/metaextract/highlight.py    value-to-bounding-box matching
src/metaextract/locate.py       AI-assisted screen + locate stage
src/metaextract/records.py      located-region and extraction-slot models
src/metaextract/reviewstore.py  durable draft + audit log (resume across sessions)
src/metaextract/tabular.py      geometry-assisted table pairing
src/metaextract/sampling.py     deterministic sample-size candidates
src/metaextract/render.py       PDF page rendering with highlights
```

### 3. Bounded extraction agent (optional)

On top of the two layers above there is an optional **agent layer**
(`src/metaextract/agent/`): an autonomous tool-use loop that assembles
treatment-vs-control records from an already-located paper, instead of a human
clicking each region in the cockpit. It is deliberately *bounded* — it inherits
the same deterministic grounding gate the cockpit uses, so every number it commits
must ground against its cited block, and anything it cannot ground (or any
row-identity match it should not automate, like a merged multi-row table block) is
flagged for a human rather than silently written.

The agent is provider-pluggable behind one planner protocol:

- `ReplayPlanner` — a deterministic, offline policy (no API key) that runs the
  demo and the test suite.
- `GeminiPlanner` — the live LLM policy (Gemini function-calling), same tools and
  same gate.
- `OpenAICompatiblePlanner` — one shared adapter for DeepSeek and other providers
  that expose OpenAI-compatible tool calls.

```bash
# offline, over a cached paper — no API key needed
metaextract agent P1 --report data/outputs/agent_run_P1.json
python scripts/agent_demo.py P1

# live Gemini policy (backward-compatible shortcut)
metaextract agent P1 --online

# live DeepSeek policy
export DEEPSEEK_API_KEY="your-api-key"
metaextract agent P1 --provider deepseek --model deepseek-v4-flash

# any OpenAI-compatible endpoint
metaextract agent P1 --provider openai-compatible \
  --base-url https://provider.example/v1 --model provider-model
```

See [docs/AGENT.md](docs/AGENT.md) for the architecture, the tool list, and an
honest account of what the grounding gate catches and what it does not.

## Evaluation Status

[![CI](https://github.com/zxjzxjnb/LLM-assisted-data-extraction-tool-for-Meta-analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/zxjzxjnb/LLM-assisted-data-extraction-tool-for-Meta-analysis/actions/workflows/ci.yml)

This is a research prototype. Evaluation on soil and land-use studies is ongoing.

- Deterministic unit tests cover validation, location resolution, highlighting,
  sampling candidates, and table-geometry helpers.
- The local demo workspace has cached P1-P12 paper experiments; PDFs and caches
  are excluded from a source checkout and require the separate demo package or
  locally prepared inputs.
- One clean table paper has been used as a smoke test for geometry-assisted
  pairing against hand extraction.
- Corpus-level location and value checks exist in `scripts/benchmark.py`,
  `scripts/bench_values.py`, and `scripts/eval_against_gt.py`.
- The current evidence supports the human-in-the-loop direction, not a claim
  that the system can fully automate extraction across all paper formats.

`verified` has a narrow machine meaning: all required fields are present and the
highlightable values pass exact-token grounding against the cited block. It does
not prove row/column identity, unit comparability, or human approval; the cockpit
only offers an analysis export after its record validator passes.

The main open problem is generalization across diverse table and figure formats.
Simple normal tables can benefit from geometry-assisted pairing; transposed,
nested, or figure-heavy papers still require manual confirmation or digitization.

## Documentation Status

| Document | Status | How to read it |
| --- | --- | --- |
| [README.md](README.md) | Current public overview | Best entry point for the repository's present scope and limitations |
| [docs/writeup.md](docs/writeup.md) | Draft project writeup | Explains the motivation and design, but the results section still contains TBD placeholders |
| [docs/ARCHITECTURE_v2.md](docs/ARCHITECTURE_v2.md) | Design proposal | A schema-driven next-version architecture; not a statement of fully shipped code |
| [docs/ARCHITECTURE_v3.md](docs/ARCHITECTURE_v3.md) | Active cockpit blueprint | Most closely matches the current product direction and implemented prototype modules |
| [docs/AGENT.md](docs/AGENT.md) | Agent layer (scaffolding) | The optional bounded-autonomy agent: loop, tools, and what the grounding gate does and does not catch |

## Installation

```bash
pip install -e .
```

For development, install optional dependencies:

```bash
pip install -e ".[dev]"
```

Create a `.env` file or export the required environment variable for the default
Gemini locator:

```bash
export GOOGLE_API_KEY="your-api-key"
```

To use a compatible model, configure a profile as described below and export the
key named by that profile's `api_key_env`.

For the DeepSeek agent planner, export its key separately:

```bash
export DEEPSEEK_API_KEY="your-api-key"
```

For Vertex AI, configure the relevant Google Cloud environment variables:

```bash
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT="your-project"
export GOOGLE_CLOUD_LOCATION="us-central1"
```

## Usage

Run the baseline extractor over a folder of PDFs:

```bash
metaextract run \
  --input data/sample_papers \
  --out data/outputs/extracted.csv \
  --cache data/outputs/cache
```

Evaluate predicted rows against hand-extracted ground truth:

```bash
metaextract eval \
  --pred data/outputs/extracted.csv \
  --truth eval/ground_truth/truth.csv \
  --tol 0.05 \
  --report data/outputs/evaluation_report.json
```

The example truth file is not included in a source checkout; provide your own
reviewed CSV or evaluation fixture before running this command.

Launch the local cockpit prototype after installing development dependencies:

```bash
streamlit run app/cockpit.py
```

The cockpit reads cached paper artifacts from `data/cache/`. To refresh a cached
study from `data/sample_papers/{study}.pdf`, use:

```bash
python scripts/prepare_paper.py P1
```

The locator can also use any OpenAI-compatible endpoint through a named profile.
Copy `data/model_profiles.example.yaml` to `data/model_profiles.yaml`, set the
API-key environment variable, and select the profile:

```bash
export METAEXTRACT_MODEL_PROFILES=data/model_profiles.yaml
export DASHSCOPE_API_KEY=your-key
python scripts/prepare_paper.py P1 --profile qwen
```

Each profile controls `endpoint`, `model`, `api_key_env`, and `response_mode`
(`auto`, `json_schema`, or `json_object`). The built-in Gemini profile and every
profile with `fallbacks: []` run without switching models. Add profile names to
`fallbacks` only when a model switch is explicitly wanted; the cache records the
profile, endpoint, response mode, and fallback reasons used for that paper.

### Paper-local retrieval for paper preparation

Run `python scripts/prepare_paper.py P5 --context bm25` for keyword retrieval, or use `--context hybrid` to combine BM25 with local English sentence embeddings. The default is `full`. Use `--output-root PATH` to keep experimental caches under a separate `PATH/data/cache`.

The locator detects contiguous table captions, single-line headers and aligned data rows from PDF word positions. A recognized row carries the printed column order, units, caption and original block ID. Other blocks retain the 320-character preview. Each metric (including aliases), moderator and applicable replicate-count query retrieves up to `--top-k 10` passages. The model sees the union in source order. Multiple rows from one table block share a citation to that block.

Hybrid mode uses equal-weight reciprocal rank fusion (constant 60). The bundled encoder runs locally with Swift and Apple's revision 1 English sentence embedding on macOS. On another platform, pass `--embedding-executable PATH` to a compatible local encoder. It takes a JSON array of strings on stdin and writes one equal-length numeric JSON vector per line, in input order.

If no candidates are available, or if selected blocks or estimated request length reach `--full-ratio` (default 0.8), the locator submits all block previews directly. An exclusion, ambiguous-only result, unresolved citation, or declared target without a region triggers a full-context recheck. The cache records the routing decision and provider-reported usage. For the paired experiment and the P5 source row, see [the 12-paper retrieval evaluation](eval/row_retrieval/README.md).

## Benchmark and Development Commands

Run deterministic tests:

```bash
pytest
```

Run location-oriented corpus checks over cached papers:

```bash
python scripts/benchmark.py
```

Run value-recall checks for table-like cached papers:

```bash
python scripts/bench_values.py
```

Run the one-paper ground-truth comparison script:

```bash
python scripts/eval_against_gt.py
```

These scripts are evaluation scaffolding, not a final benchmark suite. Their
results should be interpreted together with the cache coverage, paper type mix,
and known anomalies described in the architecture notes.

## Target Extraction Fields

The baseline schema and cockpit export logic are designed around:

- study metadata, including first author and publication year
- location, climate, and soil background moderators
- experimental design information
- paired treatment-control response variables
- treatment mean, SD, and sample size
- control mean, SD, and sample size
- source provenance such as table, figure, page, block, or evidence span
- QA flags or review status for risky rows

The intended downstream output is a reviewed, meta-analysis-ready table rather
than raw unverified model output.

## Changing target metrics (task packs)

Which metrics the locate-and-review workflow looks for is **not hard-coded** —
it lives in an editable YAML *task pack* under `data/taskpacks/`. Researchers
swap target metrics by editing that file alone, no code change:

```yaml
domain: soil_C_fractions_landuse
target_variables:
  - name: soil organic carbon        # canonical name (export column + cross-paper match)
    aliases: [SOC, TOC, organic carbon]   # synonyms papers use; normalized back to `name`
    unit_hint: g/kg
  - name: MBC
    aliases: [microbial biomass carbon]
moderators:
  - mean annual temperature
  - soil type
```

Workflow:

- **Bootstrap a pack from an existing Excel:** `python scripts/export_taskpack.py`
  imports the column vocabulary into `data/taskpacks/soil_C_fractions.yaml` as a
  starting point to edit.
- **Add aliases / units, or add/remove metrics:** edit the YAML.
- **Apply it:** `python scripts/prepare_paper.py P1` loads the default pack;
  point at another with `METAEXTRACT_TASKPACK=path/to/pack.yaml`.
- **Apply it to batch extraction guidance:** `metaextract run --taskpack
  data/taskpacks/soil_C_fractions.yaml --input ... --out ...` passes the same
  domain, canonical names, aliases, and unit hints into the extraction prompt.
- Adding or removing a metric requires a fresh `prepare_paper` locate pass for
  cached cockpit papers; otherwise the cockpit will still show the older cached
  located regions.

`TaskSpec.from_yaml()` / `to_yaml()` load and save packs programmatically, and a
bare string is still accepted wherever a metric is expected (so existing
GT-derived specs keep working).

Note: `--taskpack` constrains the model prompt and cache identity, but the
auto-extract path (`metaextract run` / `run_folder`) still emits to the fixed,
soil-specific schema in `schema.py`. So on that path, target-variable names from
any domain are honored, but task pack **moderators outside the soil schema are
not captured** — they are omitted from the prompt rather than silently dropped
(see `SCHEMA_NATIVE_DOMAINS` in `extractor.py`). The locate → cockpit path is
fully domain-general; generalizing the auto-extract schema is future work.

## Analysis families (which numbers a record holds)

Different meta-analysis designs collect different numbers per data point. A task
pack picks one with `analysis_family`; the cockpit builds its whole input form
(the slots, the auto-pairing fast path, the n picker, the export columns) from
that choice — nothing is hard-coded per design. Families are defined in
`src/metaextract/families.py`.

```yaml
domain: my_meta
analysis_family: continuous_two_arm   # default — omit to get this
target_variables:
  - name: soil organic carbon
    aliases: [SOC, TOC]
```

| Family | Per-record fields | Effect sizes | Status |
| --- | --- | --- | --- |
| `continuous_two_arm` (default) | `mean/sd/n` per arm (`Xc Sc Nc Xe Se Ne`) | lnRR, SMD / Hedges' g | **Smoke-tested** on the soil/land-use corpus (P1–P12); not a corpus-wide accuracy claim |
| `binary_two_arm` | `events/total` per arm | OR, RR | ⚠️ **Experimental — structurally supported, never tested on real binary-outcome papers** |

> ⚠️ **`binary_two_arm` and any future non-default family are untested.** The
> form renders and records export, but locate accuracy, the sample-size finder
> (it only recognizes "replicate/triplicate" wording, which medical/clinical
> papers don't use), and the validators were only ever measured on continuous
> soil-ecology papers. **If you try a non-default family on real papers, please
> open an issue with what worked and what didn't** — that feedback is what turns
> "structurally supported" into "validated". Omitting `analysis_family` keeps the
> validated continuous behavior unchanged.

## Per-record covariates (depth, fraction, …)

Some covariates vary **row to row**, not per paper. A single table often reports
one variable at several soil depths (e.g. `0–20`, `20–40`, `40–60` cm), so the
depth belongs on each record, not bound once to the whole paper. Declaring it as
a `record_covariate` gives the cockpit a dedicated per-record field and exports
it as its own column — instead of jamming the depth into the group name or
forcing one depth onto every record.

```yaml
domain: soil_C_fractions_landuse
target_variables: [ ... ]
moderators:                 # paper/site-level: one value bound to every record
  - Experimental site
  - Soil type
record_covariates:          # per-record: filled per row, one column each
  - Depth cm
```

- **`moderators`** are paper-level — the human binds one value that broadcasts to
  every exported record (`{**bound, **record}`).
- **`record_covariates`** are per-record — the cockpit shows one input per name in
  the entry form; you fill it for each record, and each exports as its own column.
  Locate never guesses the value (assigning the right depth to a row is the kind
  of matching deliberately left to the human).

Covariate names are validated against the structural columns, the family's value
fields, and the moderator names, so a name collision fails the pack loudly rather
than silently overwriting a column on export. Adding or removing a covariate
changes the task-pack stamp, so re-run `prepare_paper.py` for cached papers (a
covariate-free pack keeps the old stamp, so existing continuous caches/drafts are
untouched).

## Roadmap

- tighten the cockpit export path for reviewed records
- per-record covariates now separate row-level values (e.g. depth) from
  paper-level moderators; next: a batch helper that reuses one control across
  treatments while keeping each record's covariates (revives the fast path on
  transposed/nested tables, where auto-pairing can't)
- add more explicit review logs and provenance reports
- improve support for figure digitization handoff
- expand evaluation beyond smoke tests into a larger curated ground-truth set
- report measured location recall, value recovery, correction rate, and review
  time per verified record

## Project Boundary

This project is a practical extraction and verification tool, not a full
meta-analysis platform. It does not replace effect-size modeling, statistical
synthesis, or expert review. Its goal is to make the evidence-gathering stage
faster, more inspectable, and easier to audit.

## License

The code is licensed under the [MIT License](LICENSE). The bundled paper and its
reproductions in the demo are [CC BY 4.0](src/metaextract/demo_assets/SOURCE.md).
