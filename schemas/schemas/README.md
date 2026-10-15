# CareerGraph Data Formats (MS2)

Use these JSON examples to build in parallel. Each program should produce the agreed format, replacing sample content with real data.

## Files

| Example | Contains | Produced by | Used by |
| --- | --- | --- | --- |
| `examples/job.json` | Job details, full JD, and source | Jasper's tracker export | JD parser, retrieval, backend |
| `examples/jd_requirements.json` | Individual JD requirements | JD parser | Retrieval, matching |
| `examples/resume_profile.json` | Education, experience, skills, and resume evidence | Resume extractor | Retrieval, matching |
| `examples/match_result.json` | Requirement results, evidence references, and recommendations | Matching and recommendation code | Backend, frontend |

- **`models.py`** defines the allowed fields and values.
- **`validate.py`** checks the four files and their references.
- **`aliases.py`** adapts the root `shared/normalize.py` helper to the JD's `Skill` model.

The examples use the slides' sample job and resume.

## Shared rules

- Copy source text exactly. Use `null` for missing information.
- Match results cite requirement IDs (`R1`) and resume record or bullet IDs (`ED1`, `E1`, `P1.1`). Requirement IDs belong to a specific job.
- Keep both `raw` and `canonical` skill names. Use the shared alias table for `canonical`.
- `any_of` means one option is enough. Within a qualification option, both degree and years must be satisfied.
- Eligibility results use `met`, `not_met`, or `unknown`. Other requirement results use `supported`, `partial`, `insufficient`, or `uncertain`.
- Fill in the data and processing version fields.

## Skill aliases

Use `normalize_skill(text)` from `aliases.py` to produce a `Skill` record and
`ALIAS_VERSION` for the output's `alias_version`. The original `raw` text stays
unchanged; lookup ignores case, trims surrounding whitespace, and collapses repeated
whitespace. Blank names are rejected; meaningful punctuation such as `.NET` stays.

The shared table is root `data/aliases.json`, version `aliases-v0.3`, adapted from
Shu's v0.2 table with its source commit recorded in the file. It normalizes spellings
such as `sklearn` → `scikit-learn` and `k8s` → `kubernetes`. Related tools stay distinct:
`Keras` is not rewritten as TensorFlow, nor `PySpark` as Spark. Unlisted names use
the same case/whitespace cleanup and are recorded in `Normalizer.unmapped`.

`Normalizer.skill(raw)` returns a dictionary for resume extraction;
`normalize_skill(raw)` returns the equivalent Pydantic `Skill` for JD parsing.
Both read one table and expose its version. Keep `raw` when storing `canonical`,
and use one alias version across both inputs when matching. If re-normalizing old
records, derive names from `raw` and record the new version. Historical examples
retain their original v0.1 metadata. Add a regression and bump the table version
when changing normalization policy; a name match alone does not establish ability.

## Check your files

`jd_parser.parse_job(job, client, model=...)` accepts a validated `Job` and an
existing Google Gen AI client configured for Vertex AI, as in the course examples.
It returns `JDRequirements` using the input job's IDs and parser/alias versions.
Supported skill lists use rules; other input makes one model request whose output
must contain only `requirements`.

The parser checks the shared schema, unique requirement IDs, exact nonblank quotes,
and skill names within their quotes; skill spellings use the shared alias table.
Invalid output raises `ValueError`; model service errors propagate to the caller.
Tests use controlled responses, so they do not establish live extraction accuracy.

Parser v0.2 preserves uncertain conditions for review. Multiple skills resolve as
alternatives only when their source names form an explicit comma/`or` list; an
`and` list must be separate requirements or stay unresolved. Split alternatives
with the same quote, priority, and section are recombined into one record.
Qualification quotes
mentioning pursuing/enrollment status or an internship agreement stay unresolved,
because degree and years alone cannot represent those gates. Required conditions
use eligibility priority; preferred ones stay preferred. In both fallbacks,
the quote is retained and structured fields are cleared. These are
small guards for observed errors, not a general language parser or accuracy guarantee.

Parser v0.3 additionally checks the entire qualification quote against a narrow
degree/year format and compares its paths with the model's values. Plain degree,
years, and degree-plus-years alternatives can resolve. Degree subjects, specialized
experience, enrollment and other unsupported wording stay unresolved, with both
structured fields cleared. Required qualifications use eligibility; preferred ones
stay preferred. A capability carrying qualification fields is reclassified only
when its quote starts with an explicit degree or numeric year condition; otherwise
the suspect fields are cleared for review. No qualification is inferred from a
capability without those fields. This guard checks returned quotes, not missing
requirements or conditions omitted from a quote. The prompt now asks for all
capabilities and employment conditions; coverage still needs a source review.

Parser v0.4 first accepts complete lists under exact `Required skills:` or
`Preferred skills:` headings, with `- ` bullets containing shared known names.
Blank lines and surrounding indentation are ignored. Single skills, simple `and`
lists (separate requirements) and `or` lists (one alternatives group) need no model.
The quote retains the full bullet content without its marker; raw names keep case
and internal whitespace. Results use `parsed_by=rule` and the same validation.
Unknown skills, narrative, conditions, mixed logic, overlapping/repeated names in
a combined bullet, other headings/markers, or an empty result trigger one call with
the entire unchanged JD; no partial rules merge.
Whole names such as `Weights and Biases` are recognized first, but compound wording
such as `Weights and Biases and SQL` falls back. This deliberately small grammar
does not cover ordinary prose JDs. The reviewed live samples still use LLM extraction.

Run from this folder with Pydantic 2 installed:

```bash
python validate.py              # Check examples/
python validate.py my_outputs/  # Check your own four files
python -m unittest discover -s tests -v  # Check snapshot, aliases, and parser
```

Checks formats, JD quotes, evidence references, a result for every requirement, and consistent job IDs. Passing does not prove the matching decisions are correct; resume quotes also need separate checks.

## Change a format

Formats can change. Update `models.py` and affected examples together, run validation, and notify teammates so they can update their code.

## Run the JD batch parser

From the repository root, install the two direct dependencies with uv:

```bash
uv venv
uv pip install -r pyproject.toml
.venv/bin/python schemas/schemas/parse_jobs.py --help
```

Set `GCP_PROJECT`, `GEMINI_MODEL`, and `GOOGLE_APPLICATION_CREDENTIALS` to your
course project, an enabled model, and an existing credential JSON file path.
The default location is `global`; override with `GCP_LOCATION` or `--location`.
Start with one job; removing `--limit 1` processes the entire snapshot.

```bash
.venv/bin/python schemas/schemas/parse_jobs.py --input schemas/schemas/job.json \
  --output outputs/requirements.jsonl --model "$GEMINI_MODEL" --limit 1
docker build -t careergraph-jd .
mkdir -p outputs
docker run --rm -e GCP_PROJECT -e GCP_LOCATION \
  -e GOOGLE_APPLICATION_CREDENTIALS=/run/credentials.json \
  -v "$GOOGLE_APPLICATION_CREDENTIALS:/run/credentials.json:ro" \
  -v "$PWD/outputs:/outputs" careergraph-jd --input job.json \
  --output /outputs/requirements-docker.jsonl --model "$GEMINI_MODEL" --limit 1
```

Input may be one job object or an array. Output is one validated `JDRequirements`
JSON object per line, preserving snapshot IDs and parser/alias versions. All input
records validate before model calls. Failed parsing creates no output, although
earlier calls may incur usage. Existing output files are never overwritten.
Progress logs identify jobs and the chosen model. Credentials are mounted at run
time, never copied into the image. Direct dependencies are pinned; transitive
dependencies are not locked in this initial small setup.

After building the image, run the tests and network-disabled container smoke check:

```bash
cd schemas/schemas
CAREERGRAPH_TEST_IMAGE=careergraph-jd ../../.venv/bin/python -m unittest discover -s tests -v
../../.venv/bin/python validate.py
```

These checks use controlled model responses. Review live extracted requirements
against their source descriptions before using them for matching.
