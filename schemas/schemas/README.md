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

The examples use the slides' sample job and resume.

## Shared rules

- Copy source text exactly. Use `null` for missing information.
- Match results cite requirement IDs (`R1`) and resume record or bullet IDs (`ED1`, `E1`, `P1.1`). Requirement IDs belong to a specific job.
- Keep both `raw` and `canonical` skill names. Use the shared alias table for `canonical`.
- `any_of` means one option is enough. Within a qualification option, both degree and years must be satisfied.
- Eligibility results use `met`, `not_met`, or `unknown`. Other requirement results use `supported`, `partial`, `insufficient`, or `uncertain`.
- Fill in the data and processing version fields.

## Check your files

Run from this folder with Pydantic 2 installed:

```bash
python validate.py              # Check examples/
python validate.py my_outputs/  # Check your own four files
```

Checks formats, JD quotes, evidence references, a result for every requirement, and consistent job IDs. Passing does not prove the matching decisions are correct; resume quotes also need separate checks.

## Change a format

Formats can change. Update `models.py` and affected examples together, run validation, and notify teammates so they can update their code.
