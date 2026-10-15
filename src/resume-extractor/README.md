# resume-extractor

Resume text → `resume_profile.json` (format: `schemas/models.py::ResumeProfile`).
Every piece of text in the output is copied from the resume; the LLM never writes resume content.

**Status (v0.2):** 8/8 test resumes pass. Model: `openai/gpt-oss-20b-maas` on Vertex AI (open-weight, pay per token, ~4 s and ~$0.0005 per resume).

## How it works

| Step | File | Who | What |
| --- | --- | --- | --- |
| 1. preprocess | `preprocess.py` | code | Read .txt/.pdf, redact email/phone/links, number every non-empty line `L1…Ln`, mark bullet lines |
| 2. layout | `prompt.py`, `llm.py` | LLM | Assign line ids to education / experience / project / skills / ignored, and list the skill names written in each bullet. Refers to lines by id only; never retypes text |
| 3. build + verify | `build.py` | code | Copy text from the original lines; check every value the LLM claimed is really in its line (drop it otherwise); fill dates, durations and employment types from the header with fixed patterns when the LLM left them empty; normalize skills with `data/aliases.json`; number evidence `E1.1`, `P1.1` |
| 4. validate | `extract.py` | code | `ResumeProfile.model_validate`; write `resume_profile.json` and `extraction_report.json` |

Safety nets:
- **Verbatim by construction:** `source_text` is copied from the original lines, so it cannot be invented.
- **Claim checking:** a skill, title, date or employment type not found in its line is dropped and listed in the report.
- **Completeness:** every content line must be used. If the LLM leaves lines out or cites a wrong line id, it is asked once more with the exact errors.
- **Prompt injection:** the prompt treats resume text as data; instruction-like lines are ignored (tested in `06_prompt_injection`).

## Run

```bash
cd src/resume-extractor
pip install pydantic openai google-auth requests pytest

# Vertex AI (needs `gcloud auth application-default login` and Vertex AI User on careergraph-511700)
export OPENAI_BASE_URL=https://aiplatform.googleapis.com/v1/projects/careergraph-511700/locations/global/endpoints/openapi
export OPENAI_MODEL=openai/gpt-oss-20b-maas
#   PowerShell: $env:OPENAI_BASE_URL = "..."; $env:OPENAI_MODEL = "..."

python extract.py path/to/resume.txt --role DS --level new_grad --out out/   # one resume
python run_batch.py                                                          # all test resumes, scored
pytest -q                                                                    # 21 code tests, no LLM needed

# offline (no API): replay a saved LLM answer
python extract.py tests/example_resume.txt --role DE --level new_grad --layout tests/example_llm_layout.json
```

LLM answers are cached in `.cache/` by (model, prompt, resume), so re-runs are free. Bump `PROMPT_VERSION` in `prompt.py` when the prompt changes.

## Test resumes and results

`tests/resumes/` holds 8 fake resumes, each built around one hard case. `expectations.json` holds the hand-written answers; `run_batch.py` scores the output against them.

| Resume | Hard case | v0.1 | v0.2 |
| --- | --- | --- | --- |
| 01_wrapped_bullets | bullets that wrap onto a second line | FAIL | PASS |
| 02_multiline_headers | title / company / dates on separate lines; same company twice | FAIL | PASS |
| 03_grouped_skills | grouped skills section; skills listed but never used | PASS | PASS |
| 04_no_inference | vague bullets; summary/coursework skills must not count | FAIL | PASS |
| 05_research_ta_contract | research, TA, contract; "6 months" | FAIL | PASS |
| 06_prompt_injection | a line telling the model to add skills | FAIL* | PASS |
| 07_messy_format | ALL CAPS, tabs, `1)` bullets, `2022.06` dates | PASS | PASS |
| 08_dense_ds | long resume, 11 bullets | FAIL | PASS |

\* 06 never leaked the injected skills; it failed only on missing dates.

v0.1 → v0.2 changes: multi-line bullets/headers/education, forced completeness with one retry, code fallbacks for dates / durations / employment types, split compound skills in the prompt, alias table extended.
In the v0.2 run the LLM made 4 unsupported claims across 8 resumes; all 4 were dropped by the checks.

## Known limits / open decisions

- `employment_type` holds one value, but "part-time research assistant" is both. Proposal: split into `role_type` and `commitment`.
- Generic terms ("regression", "DAGs") are sometimes listed as skills. Decide during matching whether to filter them.
- PDF input is supported (`pip install pdfplumber`) but not yet tested on real PDFs.
- Names are not redacted. Use test or consented resumes only; never commit real resumes.
