# resume-extractor

Extract structured data from `.txt` or `.pdf` resumes into `resume_profile.json`, using the `ResumeProfile` schema in `schemas/models.py`.

The LLM identifies sections and fields. Code copies the source text, checks extracted values against the resume, and normalizes skill names with `data/aliases.json`.

## Quick start

```bash
cd src/resume-extractor
pip install pydantic openai google-auth requests pytest
# For PDF input:
pip install pdfplumber

gcloud auth application-default login
export OPENAI_BASE_URL=https://aiplatform.googleapis.com/v1/projects/careergraph-511700/locations/global/endpoints/openapi
export OPENAI_MODEL=openai/gpt-oss-20b-maas

python extract.py path/to/resume.txt --role DS --level new_grad --out out/
```

Requires the Vertex AI User role on `careergraph-511700`. In PowerShell, set variables with `$env:OPENAI_MODEL = "..."` instead of `export`.

Outputs: `resume_profile.json` and `extraction_report.json`.

To run offline with a saved LLM response:

```bash
python extract.py tests/example_resume.txt --role DE --level new_grad --layout tests/example_llm_layout.json
```

Responses are cached in `.cache/` by model, prompt, and resume. Bump `PROMPT_VERSION` in `prompt.py` when changing the prompt.

## How it works

1. **Preprocess** (`preprocess.py`): redact emails, phone numbers, and links; number non-empty lines and mark bullets.
2. **Identify** (`prompt.py`, `llm.py`): assign line IDs to education, experience, projects, skills, or ignored content; identify fields and skills from those lines.
3. **Build** (`build.py`): copy source text, drop unsupported fields, fill missing dates and employment details using fixed patterns, normalize skills, and assign evidence IDs.
4. **Validate** (`extract.py`): validate against `ResumeProfile` and write both output files.

Missing content lines or invalid line IDs trigger one retry. Resume instructions are treated as data and ignored.

## Tests

```bash
pytest -q              # 21 code tests; no API needed
python run_batch.py    # Extract and score all 8 test resumes
```

In the recorded v0.2 run, all 8 synthetic resumes passed. Cases cover wrapped bullets, multiline headers, grouped skills, vague descriptions, research/TA/contract roles, prompt injection, messy formatting, and dense resumes. All 4 unsupported LLM claims were dropped.

Fixtures are in `tests/resumes/`; expected results are in `expectations.json`.

The run used `openai/gpt-oss-20b-maas` on Vertex AI: roughly 4 seconds and $0.0005 per resume.

## Limitations

- `employment_type` stores one value, so it cannot represent both research and part-time status. A proposed fix is to split it into `role_type` and `commitment`.
- Generic terms such as “regression” and “DAGs” may appear as skills; filtering during matching is still undecided.
- PDF input is supported but has not been tested on real PDFs.
- Names are not redacted. Use synthetic or consented resumes, and never commit real resumes.
