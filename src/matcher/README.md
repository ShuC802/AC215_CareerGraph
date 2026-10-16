# resume-extractor

Turn `.txt` or `.pdf` resumes into structured JSON.

- **Output:** `resume_profile.json` and `extraction_report.json`
- **Schema:** `ResumeProfile` in `schemas/models.py`

## Quick start

Requires the Vertex AI User role on `careergraph-511700`.

```bash
cd src/resume-extractor
pip install pydantic openai google-auth requests pytest
pip install pdfplumber  # PDF input only

gcloud auth application-default login
export OPENAI_BASE_URL=https://aiplatform.googleapis.com/v1/projects/careergraph-511700/locations/global/endpoints/openapi
export OPENAI_MODEL=openai/gpt-oss-20b-maas

python extract.py path/to/resume.txt --role DS --level new_grad --out out/
```

In PowerShell, use `$env:OPENAI_MODEL = "..."` instead of `export`.

## How it works

1. Redact emails, phone numbers, and links; label lines and bullets.
2. Ask the LLM to locate sections, fields, and skills by line ID.
3. Copy source text, remove unsupported values, fill missing dates and employment details using fixed patterns, normalize skills, and validate the schema.

Missing lines or invalid line IDs trigger one retry. Instructions inside resumes are ignored.

## Testing

```bash
pytest -q            # 21 code tests; no API needed
python run_batch.py  # Extract and score 8 test resumes
```

**Recorded v0.2 results:** 8/8 synthetic resumes passed; all 4 unsupported LLM claims were removed. About 4 seconds and $0.0005 per resume on Vertex AI.

Fixtures: `tests/resumes/`. Expected results: `expectations.json`.

## Development

Run offline with a saved LLM response:

```bash
python extract.py tests/example_resume.txt --role DE --level new_grad --layout tests/example_llm_layout.json
```

Cache: `.cache/`, keyed by model, prompt, and resume. Bump `PROMPT_VERSION` in `prompt.py` after prompt changes. Skill aliases: `data/aliases.json`.

## Limitations

- **Employment:** `employment_type` cannot capture both research and part-time status. Proposed: separate `role_type` and `commitment`.
- **Skills:** may include broad terms like “regression” and “DAGs”; filtering is undecided.
- **PDFs:** supported, but untested on real PDFs.
- **Privacy:** names are not redacted. Use synthetic or consented resumes; never commit real resumes.
