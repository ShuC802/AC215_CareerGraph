# resume-extractor

Resume text → `resume_profile.json` (format: `schemas/models.py::ResumeProfile`).

## How it works

| Step | Who | What |
| --- | --- | --- |
| 1. preprocess (`preprocess.py`) | code | Read .txt/.pdf, redact email/phone/links, number every non-empty line `L1…Ln`, mark bullets |
| 2. layout (`prompt.py`, `llm.py`) | LLM | Assign each line id to education / experience / project / skills / ignored, and list skill names written in each line. The LLM never retypes text. |
| 3. build (`build.py`) | code | Copy text from the original lines, verify every value the LLM claimed is in its line (drop it otherwise), normalize skills with `data/aliases.json`, number evidence `E1.1`, `P1.1` |
| 4. validate | code | `ResumeProfile.model_validate`; write `extraction_report.json` |

Because step 3 copies from the original lines, every `source_text` is verbatim by construction. Claims the line does not support (a skill not written there, an employment type or duration not stated, an invented title) are dropped and listed in the report.

If the LLM cites a line that does not exist or uses a line twice, it is asked once more with the errors. Every line must be accounted for; unaccounted lines become warnings.

## Run

```bash
cd src/resume-extractor
uv pip install -r pyproject.toml --extra dev      # or: pip install pydantic openai pytest

# offline, with the saved layout (no API key needed)
python extract.py tests/example_resume.txt --role DE --level new_grad --layout tests/example_llm_layout.json

# with the LLM
export OPENAI_API_KEY=...  OPENAI_MODEL=...
python extract.py path/to/resume.txt --role DE --level new_grad --out out/

pytest -q
```

LLM answers are cached in `.cache/` by (model, prompt, resume), so re-runs are free. Bump `PROMPT_VERSION` in `prompt.py` when the prompt changes.

## Notes

- Use test or consented resumes only. Names are not redacted; contact details are.
- Skills not in `data/aliases.json` keep their lowercase name and appear as warnings. Add them to the alias table (shared with jd-parser).
- Preferences (role, level) come from the user, not the resume.
