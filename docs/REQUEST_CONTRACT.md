# Future matching request contract

The existing frontend is a local demo and is not connected to this backend yet. Its choices define the request values here.

## HTTP input when the API is connected

Use one `multipart/form-data` request with exactly one `resume_file` and repeated selection fields:

```text
resume_file: one PDF or DOCX file, nonempty, at most 10 MiB
role_families: DA
role_families: DS
levels: intern
levels: new_grad
```

At least one role and one level are required. Allowed role values are `DA` (Data Analyst), `DS` (Data Scientist), `MLE` (Machine Learning Engineer), and `DE` (Data Engineer). Allowed level values are `intern` (Internship), `campus` (Campus hire), and `new_grad` (New grad, 0–2 years). Duplicates are invalid. The frontend state uses `roles`; the API maps that to `role_families`. Each selection is OR within its field; a job must satisfy one selected role **and** one selected level.

The API will validate the file type and size, then call the resume reader/extractor. The current extractor CLI reads PDF, DOCX, or TXT; scanned PDF pages use OCR. The HTTP endpoint is not connected yet. The frontend's sample-resume button is a demo state, not an uploaded file; a future connected sample request needs an explicit server-side sample asset.

## Backend handoffs

```text
request resume_file ──> ResumeProfile (education, experience, evidence, raw skills)
request role_families + levels ──> Preferences object ──> job.json hard filter
filtered job IDs + parsed JDs + ResumeProfile ──> matching
```

`ResumeProfile` never contains preferences. The same parsed resume can be matched again with different selections. `Preferences` is validated by `schemas/models.py` and passed as an independent JSON object in the current CLI (`schemas/examples/preferences.json`). The CLI takes `--resume`, `--preferences`, `--jobs`, and `--jd` separately; it checks job IDs and snapshot IDs before applying the hard filter. The frontend is unchanged in this version.

Extraction stores each skill as `{"raw": "sklearn"}`. The resume's `source_text` and JD's `source_quote` remain available. Alias lookup currently happens in matching and recommendation, using the conservative v0.5 candidate in `data/aliases.json`; its short forms still need review. The two original teammate tables are in `data/alias-candidates/`.
