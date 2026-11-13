# Labeling guide: should this JD line be checked against a resume?

Version: `line-guide-v2` (phase 1, binary, lenient). The LLM labeler (`label_llm.py`, prompt v4) uses the same rules.

Label **one line at a time**. Ask: *is this a concrete requirement that a resume (or a clear yes/no from the applicant) can answer?*
When in doubt, label 0. Missing a few borderline lines is acceptable in phase 1.

## 1 = check against the resume

1. **Technical / hard requirements**: tools, languages, methods, domain knowledge
   ("Proficiency in SQL", "Experience with Spark", "Causal inference expertise", "Data Visualization").
2. **Education, GPA, years, concrete experience types**: "MS + 2 years", "GPA of 3.6 or higher",
   "Customer-facing or sales experience", "Experience in financial services".
3. **Spoken languages named explicitly**: "Fluent in English", "Spanish is mandatory".
4. **Explicit eligibility and work arrangements** (strict wording only): current enrollment, graduation window,
   location or on-site days, work authorization, citizenship, "visa sponsorship is not offered",
   start date, duration, full-time / temporary ("in office at least 3 days per week", "US based applicants only").
5. **Tech-stack lists** that name tools the team uses ("Languages: SQL and Python", "Core ML/AI: PyTorch, XGBoost"):
   the tools are technical and resume-checkable. Company-specific product names in the list are accepted noise.
6. **Mixed lines**: if any part of the line is a technical requirement or an explicit condition, label 1
   ("Strong analytical skills and proficiency in SQL" -> 1).

## 0 = do not check

1. Headings and tags: "Additional Information", "Skills:", "Shift:", "#LI-Hybrid".
2. Company / team descriptions, mission, values, culture.
3. Benefits, pay, EEO, accommodation, legal and background-check statements.
4. Job duties and responsibilities ("You will build dashboards").
5. Fragments: "40", "OR", "Hybrid", "No".
6. **Soft skills and traits**: communication, collaboration, teamwork, leadership, organization, attention to detail,
   generic problem solving, judgment, adaptability, ownership, presenting, influencing.
7. **Attitudes, interests, motivation**: "passion for", "curious", "eager to learn", "self-motivated", "thrives in ambiguity".
8. **Vague conditions**: "Sponsorship is not guaranteed", "committed to an in-office culture", "multi-lingual is a plus" (no language named).

## Why (phase 1)

The classifier decides what the matcher compares with a resume. Soft skills are rarely written on resumes, so checking them
produces confusing gaps. We keep technical requirements and strict eligibility, and accept missing some borderline lines.
A later phase may add classes (e.g. soft skills, logistics for preference filters) without changing this binary target.

## Test set

`data/labels/lines/test_draft.csv`: drafted by Claude, reviewed and corrected line by line by a team member.
`label_human` is the final answer; `label_before_v2` keeps the earlier rule for reference.
