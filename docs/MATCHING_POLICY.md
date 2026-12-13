# Matching policy (v2, Dec 2026)

How CareerGraph turns one resume and one parsed job posting into a match score and one of four
recommendations. Replaces the rule list on PPT slide 13. Code: `src/matcher/recommend.py`
(score, action), `src/matcher/rules.py` (code checks), `src/matcher/judge.py` (LLM judge).

## Why a score

Recruiters' tools work in two layers: knockout questions (work authorization, degree, minimum years)
filter first, then the remaining applications are sorted by a weighted match against the posting's
requirements and shown in bands (Workday: Strong / Good / Fair / Low; Greenhouse Talent Matching: a
recruiter-weighted calibration). We copy that structure: eligibility rules are the knockout layer,
a weighted score sorts and bands the rest. Vendors do not publish their weights, so ours follow the
principles below and are calibrated on hand-labelled runs (`labels.csv`, column `should_rank`).

## 1. Knockout (rules, no score)

Eligibility lines (degree, years, enrollment, graduation window) are checked by rules.

- A wrong degree level, or more than 2 years of full-time experience the resume does not have:
  `not_met` -> action `needs_review`.
- Up to 2 years is an entry-level ask: internships, research and projects count (`met`).
- Enrollment and graduation windows are shown to the user, never ruled on: `unknown`
  ("please confirm"). `unknown` does not block.

## 2. One status per requirement: where the evidence comes from

| Evidence | Status | Credit |
|---|---|---|
| A work or internship bullet (or job header) directly shows it | supported | 1.0 |
| Only a project bullet or the education entry shows it | supported | 0.8 |
| A bullet shows related or smaller work, or only part of the line | partial | 0.5 |
| Named only in the Skills section | insufficient, `evidence_type = listed_only` | 0.25 |
| Nowhere in the resume | insufficient | 0 |
| Cannot be shown on a resume (employer facts, too vague) | uncertain | not counted |
| Soft skills (communication, curiosity, ...) | any | not counted |

The Skills section is a keyword list: candidates add skills there to pass keyword filters, so a skill
listed there but used in no bullet is a gap to build, not proof. It earns a little credit because it
is not the same as never having touched the skill.

A skill the resume does not show in any bullet under its own name goes to the LLM judge with
`[judge only: NAME]`: the candidate may have done the same work under another name ("deep learning"
vs a YOLOv8 pipeline; "AI tools" vs prompt engineering). The LLM decides supported / partial /
insufficient. If it still answers `uncertain` for such a skill, code turns it into `insufficient`
(with `listed_only` when the Skills section names it): a missing skill is never "uncertain".

## 3. Match score

- Weights: required 1.0, preferred 0.3. Eligibility lines are not scored (layer 1).
- Duty lines ("What you'll do", see `shared/jd_sections.py`) describe the job, not the candidate:
  they are not scored when the posting has required lines. A posting with no required line is
  scored on its duty lines, with weight 1.0.
- The parser splits one posting sentence into several rows (one per skill). Importance belongs to
  the sentence the employer wrote, not to the row count: rows from the same sentence are averaged
  first, then the sentence gets its weight. (OR groups such as "TensorFlow, Caffe, or Torch" are
  already one row.)
- score = sum(weight x sentence credit) / sum(weight). `None` when nothing can be scored.

Example (`test_score_weights_work_project_listed_and_sentences`): required lines shown by a work bullet
(1.0) and by a project (0.8); one required sentence cut into two rows, one partial (0.5) and one only in
Skills (0.25), averaged to 0.375; one preferred line shown by a project (0.8 x weight 0.3).
score = (1.0 + 0.8 + 0.375 + 0.3 x 0.8) / (3 + 0.3) = 0.732 -> `reframe`.

## 4. Action

In this order:

1. Any eligibility `not_met` -> `needs_review`.
2. score >= 0.80 and no required sentence below 0.5 -> `apply`. Rare by design: few resumes fully
   match a posting.
3. Two or more required sentences at 0.25 or less (the skill is only in the Skills section, or
   nowhere) -> `build`. A single such gap does not force `build`: the card still lists it as a gap to
   build, and the score decides between `reframe` and `build` (team decision, option C).
4. score >= 0.55 -> `reframe`: most of the job is covered; the gaps are wording, depth, or a skill
   done under another name.
5. Otherwise -> `build`.

Ranking: not eligible last; then action (apply, reframe, build), then score, highest first. Inside `reframe`,
work evidence ranks above project evidence because it earns more credit.

The thresholds (0.80, 0.55, and 0.5 for "within reach" of the cross-job lists) are constants in
`recommend.py`, to be calibrated on labelled runs.

## 5. Role concepts (v2.1)

Code: `shared/role_concepts.py`. A required line weighs CORE 2.0, STANDARD 1.0 or MINOR 0.5 by what the
posting's role needs. A line with a depth word (strong, expert, advanced, proficiency, N+ years
professional) is always CORE; a core line shown only by a project or the degree earns partial credit.

Concepts (20, matched on the requirement text so parser spellings do not matter): statistics,
experimentation, product analytics, EDA, machine learning, deep learning, LLM, CV/NLP, ML deployment
(incl. monitoring, drift, retraining), software engineering, algorithms/optimization, Python, SQL,
pipelines/ETL, warehouse/data modeling/lake, cloud, big data/distributed, git/CI-CD/devops, BI/dashboards,
Excel.

Core and minor concepts per role were counted on 558 postings (Dec 11 release + MS2 snapshot, deduped
by company and title) and checked against public role guides and posting analyses:

| Role | Core | Minor |
|---|---|---|
| DS, product (75) | statistics, experimentation, product analytics, SQL, EDA | deep learning, CV/NLP, deployment, software eng. |
| DS, modeling (100) | machine learning, statistics, pipelines, deployment, EDA | Excel, BI |
| DS, general (57) | statistics, machine learning, SQL | Excel |
| DA (72) | SQL, BI, Excel, warehouse/data modeling | deep learning, deployment, CV/NLP |
| DE (87) | pipelines, warehouse, SQL, cloud, big data, devops | BI, statistics, experimentation |
| MLE (167) | machine learning, deep learning, deployment, software eng., algorithms, LLM, CV/NLP | Excel, BI, SQL |

A Data Scientist posting is product or modeling by which concept group its lines name more, plus its
title (Product, Analytics, Growth, Pricing... vs ML, Applied, Algorithm, Model...); a tie is "general".
The app sets `role` on each shortlisted JD; a JD without it is scored with standard weights.

## 6. Two more rules (v2.2)

- Nice-to-haves never carry more than 30% of a score. A posting with 2 required lines and 9 preferred
  ones is still judged mostly on the 2 it requires (`PREFERRED_SHARE` in `recommend.py`).
- Judge prompt v0.6 judges the kind of work, not the topic: "software engineering experience" needs
  software others run (services, tools, tests, code review), and analysis or ETL scripts are partial;
  "deep understanding of" a field needs work that uses its concepts. Prompt examples are generic and
  never taken from the review resumes.

Retrieval stays v3: each role the user picks gets its own slots (30% of its pool, at most 20). The
user chooses the directions; the app does not guess them from the resume.
