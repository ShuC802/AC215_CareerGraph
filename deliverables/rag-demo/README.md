# Synthetic RAG demonstration

This folder packages a fictional resume example so the retrieval and matching
artifacts can be inspected without a cloud account. The source corpus is
`snap_2026-10-14`; the final processed snapshot includes the compensation-section
boundary correction.

## Completed browser-to-backend request

Run `8a907ec47ce94af1a3c07b69e81c6155` was started through the browser UI using
the built-in fictional resume and **Data Analyst / internship** preferences. It
completed at **2026-10-20 16:48:53 UTC** (October 20 at 12:48 PM in Boston). The
API ran the `milestone2` code with the eligibility-rule and recommendation-note
changes (`matcher-v0.4`, `judge-prompt-v0.3`, `recommender-v0.5`,
`resume-extractor-v0.4-raw`) and the refreshed snapshot. This is a fresh
application request: all three matcher calls were fresh, because the current
judge prompt had no cached answers; resume parsing reused the cached LLM layout
response (no fresh provider call) and rebuilt the profile with the current
extractor; the query embedding was computed fresh. It is not an uncached-model
benchmark.

The [preferences screenshot](preferences.png) shows the actual DA/internship
selection. The [result screenshot](result.png) shows the completed fresh request
itself, not a saved-result replay. All three internships show **Needs review**
with **Eligibility: Not Met**, and each card's single note is the reason that
blocks it (the Toronto card also keeps its location warning): the fictional
candidate's M.S. ends in 2026, both Stripe postings require "graduating in
December 2027 or spring/summer 2028", and Astera requires a current bachelor's
program.

| Stage | Inspectable artifact | Recorded result |
| --- | --- | --- |
| Input | [Fictional resume](run/resume.txt), [preferences](run/preferences.json), [parsed profile](run/profile/resume_profile.json) | DA role family, intern level; 11 evidence bullets |
| Query | [Exact embedding query](run/query.txt) | Query hash matches the retrieval record; Gemini embedding has 768 dimensions |
| Retrieval | [Ranking and retrieved context](run/retrieval.json) | 8 eligible-by-preference jobs → 3 shortlisted jobs → 6 pgvector source chunks |
| Requirements | [Complete shortlist](run/shortlist.jsonl) | 36 requirements from the final snapshot, including 16 for Astera |
| Matching | [Astera](run/matches/src_d4145d95f60178abb57b.json), [Stripe Toronto](run/matches/src_2ff8e0ba9f4dcbb2b5cd.json), [Stripe US](run/matches/src_3fb2cfad126157906f7d.json) | One result for every supplied requirement; all cited resume IDs exist |
| Application output | [Final response](run/result.json), [full report](run/report.json), [completion status](run/status.json) | Three job cards, each Needs review / Eligibility: Not Met with only its blocking reason; requirement-level evidence remains in the match files |
| Logs | [Parsing](run/resume_parsing.txt), [matching](run/matching.txt), [recommendation](run/recommendation.txt) | Actual stage output from this request |
| Provenance | [Run manifest](run/provenance.json) | Source artifact hashes, final data hashes, cache disclosure, and validation checks |

For one complete trace, the query includes the synthetic PostgreSQL project.
The Astera result retrieves raw-JD chunks 2 and 3, with original character
offsets and the JD content hash. Requirement `R9` asks for familiarity with
databases, data warehouses, or ETL. The matcher returns `supported` and cites
`ED2` (the B.S. in Statistics and Computer Science) and `P1.1` (storing data in
PostgreSQL), both present in the parsed profile. Employer context is separate
from resume evidence. Because eligibility is not met, the UI shows only the
blocking reason; the evidence-linked judgments stay in the match file.

The full outputs remain included even where judgments are too strong. For
example, Astera `R10` is marked `supported` although the requirement also asks
for operating "in a fast-paced environment", which the cited bullets do not
show, and `R16` ("partnering with business stakeholders and technical team
members to build practical, high-impact solutions") is supported by presenting
results to product leadership (`E1.4`) and an A/B-test bullet (`E1.2`) that the
reason calls "stakeholder-focused experiments"; neither shows building solutions
with stakeholders. In this run the two identical Stripe postings received the
same statuses, though `R2`, `R3` and `R9` cite different evidence IDs; in the
October 19 [parser-fix evaluation](../parser-fix-evaluation.md), with the
earlier prompt, they disagreed on 6 of 8 statuses. This package demonstrates
functioning retrieval and application integration, not stable or uniformly
correct judgments.

## Independent controlled example

The [controlled example](controlled/README.md) contains the exact query, its
live retrieval result, all six source chunks, the complete 36-requirement
shortlist, and three fresh context-aware matcher outputs. It is assembled from
saved stage artifacts and is explicitly distinguished from a new UI request. It
was produced with the earlier judge prompt (`judge-prompt-v0.2`), before the
recommendation-note changes, and is kept unchanged as the evaluation's record.

## Runtime and startup evidence

The [runtime check](runtime-check.json), captured after the completed request on
October 20, 2026 UTC,
records the API and pgvector containers as healthy, 1,038 stored chunks across
239 jobs, an HTTP 200 response through the frontend, and the final snapshot and
embedding-file hashes inside the API container. This is a point-in-time check;
it does not promise those local containers will remain available.

The [startup log](startup-log.txt) records the submission startup wrapper
(`scripts/run_ms2.sh`, run for the `careergraph-rag-live` Compose project with its
local 18080 port override) building the containers, verifying the index, and
waiting for the API, frontend, and pgvector services to become ready. In this run all 1,038
existing chunks were reused and no chunk embeddings were recomputed. This is
an existing-index startup check, not a fresh cloud embedding benchmark.

## What this demonstrates

The system filters the versioned job corpus by user preferences, embeds the
resume evidence, forms the existing job shortlist, and retrieves two raw-JD
chunks per selected job from pgvector. The matcher receives all parsed
requirements plus employer context and returns evidence-linked judgments.
Eligibility lines are checked against the parsed education by code; a job the
candidate cannot apply to shows only its blocking reason.
The original job-level embedding and BM25 retrieval remains in place.

These artifacts establish a functional integration example. They do not
establish improved matching accuracy. See the
[October 19 quality evaluation](../parser-fix-evaluation.md), run with the
earlier judge prompt, for observed overclaims and generation variability.

## Check the packaged evidence

[provenance.json](provenance.json) records screenshot and startup-log origins;
the run and controlled-example manifests record their inputs and data hashes.
[SHA256SUMS](SHA256SUMS) covers every other file in this folder. From this
directory, `shasum -a 256 -c SHA256SUMS` verifies the package on macOS; use
`sha256sum -c SHA256SUMS` on Linux. No cloud calls are needed to read or verify
the saved artifacts. Repeating live inference requires the credentials and
setup in the [run guide](../../docs/RUN_MS2.md).
