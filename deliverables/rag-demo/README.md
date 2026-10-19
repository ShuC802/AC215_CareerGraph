# Synthetic RAG demonstration

This folder packages a fictional resume example so the retrieval and matching
artifacts can be inspected without a cloud account. The source corpus is
`snap_2026-10-14`; the final processed snapshot includes the compensation-section
boundary correction.

## Completed browser-to-backend request

Run `f9d1057bcb4d4225a626c675d33ca202` was started through the browser UI using
the built-in fictional resume and **Data Analyst / internship** preferences.
It completed at **2026-10-19 01:32:59 UTC** (October 18 at 9:32 PM in Boston).
The final API contained the refreshed snapshot. This is a fresh application
request with existing model caches retained: one matcher provider call was
fresh, two job judgments reused cache, and resume parsing logged no fresh
provider call. It is not an uncached-model benchmark.

The [preferences screenshot](preferences.png) shows the actual DA/internship
selection. The [result screenshot](result.png) shows a later **saved-result
replay** of this completed request, with three jobs checked and the Stripe
Toronto card visible. Its saved-result banner is intentional; the screenshot
does not represent a second fresh matching request.

| Stage | Inspectable artifact | Recorded result |
| --- | --- | --- |
| Input | [Fictional resume](run/resume.txt), [preferences](run/preferences.json), [parsed profile](run/profile/resume_profile.json) | DA role family, intern level; 11 evidence bullets |
| Query | [Exact embedding query](run/query.txt) | Query hash matches the retrieval record; Gemini embedding has 768 dimensions |
| Retrieval | [Ranking and retrieved context](run/retrieval.json) | 8 eligible-by-preference jobs → 3 shortlisted jobs → 6 pgvector source chunks |
| Requirements | [Complete shortlist](run/shortlist.jsonl) | 36 requirements from the final snapshot, including 16 for Astera |
| Matching | [Astera](run/matches/src_d4145d95f60178abb57b.json), [Stripe Toronto](run/matches/src_2ff8e0ba9f4dcbb2b5cd.json), [Stripe US](run/matches/src_3fb2cfad126157906f7d.json) | One result for every supplied requirement; all cited resume IDs exist |
| Application output | [Final response](run/result.json), [full report](run/report.json), [completion status](run/status.json) | Three job cards, with evidence, gaps, and unresolved eligibility |
| Logs | [Parsing](run/resume_parsing.txt), [matching](run/matching.txt), [recommendation](run/recommendation.txt) | Actual stage output from this request |
| Provenance | [Run manifest](run/provenance.json) | Source artifact hashes, final data hashes, cache disclosure, and validation checks |

For one complete trace, the query includes the synthetic PostgreSQL project.
The Astera result retrieves raw-JD chunks 2 and 3, with original character
offsets and the JD content hash. Requirement `R9` asks for familiarity with
databases, data warehouses, or ETL. The matcher returns `supported` and cites
`E1.3` (PySpark pipelines) and `P1.1` (storing data in PostgreSQL), both present
in the parsed profile. Employer context is separate from resume evidence.

The full outputs remain included even where judgments are too strong. For
example, the fresh Astera `R10` result infers a fast-paced environment from
internship work; that inference is not established by the cited resume text.
The separate controlled evaluation below produced a different answer for that
condition. This package demonstrates functioning retrieval and application
integration, not stable or uniformly correct judgments.

## Independent controlled example

The [controlled example](controlled/README.md) contains the exact query, its
live retrieval result, all six source chunks, the complete 36-requirement
shortlist, and three fresh context-aware matcher outputs. It is assembled from
saved stage artifacts and is explicitly distinguished from a new UI request.

## Runtime and startup evidence

The [runtime check](runtime-check.json), captured after the completed request on
October 19, 2026 UTC,
records the API and pgvector containers as healthy, 1,038 stored chunks across
239 jobs, an HTTP 200 response through the frontend, and the final snapshot and
embedding-file hashes inside the API container. This is a point-in-time check;
it does not promise those local containers will remain available.

The [startup log](startup-log.txt) records the submission startup wrapper
building the containers, verifying the index, and waiting for the API,
frontend, and pgvector services to become ready. In this run all 1,038
existing chunks were reused and no chunk embeddings were recomputed. This is
an existing-index startup check, not a fresh cloud embedding benchmark.

## What this demonstrates

The system filters the versioned job corpus by user preferences, embeds the
resume evidence, forms the existing job shortlist, and retrieves two raw-JD
chunks per selected job from pgvector. The matcher receives all parsed
requirements plus employer context and returns evidence-linked judgments.
The original job-level embedding and BM25 retrieval remains in place.

These artifacts establish a functional integration example. They do not
establish improved matching accuracy. See the
[quality evaluation](../parser-fix-evaluation.md) for observed overclaims and
generation variability.

## Check the packaged evidence

[provenance.json](provenance.json) records screenshot and startup-log origins;
the run and controlled-example manifests record their inputs and data hashes.
[SHA256SUMS](SHA256SUMS) covers every other file in this folder. From this
directory, `shasum -a 256 -c SHA256SUMS` verifies the package on macOS; use
`sha256sum -c SHA256SUMS` on Linux. No cloud calls are needed to read or verify
the saved artifacts. Repeating live inference requires the credentials and
setup in the [run guide](../../docs/RUN_MS2.md).
