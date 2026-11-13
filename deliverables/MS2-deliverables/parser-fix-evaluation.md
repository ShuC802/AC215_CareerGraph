# Parser boundary fix: refreshed snapshot and quality rerun

**The false requirements are removed. This rerun does not establish a reliable
overall improvement in matching quality.** The affected Astera job improved
with retrieved context, but unsupported inferences and substantial generation
variability remain. Counts and provenance are in
[the evidence summary](parser-fix-evaluation.json).

## What changed in the snapshot

The controlled refresh removes five false requirements across three Astera jobs:
three instances of “Internship experience and compensation” and two inclusive
recruiting paragraphs. The snapshot now contains 3,277 requirements across 239
jobs. Every surviving requirement field is identical to the previous snapshot
except for renumbered IDs. All 392 eligibility requirements remain.

The three affected records use `jd-parser-v0.7.10-compensation-boundary`. The
other 236 records retain their original `v0.7.9` metadata after exact old/new
routing and source validation. For the one unchanged model-bound paragraph in
the affected records, the refresh reuses its earlier production classifications.
These classifications came from the old parse, not evaluation labels.

This is deliberately a controlled refresh, not a claim of 239 fresh model parses.
A fresh classification of that unchanged paragraph omitted a real teamwork
condition and changed four priorities. That alternative and an interrupted full
run remain local for inspection; neither was promoted. See the
[refresh manifest](../data/processed/refresh_manifest.json).

The JSONL and SQLite snapshots agree on all 239 jobs. Three job vectors were
refreshed; the remaining 236 rows are byte-identical. All 1,038 original-JD
pgvector chunks were reused without re-embedding. The sample still retrieves
the same three jobs in the same order from its eight-job pool.

## Comparison on the same surviving requirements

The same synthetic profile, three job IDs, six source chunks, model
`openai/gpt-oss-120b-maas`, temperature 0, and evaluation date `2026-10-19` were
held fixed. Six new matcher calls were uncached, with no retries. Labels were
mapped by exact source quote and unchanged semantic fields, rather than IDs.

The original diagnostic had 32 labeled rows. The two false Astera conditions
are removed from **both** sides of this comparison, leaving 30 comparable rows
and 22 distinct clauses. Their deletion is an extraction improvement, not two
newly correct matcher predictions. The frozen reference is a provisional Codex
draft and has not been reviewed by the team.

| On the same 30 clauses | Before baseline | After baseline | Before context | After context |
| --- | ---: | ---: | ---: | ---: |
| Exact agreement | 14/30 | 14/30 | 11/30 | 12/30 |
| Agreement including allowed alternatives | 23/30 | 21/30 | 18/30 | 19/30 |
| Overclaims | 5 | 6 | 9 | 8 |
| Other disagreements | 1 | 2 | 1 | 2 |

On the **affected Astera job alone**, acceptable judgments changed from 11/14
to 10/14 without context, and from 10/14 to 12/14 with context. The context run
now marks the compound data-quality/adaptability condition `partial`, explaining
that it “lacks explicit fast‑paced adaptability evidence.” The baseline still
marks the whole condition `supported`, inferring fast-paced work from pipeline
and missing-data experience.

The remaining problem also appears on an unchanged Stripe job: the context run
marks AI-tool proficiency supported because the candidate “Used AI tools
(LangChain, OpenAI embeddings) to build a prototype.” The judge rubric limits
API-building evidence to partial support for this requirement. A citation that
exists is not necessarily evidence for the claim made about it.

The two Stripe baseline prompts are identical, but their fresh outputs disagree
on **6 of 8 statuses**. All six deterministic results agree between modes and
every output passes schema/citation validation. These controls show why one
sample per mode cannot establish a causal improvement. In this sample, context
still has lower acceptable agreement than baseline: 19/30 versus 21/30.

The new baseline consumed 3,737 observed input tokens; context consumed 5,922.
These counts cover the six matcher calls, excluding exploratory parsing and
embedding work, and are not a billing estimate.

## Historical benchmark control

The original seven-pair, 54-label benchmark was also repeated with 14 fresh,
uncached calls and no retries. All 14 prompt hashes and all five retrieved-context
payloads match the earlier run. Its hand-labeled requirements are unchanged; this
control started before snapshot promotion and does not measure the parser fix.

| Historical control | Earlier baseline | Repeated baseline | Earlier context | Repeated context |
| --- | ---: | ---: | ---: | ---: |
| Exact agreement | 46/54 | 43/54 | 42/54 | 39/54 |
| Agreement including allowed alternatives | 53/54 | 52/54 | 52/54 | 50/54 |
| Overclaims | 1 | 2 | 2 | 1 |

In the repeat, context improved one label's acceptability and worsened three
relative to baseline. Its lower overclaim count came with two underclaims and
one other disagreement; it did not improve total agreement. All 24 deterministic
results remained identical between modes. Observed input tokens were again
6,922 without context and 12,495 with context. These first-pass historical labels
are separate from the provisional current-demo labels and should not be pooled.

## Verification and next change

All 179 tests passed, including the seven parser regressions and real pgvector
checks; none were skipped. The isolated demo at `http://127.0.0.1:18080` was
rebuilt, and its health endpoint and snapshot/vector hashes were verified.

The next target is the judge's evidence standard: require support for every
component before marking a compound requirement supported, and enforce its
existing restriction on inferring AI-assistant use from an API project. This
refresh does not change that judge behavior.

Full prompts, responses, telemetry, frozen-label mapping, and refresh traces are
retained locally in `out/rag-quality-after-parser/`; the previous evaluation is
preserved in `out/rag-quality/`. The local runner is
`out/rag-quality-after-parser/run_current_eval.py` and requires a new `--out`
directory for each run. The evidence summary records artifact hashes.
