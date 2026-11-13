# RAG matching-quality evaluation

This is the initial evaluation before the parser boundary correction. See the
[snapshot refresh and quality rerun](parser-fix-evaluation.md) for the follow-up.

**Finding: this evaluation does not show a quality benefit from adding retrieved
JD context. Keep the feature optional and fix false parsed requirements first.**

Run on October 18, 2026, using `openai/gpt-oss-120b-maas` in `ap-215` and the
RAG implementation at `dd33619`. This evaluates judgments, not whether the
pgvector integration works. The [evidence summary](rag-evaluation.json) contains
counts, changed judgments, provenance, and limitations.

## Controlled historical benchmark

The same seven resume/job pairs were judged with and without two retrieved
source chunks per job. Both modes used the same complete requirements, profiles,
model, temperature 0, and date; mode order alternated by pair. All 14 matcher
calls were uncached, with no retries. Five Gemini query embeddings supplied the
contexts. All 24 deterministic requirement results stayed identical.

| Against 54 existing reference labels | Without context | With context |
| --- | ---: | ---: |
| Exact agreement | 46/54 (85.2%) | 42/54 (77.8%) |
| Agreement including allowed alternatives | 53/54 (98.1%) | 52/54 (96.3%) |
| Overclaims | 1 | 2 |
| Underclaims / other disagreements | 0 / 0 | 0 / 0 |
| Observed input tokens | 6,922 | 12,495 |

There were zero unacceptable-to-acceptable changes and one change in the other
direction. Three additional changes remained within the reference's accepted
alternatives. Input tokens rose 80.5%; this is token usage, not a billing estimate.

The new overclaim was the dense-DS resume against Lyft's data-modeling requirement:
the context run reasoned, “Stored scraped data in PostgreSQL, showing data modeling
fundamentals.” The reference expects partial or insufficient support because
storing data does not itself demonstrate data-model design. Both modes also
overclaimed strong statistical knowledge from an Applied Mathematics degree.

One recommendation changed from `build` to `reframe` on a different pair, where
both statuses were acceptable under the reference. Action changes alone are not
evidence of improvement. Its context reason cited SQL even though the prompt
marked SQL as checked separately; the broad accepted alternative admits the
status but does not validate that reasoning.

These labels were initially drafted by Claude and are marked “Shu (first pass,
Oct 2026; to refine later).” They apply to historical hand-labeled requirements;
the current parser has different requirement IDs and splits. The five underlying
raw job descriptions match the current snapshot exactly. This comparison isolates
context on the historical judge benchmark; it does not measure current-parser
accuracy or shortlist recall.

## Current-pipeline diagnostic

The recent synthetic demo was compared with a new baseline using the same profile
and full shortlist. A separate Codex reviewer labeled its 32 LLM-routed rows from
the requirements and resume before reading either set of results. Those labels
are **provisional and not team reviewed**; keep these scores separate from the
historical benchmark.

| Against provisional reference | Without context | With context |
| --- | ---: | ---: |
| Exact agreement | 14/32 | 11/32 |
| Agreement including allowed alternatives | 23/32 | 18/32 |
| Overclaims | 5 | 9 |

Five acceptable judgments became unacceptable; none improved in acceptability.
All six deterministic results and citation/provenance checks passed.

Three concrete issues need attention:

1. **False requirements from parsing.** Astera's “Internship experience and
   compensation” heading and inclusive recruiting paragraph are treated as
   required candidate capabilities. Replaying the rule router reproduces this
   without an LLM call: the heading is unrecognized, so the Qualifications section
   continues into unrelated text.
2. **Compound requirements overclaimed in both modes.** Evidence of missing-data
   handling does not establish learning tools quickly and working effectively in
   a fast-paced environment, yet both runs mark the entire clause supported.
3. **AI-assistant use inferred from an API project.** Both context Stripe results
   upgrade a RAG prototype to supported AI-tool usage. The judge rubric explicitly
   says building on an LLM API is “at most partial.” One recommendation changes
   from `build` to `needs_review` after this unsupported upgrade.

The two Stripe records duplicate the same requirement text: there are only 24
distinct clauses. Their identical baseline prompts disagree on four of eight
statuses, demonstrating generation variability even at temperature 0. Neither
this diagnostic nor one sample per historical mode establishes a causal effect
or a statistically reliable population improvement. Valid citation IDs also do
not establish that the cited text supports the reason.

## Reproduce and inspect

Use [the paired evaluator](../src/matcher/eval_rag.py) and its
[run instructions](../src/matcher/README.md#compare-matching-with-and-without-retrieved-context).
Its seven focused aggregation tests and the full 91-test matcher suite passed.
The production matcher, retrieval logic, parsed snapshot, and job vectors were
not changed during this evaluation.

Full model outputs and the frozen provisional reference are retained locally in
the ignored `out/rag-quality/` directory; their paths and hashes are recorded in
the evidence summary. This evaluation motivated the subsequent section-boundary
fix, regression tests, and controlled snapshot refresh linked above.
