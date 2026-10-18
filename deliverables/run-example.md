# One completed local request

On October 18, 2026, Jasper used the Docker demo with his own resume and selected **Data Scientist**, **Campus hire**, and **New grad / 0–2 years**. The original resume, parsed profile, model prompts, and per-job evidence remain local. The run ID links the artifacts below: `bcf651c501754b418ceb4cdc61027604`.

| Stage | Observed output | Evidence |
| --- | --- | --- |
| Docker startup | API container healthy; frontend container started | [Running-instance screenshot](running-instances.png) |
| Resume parsing | 59 input lines; 9 evidence bullets retained; 2 unsupported claims dropped | [Privacy-reviewed stage-log excerpts](stage-log-excerpts.txt) |
| Preference filter | 89 DS jobs: 8 campus hire and 81 new grad | [Retrieval trace](retrieval.json), saved `job.json` |
| Retrieval | Embedded resume evidence; considered the top 40 DS jobs by vector similarity; BM25/reciprocal-rank reranking selected 20 IDs | [Retrieval trace](retrieval.json) |
| Detailed matching | 20/20 selected jobs produced validated match results | [Stage-log excerpts](stage-log-excerpts.txt), [run status](status.json) |
| Recommendation | Run completed; 20 jobs matched; 8 cards returned to the frontend | [Sanitized output](result-summary.json), [run status](status.json) |
| User interface | Upload, preference selection, and a saved match result displayed in the browser | [App-flow screenshot](app-flow.jpg) |

For a concrete retrieval-to-context handoff, the first selected ID is `src:e3fb328a8999f0259d54`, **Software Engineer I, Data Science (New Grad)** at True Anomaly. Its saved parsed JD contains the required clause “Proficiency in Python for data analysis: pandas, numpy, matplotlib, seaborn.” The selected job's parsed requirements were passed to detailed matching. The query text itself is withheld because it is drawn from Jasper's resume; `retrieval.json` records its SHA-256 hash and the ranking scores.

The sanitized final output lists the eight displayed jobs without resume quotations or generated explanations: one `apply`, one `reframe`, and six `build`. Four displayed jobs have `eligibility=unknown`; an action label does **not** establish eligibility to apply. The full report and its explanations were kept private so this submission does not publish resume-derived text. The current retrieval index consists of saved JSONL vectors loaded into memory; this example does not demonstrate a vector database.

The recommender log also lists internal `needs_review` jobs. The API moves those cards behind assessable jobs before showing eight cards, so the displayed `rank` values are not consecutive. This is why the private report's first eight lines and the frontend's eight cards are different views of the same completed run.
