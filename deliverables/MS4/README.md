# Milestone 4 deliverables

Each requirement, where it is in the repository, and the evidence.
Setup and usage: [repository README](../../README.md).

| Requirement | Where |
|---|---|
| **1. Application design document** | [docs/DESIGN.md](../../docs/DESIGN.md) |
| UI wireframes and primary user flow | [DESIGN §1](../../docs/DESIGN.md#1-user-interface): MS2 wireframe, the three screens, loading / empty / error / offline states |
| Solution architecture | [DESIGN §2](../../docs/DESIGN.md#2-solution-architecture) and [diagram](../../docs/images/architecture.svg) |
| Technical architecture | [DESIGN §3](../../docs/DESIGN.md#3-technical-architecture): technologies and design patterns |
| Data flow diagram | [DESIGN §4](../../docs/DESIGN.md#4-data-flow) and [diagram](../../docs/images/dataflow.svg) |
| Sequence diagram | [DESIGN §5](../../docs/DESIGN.md#5-sequence-diagram) |
| API contract | [DESIGN §6](../../docs/DESIGN.md#6-api-contract), [OpenAPI spec](../../docs/api/openapi.json), live docs at http://localhost:8000/docs |
| Code organization | [DESIGN §7](../../docs/DESIGN.md#7-code-organization) |
| **2. APIs and frontend** | API: [src/api-service](../../src/api-service) · Frontend: [src/frontend-app](../../src/frontend-app) |
| README | [README.md](../../README.md): components, setup, usage |
| Containerization | [compose.yaml](../../compose.yaml): `frontend` (nginx + React) and `api` (FastAPI) containers |
| Local URLs | App http://localhost:8080 · API http://localhost:8000 · API docs http://localhost:8000/docs |
| **3. Continuous integration** | [.github/workflows/ci.yml](../../.github/workflows/ci.yml): lint (ruff, ESLint), tests with coverage, Docker build + browser tests on every push and pull request |
| **4. Automated tests** | Unit, integration and system tests; coverage **74%** (gate: 50%). See [TESTING.md](../../TESTING.md) |
| **5. Test documentation** | [TESTING.md](../../TESTING.md): tools, strategy, what each test covers, how to run locally |

## Evidence

End-to-end run with live models (online mode) on the daily job release
`run_tracker-2026-12-01_1362707a` (349 jobs), sample resume, Data Scientist +
Machine Learning Engineer, new grad.

**1. Preferences**

![Preferences](online-1-preferences.png)

**2. Retrieved candidates appear first, while detailed matching runs**

![Preliminary candidates](online-2-preliminary.png)

**3. Checked job cards appear as each job finishes**

![Partial results](online-3-partial.png)

**4. Final cards, with the job catalog release in the footer**

![Results](online-4-results.png)

**5. API documentation served by the API container**

![API docs](api-docs.png)

**6. CI: all three jobs pass; coverage report in the run summary**

![CI](ci-success.png)

The same three jobs pass on the `milestone4` branch with the merged code:
[run 47046887054](https://github.com/ShuC802/AC215_CareerGraph/actions/runs/47046887054)
on commit `21c2195` (483 unit and integration tests, 5 browser tests, coverage 74%).

**7. Plan across jobs, above the first job card**

From the `milestone4` branch (merged code): live models on the 239 jobs stored
in the repository (no data store), sample resume, Data Scientist + Machine
Learning Engineer, new grad.

![Plan across jobs](../../docs/images/ui-6-plan.png)
