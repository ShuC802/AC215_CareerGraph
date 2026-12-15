# Milestone 5: final deliverables

| Deliverable | Link |
|---|---|
| Live app (GKE, HTTPS) | https://8-232-64-172.sslip.io (click **Use a sample resume**) |
| Video (5:58, 1080p) | https://drive.google.com/file/d/1-el2gu_W_wIU0BDedZwd8UPThMy3f-Ud/view?usp=drivesdk |
| Blog post | https://harvard-iacs.github.io/AC215-Projects/projects/ac215-fall-2026/careergraph/ |
| Blog pull request | https://github.com/Harvard-IACS/AC215-Projects/pull/21 |

## Where to find each grading item

| Item | Where |
|---|---|
| Setup, deployment, usage, known issues | [Main README](../../README.md): sections 1 to 4 and "Known issues" |
| Deployment (Pulumi, GKE Autopilot, HTTPS, scaling) | [deploy/README.md](../../deploy/README.md) |
| CI/CD | [.github/workflows/ci.yml](../../.github/workflows/ci.yml) runs on every pull request: lint, unit tests per container with a 75% coverage gate, HTTP integration tests, browser tests. [.github/workflows/cd.yml](../../.github/workflows/cd.yml) runs on merge to `main`: tests, image build, rollout to GKE, live-site check, rollback on failure |
| Test coverage | [TESTING.md](../../TESTING.md). CI fails below 75%; last full measurement was 88% |
| ML workflow validation | [.github/workflows/retrain.yml](../../.github/workflows/retrain.yml) and [cloud/line_classifier_train/README.md](../../cloud/line_classifier_train/README.md): prepare, baseline, train (T4), evaluate, register, deploy on Vertex AI with MLflow tracking. A new model is deployed only if it is about as accurate as the live one and does not send more than 10% more lines to the LLM |
| Requirement parser results | [src/jd-parser/README.md](../../src/jd-parser/README.md): on 36 held-out postings, recall 0.607 to 0.978 and precision 0.489 to 0.822 against the MS4 parser |
| Design and matching rules | [docs/DESIGN.md](../../docs/DESIGN.md), [docs/MATCHING_POLICY.md](../../docs/MATCHING_POLICY.md) |

## Team

Shu Chen (ShuC802), Kangping Liu (Katsurado), Yuetong (Jasper) Liu (jasperrrliu-ui)
