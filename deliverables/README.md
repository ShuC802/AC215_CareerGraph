# Milestone 3 deliverables

> Milestone 4: see [MS4/README.md](MS4/README.md).

This is the Milestone 3 submission index. The earlier application's evidence and
documentation are in [MS2-deliverables](MS2-deliverables/README.md). The
[repository README](MS3-README.md#milestone-3-deliverables) highlights what
changed since MS2 and states the current system boundary.

| Requirement | Code, instructions, and evidence |
| --- | --- |
| Reproduce training and W&B tracking | [Vertex training guide](../cloud/line_classifier_train/README.md), [classifier experiments](../src/line-classifier/README.md), and [Model 3 W&B run](https://forge.coreweave.com/wandb/jasperrrliu-harvard-university/ms3-run/runs/rbj0y7z7). The run below records the completed five-epoch training history. |
| Run the ML preprocessing pipeline | [Six-step Vertex preprocessing guide](../cloud/README.md#first-vertex-preprocessing-run) and the completed run below. |
| Deploy the service | [Cloud Run serving guide](../cloud/line_classifier_serve/README.md) gives the image build, configuration, and deployment commands for the line-classifier model service. |
| Access and test the API | [Request contract and example calls](../cloud/line_classifier_serve/README.md) and the [root README example](MS3-README.md#milestone-3-deliverables). The live `/predict` response is shown below. |
| Train and gate a model in a pipeline | [Three-step Vertex pipeline guide](../cloud/line_classifier_train/README.md#pipeline-prepare-train-evaluate): prepare, train, evaluate for classifier Model 1. The completed run is described below. |
| Related skills in the app (experimental) | [Skill co-occurrence library](../src/skill-factor/README.md): method, evaluation, the line on each job card, and the API route. A job card is shown below. |

The deployed `ms3-model` service classifies lines in a JD. The preprocessing
pipeline prepares a job queue; it does not yet invoke the classifier or deploy
the full JD parser. The classifier training pipeline trains Model 1 and is not
connected to the deployed Model 3 service. The screenshots below document those
separate completed pieces, not a connected end-to-end parsing pipeline.

## Running-system evidence

### Model 3 training tracked in W&B

The five-epoch fine-tuned transformer run records training loss and validation
F1 by epoch. [Open the run](https://forge.coreweave.com/wandb/jasperrrliu-harvard-university/ms3-run/runs/rbj0y7z7)
to inspect its configuration, history, and model artifact.

![Model 3 W&B run history](wandb-model3-history.png)

### Vertex preprocessing pipeline

The `careergraph-preprocess` run
`careergraph-preprocess-run-tracker-2026-11-12-b135fcc5c3d7` completed all six
steps in `us-central1`.

![Six successful Vertex preprocessing steps](vertex-preprocess-success.png)

### Cloud Run model service

The `ms3-model` revision is healthy in `us-central1` and serves traffic on port
8080 with 2 CPUs, 4 GiB of memory, and concurrency 1.

![Healthy Cloud Run service revision](cloud-run-service.png)

### Deployed API response

The response came from a request to the deployed Cloud Run `/predict` URL. It
returns a score and `keep` decision for each JD line.

![Deployed predict endpoint response](cloud-run-predict.png)

### Classifier training pipeline

The `careergraph-line-classifier` run
`careergraph-line-classifier-20261113234627` completed its three steps
(prepare, train, evaluate) in `us-central1` in 8 minutes. It ran in a team
member's own GCP project (`ap-215`) under a dedicated service account. Model 1
reached test F1 `0.9048` against a required `0.88`. The
[pipeline guide](../cloud/line_classifier_train/README.md#completed-run-2026-11-14-0446-utc)
records the image digest, the source commit, and the output location.

![Three successful classifier pipeline steps](vertex-classifier-pipeline-success.png)

### Related skills on a job card

The matches page of the local Compose app, built from this branch, with the
synthetic sample resume. The last line of the card comes from the skill
co-occurrence library.

![Job card with a related skills line](related-skills-card.png)

### CI on milestone3

GitHub Actions runs the offline tests and the Docker start check on every push to `milestone3`.

![Successful CI run on milestone3](ci-milestone3-success.png)
