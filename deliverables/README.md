# Milestone 3 deliverables

This is the Milestone 3 submission index. The earlier application's evidence and
documentation are in [MS2-deliverables](MS2-deliverables/README.md). The
[repository README](../README.md#milestone-3-deliverables) highlights what
changed since MS2 and states the current system boundary.

| Requirement | Code, instructions, and evidence |
| --- | --- |
| Reproduce training and W&B tracking | [Vertex training guide](../cloud/line_classifier_train/README.md), [classifier experiments](../src/line-classifier/README.md), and [Model 3 W&B run](https://forge.coreweave.com/wandb/jasperrrliu-harvard-university/ms3-run/runs/rbj0y7z7). The run below records the completed five-epoch training history. |
| Run the ML preprocessing pipeline | [Six-step Vertex preprocessing guide](../cloud/README.md#first-vertex-preprocessing-run) and the completed run below. |
| Deploy the service | [Cloud Run serving guide](../cloud/line_classifier_serve/README.md) gives the image build, configuration, and deployment commands for the line-classifier model service. |
| Access and test the API | [Request contract and example calls](../cloud/line_classifier_serve/README.md) and the [root README example](../README.md#milestone-3-deliverables). The live `/predict` response is shown below. |

The deployed `ms3-model` service classifies lines in a JD. The preprocessing
pipeline prepares a job queue; it does not yet invoke the classifier or deploy
the full JD parser. The screenshots below document those separate completed
pieces, not a connected end-to-end parsing pipeline.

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
