"""CareerGraph on Google Kubernetes Engine, written as Pulumi code.

`pulumi up` creates, in order:
  Google Cloud  a GKE Autopilot cluster, a static public IP, a bucket for resume runs,
                and a service account the app pods act as (Vertex AI + the two buckets, no key file)
  Kubernetes    namespace, the pods' Kubernetes service account (linked to the Google one),
                api Deployment + internal Service, frontend Deployment + public LoadBalancer Service

Settings come from `pulumi config` (see README.md in this folder). After the first `pulumi up`,
the CD workflow (.github/workflows/cd.yml) changes only the image tags; Pulumi ignores those.
"""

import pulumi
import pulumi_gcp as gcp
import pulumi_kubernetes as k8s

config = pulumi.Config()
gcp_config = pulumi.Config("gcp")
project = gcp_config.require("project")
region = gcp_config.get("region") or "us-central1"
image_tag = config.require("imageTag")                      # commit SHA of images CD already pushed
registry = config.get("registry") or f"{region}-docker.pkg.dev/{project}/careergraph"
data_store = config.get("dataStore") or "gs://ms3_data_ingestion/careergraph"   # job releases (read only)
llm_model = config.get("llmModel") or "openai/gpt-oss-120b-maas"
# One pod each keeps the cost near $2 a day; scale up for demos (see README.md).
api_replicas = config.get_int("apiReplicas") or 1
frontend_replicas = config.get_int("frontendReplicas") or 1
namespace_name = "careergraph"
ksa_name = "careergraph-api"

# ---------------------------------------------------------------- Google Cloud
services = [gcp.projects.Service(f"api-{name.split('.')[0]}", service=name, disable_on_destroy=False)
            for name in ("container.googleapis.com", "compute.googleapis.com", "aiplatform.googleapis.com",
                         # needed to change project permissions (app-vertex below) and service accounts
                         "cloudresourcemanager.googleapis.com", "iam.googleapis.com")]

# Autopilot: Google manages the machines; we only say what each pod needs, and pay per pod.
cluster = gcp.container.Cluster(
    "careergraph",
    name="careergraph",
    location=region,
    enable_autopilot=True,
    deletion_protection=False,
    opts=pulumi.ResourceOptions(depends_on=services),
)

public_ip = gcp.compute.Address("careergraph-ip", name="careergraph-ip", region=region,
                                opts=pulumi.ResourceOptions(depends_on=services))

# Uploaded resumes and their results. Private, and deleted automatically after 7 days.
runs_bucket = gcp.storage.Bucket(
    "careergraph-runs",
    name=f"{project}-careergraph-runs",
    location=region.upper(),
    uniform_bucket_level_access=True,
    public_access_prevention="enforced",
    force_destroy=True,
    lifecycle_rules=[gcp.storage.BucketLifecycleRuleArgs(
        action=gcp.storage.BucketLifecycleRuleActionArgs(type="Delete"),
        condition=gcp.storage.BucketLifecycleRuleConditionArgs(age=7))],
)

app_sa = gcp.serviceaccount.Account("careergraph-app", account_id="careergraph-app",
                                    display_name="CareerGraph API pods",
                                    opts=pulumi.ResourceOptions(depends_on=services))
app_member = app_sa.email.apply(lambda email: f"serviceAccount:{email}")
gcp.projects.IAMMember("app-vertex", project=project, role="roles/aiplatform.user", member=app_member,
                       opts=pulumi.ResourceOptions(depends_on=services))
gcp.storage.BucketIAMMember("app-runs", bucket=runs_bucket.name, role="roles/storage.objectAdmin",
                            member=app_member)
gcp.storage.BucketIAMMember("app-data", bucket=data_store.removeprefix("gs://").split("/")[0],
                            role="roles/storage.objectViewer", member=app_member)
# Workload Identity: pods running as Kubernetes account careergraph/careergraph-api act as app_sa.
gcp.serviceaccount.IAMMember(
    "app-workload-identity",
    service_account_id=app_sa.name,
    role="roles/iam.workloadIdentityUser",
    member=f"serviceAccount:{project}.svc.id.goog[{namespace_name}/{ksa_name}]",
    opts=pulumi.ResourceOptions(depends_on=[cluster]),   # the identity pool exists once the cluster does
)

# ---------------------------------------------------------------- Kubernetes
# Credentials for the new cluster come from your gcloud login (gke-gcloud-auth-plugin).
kubeconfig = pulumi.Output.all(cluster.name, cluster.endpoint, cluster.master_auth).apply(
    lambda args: f"""apiVersion: v1
kind: Config
clusters:
- name: {args[0]}
  cluster:
    server: https://{args[1]}
    certificate-authority-data: {args[2]["cluster_ca_certificate"]}
contexts:
- name: {args[0]}
  context: {{cluster: {args[0]}, user: {args[0]}}}
current-context: {args[0]}
users:
- name: {args[0]}
  user:
    exec:
      apiVersion: client.authentication.k8s.io/v1beta1
      command: gke-gcloud-auth-plugin
      installHint: Install it with `gcloud components install gke-gcloud-auth-plugin`
      provideClusterInfo: true
""")
provider = k8s.Provider("gke", kubeconfig=kubeconfig)
k8s_opts = pulumi.ResourceOptions(provider=provider)

namespace = k8s.core.v1.Namespace("careergraph", metadata={"name": namespace_name}, opts=k8s_opts)
in_namespace = pulumi.ResourceOptions(provider=provider, depends_on=[namespace])
ksa = k8s.core.v1.ServiceAccount(
    ksa_name,
    metadata={"name": ksa_name, "namespace": namespace_name,
              "annotations": {"iam.gke.io/gcp-service-account": app_sa.email}},
    opts=in_namespace,
)

# CD changes only the image (kubectl set image); a later `pulumi up` must not roll it back.
keep_cd_image = pulumi.ResourceOptions(provider=provider, depends_on=[namespace, ksa],
                                       ignore_changes=["spec.template.spec.containers[0].image"])

locked_down = {"allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
               "capabilities": {"drop": ["ALL"]}}

api_labels = {"app": "api"}
api = k8s.apps.v1.Deployment(
    "api",
    metadata={"name": "api", "namespace": namespace_name},
    spec={
        "replicas": api_replicas,
        "selector": {"matchLabels": api_labels},
        # Replace one pod at a time and keep the old one until the new one is ready: no downtime.
        "strategy": {"rollingUpdate": {"maxUnavailable": 0, "maxSurge": 1}},
        "template": {
            "metadata": {"labels": api_labels},
            "spec": {
                "serviceAccountName": ksa_name,
                # A pod being replaced gets up to 5 minutes to finish the runs it already started.
                "terminationGracePeriodSeconds": 300,
                "securityContext": {"runAsNonRoot": True, "runAsUser": 10001, "fsGroup": 10001},
                "containers": [{
                    "name": "api",
                    "image": f"{registry}/api:{image_tag}",
                    "ports": [{"containerPort": 8000}],
                    "env": [
                        {"name": "GCP_PROJECT_ID", "value": project},
                        {"name": "CAREERGRAPH_OFFLINE", "value": "0"},
                        {"name": "CAREERGRAPH_DATA_STORE", "value": data_store},
                        # Shared by every api pod, so any pod can answer any poll.
                        {"name": "CAREERGRAPH_RUN_STORE",
                         "value": runs_bucket.name.apply(lambda name: f"gs://{name}/runs")},
                        {"name": "CAREERGRAPH_RUN_WORKERS", "value": "2"},
                        {"name": "OPENAI_BASE_URL",
                         "value": f"https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi"},
                        {"name": "OPENAI_MODEL", "value": llm_model},
                        {"name": "RESUME_MODEL", "value": llm_model},
                        {"name": "LLM_TIMEOUT", "value": "180"},
                    ],
                    "resources": {"requests": {"cpu": "1", "memory": "2Gi", "ephemeral-storage": "1Gi"},
                                  "limits": {"cpu": "1", "memory": "2Gi", "ephemeral-storage": "1Gi"}},
                    "readinessProbe": {"httpGet": {"path": "/health", "port": 8000},
                                       "periodSeconds": 10, "timeoutSeconds": 5, "failureThreshold": 3},
                    "livenessProbe": {"httpGet": {"path": "/health", "port": 8000}, "initialDelaySeconds": 30,
                                      "periodSeconds": 20, "timeoutSeconds": 5, "failureThreshold": 3},
                    "securityContext": locked_down,
                    "volumeMounts": [{"name": "runtime", "mountPath": "/app/runtime"},
                                     {"name": "tmp", "mountPath": "/tmp"}],
                }],
                "volumes": [{"name": "runtime", "emptyDir": {"sizeLimit": "512Mi"}},
                            {"name": "tmp", "emptyDir": {"sizeLimit": "256Mi"}}],
            },
        },
    },
    opts=keep_cd_image,
)

# Internal only. The name "api" matters: nginx in the frontend proxies /api/ to http://api:8000/.
k8s.core.v1.Service(
    "api",
    metadata={"name": "api", "namespace": namespace_name},
    spec={"selector": api_labels, "ports": [{"port": 8000, "targetPort": 8000}]},
    opts=in_namespace,
)

frontend_labels = {"app": "frontend"}
frontend = k8s.apps.v1.Deployment(
    "frontend",
    metadata={"name": "frontend", "namespace": namespace_name},
    spec={
        "replicas": frontend_replicas,
        "selector": {"matchLabels": frontend_labels},
        "strategy": {"rollingUpdate": {"maxUnavailable": 0, "maxSurge": 1}},
        "template": {
            "metadata": {"labels": frontend_labels},
            "spec": {
                "containers": [{
                    "name": "frontend",
                    "image": f"{registry}/frontend:{image_tag}",
                    "ports": [{"containerPort": 80}],
                    "resources": {"requests": {"cpu": "250m", "memory": "512Mi"},
                                  "limits": {"cpu": "250m", "memory": "512Mi"}},
                    "readinessProbe": {"httpGet": {"path": "/", "port": 80}, "periodSeconds": 10},
                    "livenessProbe": {"httpGet": {"path": "/", "port": 80},
                                      "initialDelaySeconds": 10, "periodSeconds": 20},
                }],
            },
        },
    },
    opts=keep_cd_image,
)

# The only public entry point: http://<static IP>/ (the page) and /api/... (proxied by nginx).
k8s.core.v1.Service(
    "frontend",
    metadata={"name": "frontend", "namespace": namespace_name},
    spec={"type": "LoadBalancer", "loadBalancerIP": public_ip.address,
          "selector": frontend_labels, "ports": [{"port": 80, "targetPort": 80}]},
    opts=pulumi.ResourceOptions(provider=provider, depends_on=[namespace, api]),
)

pulumi.export("public_url", public_ip.address.apply(lambda ip: f"http://{ip}"))
pulumi.export("cluster", cluster.name)
pulumi.export("location", cluster.location)
pulumi.export("runs_bucket", runs_bucket.name)
pulumi.export("app_service_account", app_sa.email)
pulumi.export("get_credentials",
              pulumi.Output.concat("gcloud container clusters get-credentials ", cluster.name,
                                   " --location ", cluster.location, " --project ", project))
