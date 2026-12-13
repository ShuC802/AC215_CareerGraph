"""Checks the Pulumi program without Google Cloud: Pulumi's mock mode records every resource.

Run from the deploy folder after `pip install -r requirements.txt pytest`:  python -m pytest -q
"""

import importlib.util
import json
import os
import stat
from pathlib import Path

import pulumi

created: dict[str, dict] = {}


class Mocks(pulumi.runtime.Mocks):
    def new_resource(self, args: pulumi.runtime.MockResourceArgs):
        outputs = dict(args.inputs)
        if args.typ == "gcp:compute/address:Address":
            outputs["address"] = "203.0.113.10"
        if args.typ == "gcp:compute/globalAddress:GlobalAddress":
            outputs["address"] = "198.51.100.7"
        if args.typ == "gcp:serviceaccount/account:Account":
            outputs["email"] = f"{args.inputs['accountId']}@demo-project.iam.gserviceaccount.com"
            outputs["name"] = f"projects/demo-project/serviceAccounts/{outputs['email']}"
        if args.typ == "gcp:container/cluster:Cluster":
            outputs.update(endpoint="10.0.0.1", masterAuth={"clusterCaCertificate": "Q0E="})
        created[f"{args.typ}::{args.name}"] = outputs
        return f"{args.name}-id", outputs

    def call(self, args: pulumi.runtime.MockCallArgs):
        return {}


os.environ["CAREERGRAPH_PULUMI_TEST"] = "1"   # do not ask a real cluster which images run
pulumi.runtime.set_mocks(Mocks(), project="careergraph", stack="test", preview=False)
pulumi.runtime.set_all_config({"gcp:project": "demo-project", "gcp:region": "us-central1",
                               "careergraph:imageTag": "abc1234"})

# Load deploy/__main__.py by path ("import __main__" would give pytest's own main module).
_spec = importlib.util.spec_from_file_location("careergraph_program", Path(__file__).with_name("__main__.py"))
program = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(program)


@pulumi.runtime.test
def test_public_url_uses_the_static_ip():
    return program.public_ip.address.apply(lambda ip: assert_equal(ip, "203.0.113.10"))


def assert_equal(actual, expected):
    assert actual == expected, (actual, expected)


@pulumi.runtime.test
def test_api_pods_share_the_run_store_and_use_the_commit_image():
    def check(spec):
        container = spec["template"]["spec"]["containers"][0]
        env = {item["name"]: item["value"] for item in container["env"]}
        assert container["image"] == "us-central1-docker.pkg.dev/demo-project/careergraph/api:abc1234"
        assert env["CAREERGRAPH_RUN_STORE"] == "gs://demo-project-careergraph-runs/runs"
        assert env["CAREERGRAPH_OFFLINE"] == "0"
        assert "/projects/demo-project/" in env["OPENAI_BASE_URL"]
        assert spec["replicas"] == 1          # cheap default; scaled by hand for demos
        assert spec["template"]["spec"]["service_account_name"] == "careergraph-api"
        assert spec["strategy"]["rolling_update"]["max_unavailable"] == 0
    return program.api.spec.apply(check)


@pulumi.runtime.test
def test_only_the_frontend_is_public():
    def check(_):
        services = {name.split("::")[1]: outputs for name, outputs in created.items()
                    if name.startswith("kubernetes:core/v1:Service::")}
        assert services["frontend"]["spec"]["type"] == "LoadBalancer"
        assert services["frontend"]["spec"]["loadBalancerIP"] == "203.0.113.10"
        assert services["api"]["spec"].get("type", "ClusterIP") == "ClusterIP"
        assert services["api"]["metadata"]["name"] == "api"   # nginx proxies to http://api:8000
    return pulumi.Output.all(program.api.id, program.frontend.id, program.public_ip.address).apply(check)


@pulumi.runtime.test
def test_pods_get_google_access_through_workload_identity_not_keys():
    def check(_):
        binding = created["gcp:serviceaccount/iAMMember:IAMMember::app-workload-identity"]
        assert binding["role"] == "roles/iam.workloadIdentityUser"
        assert binding["member"] == "serviceAccount:demo-project.svc.id.goog[careergraph/careergraph-api]"
        ksa = created["kubernetes:core/v1:ServiceAccount::careergraph-api"]
        assert ksa["metadata"]["annotations"]["iam.gke.io/gcp-service-account"].startswith("careergraph-app@")
        assert not any("serviceaccount/key" in name.lower() for name in created)
        bucket = created["gcp:storage/bucket:Bucket::careergraph-runs"]
        assert bucket["publicAccessPrevention"] == "enforced"
        assert json.dumps(bucket["lifecycleRules"]).count('"age": 7') == 1
    return pulumi.Output.all(program.ksa.id, program.runs_bucket.id, program.api.id).apply(check)


@pulumi.runtime.test
def test_apis_needed_for_permissions_are_enabled_first():
    """The first real deployment failed because Cloud Resource Manager was off in a new project."""
    def check(_):
        enabled = {outputs["service"] for name, outputs in created.items()
                   if name.startswith("gcp:projects/service:Service::")}
        assert {"cloudresourcemanager.googleapis.com", "iam.googleapis.com", "container.googleapis.com",
                "aiplatform.googleapis.com"} <= enabled
    return pulumi.Output.all(program.api.id, program.app_sa.email).apply(check)


@pulumi.runtime.test
def test_https_entry_has_a_certificate_for_the_ip_hostname_and_redirects_http():
    def check(_):
        cert = created["kubernetes:networking.gke.io/v1:ManagedCertificate::careergraph-cert"]
        assert cert["spec"]["domains"] == ["198-51-100-7.sslip.io"]
        redirect = created["kubernetes:networking.gke.io/v1beta1:FrontendConfig::careergraph-https-redirect"]
        assert redirect["spec"]["redirectToHttps"]["enabled"] is True
        ingress = created["kubernetes:networking.k8s.io/v1:Ingress::careergraph-web"]
        notes = ingress["metadata"]["annotations"]
        assert notes["kubernetes.io/ingress.global-static-ip-name"] == "careergraph-web-ip"
        assert notes["networking.gke.io/managed-certificates"] == "careergraph-cert"
        assert notes["networking.gke.io/v1beta1.FrontendConfig"] == "careergraph-https-redirect"
        backend = ingress["spec"]["defaultBackend"]["service"]
        web = created["kubernetes:core/v1:Service::frontend-web"]
        assert backend == {"name": "frontend-web", "port": {"number": 80}}
        assert web["spec"]["type"] == "ClusterIP" and web["spec"]["selector"] == {"app": "frontend"}
        assert web["metadata"]["annotations"]["cloud.google.com/neg"] == '{"ingress": true}'
    return pulumi.Output.all(program.web_ip.address, program.certificate.id, program.redirect.id,
                             program.hostname).apply(check)


@pulumi.runtime.test
def test_the_https_url_is_exported():
    return program.hostname.apply(lambda host: assert_equal(host, "198-51-100-7.sslip.io"))


@pulumi.runtime.test
def test_rollouts_leave_no_gap_behind_the_load_balancer():
    """The first HTTPS deploy got 502s: old pods stopped before the load balancer dropped them."""
    def check(specs):
        api_spec, web_spec = specs
        web = web_spec["template"]["spec"]["containers"][0]
        assert web["lifecycle"]["pre_stop"]["exec_"]["command"] == ["sleep", "20"]
        assert web_spec["min_ready_seconds"] >= 10
        assert web_spec["strategy"]["rolling_update"]["max_unavailable"] == 0
        api = api_spec["template"]["spec"]["containers"][0]
        assert api["lifecycle"]["pre_stop"]["exec_"]["command"] == ["sleep", "10"]
    return pulumi.Output.all(program.api.spec, program.frontend.spec).apply(check)


def fake_kubectl(tmp_path, monkeypatch, output: str, code: int = 0):
    script = tmp_path / "kubectl"
    script.write_text(f"#!/bin/sh\nprintf '%s' '{output}'\nexit {code}\n")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("CAREERGRAPH_PULUMI_TEST")


def test_pulumi_up_keeps_the_image_cd_deployed(tmp_path, monkeypatch):
    """CD changes images with kubectl; pulumi up must reuse them, not roll back to imageTag."""
    live = "us-central1-docker.pkg.dev/demo-project/careergraph/api:20b21b4f903a"
    fake_kubectl(tmp_path, monkeypatch, live)
    assert program.running_image("api") == live
    assert program.image_for("api") == live


def test_without_a_running_deployment_the_configured_tag_is_used(tmp_path, monkeypatch):
    fake_kubectl(tmp_path, monkeypatch, "", code=1)          # e.g. first deployment: no Deployment yet
    assert program.running_image("api") is None
    assert program.image_for("api") == "us-central1-docker.pkg.dev/demo-project/careergraph/api:abc1234"
    monkeypatch.setattr(program, "image_tag", None)
    import pytest
    with pytest.raises(ValueError, match="get-credentials"):
        program.image_for("api")


@pulumi.runtime.test
def test_pulumi_may_take_the_image_field_back_from_kubectl():
    def check(metas):
        for meta in metas:
            assert meta["annotations"]["pulumi.com/patchForce"] == "true"
    return pulumi.Output.all(program.api.metadata, program.frontend.metadata).apply(check)
