"""Static checks on the container image and Kubernetes manifests.

The k8s GitHub Actions workflow proves the deployment runs on a real (kind) cluster; these
tests pin the safety properties so a later edit can't quietly drop them.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
K8S = ROOT / "k8s"


def _load(name: str) -> dict:
    return yaml.safe_load((K8S / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def deployment() -> dict:
    return _load("deployment.yaml")


@pytest.fixture(scope="module")
def container(deployment) -> dict:
    containers = deployment["spec"]["template"]["spec"]["containers"]
    assert len(containers) == 1
    return containers[0]


def test_kustomization_lists_every_manifest():
    kustomization = _load("kustomization.yaml")
    manifests = {p.name for p in K8S.glob("*.yaml")} - {"kustomization.yaml"}
    assert set(kustomization["resources"]) == manifests
    assert kustomization["namespace"] == "cloudguard"


def test_namespace_enforces_restricted_pod_security():
    labels = _load("namespace.yaml")["metadata"]["labels"]
    assert labels["pod-security.kubernetes.io/enforce"] == "restricted"


def test_pod_runs_non_root_with_no_api_token(deployment):
    pod = deployment["spec"]["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["securityContext"]["runAsUser"] != 0
    assert pod["securityContext"]["seccompProfile"]["type"] == "RuntimeDefault"


def test_container_is_locked_down(container):
    sc = container["securityContext"]
    assert sc["allowPrivilegeEscalation"] is False
    assert sc["readOnlyRootFilesystem"] is True
    assert sc["capabilities"]["drop"] == ["ALL"]


def test_writable_paths_are_volumes(deployment, container):
    """Read-only root fs means every path the app writes must be a mounted volume."""
    mounts = {m["mountPath"] for m in container["volumeMounts"]}
    assert {"/data", "/tmp"} <= mounts
    env = {e["name"]: e.get("value") for e in container["env"]}
    for var in ("CLOUDGUARD_AUDIT_LOG", "CLOUDGUARD_PROPOSALS"):
        assert env[var].startswith("/data/")


def test_resources_and_probes_are_set(container):
    assert {"cpu", "memory"} <= container["resources"]["requests"].keys()
    assert {"cpu", "memory"} <= container["resources"]["limits"].keys()
    for probe in ("startupProbe", "readinessProbe", "livenessProbe"):
        assert container[probe]["httpGet"]["path"] == "/_stcore/health"


def test_single_replica_while_state_is_per_pod(deployment):
    assert deployment["spec"]["replicas"] == 1


def test_mock_mode_is_the_default():
    assert _load("configmap.yaml")["data"]["CLOUDGUARD_MODE"] == "mock"


def test_llm_key_only_comes_from_an_optional_secret(container):
    key = next(e for e in container["env"] if e["name"] == "GEMINI_API_KEY")
    assert "value" not in key
    assert key["valueFrom"]["secretKeyRef"]["optional"] is True


def test_no_secret_values_in_manifests():
    for path in K8S.glob("*.yaml"):
        text = path.read_text(encoding="utf-8")
        assert "kind: Secret" not in text, f"{path.name} defines a Secret; create it out of band"
        assert not re.search(r"AIza[0-9A-Za-z_\-]{20,}", text), f"{path.name} contains an API key"


def test_ports_line_up_across_image_deployment_and_service(container):
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    exposed = int(re.search(r"^EXPOSE (\d+)", dockerfile, re.M).group(1))
    assert container["ports"][0]["containerPort"] == exposed
    assert f"--server.port={exposed}" in dockerfile
    service_port = _load("service.yaml")["spec"]["ports"][0]
    assert service_port["targetPort"] == container["ports"][0]["name"]


def test_image_runs_as_the_same_non_root_user(deployment):
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    user = re.search(r"^USER (\S+)", dockerfile, re.M).group(1)
    assert user == str(deployment["spec"]["template"]["spec"]["securityContext"]["runAsUser"])


def test_dockerignore_keeps_secrets_and_local_state_out():
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    for entry in (".env", "audit_log.jsonl", "proposals.jsonl", "ground_truth.live.json", "mock/live*.json"):
        assert entry in ignored
