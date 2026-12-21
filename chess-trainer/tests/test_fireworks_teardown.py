import io
import urllib.error

import pytest

from chess_trainer import fireworks_io as fw


DEPLOYMENT = "accounts/acct/deployments/diagnostic-1"


def http_error(code):
    return urllib.error.HTTPError(
        "https://example.invalid", code, "error", {}, io.BytesIO(b"failure")
    )


def test_proof_is_frozen_and_validation_rejects_forgery():
    proof = fw.DeploymentTeardownProof(DEPLOYMENT, "ABSENT")
    assert fw.require_teardown_proof(proof, DEPLOYMENT) is proof
    with pytest.raises(Exception):
        proof.terminal_state = "DELETED"
    for invalid in (
        object(),
        fw.DeploymentTeardownProof("other", "ABSENT"),
        fw.DeploymentTeardownProof(DEPLOYMENT, "DELETING"),
    ):
        with pytest.raises(ValueError):
            fw.require_teardown_proof(invalid, DEPLOYMENT)


def test_verify_accepts_deleted_get_and_absent_list():
    proof = fw.verify_deployment_teardown(
        "diagnostic-short-id",
        get=lambda _: {"state": "DELETED"},
        list_deployments=lambda: [],
        attempts=1,
        poll_seconds=0,
    )
    assert proof == fw.DeploymentTeardownProof("diagnostic-short-id", "DELETED")


def test_verify_polls_while_deleting():
    states = iter(("DELETING", "DELETED"))
    sleeps = []
    proof = fw.verify_deployment_teardown(
        DEPLOYMENT,
        get=lambda _: {"state": next(states)},
        list_deployments=lambda: [],
        attempts=2,
        poll_seconds=0.25,
    )
    assert proof.terminal_state == "DELETED"


def test_verify_waits_for_stale_active_list():
    lists = iter(
        ([{"name": DEPLOYMENT, "state": "READY"}], [])
    )
    proof = fw.verify_deployment_teardown(
        DEPLOYMENT,
        get=lambda _: {"state": "DELETED"},
        list_deployments=lambda: next(lists),
        attempts=2,
        poll_seconds=0,
    )
    assert proof.terminal_state == "DELETED"


def test_verify_typed_404_plus_list_absence():
    def missing(_):
        try:
            raise http_error(404)
        except urllib.error.HTTPError as exc:
            raise RuntimeError("wrapped provider error") from exc

    proof = fw.verify_deployment_teardown(
        DEPLOYMENT,
        get=missing,
        list_deployments=lambda: [],
        attempts=1,
        poll_seconds=0,
    )
    assert proof.terminal_state == "ABSENT"


def test_verify_does_not_string_match_404():
    def forged(_):
        raise RuntimeError("Fireworks failed (404): pretend missing")

    with pytest.raises(RuntimeError) as exc:
        fw.verify_deployment_teardown(
            DEPLOYMENT,
            get=forged,
            list_deployments=lambda: [],
            attempts=1,
            poll_seconds=0,
        )
    assert exc.value.__cause__ is not None


@pytest.mark.parametrize(
    "get_value,list_value",
    [
        ({"unexpected": "shape"}, []),
        ({"state": "MYSTERY"}, []),
        ({"state": "DELETED"}, "not-a-list"),
        ({"state": "DELETED"}, [{}]),
        ({"state": "DELETED"}, [{"name": DEPLOYMENT}]),
    ],
)
def test_verify_malformed_or_unknown_never_proves(get_value, list_value):
    with pytest.raises(RuntimeError):
        fw.verify_deployment_teardown(
            DEPLOYMENT,
            get=lambda _: get_value,
            list_deployments=lambda: list_value,
            attempts=1,
            poll_seconds=0,
        )


def test_teardown_sends_mandatory_query_and_independently_verifies(monkeypatch):
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["method"] = request.get_method()
        seen["timeout"] = timeout
        return Response()

    monkeypatch.setattr(fw, "_headers", lambda: {"Authorization": "test"})
    monkeypatch.setattr(fw.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(
        fw,
        "verify_deployment_teardown",
        lambda deployment_id, **kwargs: fw.DeploymentTeardownProof(
            deployment_id, "ABSENT"
        ),
    )
    assert fw.teardown_deployment(DEPLOYMENT) == fw.DeploymentTeardownProof(
        DEPLOYMENT, "ABSENT"
    )
    assert seen == {
        "url": f"{fw._API_BASE}/v1/{DEPLOYMENT}?ignore_checks=true",
        "method": "DELETE",
        "timeout": 20,
    }


def test_delete_404_still_runs_independent_verification(monkeypatch):
    calls = []
    monkeypatch.setattr(fw, "_headers", lambda: {})
    monkeypatch.setattr(
        fw.urllib.request, "urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(http_error(404))
    )
    monkeypatch.setattr(
        fw,
        "verify_deployment_teardown",
        lambda deployment_id, **kwargs: calls.append(deployment_id)
        or fw.DeploymentTeardownProof(deployment_id, "ABSENT"),
    )
    assert fw.teardown_deployment(DEPLOYMENT).terminal_state == "ABSENT"
    assert calls == [DEPLOYMENT]


def test_delete_400_is_not_success(monkeypatch):
    monkeypatch.setattr(fw, "_headers", lambda: {})
    monkeypatch.setattr(
        fw.urllib.request, "urlopen", lambda *args, **kwargs: (_ for _ in ()).throw(http_error(400))
    )
    monkeypatch.setattr(
        fw, "verify_deployment_teardown", lambda *args, **kwargs: pytest.fail()
    )
    with pytest.raises(fw.FireworksHTTPError) as exc:
        fw.teardown_deployment(DEPLOYMENT)
    assert exc.value.status_code == 400


@pytest.mark.parametrize(
    "deployment_id",
    ["", "diagnostic-1", "accounts/a/deployments/x?ignore_checks=false", "accounts/a/models/x"],
)
def test_teardown_rejects_noncanonical_resource_before_transport(
    monkeypatch, deployment_id
):
    monkeypatch.setattr(
        fw.urllib.request, "urlopen", lambda *args, **kwargs: pytest.fail()
    )
    with pytest.raises(ValueError):
        fw.teardown_deployment(deployment_id)


def test_list_deployments_paginates(monkeypatch):
    paths = []
    pages = iter(
        (
            {"deployments": [{"name": "one"}], "nextPageToken": "a/b"},
            {"deployments": [{"name": "two"}]},
        )
    )
    monkeypatch.setattr(fw, "get_account", lambda: "accounts/acct")
    monkeypatch.setattr(
        fw, "_get", lambda path: paths.append(path) or next(pages)
    )
    assert [item["name"] for item in fw.list_deployments()] == ["one", "two"]
    assert paths[-1].endswith("?pageToken=a%2Fb")