"""Offline tests for the keyless-GCP plumbing and the GPU launcher.

Nothing here touches Google. Two things are faked:

* the **local identity endpoint**, with a throwaway HTTP server, so the whole
  subject-token probe path can be exercised including its failure modes; and
* the **credential config**, written into a tmp dir.

The tests that matter most are the ones asserting things *cannot* happen: that
a token never reaches stdout or a report file, and that a VM request always
carries its auto-shutdown.
"""

from __future__ import annotations

import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from chess_trainer.gcp import catalog, gpu_lab, gpu_report, wif

# A JWT-shaped string. Not a real credential -- just three base64url segments so
# the parsing paths behave exactly as they would on a live token.
_PAYLOAD = base64.urlsafe_b64encode(
    json.dumps(
        {
            "iss": "https://sts.replit.com",
            "aud": "//iam.googleapis.com/projects/123456789012/locations/global"
            "/workloadIdentityPools/replit-apps/providers/replit-identity",
            "sub": "repl:secret-subject-value",
            "repl_id": "abc-123",
            "exp": 4102444800,
        }
    ).encode()
).decode().rstrip("=")
FAKE_TOKEN = f"eyJhbGciOiJSUzI1NiJ9.{_PAYLOAD}.c2lnbmF0dXJlLXZhbHVl"

AUDIENCE = (
    "//iam.googleapis.com/projects/123456789012/locations/global"
    "/workloadIdentityPools/replit-apps/providers/replit-identity"
)


# ---------------------------------------------------------------------------
# Fixtures: a fake identity endpoint and a fake credential config
# ---------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    mode = "ok"

    def do_GET(self):  # noqa: N802 -- http.server's required name
        if type(self).mode == "refuse":
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b"Bad Request")
            return
        if type(self).mode == "wrong_field":
            body = json.dumps({"token": FAKE_TOKEN}).encode()
        else:
            body = json.dumps({"id_token": FAKE_TOKEN}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # keep pytest output clean
        return


@pytest.fixture
def identity_endpoint():
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    _Handler.mode = "ok"
    yield f"http://127.0.0.1:{server.server_port}/identityv2/gcloud/token", _Handler
    server.shutdown()
    server.server_close()


@pytest.fixture
def cred_config(tmp_path, identity_endpoint):
    url, _ = identity_endpoint
    path = tmp_path / "gcp-wif.json"
    path.write_text(
        json.dumps(
            {
                "type": "external_account",
                "audience": AUDIENCE,
                "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
                "token_url": "https://sts.googleapis.com/v1/token",
                "credential_source": {
                    "url": url,
                    "headers": {"X-Replit-Identity-Audience": AUDIENCE},
                    "format": {"type": "json", "subject_token_field_name": "id_token"},
                },
                "service_account_impersonation_url": (
                    "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/"
                    "replit-app@my-gcp-project.iam.gserviceaccount.com:generateAccessToken"
                ),
            }
        )
    )
    return path


# ---------------------------------------------------------------------------
# Link 0 -- config parsing
# ---------------------------------------------------------------------------
def test_config_parses_the_fields_we_derive_everything_else_from(cred_config):
    cfg = wif.load_credential_config(cred_config)
    assert cfg.audience == AUDIENCE
    assert cfg.project_number == "123456789012"
    # The audience only carries the project *number*; the id is recovered from
    # the service account email so the user never has to repeat it.
    assert cfg.project_id == "my-gcp-project"
    assert cfg.service_account_email == "replit-app@my-gcp-project.iam.gserviceaccount.com"
    assert cfg.subject_token_field == "id_token"


def test_a_service_account_key_is_refused_loudly(tmp_path):
    path = tmp_path / "key.json"
    path.write_text(json.dumps({"type": "service_account", "private_key": "-----BEGIN..."}))
    with pytest.raises(wif.WifError, match="private key|KEY"):
        wif.load_credential_config(path)


def test_missing_config_explains_how_to_make_one(tmp_path):
    with pytest.raises(wif.WifError, match="create-cred-config"):
        wif.load_credential_config(tmp_path / "nope.json")


# ---------------------------------------------------------------------------
# Link 1 -- the probe
# ---------------------------------------------------------------------------
def test_probe_succeeds_and_never_carries_the_token(cred_config):
    cfg = wif.load_credential_config(cred_config)
    result = wif.probe_identity_endpoint(cfg)
    assert result.ok
    assert result.status == 200
    assert result.token_present and result.looks_like_jwt
    assert result.token_chars == len(FAKE_TOKEN)
    # The whole point: the credential is not retained anywhere on the result.
    assert FAKE_TOKEN not in repr(result)
    assert FAKE_TOKEN not in json.dumps(result.__dict__, default=str)


def test_probe_reports_a_refusal_verbatim(cred_config, identity_endpoint):
    _, handler = identity_endpoint
    handler.mode = "refuse"
    cfg = wif.load_credential_config(cred_config)
    result = wif.probe_identity_endpoint(cfg)
    assert not result.ok
    assert result.status == 400
    assert result.error_body == "Bad Request"


def test_probe_notices_a_missing_token_field(cred_config, identity_endpoint):
    _, handler = identity_endpoint
    handler.mode = "wrong_field"
    cfg = wif.load_credential_config(cred_config)
    result = wif.probe_identity_endpoint(cfg)
    assert not result.ok
    assert "id_token" in result.error_body
    assert FAKE_TOKEN not in result.error_body


def test_probe_survives_a_dead_endpoint(cred_config, tmp_path):
    cfg = wif.load_credential_config(cred_config)
    # Port 9 is the discard service; nothing serves HTTP there.
    cfg.endpoint_url = "http://127.0.0.1:9/identityv2/gcloud/token"
    result = wif.probe_identity_endpoint(cfg, timeout=2)
    assert not result.ok
    assert result.transport_error


def test_claims_are_opt_in_and_omit_the_subject(cred_config):
    cfg = wif.load_credential_config(cred_config)
    assert wif.probe_identity_endpoint(cfg).claims == {}

    result = wif.probe_identity_endpoint(cfg, want_claims=True)
    assert result.claims["iss"] == "https://sts.replit.com"
    assert result.claims["aud"] == AUDIENCE
    # `sub` identifies the workload: its *name* may be listed, never its value.
    assert "sub" not in result.claims
    assert "secret-subject-value" not in json.dumps(result.claims)
    assert "repl_id" in result.claims["claim_names"]


# ---------------------------------------------------------------------------
# The support report
# ---------------------------------------------------------------------------
def test_failure_report_is_support_ready_and_leaks_nothing(cred_config, identity_endpoint):
    _, handler = identity_endpoint
    handler.mode = "refuse"
    cfg = wif.load_credential_config(cred_config)
    result = wif.probe_identity_endpoint(cfg)

    text = wif.render_support_report(result, cfg, repl_id="test-repl", when="2026-01-01 00:00:00")
    assert "FAILED" in text
    assert "test-repl" in text
    assert cfg.endpoint_url in text          # exactly what was sent
    assert "X-Replit-Identity-Audience" in text
    assert AUDIENCE in text                  # the audience is public, not secret
    assert "Bad Request" in text             # exactly what came back
    assert "service account key" in text.lower()  # the fallback we refuse to take
    assert FAKE_TOKEN not in text


def test_success_report_records_shape_not_content(cred_config):
    cfg = wif.load_credential_config(cred_config)
    result = wif.probe_identity_endpoint(cfg, want_claims=True)
    text = wif.render_support_report(result, cfg, repl_id="r", when="2026-01-01 00:00:00")
    assert "SUCCESS" in text
    assert str(result.token_chars) in text
    assert FAKE_TOKEN not in text
    assert "secret-subject-value" not in text


# ---------------------------------------------------------------------------
# The TTL guarantee
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", sorted(catalog.ACCELERATORS))
def test_every_accelerator_gets_a_hard_auto_shutdown(key):
    accelerator = catalog.get(key)
    instance = gpu_lab.build_instance(
        name="t",
        zone="us-central1-a",
        accelerator=accelerator,
        ttl_minutes=30,
        image_link="projects/p/global/images/i",
        spot=True,
        disk_gb=100,
        expires_at=1,
    )
    # Layer 1: enforced by Google's control plane, not by us.
    assert instance.scheduling.max_run_duration.seconds == 30 * 60
    assert instance.scheduling.instance_termination_action == "DELETE"
    assert instance.scheduling.provisioning_model == "SPOT"
    # Layer 2: guest-side clean shutdown, scheduled ahead of the hard deadline.
    script = next(i.value for i in instance.metadata.items if i.key == "startup-script")
    assert "shutdown -h +28" in script
    # Layer 3: a countdown `status` can display.
    assert instance.labels[gpu_lab.MANAGED_LABEL] == gpu_lab.MANAGED_VALUE
    assert instance.labels["expires-at-unix"] == "1"


def test_ttl_cannot_be_removed_or_stretched_past_a_day():
    parser = gpu_lab.build_parser()
    assert not any(
        "no-ttl" in opt or "disable-ttl" in opt
        for action in parser._actions
        for opt in action.option_strings
    )
    assert gpu_lab.clamp_ttl(gpu_lab.MAX_TTL_MINUTES) == gpu_lab.MAX_TTL_MINUTES
    with pytest.raises(gpu_lab.LabError):
        gpu_lab.clamp_ttl(gpu_lab.MAX_TTL_MINUTES + 1)
    with pytest.raises(gpu_lab.LabError):
        gpu_lab.clamp_ttl(0)


def test_no_service_account_is_attached_to_the_vm():
    instance = gpu_lab.build_instance(
        name="t", zone="z", accelerator=catalog.get("l4"), ttl_minutes=10,
        image_link="i", spot=True, disk_gb=50, expires_at=1,
    )
    assert list(instance.service_accounts) == []


# ---------------------------------------------------------------------------
# The attach-vs-built-in distinction (an easy, confusing API error)
# ---------------------------------------------------------------------------
def test_n1_accelerators_are_attached_and_g2_a2_a3_are_not():
    attached = gpu_lab.build_instance(
        name="t", zone="us-central1-a", accelerator=catalog.get("t4"), ttl_minutes=10,
        image_link="i", spot=True, disk_gb=50, expires_at=1,
    )
    assert len(attached.guest_accelerators) == 1
    assert attached.guest_accelerators[0].accelerator_type.endswith("nvidia-tesla-t4")
    assert "n1-" in attached.machine_type

    builtin = gpu_lab.build_instance(
        name="t", zone="us-central1-a", accelerator=catalog.get("l4"), ttl_minutes=10,
        image_link="i", spot=True, disk_gb=50, expires_at=1,
    )
    assert list(builtin.guest_accelerators) == []
    assert "g2-" in builtin.machine_type


# ---------------------------------------------------------------------------
# Cost reporting
# ---------------------------------------------------------------------------
def test_spot_is_cheaper_than_on_demand_everywhere():
    for accelerator in catalog.ACCELERATORS.values():
        assert 0 < accelerator.spot_usd_hr < accelerator.on_demand_usd_hr


def test_price_estimate_matches_machine_family_and_includes_disk():
    bare = catalog.estimate_usd_hr("g2-standard-8", spot=True)
    with_disk = catalog.estimate_usd_hr("g2-standard-8", spot=True, disk_gb=100)
    assert bare == pytest.approx(catalog.get("l4").spot_usd_hr)
    assert with_disk > bare
    # Unknown families must say "unknown" rather than invent a number.
    assert catalog.estimate_usd_hr("e2-micro", spot=True) is None
    # A larger variant of a known family still resolves.
    assert catalog.estimate_usd_hr("g2-standard-16", spot=True) is not None


def test_status_flags_unmanaged_vms_as_having_no_ttl():
    views = [
        gpu_lab.VmView(
            name="stray", zone="us-central1-a", status="RUNNING",
            machine_type="a2-highgpu-1g", accelerators="1xnvidia-tesla-a100",
            spot=False, created="2026-01-01T00:00:00+00:00", expires_at=None,
            managed=False, disk_gb=100,
        )
    ]
    text = gpu_lab.render_status(views, managed_only=False)
    assert "UNMANAGED" in text
    assert "WARNING" in text
    assert "Burn rate" in text


def test_status_is_calm_when_nothing_is_running():
    text = gpu_lab.render_status([], managed_only=True)
    assert "nothing is billing" in text


# ---------------------------------------------------------------------------
# The quota request the user has to file
# ---------------------------------------------------------------------------
def test_zero_quota_produces_an_actionable_spot_request():
    accelerator = catalog.get("l4")
    report = gpu_report.Readiness(
        project_id="my-gcp-project",
        accelerator_key="l4",
        accelerator_type="nvidia-l4",
        compute_api_enabled=True,
        zones=["us-central1-a"],
        global_limit=0,
    )
    assert not report.ready
    text = gpu_report.render(report, accelerator)
    assert "NOT READY" in text
    assert "PREEMPTIBLE_NVIDIA_L4_GPUS" in text          # the metric that blocks spot
    assert "compute.googleapis.com/preemptible_nvidia_l4_gpus" in text
    assert "console.cloud.google.com/iam-admin/quotas?project=my-gcp-project" in text
    assert "GPUS_ALL_REGIONS" in text                    # global cap also zero


def test_disabled_compute_api_short_circuits_with_the_enable_command():
    report = gpu_report.Readiness(
        project_id="p", accelerator_key="l4", accelerator_type="nvidia-l4",
        compute_api_enabled=False,
        compute_api_error="403 SERVICE_DISABLED",
    )
    text = gpu_report.render(report, catalog.get("l4"))
    assert "gcloud services enable compute.googleapis.com --project=p" in text
    assert "quota" not in text.lower()  # do not confuse people with later steps


def test_service_disabled_detection_distinguishes_403_flavours():
    assert gpu_report._is_service_disabled(Exception("403 ... SERVICE_DISABLED ..."))
    assert gpu_report._is_service_disabled(Exception("Compute Engine API has not been used in project"))
    assert not gpu_report._is_service_disabled(Exception("403 Permission denied on resource"))


def test_ready_report_tells_you_the_next_command():
    report = gpu_report.Readiness(
        project_id="p", accelerator_key="l4", accelerator_type="nvidia-l4",
        compute_api_enabled=True, zones=["us-central1-a"], global_limit=8,
        spot_quota=[gpu_report.QuotaLine("us-central1", "PREEMPTIBLE_NVIDIA_L4_GPUS", 4, 0)],
    )
    assert report.ready
    text = gpu_report.render(report, catalog.get("l4"))
    assert "READY" in text
    assert "gpu_lab create" in text
    assert "--zone us-central1-a" in text


# ---------------------------------------------------------------------------
# make-config -- writing gcp-wif.json without gcloud
# ---------------------------------------------------------------------------
def test_generated_config_matches_gclouds_schema_and_round_trips(tmp_path):
    data = wif.render_credential_config(
        project_id="my-gcp-project", project_number="123456789012"
    )
    # Exactly the keys `gcloud ... create-cred-config` emits -- nothing invented.
    assert set(data) == {
        "universe_domain", "type", "audience", "subject_token_type",
        "token_url", "credential_source", "service_account_impersonation_url",
    }
    out = tmp_path / "gcp-wif.json"
    out.write_text(json.dumps(data))
    cfg = wif.load_credential_config(out)
    assert cfg.audience == (
        "//iam.googleapis.com/projects/123456789012/locations/global"
        "/workloadIdentityPools/replit-apps/providers/replit-identity"
    )
    assert cfg.project_number == "123456789012"
    assert cfg.project_id == "my-gcp-project"
    assert cfg.endpoint_url == wif.IDENTITY_ENDPOINT
    # The header must carry the SAME audience the config asserts.
    assert cfg.endpoint_headers[wif.AUDIENCE_HEADER] == cfg.audience
    assert cfg.subject_token_field == "id_token"
    assert cfg.service_account_email == "replit-app@my-gcp-project.iam.gserviceaccount.com"


def test_make_config_cli_refuses_to_clobber_and_validates_number(tmp_path, capsys):
    out = tmp_path / "gcp-wif.json"
    argv = ["make-config", "--project-id", "p1", "--project-number", "42", "--out", str(out)]
    assert wif.main(argv) == 0
    assert "p1" in capsys.readouterr().out
    assert wif.main(argv) == 2                    # exists; no silent clobber
    assert "--force" in capsys.readouterr().err
    assert wif.main(argv + ["--force"]) == 0
    capsys.readouterr()
    bad = ["make-config", "--project-id", "p1", "--project-number", "not-a-number",
           "--out", str(tmp_path / "x.json")]
    assert wif.main(bad) == 2
    assert "numeric" in capsys.readouterr().err
    assert not (tmp_path / "x.json").exists()


# ---------------------------------------------------------------------------
# CLI cross-check -- the second, error-naming client of the identity service
# ---------------------------------------------------------------------------
_FAKE_CLI_TOKEN = "SECRET-CLI." + "x" * 40 + ".SIG"


def _fake_replit_cli(tmp_path, monkeypatch, script_body: str) -> None:
    bindir = tmp_path / "clibin"
    bindir.mkdir(exist_ok=True)
    exe = bindir / "replit"
    exe.write_text("#!/bin/sh\n" + script_body)
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(bindir), prepend=os.pathsep)


def test_cli_mint_check_never_leaks_the_token(tmp_path, monkeypatch):
    _fake_replit_cli(tmp_path, monkeypatch, f'echo "{_FAKE_CLI_TOKEN}"\nexit 0\n')
    res = wif.cli_mint_check("//iam.googleapis.com/x")
    assert res.available and res.ok and res.exit_code == 0
    assert _FAKE_CLI_TOKEN not in res.detail
    assert "discarded" in res.detail
    assert str(len(_FAKE_CLI_TOKEN)) in res.detail  # length reported, not content


def test_cli_mint_check_surfaces_named_rpc_error(tmp_path, monkeypatch):
    _fake_replit_cli(
        tmp_path, monkeypatch,
        'echo "Error: failed to mint identity token: rpc error:'
        ' code = FailedPrecondition desc = identity token is not enabled" >&2\nexit 1\n',
    )
    res = wif.cli_mint_check("//iam.googleapis.com/x")
    assert res.available and not res.ok and res.exit_code == 1
    assert "identity token is not enabled" in res.detail


def test_cli_mint_check_handles_missing_binary(tmp_path, monkeypatch):
    empty = tmp_path / "emptybin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    res = wif.cli_mint_check("aud")
    assert not res.available and res.exit_code is None and not res.ok


def test_support_report_carries_cli_verdict_but_never_a_token():
    probe = wif.ProbeResult(
        url=wif.IDENTITY_ENDPOINT,
        audience="//iam.googleapis.com/real",
        header_names=[wif.AUDIENCE_HEADER],
        status=400,
        error_body="Bad Request",
    )
    refused = wif.CliMintResult(
        available=True, exit_code=1,
        detail="rpc error: code = FailedPrecondition desc = identity token is not enabled",
    )
    text = wif.render_support_report(probe, None, repl_id="rid", when="now", cli=refused)
    assert "identity token is not enabled" in text
    assert "named RPC status" in text
    assert "replit identityv2 create --audience //iam.googleapis.com/real" in text

    minted = wif.CliMintResult(
        available=True, exit_code=0,
        detail="minted a token (52 chars on stdout, discarded unread)",
    )
    text2 = wif.render_support_report(probe, None, repl_id="rid", when="now", cli=minted)
    assert "**can** mint" in text2
    assert "discarded unread" in text2
    assert _FAKE_CLI_TOKEN not in text2
