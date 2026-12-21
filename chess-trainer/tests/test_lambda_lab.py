"""lambda_lab safety rails -- pure unit tests, no network.

The launch guards are the point of the module: an undry/retried launch is
real money, so the tests pin (1) deadline round-trips through the instance
name, (2) the fail-closed self-terminate payload (no exit path without a 2xx
terminate ack, key off argv), (3) that cmd_launch cannot reach the launch
POST without --yes / with a fleet already running, and (4) that _api itself
refuses to retry the launch endpoint regardless of caller discipline.
"""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
import subprocess
import urllib.error

import pytest

from chess_trainer import lambda_lab


def utc(*a):
    return dt.datetime(*a, tzinfo=dt.timezone.utc)


# ---------------------------------------------------------------- names/ttl


def test_instance_name_roundtrips_deadline():
    deadline = utc(2026, 8, 9, 21, 30)
    name = lambda_lab.build_instance_name(deadline, nonce="ab12")
    assert name == "lab-ab12-until-20260809t2130z"
    assert lambda_lab.parse_deadline_from_name(name) == deadline


@pytest.mark.parametrize("bad", ["", "my-box", "lab-until-nonsensez", "lab-x-until-2026z"])
def test_parse_deadline_rejects_garbage(bad):
    assert lambda_lab.parse_deadline_from_name(bad) is None


@pytest.mark.parametrize("ttl", [0.1, 0.0, 24.1, 100.0, -1.0])
def test_ttl_outside_bounds_refused(ttl):
    with pytest.raises(SystemExit):
        lambda_lab.validate_ttl_hours(ttl)


def test_ttl_in_bounds_ok():
    assert lambda_lab.validate_ttl_hours(4.0) == 4.0


def test_worst_case_cost():
    assert lambda_lab.worst_case_cost_usd(429, 4) == 17.16


# ------------------------------------------------------------- user_data


def _decoded_user_data(key="sk-FAKE-KEY"):
    deadline = utc(2026, 8, 9, 21, 30)
    ud = lambda_lab.build_user_data(key, "lab-ab12-until-20260809t2130z", deadline)
    blobs = [line.split("content: ", 1)[1].strip()
             for line in ud.splitlines() if "content: " in line]
    decoded = [base64.b64decode(b).decode() for b in blobs]
    env = next(d for d in decoded if d.startswith("INSTANCE_NAME="))
    curlrc = next(d for d in decoded if d.startswith("header = "))
    script = next(d for d in decoded if d.startswith("#!"))
    return ud, env, curlrc, script, deadline


def test_user_data_key_isolation():
    ud, env, curlrc, script, _ = _decoded_user_data()
    # never in the YAML plaintext layer, never on curl argv, never in the env
    assert "sk-FAKE-KEY" not in ud
    assert "sk-FAKE-KEY" not in env
    assert "sk-FAKE-KEY" not in script
    assert 'header = "Authorization: Bearer sk-FAKE-KEY"' in curlrc
    assert '-K "$CURLRC"' in script
    assert "Authorization: Bearer ${" not in script


def test_user_data_selfterminate_is_fail_closed():
    ud, env, _, script, deadline = _decoded_user_data()
    assert ud.startswith("#cloud-config\n")
    assert f"DEADLINE_EPOCH={int(deadline.timestamp())}" in env
    assert "INSTANCE_NAME=lab-ab12-until-20260809t2130z" in env
    # terminates via the API (an OS shutdown would keep billing)
    assert "/instance-operations/terminate" in script
    assert "instance_ids" in script
    # only a 200 listing is even parsed
    assert '"$code" != "200"' in script
    # a missing name is retried, never trusted as termination...
    assert "NOT trusting this as termination" in script
    # ...and there is NO exit path at all: only a 2xx terminate ack (then the
    # box dies under the loop) can end this script
    assert "exit" not in script
    assert "'0600'" in ud and "'0700'" in ud
    assert "systemd-run" in ud


def test_selfterminate_script_is_valid_bash(tmp_path):
    _, _, _, script, _ = _decoded_user_data()
    p = tmp_path / "selfterm.sh"
    p.write_text(script)
    proc = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


# ------------------------------------------------------------ launch guards


class _Recorder:
    """Records API calls; only the launch POST is answered."""

    def __init__(self):
        self.calls = []

    def __call__(self, method, path, payload=None, *, retries=3):
        self.calls.append({"method": method, "path": path,
                           "payload": payload, "retries": retries})
        if path == "/instance-operations/launch":
            return {"data": {"instance_ids": ["i-new"]}}
        raise AssertionError(f"unexpected API call {method} {path}")


TYPES = {
    "gpu_1x_h100_sxm5": {
        "instance_type": {"name": "gpu_1x_h100_sxm5", "price_cents_per_hour": 429,
                          "specs": {"gpus": 1, "vcpus": 26, "memory_gib": 225,
                                    "storage_gib": 2816}},
        "regions_with_capacity_available": [{"name": "us-south-2"}],
    }
}


@pytest.fixture()
def recorder(monkeypatch):
    rec = _Recorder()
    monkeypatch.setattr(lambda_lab, "_api", rec)
    monkeypatch.setattr(lambda_lab, "list_instance_types", lambda: TYPES)
    monkeypatch.setattr(lambda_lab, "list_instances", lambda: [])
    monkeypatch.setattr(lambda_lab, "ensure_ssh_key",
                        lambda *a, **k: pytest.fail("ssh key touched in dry run"))
    monkeypatch.setenv(lambda_lab.KEY_ENV, "sk-test")
    return rec


def test_launch_without_yes_is_dry_run(recorder, capsys):
    rc = lambda_lab.main(["launch", "--type", "gpu_1x_h100_sxm5",
                          "--region", "us-south-2", "--ttl-hours", "4"])
    assert rc == 2
    out = capsys.readouterr().out
    assert "dry run" in out
    assert "$17.16" in out  # worst case is shown before any money moves
    assert recorder.calls == []


def test_launch_refuses_region_without_capacity(recorder):
    with pytest.raises(SystemExit, match="no capacity"):
        lambda_lab.main(["launch", "--type", "gpu_1x_h100_sxm5",
                         "--region", "europe-central-1", "--ttl-hours", "4", "--yes"])


def test_launch_refuses_unknown_type(recorder):
    with pytest.raises(SystemExit, match="unknown instance type"):
        lambda_lab.main(["launch", "--type", "gpu_9x_nonsense",
                         "--region", "us-south-2", "--ttl-hours", "4", "--yes"])


def test_launch_refuses_second_instance(recorder, monkeypatch):
    monkeypatch.setattr(lambda_lab, "list_instances",
                        lambda: [{"id": "abc", "name": "lab-old"}])
    with pytest.raises(SystemExit, match="already exist"):
        lambda_lab.main(["launch", "--type", "gpu_1x_h100_sxm5",
                         "--region", "us-south-2", "--ttl-hours", "4", "--yes"])


def test_launch_refuses_silly_ttl(recorder):
    with pytest.raises(SystemExit, match="outside"):
        lambda_lab.main(["launch", "--type", "gpu_1x_h100_sxm5",
                         "--region", "us-south-2", "--ttl-hours", "48", "--yes"])


def test_launch_with_yes_sends_exactly_one_launch_post(recorder, monkeypatch):
    monkeypatch.setattr(lambda_lab, "ensure_ssh_key", lambda *a, **k: "test-key")
    monkeypatch.setattr(lambda_lab.time, "sleep", lambda s: None)

    active = {
        "id": "i-new", "name": "lab-x-until-20991231t2359z", "status": "active",
        "ip": "1.2.3.4", "region": {"name": "us-south-2"},
        "instance_type": {"name": "gpu_1x_h100_sxm5", "price_cents_per_hour": 429},
        "tags": [],
    }
    calls = {"n": 0}

    def instances():
        calls["n"] += 1
        return [active] if any(
            c["path"] == "/instance-operations/launch" for c in recorder.calls
        ) else []

    monkeypatch.setattr(lambda_lab, "list_instances", instances)

    rc = lambda_lab.main(["launch", "--type", "gpu_1x_h100_sxm5",
                          "--region", "us-south-2", "--ttl-hours", "4", "--yes"])
    assert rc == 0
    launches = [c for c in recorder.calls if c["path"] == "/instance-operations/launch"]
    assert len(launches) == 1
    assert launches[0]["retries"] == 0
    payload = launches[0]["payload"]
    assert payload["ssh_key_names"] == ["test-key"]
    assert "-until-" in payload["name"]
    assert payload["user_data"].startswith("#cloud-config")
    assert {t["key"] for t in payload["tags"]} == {"expires-at-utc", "purpose", "owner"}


# ------------------------------------------------- _api central launch guard


def _fake_urlopen_500(counter):
    def fake(req, timeout=0):
        counter[req.full_url] = counter.get(req.full_url, 0) + 1
        raise urllib.error.HTTPError(req.full_url, 500, "boom", None,
                                     io.BytesIO(b'{"error":"x"}'))
    return fake


def test_api_never_retries_launch_even_if_asked(monkeypatch):
    counter: dict[str, int] = {}
    monkeypatch.setattr(lambda_lab.urllib.request, "urlopen", _fake_urlopen_500(counter))
    monkeypatch.setattr(lambda_lab.time, "sleep", lambda s: None)
    monkeypatch.setenv(lambda_lab.KEY_ENV, "sk-test")

    with pytest.raises(lambda_lab.LambdaAPIError):
        lambda_lab._api("POST", "/instance-operations/launch", {"x": 1}, retries=5)
    launch_url = lambda_lab.API_BASE + "/instance-operations/launch"
    assert counter[launch_url] == 1  # one attempt, one possible invoice

    with pytest.raises(lambda_lab.LambdaAPIError):
        lambda_lab._api("GET", "/instances")
    assert counter[lambda_lab.API_BASE + "/instances"] == 4  # default 3 retries


# ------------------------------------------------------------ status rows


def test_status_rows_flag_overdue():
    past = dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=90)
    inst = {
        "id": "i-1", "name": lambda_lab.build_instance_name(past, nonce="dead"),
        "status": "active", "ip": "1.2.3.4",
        "region": {"name": "us-south-2"},
        "instance_type": {"name": "gpu_1x_h100_sxm5", "price_cents_per_hour": 429},
        "tags": [],
    }
    rows = lambda_lab._instance_rows([inst])
    assert rows[0]["usd_per_hour"] == 4.29
    assert rows[0]["remaining_min"] < 0


def test_terminate_needs_targets(monkeypatch):
    monkeypatch.setattr(lambda_lab, "list_instances", lambda: [])
    with pytest.raises(SystemExit, match="nothing to terminate"):
        lambda_lab.main(["terminate"])
