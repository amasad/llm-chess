"""
lambda_lab -- rent a Lambda Cloud GPU and never forget it is running
=====================================================================

::

    PYTHONPATH=chess-trainer python -m chess_trainer.lambda_lab inventory
    PYTHONPATH=chess-trainer python -m chess_trainer.lambda_lab status
    PYTHONPATH=chess-trainer python -m chess_trainer.lambda_lab ssh-setup
    PYTHONPATH=chess-trainer python -m chess_trainer.lambda_lab launch \\
        --type gpu_1x_h100_sxm5 --region us-south-2 --ttl-hours 4 --yes
    PYTHONPATH=chess-trainer python -m chess_trainer.lambda_lab ssh
    PYTHONPATH=chess-trainer python -m chess_trainer.lambda_lab terminate --all

Why this exists
---------------
The same failure mode :mod:`chess_trainer.gcp.gpu_lab` is built against: a
rented GPU that outlives the experiment because somebody closed the laptop.
An ``gpu_8x_a100_80gb_sxm4`` left running over a long weekend is ~$1,600.

How Lambda differs from GCP, and how that shapes the design
-----------------------------------------------------------
1. **There is no control-plane TTL.** GCP's ``maxRunDuration`` is enforced by
   Google even if this workspace evaporates. Lambda offers nothing
   equivalent -- and worse, an OS-level ``shutdown -h`` does *not* stop
   billing; only an API **terminate** does. The most trustworthy kill switch
   available is therefore a **self-terminate service running on the rented
   box itself**: cloud-init ``user_data`` installs a tiny systemd service
   that waits for the deadline, then calls the Lambda API to terminate its
   own instance (found by its unique launch name). It survives this
   workspace dying. It does *not* survive the guest OS wedging -- that
   residual risk is real, which is why ``status`` shows a countdown and
   screams when an instance is past its deadline.
2. **The API key must ride on the box** for self-terminate to work (root-only
   file, mode 0600, single-tenant machine we rent). The alternative -- no
   credentials on the box -- means no kill switch that survives the
   workspace, which is strictly worse. Rotate the key at
   https://cloud.lambda.ai if a box is ever compromised.
3. **Cloudflare 403s Python's default User-Agent.** Every request must send a
   real ``User-Agent`` or the API returns an empty 403 that looks exactly
   like an auth failure. This cost an hour once; do not remove the header.
4. There is deliberately **no flag to disable the TTL**. ``--ttl-hours`` only
   chooses how long, within a ceiling (%(ttl_max)s h). An option to turn the
   safety off is an option somebody will use at 2am.

Other rules
-----------
* ``launch`` is a dry run unless ``--yes`` is given, refuses to stack a second
  instance unless ``--fleet-ok``, and refuses regions with no live capacity.
* The default image is Lambda Stack (drivers + CUDA + PyTorch preinstalled);
  on a bare Ubuntu image you pay GPU rates to run apt for ten minutes.
* The workspace SSH key lives in ``artifacts/lambda/`` (gitignored); the
  private key must never reach git.
* Strictly no auto-retry on the launch POST -- a retried launch is a second
  invoice. GETs and terminate retry; launch fails loud instead.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import re
import secrets as _secrets
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

API_BASE = "https://cloud.lambda.ai/api/v1"
USER_AGENT = "chess-trainer-lambda-lab/1.0"
KEY_ENV = "LAMBDA_API_KEY"

TTL_MIN_HOURS = 0.25
TTL_MAX_HOURS = 24.0

REPO_ROOT = Path(__file__).resolve().parent.parent
SSH_DIR = REPO_ROOT / "artifacts" / "lambda"
SSH_KEY_PATH = SSH_DIR / "lambda_lab_ed25519"
DEFAULT_KEY_NAME = "chess-trainer-workspace"

_NAME_RE = re.compile(r"-until-(\d{8}t\d{4})z$")
_NAME_STAMP_FMT = "%Y%m%dt%H%M"


class LambdaAPIError(RuntimeError):
    """An API call failed after any permitted retries. Always fatal, always loud."""

    def __init__(self, method: str, path: str, status: int, body: str):
        self.status = status
        super().__init__(
            f"Lambda API {method} {path} -> HTTP {status}: {body[:300]}"
        )


def _api_key() -> str:
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        raise SystemExit(
            f"{KEY_ENV} is not set. Add it as a Replit secret before using lambda_lab."
        )
    return key


def _api(method: str, path: str, payload: dict | None = None, *, retries: int = 3) -> dict:
    """One API call. GETs/terminate retry on 5xx and network errors.

    The launch endpoint is forced to zero retries HERE, not by caller
    discipline: an ambiguous network failure after a launch POST may already
    have created an instance, and a retry would be a second invoice.
    """

    if path == "/instance-operations/launch":
        retries = 0
    body = json.dumps(payload).encode() if payload is not None else None
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(
            API_BASE + path,
            data=body,
            method=method,
            headers={
                "User-Agent": USER_AGENT,  # Cloudflare 403s python-urllib's default UA
                "Authorization": "Bearer " + _api_key(),
                **({"Content-Type": "application/json"} if body else {}),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")
            if e.code >= 500 and attempt < retries:
                last_err = LambdaAPIError(method, path, e.code, detail)
            else:
                raise LambdaAPIError(method, path, e.code, detail) from None
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt >= retries:
                raise LambdaAPIError(method, path, -1, str(e)) from None
            last_err = e
        time.sleep(2 * (attempt + 1))
    raise LambdaAPIError(method, path, -1, str(last_err))


def list_instance_types() -> dict[str, Any]:
    return _api("GET", "/instance-types")["data"]


def quote_instance_type(instance_type: str, region: str) -> dict[str, Any]:
    """Return the live, capacity-confirmed quote for one requested box shape."""
    entry = list_instance_types().get(instance_type)
    if not isinstance(entry, dict):
        raise SystemExit(f"unknown Lambda instance type: {instance_type!r}")
    spec = entry.get("instance_type")
    if not isinstance(spec, dict):
        raise SystemExit(f"Lambda quote for {instance_type!r} is malformed")
    cents = spec.get("price_cents_per_hour")
    if not isinstance(cents, int) or cents <= 0:
        raise SystemExit(f"Lambda quote for {instance_type!r} has invalid price")
    regions = {
        row.get("name") for row in entry.get("regions_with_capacity_available", [])
        if isinstance(row, dict)
    }
    if region not in regions:
        raise SystemExit(
            f"Lambda {instance_type!r} has no live capacity in {region!r}; "
            "refusing a stale-price launch.")
    return {
        "instance_type": instance_type,
        "region": region,
        "price_cents_per_hour": cents,
        "quoted_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def list_instances() -> list[dict[str, Any]]:
    return _api("GET", "/instances")["data"]


def list_ssh_keys() -> list[dict[str, Any]]:
    return _api("GET", "/ssh-keys")["data"]


# ---------------------------------------------------------------------------
# names, deadlines, cost


def validate_ttl_hours(ttl: float) -> float:
    if not (TTL_MIN_HOURS <= ttl <= TTL_MAX_HOURS):
        raise SystemExit(
            f"--ttl-hours {ttl} is outside [{TTL_MIN_HOURS}, {TTL_MAX_HOURS}]. "
            "The ceiling is deliberate; there is no override flag."
        )
    return ttl


def build_instance_name(deadline_utc: dt.datetime, nonce: str | None = None) -> str:
    """Unique name carrying the deadline, so a human sees it in every listing."""

    nonce = nonce or _secrets.token_hex(2)
    stamp = deadline_utc.strftime(_NAME_STAMP_FMT)
    return f"lab-{nonce}-until-{stamp}z"


def parse_deadline_from_name(name: str) -> dt.datetime | None:
    m = _NAME_RE.search(name or "")
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1), _NAME_STAMP_FMT).replace(
            tzinfo=dt.timezone.utc
        )
    except ValueError:
        return None


def worst_case_cost_usd(price_cents_per_hour: int, ttl_hours: float) -> float:
    return round(price_cents_per_hour * ttl_hours / 100.0, 2)


# ---------------------------------------------------------------------------
# self-terminate user_data

_SELFTERM_SCRIPT = """#!/usr/bin/env bash
# Installed by chess_trainer.lambda_lab. Terminates THIS instance at the deadline.
# An OS shutdown does not stop Lambda billing; only the API terminate does.
#
# FAIL-CLOSED: this script never concludes "already terminated" on its own.
# It keeps trying until a terminate POST is acknowledged with 2xx; after that
# the box dies under it. A name missing from a listing is retried, never
# trusted -- a transient or malformed 200 must not strand a billing instance.
# The API key lives in a root-only curlrc, not on curl's argv, so it never
# shows in process listings.
set -u
set -a; source /root/.lambda_lab_selfterm.env; set +a
CURLRC=/root/.lambda_lab_selfterm.curlrc
LOG=/var/log/lambda-selfterm.log
log() { echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
log "armed: name=${INSTANCE_NAME} deadline_epoch=${DEADLINE_EPOCH}"
while :; do
  now=$(date +%s)
  if [ "$now" -ge "$DEADLINE_EPOCH" ]; then break; fi
  sleep 30
done
log "deadline reached, terminating ${INSTANCE_NAME}"
while :; do
  code=$(curl -sS -m 30 -K "$CURLRC" -o /tmp/lambda_list.json -w "%{http_code}" \\
    "https://cloud.lambda.ai/api/v1/instances") || code=000
  if [ "$code" != "200" ]; then log "list HTTP $code, retrying"; sleep 60; continue; fi
  id=$(python3 - <<'PY' 2>>"$LOG"
import json, os
try:
    d = json.load(open("/tmp/lambda_list.json"))
    print(next((i["id"] for i in d.get("data", []) if i.get("name") == os.environ["INSTANCE_NAME"]), ""))
except Exception:
    pass
PY
)
  if [ -z "$id" ]; then
    log "name ${INSTANCE_NAME} not in listing or parse failed; NOT trusting this as termination, retrying"
    sleep 60; continue
  fi
  code=$(curl -sS -m 30 -K "$CURLRC" -o /tmp/lambda_term.json -w "%{http_code}" -X POST \\
    -H "Content-Type: application/json" -d "{\\"instance_ids\\": [\\"$id\\"]}" \\
    "https://cloud.lambda.ai/api/v1/instance-operations/terminate") || code=000
  log "terminate $id -> HTTP $code $(head -c 200 /tmp/lambda_term.json 2>/dev/null)"
  case "$code" in
    2*) log "terminate acknowledged; waiting for shutdown"; sleep 300;;
    *) sleep 60;;
  esac
done
"""


def build_user_data(api_key: str, instance_name: str, deadline_utc: dt.datetime) -> str:
    """Cloud-init payload installing the self-terminate service.

    Both files are base64-encoded so no YAML quoting can corrupt them, and so
    the key never appears in plaintext in the request body's YAML layer.
    """

    env_file = (
        f"INSTANCE_NAME={instance_name}\n"
        f"DEADLINE_EPOCH={int(deadline_utc.timestamp())}\n"
    )
    curlrc = (
        f'header = "Authorization: Bearer {api_key}"\n'
        'user-agent = "chess-trainer-selfterm/1.0"\n'
    )
    env_b64 = base64.b64encode(env_file.encode()).decode()
    curlrc_b64 = base64.b64encode(curlrc.encode()).decode()
    script_b64 = base64.b64encode(_SELFTERM_SCRIPT.encode()).decode()
    return (
        "#cloud-config\n"
        "write_files:\n"
        "  - path: /root/.lambda_lab_selfterm.env\n"
        "    owner: root:root\n"
        "    permissions: '0600'\n"
        "    encoding: b64\n"
        f"    content: {env_b64}\n"
        "  - path: /root/.lambda_lab_selfterm.curlrc\n"
        "    owner: root:root\n"
        "    permissions: '0600'\n"
        "    encoding: b64\n"
        f"    content: {curlrc_b64}\n"
        "  - path: /usr/local/bin/lambda-selfterm.sh\n"
        "    owner: root:root\n"
        "    permissions: '0700'\n"
        "    encoding: b64\n"
        f"    content: {script_b64}\n"
        "runcmd:\n"
        "  - [ bash, -c, \"systemd-run --unit=lambda-selfterm "
        "--property=Restart=always --property=RestartSec=30 "
        "/usr/local/bin/lambda-selfterm.sh\" ]\n"
    )


# ---------------------------------------------------------------------------
# ssh key management


def ensure_ssh_key(key_name: str | None = None) -> str:
    """Make sure a workspace keypair exists locally AND is registered remotely.

    Returns the remote key name to pass to launch. Fails loud on any mismatch
    instead of silently registering a second key.
    """

    key_name = key_name or os.environ.get(
        "LAMBDA_LAB_SSH_KEY_NAME", DEFAULT_KEY_NAME)
    pub_path = SSH_KEY_PATH.with_suffix(".pub")
    if not SSH_KEY_PATH.exists():
        SSH_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-C", key_name,
             "-f", str(SSH_KEY_PATH)],
            check=True, capture_output=True,
        )
        SSH_KEY_PATH.chmod(stat.S_IRUSR | stat.S_IWUSR)
        print(f"generated workspace keypair at {SSH_KEY_PATH} (gitignored)")
    if not pub_path.exists():
        # private key survived but .pub was lost -- derive it, don't crash
        derived = subprocess.run(
            ["ssh-keygen", "-y", "-f", str(SSH_KEY_PATH)],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        pub_path.write_text(derived + "\n")
    local_pub = pub_path.read_text().strip()

    remote = {k["name"]: k for k in list_ssh_keys()}
    if key_name in remote:
        remote_pub = (remote[key_name].get("public_key") or "").strip()
        # compare only type+key material; comments may differ
        if remote_pub.split()[:2] != local_pub.split()[:2]:
            raise SystemExit(
                f"ssh key '{key_name}' exists on Lambda but does NOT match the local "
                f"keypair at {SSH_KEY_PATH}. Delete one side (or pass --key-name) "
                "before launching; refusing to guess."
            )
        return key_name
    _api("POST", "/ssh-keys", {"name": key_name, "public_key": local_pub}, retries=0)
    print(f"registered public key on Lambda as '{key_name}'")
    return key_name


# ---------------------------------------------------------------------------
# verbs


def cmd_inventory(args: argparse.Namespace) -> int:
    data = list_instance_types()
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    avail, unavail = [], []
    for name, entry in data.items():
        it = entry["instance_type"]
        sp = it["specs"]
        regions = [r["name"] for r in entry["regions_with_capacity_available"]]
        row = (it["price_cents_per_hour"] / 100, name,
               it.get("gpu_description", ""), sp["gpus"], sp["vcpus"],
               sp["memory_gib"], sp["storage_gib"], regions)
        (avail if regions else unavail).append(row)
    print(f"{len(avail)} instance types with capacity RIGHT NOW:")
    print(f"{'$/hr':>7}  {'type':34} {'GPU':26} {'n':>2} {'vCPU':>4} "
          f"{'RAM':>5} {'disk':>6}  regions")
    for r in sorted(avail):
        print(f"{r[0]:>7.2f}  {r[1]:34} {r[2][:26]:26} {r[3]:>2} {r[4]:>4} "
              f"{r[5]:>5} {r[6]:>6}  {','.join(r[7])}")
    print(f"\n{len(unavail)} types with no capacity now:")
    print("  " + "; ".join(f"{r[1]} @${r[0]:.2f}" for r in sorted(unavail)))
    return 0


def _instance_rows(instances: list[dict]) -> list[dict]:
    now = dt.datetime.now(dt.timezone.utc)
    rows = []
    for i in instances:
        it = i.get("instance_type") or {}
        price = (it.get("price_cents_per_hour") or 0) / 100
        deadline = parse_deadline_from_name(i.get("name") or "")
        for t in i.get("tags") or []:
            if t.get("key") in ("expires-at-utc", "expires_at_utc") and not deadline:
                try:
                    deadline = dt.datetime.fromisoformat(t["value"])
                except ValueError:
                    pass
        remaining_min = (deadline - now).total_seconds() / 60 if deadline else None
        rows.append({
            "id": i.get("id"),
            "name": i.get("name"),
            "type": it.get("name"),
            "region": (i.get("region") or {}).get("name"),
            "status": i.get("status"),
            "ip": i.get("ip"),
            "usd_per_hour": price,
            "deadline_utc": deadline.isoformat() if deadline else None,
            "remaining_min": round(remaining_min) if remaining_min is not None else None,
        })
    return rows


def cmd_status(args: argparse.Namespace) -> int:
    rows = _instance_rows(list_instances())
    if args.json:
        print(json.dumps({"instances": rows,
                          "burn_usd_per_hour": round(sum(r["usd_per_hour"] for r in rows), 2)}))
        return 0
    if not rows:
        print("no instances -> current burn $0/hr")
        return 0
    burn = sum(r["usd_per_hour"] for r in rows)
    print(f"{len(rows)} instance(s), total burn ${burn:.2f}/hr")
    for r in rows:
        rem = r["remaining_min"]
        if rem is None:
            countdown = "NO DEADLINE PARSED -- terminate by hand when done"
        elif rem < 0:
            countdown = (f"*** {-rem} min PAST DEADLINE -- self-terminate should have "
                         f"fired; run: python -m chess_trainer.lambda_lab terminate {r['id']} ***")
        else:
            countdown = f"{rem} min left"
        print(f"  {r['id']}  {r['name']}  {r['type']}  {r['region']}  "
              f"{r['status']}  ip={r['ip']}  ${r['usd_per_hour']:.2f}/hr  {countdown}")
    return 0


def cmd_ssh_setup(args: argparse.Namespace) -> int:
    name = ensure_ssh_key(args.key_name)
    print(f"ssh key ready: '{name}' (private key: {SSH_KEY_PATH})")
    return 0


def cmd_ssh(args: argparse.Namespace) -> int:
    rows = _instance_rows(list_instances())
    active = [r for r in rows if r["ip"]]
    if not active:
        print("no instances with an IP; nothing to ssh to")
        return 2
    for r in active:
        print(f"ssh -i {SSH_KEY_PATH} ubuntu@{r['ip']}    # {r['name']} ({r['type']})")
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    ttl = validate_ttl_hours(args.ttl_hours)
    types = list_instance_types()
    if args.type not in types:
        raise SystemExit(f"unknown instance type '{args.type}'. "
                         f"Run the inventory verb to see valid names.")
    entry = types[args.type]
    live_regions = [r["name"] for r in entry["regions_with_capacity_available"]]
    if args.region not in live_regions:
        raise SystemExit(
            f"no capacity for {args.type} in '{args.region}' right now. "
            f"Live regions: {', '.join(live_regions) or 'NONE'}")

    running = list_instances()
    if running and not args.fleet_ok:
        listing = "; ".join(f"{i.get('name')} ({i.get('id')})" for i in running)
        raise SystemExit(
            f"{len(running)} instance(s) already exist: {listing}. "
            "Terminate them first, or pass --fleet-ok if you really want a fleet.")

    price = entry["instance_type"]["price_cents_per_hour"]
    deadline = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=ttl)
    name = build_instance_name(deadline)
    cost = worst_case_cost_usd(price, ttl)

    print(f"plan: 1x {args.type} in {args.region}")
    print(f"  price      ${price/100:.2f}/hr -> worst case ${cost:.2f} over {ttl} h")
    print(f"  name       {name}")
    print(f"  deadline   {deadline.isoformat(timespec='minutes')} "
          "(self-terminate service on the box; OS shutdown does NOT stop billing)")
    if not args.yes:
        print("dry run: pass --yes to actually launch (this spends real money)")
        return 2

    key_name = ensure_ssh_key(args.key_name)
    payload = {
        "region_name": args.region,
        "instance_type_name": args.type,
        "ssh_key_names": [key_name],
        "name": name,
        "user_data": build_user_data(_api_key(), name, deadline),
        "tags": [
            # Tag keys must match ^[a-z][a-z0-9-:]+$ (no underscores) -- the
            # API 400s otherwise (hit live 2026-08-09).
            {"key": "expires-at-utc", "value": deadline.isoformat(timespec="minutes")},
            {"key": "purpose", "value": args.purpose},
            {"key": "owner", "value": "chess-trainer"},
        ],
    }
    # never auto-retry a launch: a retried launch is a second invoice
    out = _api("POST", "/instance-operations/launch", payload, retries=0)
    ids = (out.get("data") or {}).get("instance_ids") or []
    print(f"launched: {ids}")
    print(f"terminate early with: python -m chess_trainer.lambda_lab terminate {' '.join(ids)}")

    deadline_wait = time.monotonic() + 15 * 60
    while time.monotonic() < deadline_wait:
        time.sleep(20)
        rows = [r for r in _instance_rows(list_instances()) if r["id"] in ids]
        if rows and all(r["status"] == "active" and r["ip"] for r in rows):
            for r in rows:
                print(f"active: ssh -i {SSH_KEY_PATH} ubuntu@{r['ip']}   # {r['name']}")
            return 0
        state = ", ".join(f"{r['id']}={r['status']}" for r in rows) or "not visible yet"
        print(f"  booting... ({state})")
    print("instance not active after 15 min -- it is still billing; "
          "check status, and terminate if this is stuck")
    return 1


def cmd_terminate(args: argparse.Namespace) -> int:
    rows = _instance_rows(list_instances())
    if args.all:
        targets = [r["id"] for r in rows]
    else:
        targets = args.ids
    if not targets:
        raise SystemExit("nothing to terminate: pass instance ids or --all")
    unknown = [t for t in targets if t not in {r["id"] for r in rows}]
    if unknown:
        raise SystemExit(f"unknown instance id(s): {unknown}; run status first")
    out = _api("POST", "/instance-operations/terminate", {"instance_ids": targets})
    done = [i.get("id") for i in (out.get("data") or {}).get("terminated_instances", [])]
    print(f"terminate accepted for: {done}")
    time.sleep(10)
    left = [r for r in _instance_rows(list_instances()) if r["id"] in targets]
    if left:
        print("still winding down (normal for a minute or two):")
        for r in left:
            print(f"  {r['id']} {r['status']}")
    else:
        print("all gone; burn from these instances has stopped")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m chess_trainer.lambda_lab",
        description="Rent Lambda Cloud GPUs with a TTL that survives this workspace.")
    sub = p.add_subparsers(dest="verb", required=True)

    q = sub.add_parser("inventory", help="instance types, prices, live capacity (read-only)")
    q.add_argument("--json", action="store_true")
    q.set_defaults(fn=cmd_inventory)

    s = sub.add_parser("status", help="running instances, burn $/hr, TTL countdowns")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_status)

    k = sub.add_parser("ssh-setup", help="create + register the workspace ssh key")
    k.add_argument("--key-name", default=DEFAULT_KEY_NAME)
    k.set_defaults(fn=cmd_ssh_setup)

    h = sub.add_parser("ssh", help="print ssh commands for running instances")
    h.set_defaults(fn=cmd_ssh)

    l = sub.add_parser("launch", help="rent a GPU (dry run without --yes)")
    l.add_argument("--type", required=True, help="instance type name, e.g. gpu_1x_h100_sxm5")
    l.add_argument("--region", required=True, help="region with live capacity, e.g. us-south-2")
    l.add_argument("--ttl-hours", type=float, required=True,
                   help=f"self-terminate deadline, {TTL_MIN_HOURS}-{TTL_MAX_HOURS} h; no override")
    l.add_argument("--purpose", default="experiment")
    l.add_argument("--key-name", default=DEFAULT_KEY_NAME)
    l.add_argument("--fleet-ok", action="store_true",
                   help="allow launching although instances already exist")
    l.add_argument("--yes", action="store_true", help="actually spend money")
    l.set_defaults(fn=cmd_launch)

    t = sub.add_parser("terminate", help="terminate instances by id, or --all")
    t.add_argument("ids", nargs="*")
    t.add_argument("--all", action="store_true")
    t.set_defaults(fn=cmd_terminate)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
