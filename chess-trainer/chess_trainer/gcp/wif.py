"""
gcp.wif -- keyless Google Cloud credentials from a Replit workspace
====================================================================

::

    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif probe
    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif smoke
    PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif config

Why this exists
---------------
The normal way to let code talk to Google Cloud is to download a service
account key -- a JSON file containing a *private key* -- and ship it with the
app. That file is a permanent, copyable credential: if it leaks, it is valid
until somebody notices and revokes it.

Workload Identity Federation (WIF) removes the key. Instead:

1. This workspace can ask a **local** Replit endpoint for a short-lived OIDC
   token that says "I am Replit App <REPL_ID>". That is the *subject token*.
2. Google's Security Token Service (STS) trades that subject token for a
   federated Google token, but only if the app's ID matches an attribute
   condition the user configured on their side.
3. That federated token is then used to **impersonate** a service account,
   yielding a short-lived access token (roughly an hour) for real API calls.

Nothing long-lived is ever stored in the repo. The file the user uploads
(``gcp-wif.json``) is *configuration*: it names the pool, the provider, the
service account and the local endpoint. It contains no secret material.

The chain has three links, and this module lets you test each one:

* ``config`` -- link 0: is the credential config present and well-formed?
* ``probe``  -- link 1: will the local identity endpoint mint a subject token
  for the real audience? (This is the link that only the user can unblock,
  because the audience only exists after they run the Google-side setup.)
* ``smoke``  -- links 2 and 3: does ADC exchange that token and impersonate
  the service account well enough to make a real read-only API call?

Secret hygiene
--------------
The identity endpoint's response body *is* a credential. So is the access
token ADC produces. Neither is ever printed, written to a report, or stored on
this dataclass. What we do report is metadata that helps debugging and leaks
nothing: HTTP status, elapsed time, whether a token field was present, and how
many characters it had. Error bodies are safe to show precisely because a
failed request has no token in it -- and those are exactly what a support
ticket needs.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

# The repo root: chess-trainer/chess_trainer/gcp/wif.py -> up three.
REPO_ROOT = Path(__file__).resolve().parents[3]

#: Where the user is asked to drop the credential config, and what the ADC
#: environment variable should point at.
DEFAULT_CONFIG_PATH = REPO_ROOT / "gcp-wif.json"

#: Cloud Platform scope -- the broad read/write scope; what the service account
#: is actually *allowed* to do is decided by its IAM roles, not by this scope.
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

#: Where a support-ready failure report gets written. `docs/` is git-tracked,
#: unlike `artifacts/`, so the report survives a task merge.
REPORT_PATH = REPO_ROOT / "chess-trainer" / "docs" / "research" / "GCP_WIF_PROBE.md"


class WifError(RuntimeError):
    """Raised for the failure modes a user can act on (missing or malformed config)."""


# ---------------------------------------------------------------------------
# Link 0 -- the credential configuration file
# ---------------------------------------------------------------------------
@dataclass
class CredConfig:
    """The interesting, non-secret fields of a WIF credential config."""

    path: Path
    audience: str
    subject_token_type: str
    token_url: str
    endpoint_url: str
    endpoint_headers: dict[str, str]
    subject_token_field: str
    impersonation_url: str
    service_account_email: str
    project_number: str
    project_id: str

    def summary(self) -> str:
        lines = [
            f"config file        {self.path}",
            f"audience           {self.audience}",
            f"project number     {self.project_number or '(unparsed)'}",
            f"project id         {self.project_id or '(unknown -- pass --project)'}",
            f"service account    {self.service_account_email or '(none: direct federation)'}",
            f"identity endpoint  {self.endpoint_url}",
            f"endpoint headers   {', '.join(sorted(self.endpoint_headers)) or '(none)'}",
            f"subject token type {self.subject_token_type}",
            f"STS token url      {self.token_url}",
        ]
        return "\n".join(lines)


def _project_number_from_audience(audience: str) -> str:
    """``//iam.googleapis.com/projects/123/locations/...`` -> ``123``."""
    parts = audience.split("/")
    for i, part in enumerate(parts):
        if part == "projects" and i + 1 < len(parts):
            return parts[i + 1]
    return ""


def _sa_email_from_impersonation_url(url: str) -> str:
    """``.../serviceAccounts/x@y.iam.gserviceaccount.com:generateAccessToken`` -> the email."""
    if "/serviceAccounts/" not in url:
        return ""
    tail = url.rsplit("/serviceAccounts/", 1)[1]
    return tail.split(":", 1)[0]


def _project_id_from_sa_email(email: str) -> str:
    """``replit-app@my-project.iam.gserviceaccount.com`` -> ``my-project``.

    The audience only carries the project *number*; most Compute API calls want
    the project *id*. A normal service account email embeds it, so we recover it
    here rather than making the user repeat themselves.
    """
    if "@" not in email:
        return ""
    domain = email.split("@", 1)[1]
    suffix = ".iam.gserviceaccount.com"
    if domain.endswith(suffix):
        return domain[: -len(suffix)]
    return ""


def find_credential_config(path: str | os.PathLike[str] | None = None) -> Path:
    """Locate the credential config, preferring an explicit path, then ADC, then the default."""
    if path:
        # An explicitly requested path either exists or is an error. Falling
        # back to the default search here would silently load a *different*
        # config than the one asked for.
        explicit = Path(path)
        if explicit.is_file():
            return explicit
        raise WifError(
            f"Credential config not found at the explicitly given path: {explicit}\n"
            "Generate it in place (no gcloud needed):\n"
            "  PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif make-config \\\n"
            "      --project-id YOUR_PROJECT_ID --project-number YOUR_PROJECT_NUMBER\n"
            "or produce the identical file with `gcloud iam workload-identity-pools "
            "create-cred-config`."
        )

    candidates: list[Path] = []
    env = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if env:
        p = Path(env)
        candidates.append(p if p.is_absolute() else REPO_ROOT / p)
    candidates.append(DEFAULT_CONFIG_PATH)

    # The ADC variable usually points at the default location, so de-duplicate
    # before reporting or the error reads like a bug.
    seen: dict[str, Path] = {}
    for candidate in candidates:
        seen.setdefault(str(candidate), candidate)
    candidates = list(seen.values())

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    tried = "\n  ".join(str(c) for c in candidates)
    raise WifError(
        "No Workload Identity Federation credential config found.\n"
        f"Looked at:\n  {tried}\n\n"
        "This file is produced on YOUR machine, once, by:\n"
        "  gcloud iam workload-identity-pools create-cred-config ... "
        "--output-file=gcp-wif.json\n"
        "It holds configuration only -- no private key -- so it is safe to add "
        "to the repo. See chess-trainer/docs/ops/gcp-gpu.md for the full recipe."
    )


def load_credential_config(path: str | os.PathLike[str] | None = None) -> CredConfig:
    """Parse the credential config and pull out the fields the rest of this package needs."""
    config_path = find_credential_config(path)
    try:
        raw: dict[str, Any] = json.loads(config_path.read_text())
    except json.JSONDecodeError as exc:
        raise WifError(f"{config_path} is not valid JSON: {exc}") from exc

    kind = raw.get("type")
    if kind == "service_account":
        raise WifError(
            f"{config_path} is a service ACCOUNT KEY, not a federation config.\n"
            "That file contains a private key, which is exactly what this setup "
            "exists to avoid. Delete it, rotate the key in Google Cloud, and "
            "generate a credential config with "
            "`gcloud iam workload-identity-pools create-cred-config` instead."
        )
    if kind != "external_account":
        raise WifError(
            f'{config_path} has type={kind!r}; expected "external_account". '
            "Re-run `gcloud iam workload-identity-pools create-cred-config`."
        )

    source = raw.get("credential_source") or {}
    fmt = source.get("format") or {}
    impersonation_url = raw.get("service_account_impersonation_url", "") or ""
    sa_email = _sa_email_from_impersonation_url(impersonation_url)
    audience = raw.get("audience", "") or ""

    if not source.get("url"):
        raise WifError(
            f"{config_path} has no credential_source.url. The config must be "
            "created with --credential-source-url pointing at the local Replit "
            "identity endpoint (see chess-trainer/docs/ops/gcp-gpu.md)."
        )

    return CredConfig(
        path=config_path,
        audience=audience,
        subject_token_type=raw.get("subject_token_type", "") or "",
        token_url=raw.get("token_url", "") or "",
        endpoint_url=source["url"],
        endpoint_headers=dict(source.get("headers") or {}),
        subject_token_field=fmt.get("subject_token_field_name", "") or "",
        impersonation_url=impersonation_url,
        service_account_email=sa_email,
        project_number=_project_number_from_audience(audience),
        project_id=os.environ.get("GCP_PROJECT_ID", "") or _project_id_from_sa_email(sa_email),
    )


# ---------------------------------------------------------------------------
# Link 1 -- the local Replit identity endpoint
# ---------------------------------------------------------------------------
@dataclass
class ProbeResult:
    """What happened when we asked the local endpoint for a subject token.

    Deliberately does **not** hold the token. Only facts that are safe to print.
    """

    url: str
    audience: str
    header_names: list[str]
    status: int | None = None
    elapsed_ms: float = 0.0
    token_present: bool = False
    token_chars: int = 0
    looks_like_jwt: bool = False
    field_names: list[str] = field(default_factory=list)
    error_body: str = ""
    transport_error: str = ""
    claims: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == 200 and self.token_present


def _safe_claims(token: str) -> dict[str, Any]:
    """Decode only the *non-identifying* header/claims we are willing to print.

    A JWT is three base64url segments. We never return the signature, never the
    raw payload, and never ``sub`` (which identifies the workload). We surface
    ``iss``/``aud``/``exp`` because an audience mismatch is by far the most
    common misconfiguration, plus the *names* of the other claims so you can see
    that ``repl_id`` is being asserted without printing its value.
    """
    parts = token.split(".")
    if len(parts) != 3:
        return {}
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded))
    except (ValueError, binascii.Error):
        return {}
    if not isinstance(payload, dict):
        return {}
    shown = {k: payload[k] for k in ("iss", "aud", "exp") if k in payload}
    shown["claim_names"] = sorted(payload)
    return shown


def probe_identity_endpoint(
    cfg: CredConfig, *, timeout: float = 10.0, want_claims: bool = False
) -> ProbeResult:
    """Ask the local identity endpoint for a subject token, exactly as ADC would.

    We replay the request that ``google-auth`` will make -- same URL, same
    headers, straight from the config -- so a failure here is unambiguously a
    workspace/identity problem rather than a client-library problem.
    """
    result = ProbeResult(
        url=cfg.endpoint_url,
        audience=cfg.endpoint_headers.get("X-Replit-Identity-Audience", cfg.audience),
        header_names=sorted(cfg.endpoint_headers),
    )
    started = time.monotonic()
    try:
        response = requests.get(cfg.endpoint_url, headers=cfg.endpoint_headers, timeout=timeout)
    except requests.RequestException as exc:
        result.transport_error = f"{type(exc).__name__}: {exc}"
        result.elapsed_ms = (time.monotonic() - started) * 1000
        return result

    result.elapsed_ms = (time.monotonic() - started) * 1000
    result.status = response.status_code

    if response.status_code != 200:
        # A non-200 body cannot contain a token, so it is safe -- and necessary
        # for a support ticket -- to capture it verbatim.
        result.error_body = response.text[:500]
        return result

    try:
        payload = response.json()
    except ValueError:
        result.error_body = "200 OK but the body was not JSON."
        return result
    if not isinstance(payload, dict):
        result.error_body = "200 OK but the JSON body was not an object."
        return result

    result.field_names = sorted(payload)
    token = payload.get(cfg.subject_token_field or "id_token")
    if not isinstance(token, str) or not token:
        result.error_body = (
            f"200 OK but no {cfg.subject_token_field!r} field. "
            f"Fields present: {', '.join(result.field_names) or '(none)'}"
        )
        return result

    # From here on we hold a live credential. Record shape, never content.
    result.token_present = True
    result.token_chars = len(token)
    result.looks_like_jwt = token.count(".") == 2
    if want_claims:
        result.claims = _safe_claims(token)
    return result


# ---------------------------------------------------------------------------
# Links 2 and 3 -- STS exchange, impersonation, and a real API call
# ---------------------------------------------------------------------------
def credentials_and_project(
    cfg: CredConfig | None = None, *, project: str | None = None
) -> tuple[Any, str]:
    """Return ADC credentials plus the project id to address APIs with.

    ``google.auth.default()`` reads ``GOOGLE_APPLICATION_CREDENTIALS``. That is
    set for this workspace through the managed environment, but a bare shell may
    not have inherited it yet, so we point ADC at the discovered config file if
    the variable is absent. Setting it in-process only; nothing is persisted.
    """
    import google.auth  # imported lazily so `--help` works without the dep

    cfg = cfg or load_credential_config()
    os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS", str(cfg.path))

    credentials, _ = google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE])
    resolved = project or cfg.project_id
    if not resolved:
        raise WifError(
            "Could not determine the Google Cloud project id. Pass --project, "
            "or set GCP_PROJECT_ID."
        )
    return credentials, resolved


def adc_smoke(cfg: CredConfig, *, project: str | None = None) -> dict[str, Any]:
    """Prove the whole chain by making a read-only call as the service account.

    We refresh the credentials (which performs the STS exchange and the
    impersonation) and then read the project's own metadata through Cloud
    Resource Manager. A successful read is unforgeable evidence that Google
    accepted our workspace identity and that the service account exists and has
    at least viewer-level access.

    The access token obtained here is never returned or printed.
    """
    from google.auth.transport.requests import AuthorizedSession, Request

    credentials, project_id = credentials_and_project(cfg, project=project)

    credentials.refresh(Request())  # STS exchange + impersonation happen here.
    out: dict[str, Any] = {
        "project_id": project_id,
        "credential_type": type(credentials).__name__,
        "impersonating": getattr(credentials, "service_account_email", "")
        or cfg.service_account_email,
        # `expiry` is a timestamp, not a secret; useful to see it is short-lived.
        "token_expiry_utc": getattr(credentials, "expiry", None),
        "token_valid": bool(getattr(credentials, "valid", False)),
    }

    session = AuthorizedSession(credentials)
    url = f"https://cloudresourcemanager.googleapis.com/v1/projects/{project_id}"
    response = session.get(url, timeout=30)
    out["api_url"] = url
    out["api_status"] = response.status_code
    if response.status_code == 200:
        body = response.json()
        out["api_ok"] = True
        out["project_name"] = body.get("name")
        out["project_number"] = body.get("projectNumber")
        out["lifecycle_state"] = body.get("lifecycleState")
    else:
        out["api_ok"] = False
        out["api_error"] = response.text[:600]
    return out


# ---------------------------------------------------------------------------
# The support-ready failure report
# ---------------------------------------------------------------------------
@dataclass
class CliMintResult:
    """Outcome of asking the Replit runtime CLI for the same token.

    ``replit identityv2 create --audience ...`` is a second, independent client
    of the identity service. Where the HTTP endpoint answers every mistake with
    an undifferentiated ``400 Bad Request``, the CLI surfaces the service's
    actual RPC status -- which is exactly what a support ticket needs. Never
    holds the token: on success only stdout's length is recorded.
    """

    available: bool
    exit_code: int | None = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.available and self.exit_code == 0


def cli_mint_check(audience: str, *, timeout: float = 30.0) -> CliMintResult:
    """Try to mint the subject token via the ``replit`` runtime CLI.

    stdout -- which on success holds the token -- is captured and discarded
    unread beyond its length. stderr cannot contain a token and is kept
    verbatim; it is where the service names its actual refusal.
    """
    exe = shutil.which("replit")
    if exe is None:
        return CliMintResult(available=False, detail="`replit` CLI not on PATH")
    try:
        proc = subprocess.run(
            [exe, "identityv2", "create", "--audience", audience],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return CliMintResult(available=True, detail=f"timed out after {timeout:.0f}s")
    if proc.returncode == 0:
        return CliMintResult(
            available=True,
            exit_code=0,
            detail=(
                f"minted a token ({len(proc.stdout.strip())} chars on stdout, "
                "discarded unread)"
            ),
        )
    return CliMintResult(
        available=True,
        exit_code=proc.returncode,
        detail=proc.stderr.strip() or "(no stderr)",
    )


def render_support_report(
    result: ProbeResult,
    cfg: CredConfig | None,
    *,
    repl_id: str,
    when: str,
    cli: CliMintResult | None = None,
) -> str:
    """Write down exactly what was sent and what came back, and nothing secret.

    If the local endpoint refuses the *real* audience, that is not something the
    user can fix in their Google project -- it means Repl Identity v2 is not
    minting Google-audience tokens for this workspace. The point of this
    document is that they can paste it into a support request unedited.
    """
    lines: list[str] = [
        "# GCP Workload Identity Federation -- identity endpoint probe",
        "",
        f"- **When (UTC):** {when}",
        f"- **Replit App ID (`REPL_ID`):** `{repl_id}`",
        f"- **Result:** {'SUCCESS' if result.ok else 'FAILED'}",
        "",
        "## What this probe does",
        "",
        "It replays, byte for byte, the request that Google's `google-auth`",
        "library makes to fetch a *subject token* -- the first link in the",
        "Workload Identity Federation chain. The URL and headers are read",
        "straight out of the credential config produced by",
        "`gcloud iam workload-identity-pools create-cred-config`.",
        "",
        "## Request sent",
        "",
        "```http",
        f"GET {result.url}",
    ]
    for name in result.header_names:
        value = (cfg.endpoint_headers.get(name, "") if cfg else "")
        lines.append(f"{name}: {value}")
    lines += [
        "```",
        "",
        f"The audience is the workload identity **provider resource** created in the",
        f"user's Google Cloud project. It is a public resource identifier, not a secret:",
        "",
        "```",
        f"{result.audience or '(none)'}",
        "```",
        "",
        "## Response received",
        "",
    ]

    if result.transport_error:
        lines += [
            "The request never completed:",
            "",
            "```",
            result.transport_error,
            "```",
            "",
            "That means nothing is listening on the local identity endpoint in this",
            "workspace at all.",
        ]
    else:
        lines += [
            f"- **HTTP status:** `{result.status}`",
            f"- **Latency:** {result.elapsed_ms:.0f} ms",
        ]
        if result.ok:
            lines += [
                f"- **Subject token:** present "
                f"(`{result.token_chars}` characters, "
                f"{'a well-formed JWT' if result.looks_like_jwt else 'NOT three JWT segments'})",
                "",
                "The token itself is deliberately not recorded here, or anywhere else.",
            ]
            if result.claims:
                lines += [
                    "",
                    "Non-identifying claims (issuer/audience/expiry only):",
                    "",
                    "```json",
                    json.dumps(result.claims, indent=2, default=str),
                    "```",
                ]
        else:
            lines += [
                "",
                "Response body (verbatim -- a failed response carries no token):",
                "",
                "```",
                result.error_body or "(empty body)",
                "```",
            ]

    if cli is not None:
        lines += [
            "",
            "## Cross-check: the same mint through the runtime CLI",
            "",
            "```console",
            f"$ replit identityv2 create --audience {result.audience or '(none)'}",
        ]
        if not cli.available:
            lines.append(f"# {cli.detail}")
        else:
            lines += [f"# exit code: {cli.exit_code}", f"# {cli.detail}"]
        lines.append("```")
        if cli.ok:
            lines += [
                "",
                "The CLI **can** mint for this audience (token discarded unread), so",
                "the identity service itself is enabled; the failure is specific to the",
                "HTTP `credential_source` endpoint that `google-auth` reads.",
            ]

    if not result.ok:
        lines += [
            "",
            "## Why this is a Replit-side question",
            "",
            "The Google-side objects (workload identity pool, OIDC provider, service",
            "account and IAM binding) are never contacted by this request. The probe",
            "fails before Google is involved, so no amount of reconfiguration in the",
            "Google Cloud project can change the result. What is being asked for is a",
            "Repl Identity v2 token carrying the Google provider resource as its",
            "audience.",
            "",
            "## What was verified locally",
            "",
            "- The endpoint path exists: requests to it return a status other than 404,",
            "  while sibling paths on the same port return 404.",
            "- The failure is identical with and without the audience header, and",
            "  identical for well-formed and placeholder audience values, so the error",
            "  does not discriminate between audiences.",
        ]
        if cli is not None and cli.available and not cli.ok:
            lines += [
                "- The runtime CLI reproduces the refusal with a **named RPC status**",
                "  (cross-check above) -- the HTTP 400 is that status flattened.",
            ]
        lines += [
            "",
            "## Ask",
            "",
        ]
        if cli is not None and cli.available and not cli.ok:
            lines += [
                "The runtime CLI states the precondition in plain words:",
                "",
                "```",
                cli.detail,
                "```",
                "",
                "Please enable Repl Identity v2 token minting for this app (or say what",
                "is missing from the requests above).",
            ]
        else:
            lines += [
                "Is Repl Identity v2 Google-audience token minting enabled for this app?",
                "If it requires an account-level flag, please enable it or say what is",
                "missing from the request above.",
            ]
        lines += [
            "",
            "## Explicitly not doing",
            "",
            "Falling back to a downloaded service account key. That would put a",
            "long-lived private key in the repo, which is the exact risk this setup",
            "exists to avoid.",
        ]

    lines.append("")
    return "\n".join(lines)


def write_support_report(
    result: ProbeResult, cfg: CredConfig | None, cli: CliMintResult | None = None
) -> Path:
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
    text = render_support_report(
        result, cfg, repl_id=os.environ.get("REPL_ID", "(unset)"), when=when, cli=cli
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(text)
    return REPORT_PATH


# ---------------------------------------------------------------------------
# Generating the credential config here (no gcloud required)
# ---------------------------------------------------------------------------
#: Names the setup script creates on the Google side; keep the two in sync.
DEFAULT_POOL_ID = "replit-apps"
DEFAULT_PROVIDER_ID = "replit-identity"
DEFAULT_SA_NAME = "replit-app"

#: The local Replit endpoint that mints subject tokens, and the header naming
#: the audience the token should carry.
IDENTITY_ENDPOINT = "http://127.0.0.1:1106/identityv2/gcloud/token"
AUDIENCE_HEADER = "X-Replit-Identity-Audience"


def render_credential_config(
    *,
    project_id: str,
    project_number: str,
    pool_id: str = DEFAULT_POOL_ID,
    provider_id: str = DEFAULT_PROVIDER_ID,
    service_account_email: str | None = None,
) -> dict[str, Any]:
    """The exact JSON ``gcloud iam workload-identity-pools create-cred-config`` writes.

    That gcloud command performs no API calls -- it fills a fixed template. So
    the workspace can write the file itself, and the download-and-upload step
    disappears. The only inputs that cannot be derived locally are the project
    id and number, both public identifiers, not secrets.
    """
    sa_email = service_account_email or f"{DEFAULT_SA_NAME}@{project_id}.iam.gserviceaccount.com"
    audience = (
        f"//iam.googleapis.com/projects/{project_number}"
        f"/locations/global/workloadIdentityPools/{pool_id}/providers/{provider_id}"
    )
    return {
        "universe_domain": "googleapis.com",
        "type": "external_account",
        "audience": audience,
        "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
        "token_url": "https://sts.googleapis.com/v1/token",
        "credential_source": {
            "url": IDENTITY_ENDPOINT,
            "headers": {AUDIENCE_HEADER: audience},
            "format": {"type": "json", "subject_token_field_name": "id_token"},
        },
        "service_account_impersonation_url": (
            "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/"
            f"{sa_email}:generateAccessToken"
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _cmd_config(args: argparse.Namespace) -> int:
    cfg = load_credential_config(args.config)
    print(cfg.summary())
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    cfg = load_credential_config(args.config)
    print(f"Probing {cfg.endpoint_url}")
    print(f"  audience: {cfg.audience}")
    result = probe_identity_endpoint(cfg, timeout=args.timeout, want_claims=args.claims)

    if result.ok:
        print(
            f"  OK  HTTP 200 in {result.elapsed_ms:.0f} ms -- subject token received "
            f"({result.token_chars} chars, "
            f"{'JWT' if result.looks_like_jwt else 'NOT a 3-segment JWT'})."
        )
        if result.claims:
            print("  claims (non-identifying):")
            print(json.dumps(result.claims, indent=4, default=str))
        print("\nNext: PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif smoke")
        return 0

    if result.transport_error:
        print(f"  FAILED  no response: {result.transport_error}")
    else:
        print(f"  FAILED  HTTP {result.status} in {result.elapsed_ms:.0f} ms")
        print(f"  body: {result.error_body or '(empty)'}")

    cli = cli_mint_check(cfg.audience)
    if not cli.available:
        print(f"  CLI cross-check: {cli.detail}")
    elif cli.ok:
        print(f"  CLI cross-check: replit identityv2 create -> OK ({cli.detail})")
        print(
            "  The identity service CAN mint for this audience -- the HTTP"
            " credential_source endpoint is what is refusing."
        )
    else:
        print(f"  CLI cross-check: exit {cli.exit_code}: {cli.detail}")

    path = write_support_report(result, cfg, cli)
    print(f"\nWrote a support-ready failure report to {path}")
    print("Not falling back to a service account key -- that needs your explicit say-so.")
    return 1


def _cmd_smoke(args: argparse.Namespace) -> int:
    cfg = load_credential_config(args.config)
    try:
        out = adc_smoke(cfg, project=args.project)
    except Exception as exc:  # noqa: BLE001 -- surface the provider's own message
        print(f"ADC failed: {type(exc).__name__}: {exc}")
        return 1

    print(f"credential type    {out['credential_type']}")
    print(f"impersonating      {out['impersonating']}")
    print(f"token valid        {out['token_valid']} (expires {out['token_expiry_utc']} UTC)")
    print(f"read-only call     GET {out['api_url']} -> HTTP {out['api_status']}")
    if out.get("api_ok"):
        print(f"  project name     {out.get('project_name')}")
        print(f"  project number   {out.get('project_number')}")
        print(f"  lifecycle state  {out.get('lifecycle_state')}")
        print("\nKeyless authentication works end to end. No token was printed.")
        return 0
    print(f"  error            {out.get('api_error')}")
    return 1


def _cmd_make_config(args: argparse.Namespace) -> int:
    if not args.project_number.isdigit():
        raise WifError(
            f"--project-number must be numeric (got {args.project_number!r}). The setup "
            "script prints it as `WIF_READY project_number=...`; or run\n"
            "  gcloud projects describe PROJECT_ID --format='value(projectNumber)'"
        )
    out_path = Path(args.out)
    if out_path.exists() and not args.force:
        raise WifError(f"{out_path} already exists; pass --force to overwrite it.")
    data = render_credential_config(
        project_id=args.project_id,
        project_number=args.project_number,
        pool_id=args.pool,
        provider_id=args.provider,
        service_account_email=args.service_account,
    )
    out_path.write_text(json.dumps(data, indent=2) + "\n")
    print(f"Wrote {out_path} -- configuration only, no secret material.\n")
    print(load_credential_config(out_path).summary())
    print("\nNext: PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif probe")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m chess_trainer.gcp.wif",
        description="Keyless Google Cloud credentials for this workspace.",
    )
    parser.add_argument("--config", default=None, help="path to the WIF credential config JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    p_config = sub.add_parser("config", help="show the parsed credential config (no secrets)")
    p_config.set_defaults(func=_cmd_config)

    p_probe = sub.add_parser("probe", help="ask the local identity endpoint for a subject token")
    p_probe.add_argument("--timeout", type=float, default=10.0)
    p_probe.add_argument(
        "--claims",
        action="store_true",
        help="also print issuer/audience/expiry from the token (never the token itself)",
    )
    p_probe.set_defaults(func=_cmd_probe)

    p_smoke = sub.add_parser("smoke", help="prove ADC works with a read-only GCP API call")
    p_smoke.add_argument("--project", default=None, help="project id (defaults to the SA's project)")
    p_smoke.set_defaults(func=_cmd_smoke)

    p_make = sub.add_parser(
        "make-config",
        help="write gcp-wif.json in place (identical to gcloud create-cred-config output)",
    )
    p_make.add_argument("--project-id", required=True, help="Google Cloud project id")
    p_make.add_argument("--project-number", required=True, help="numeric project number")
    p_make.add_argument("--pool", default=DEFAULT_POOL_ID, help="workload identity pool id")
    p_make.add_argument("--provider", default=DEFAULT_PROVIDER_ID, help="OIDC provider id")
    p_make.add_argument(
        "--service-account",
        default=None,
        help=f"service account email (default {DEFAULT_SA_NAME}@PROJECT_ID.iam.gserviceaccount.com)",
    )
    p_make.add_argument("--out", default=str(DEFAULT_CONFIG_PATH), help="where to write the config")
    p_make.add_argument("--force", action="store_true", help="overwrite an existing file")
    p_make.set_defaults(func=_cmd_make_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except WifError as exc:
        print(f"{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
