# Google Cloud GPUs, without a service account key

This project rents GPU capacity from Google Cloud for experiments. This note
covers how the workspace authenticates (keylessly), how to check whether a GPU
can actually be started, and how to start one without risking a forgotten VM
quietly billing for a week.

Three commands, all run from the **workspace root**:

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif        probe   # can we get an identity?
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_report         # can we get a GPU?
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab    status  # what is running?
```

---

## Why keyless

The usual way to let code talk to Google Cloud is to download a service account
key: a JSON file containing a private key. It is a permanent, copyable
credential that stays valid until somebody notices a leak and revokes it. In a
repo — especially one that gets forked and shared — that is the wrong shape of
secret to own.

Workload Identity Federation removes the key entirely:

1. The workspace asks a **local** Replit endpoint for a short-lived OIDC token
   asserting "I am Replit App `$REPL_ID`".
2. Google's Security Token Service trades that for a federated token, but only
   if the app id matches an attribute condition configured on the Google side.
3. The federated token is used to **impersonate** a service account, producing
   an access token that expires in about an hour.

Generate `gcp-wif.json` locally for your own project. Never commit it or a service account key. Verify identity federation before renting a GPU.

## One-time setup on Google's side

This half cannot be done from the workspace: it needs `gcloud` acting as a
person who can administer the Google Cloud project — an identity this workspace
deliberately never holds. Two ways to run it once.

### Recommended: Google Cloud Shell (nothing to install)

1. Open <https://shell.cloud.google.com> — a browser terminal with `gcloud`
   preinstalled and already signed in as you. Select a project with billing:
   `gcloud projects list`, then `gcloud config set project YOUR_PROJECT_ID`.
   (No project yet? `gcloud projects create some-unique-id`, then link billing
   with `gcloud billing projects link some-unique-id --billing-account=…` —
   GPUs won't run without billing.)
2. Run [`gcp-cloudshell-setup.sh`](gcp-cloudshell-setup.sh) (in this
   directory). Don't paste it bare into the terminal: a pasted `exit` ends the
   session mid-paste and the remaining lines run unguarded. Feed it through a
   heredoc so it executes as one unit:

   ```bash
   cat > wif-setup.sh <<'SCRIPT'
   # …entire contents of gcp-cloudshell-setup.sh…
   SCRIPT
   REPL_ID="YOUR_REPL_ID" bash wif-setup.sh
   ```

   It is idempotent — safe to run twice — and creates the service account,
   pool, provider, impersonation binding and the two IAM roles. No keys.
3. It finishes by printing one line:
   `WIF_READY project_id=... project_number=...` — bring that line back to the
   workspace.

Then, in the workspace, generate the credential config in place (see
[Generating `gcp-wif.json` in place](#generating-gcp-wifjson-in-place) below)
and run `wif probe` / `wif smoke`. No file ever needs downloading or uploading.

The script hardens one thing the manual recipe below does not: its trust
condition accepts both `<app-id>` and `<app-id>:<suffix>` token subjects (see
the caveat at the end of this section), with impersonation bound pool-wide
behind that gate — so keep the pool exclusive to this app.

### Alternative: your own machine

First, get the app id from the Replit **Shell** (not from a task container — see
the caveat below):

```bash
echo "$REPL_ID"
```

Then, on your machine:

```bash
export PROJECT_ID="your-google-cloud-project-id"
export REPL_ID="YOUR_REPL_ID"
export POOL_ID="replit-apps"
export PROVIDER_ID="replit-identity"
export SERVICE_ACCOUNT_NAME="replit-app"

gcloud config set project "$PROJECT_ID"

export PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
export SERVICE_ACCOUNT_EMAIL="${SERVICE_ACCOUNT_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
export PROVIDER_RESOURCE="projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL_ID}/providers/${PROVIDER_ID}"
export REPL_AUDIENCE="//iam.googleapis.com/${PROVIDER_RESOURCE}"

gcloud services enable \
  iam.googleapis.com cloudresourcemanager.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com compute.googleapis.com

gcloud iam service-accounts create "$SERVICE_ACCOUNT_NAME" \
  --display-name="Replit App ${REPL_ID}"

gcloud iam workload-identity-pools create "$POOL_ID" \
  --location="global" --display-name="Replit Apps"

gcloud iam workload-identity-pools providers create-oidc "$PROVIDER_ID" \
  --location="global" --workload-identity-pool="$POOL_ID" \
  --display-name="Replit Identity" \
  --issuer-uri="https://sts.replit.com" \
  --attribute-mapping="google.subject=assertion.sub,attribute.repl_id=assertion.repl_id" \
  --attribute-condition="assertion.repl_id == '${REPL_ID}'"

gcloud iam service-accounts add-iam-policy-binding "$SERVICE_ACCOUNT_EMAIL" \
  --role="roles/iam.workloadIdentityUser" \
  --member="principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL_ID}/attribute.repl_id/${REPL_ID}"
```

Grant the service account only what it needs. For this project that is Compute:

```bash
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${SERVICE_ACCOUNT_EMAIL}" \
  --role="roles/compute.instanceAdmin.v1"
gcloud projects add-iam-policy-binding "$PROJECT_ID" \
  --member="serviceAccount:${SERVICE_ACCOUNT_EMAIL}" \
  --role="roles/browser"        # lets the smoke check read project metadata
```

Finally, generate the credential config and upload it to the repo root as
`gcp-wif.json`:

```bash
gcloud iam workload-identity-pools create-cred-config "$PROVIDER_RESOURCE" \
  --service-account="$SERVICE_ACCOUNT_EMAIL" \
  --credential-source-url="http://127.0.0.1:1106/identityv2/gcloud/token" \
  --credential-source-headers="X-Replit-Identity-Audience=${REPL_AUDIENCE}" \
  --credential-source-type="json" \
  --credential-source-field-name="id_token" \
  --subject-token-type="urn:ietf:params:oauth:token-type:jwt" \
  --output-file="gcp-wif.json"
```

Do not set a custom allowed audience on the provider. Google requires the token
audience to match the provider resource.

### Generating `gcp-wif.json` in place

`gcloud iam workload-identity-pools create-cred-config` performs no API calls —
it fills a fixed template. So the workspace can write the identical file itself;
the only inputs it cannot derive are the two public project identifiers from the
`WIF_READY` line:

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif make-config \
    --project-id YOUR_PROJECT_ID --project-number YOUR_PROJECT_NUMBER
```

This writes `gcp-wif.json` at the repo root (refusing to clobber an existing one
without `--force`) and prints the parsed summary. Uploading a gcloud-generated
file works exactly the same — `make-config` just removes the round trip.

> **Caveat — which `REPL_ID`?** A trust condition pinning one exact string is
> fragile: agent task containers assert a suffixed variant of the app id
> (`<uuid>:<suffix>`), while the workspace Shell reports the plain UUID. A
> condition written against the wrong one silently rejects half the tokens. The
> Cloud Shell script above sidesteps this by accepting both forms
> (`repl_id == '<id>' || repl_id.startsWith('<id>:')`). If you used the manual
> recipe with an exact match and `probe` succeeds but the STS exchange fails
> with a condition/`unauthorized_client` error, this mismatch is the first
> thing to check.

---

## The Replit side (already wired)

- `google-auth`, `google-cloud-compute` and `requests` are declared in the root
  `pyproject.toml` / `uv.lock`, not ad-hoc installed, and mirrored into
  `chess-trainer/requirements.txt`.
- `GOOGLE_APPLICATION_CREDENTIALS` is set in the **development** environment to
  `./gcp-wif.json` through Replit's managed environment
  variables. An absolute path, so it resolves regardless of a process's working
  directory.

Nothing else needs doing once `gcp-wif.json` lands.

---

## Verifying the chain

The chain has links that fail in different places, so test them in order.

```bash
# link 0 -- is the config present and well formed? (prints no secrets)
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif config

# link 1 -- will the LOCAL endpoint mint a subject token for the real audience?
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif probe

# links 2-3 -- STS exchange + impersonation + a real read-only API call
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.wif smoke
```

`probe` is the interesting one. It replays byte for byte the request that
`google-auth` will make, reading the URL and headers straight out of
`gcp-wif.json`, so a failure there is unambiguously a workspace/identity problem
rather than a client-library or Google-configuration problem. On refusal it
also cross-checks through the second client of the same service — `replit
identityv2 create --audience …` — which names the actual RPC status where the
HTTP endpoint answers only `400 Bad Request` (observed:
`FailedPrecondition: identity token is not enabled`, i.e. the feature flag is
off for the app and support has to enable it). It then writes a support-ready
report to `chess-trainer/docs/research/GCP_WIF_PROBE.md` recording exactly what
was sent and what came back — paste that into a support request unedited. The
CLI cross-check discards stdout unread; a success is reported as a token
*length*, never a token.

`smoke` proves the whole thing by reading the project's own metadata through
Cloud Resource Manager as the impersonated service account.

### Secret hygiene

The identity endpoint's response body *is* a credential, and so is the access
token ADC derives from it. Neither is ever printed, returned, or written to a
report. What gets reported is metadata that leaks nothing: HTTP status, latency,
whether a token field was present, and its length. Error bodies *are* shown
verbatim — a failed request contains no token, and that body is precisely what a
support ticket needs.

`probe --claims` additionally prints the issuer, audience and expiry (an audience
mismatch being the most common misconfiguration) plus the *names* of the other
claims. It never prints the token or the `sub` claim.

---

## Can we actually get a GPU?

```bash
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_report
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_report --accelerator a100 --json
```

Read-only. It answers three questions in the order they block you:

1. **Is the Compute Engine API enabled?** Off by default in a new project; every
   call fails with the same 403 until it is on.
2. **Which zones stock the accelerator?** Availability is per-zone and changes
   over time, so we ask Google rather than hardcoding a list that rots.
3. **What is the GPU quota?** This is the one that surprises people. A fresh
   project's GPU quota is **zero in every region**, and the first VM creation
   fails with a quota error that reads like a bug.

When quota is zero the report prints the exact request to file: the console URL,
the metric name and id, the region, and the amount. Note that **Spot VMs draw on
a separate `PREEMPTIBLE_*` quota** — raising the on-demand metric alone will not
unblock a spot launch. The global `GPUS_ALL_REGIONS` cap has to be non-zero too,
or a per-region grant has no effect.

---

## Renting a GPU

```bash
# see the exact request without creating anything (needs no credentials)
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab create --dry-run

PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab create --ttl 60
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab status
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab status --all
PYTHONPATH=chess-trainer python -m chess_trainer.gcp.gpu_lab delete NAME --zone us-central1-a
```

`status` shows everything the tool created: state, GPUs, spot-or-not, **TTL
remaining**, estimated hourly rate, estimated spend so far, and a combined burn
rate. `--all` widens it to every instance in the project, flagging anything
created outside the tool as `UNMANAGED` — those carry no TTL and nothing will
shut them down.

SSH in with `gcloud compute ssh NAME --zone ZONE --project PROJECT`.

### Safety guarantees

The expensive mistake with cloud GPUs is never the experiment; it is the VM that
stayed up afterwards. Nobody plans that, they just close the laptop. So:

- **A VM created by this tool cannot outlive its TTL.** The authoritative
  mechanism is `scheduling.maxRunDuration` with
  `instanceTerminationAction=DELETE`, enforced by Google's control plane. Once
  the VM exists, the deadline exists independently of this workspace, this repo
  and the network. If everything else here is broken, it still fires.
- **A guest-side `shutdown -h`** is scheduled at boot two minutes before the hard
  deadline, so a healthy machine powers down cleanly and flushes its disk first.
- **It deletes rather than stops.** A stopped VM still bills for its boot disk.
- **There is no flag to disable the TTL.** `--ttl` only chooses how long, between
  5 minutes and 24 hours. An option to turn the safety off is an option somebody
  uses at 2am.
- **Spot by default.** Roughly a third of on-demand, and a second cost ceiling.
  `--on-demand` exists for when spot capacity is refused, and says so loudly.
  Spot refusals are a normal outcome, not a bug.
- **No service account is attached to the VM.** It is a compute sandbox with no
  business holding this project's credentials. Opt in only if a job needs it.

`stop` deliberately warns that stopping neither cancels the TTL nor stops disk
billing — if you are finished, `delete` is the cheaper verb.

### Machines and rough prices

Estimates only, used to show a burn rate rather than to predict a bill; check
<https://cloud.google.com/compute/gpus-pricing> for real numbers.

| key       | GPU              | machine         | VRAM | spot ~$/hr | on-demand ~$/hr |
|-----------|------------------|-----------------|------|-----------|-----------------|
| `t4`      | nvidia-tesla-t4  | n1-standard-8   | 16GB | 0.20      | 0.73            |
| `l4`      | nvidia-l4        | g2-standard-8   | 24GB | 0.28      | 0.85            |
| `a100`    | nvidia-tesla-a100| a2-highgpu-1g   | 40GB | 1.47      | 3.67            |
| `a100-80` | nvidia-a100-80gb | a2-ultragpu-1g  | 80GB | 2.03      | 5.07            |
| `h100`    | nvidia-h100-80gb | a3-highgpu-8g   | 80GB | 35.00     | 88.00           |

`l4` is the default: the best price/performance for 4B-class work and widely
available on spot. `h100` is sold only in 8-GPU blocks — read the TTL twice.

One non-obvious API detail encoded in `catalog.py`: T4 and the other older
accelerators are *attached* to a general-purpose N1 machine via
`guestAccelerators`, while L4/A100/H100 are welded into dedicated machine
families (`g2-`/`a2-`/`a3-`) where you must **not** send `guestAccelerators` at
all. Sending both is a confusing API error.

### Image choice

VMs boot a Deep Learning VM image from Google's
`deeplearning-platform-release` project, which ships the NVIDIA driver, CUDA and
PyTorch preinstalled. On a plain Ubuntu image you would spend the first ten
minutes of a rented GPU running apt at GPU prices. We resolve an image *family*
rather than pinning a build so the image stays current, and try a short
preference list because families do get retired.
