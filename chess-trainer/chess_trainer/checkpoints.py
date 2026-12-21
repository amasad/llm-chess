"""
checkpoints -- remembering where our trained weights live
=========================================================

When Tinker saves weights it returns a *path* (a ``tinker://run-id/...`` URI),
not a local file. Later processes -- the RL trainer, the evaluator, the play CLI,
the web engine -- need that path to load what we trained. So we keep a tiny local
"address book" in a small JSON file.

Two layers live in that file:

* **Flat pointers** (``"sft"``, ``"rl"``, ``"sft_sampler"``, ``"rl_sampler"``)
  map a friendly name to the *latest* Tinker path. These are the original,
  overwrite-in-place bookkeeping and are kept for backward compatibility -- the
  RL trainer still resumes training from the ``sft``/``rl`` state pointers.

* A **registry**: an append-only list of named sampler checkpoints plus a single
  designated *default*. This is what decouples training from the live app. New
  training runs *append* a registry entry but never change the default, so the
  deployed engine keeps playing a pinned, known-good checkpoint until a human
  explicitly promotes a different one.

This is intentionally boring. It is just a small JSON file. Keeping it here means
no other module has to know how that bookkeeping works.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone

from chess_trainer.config import CONFIG
from chess_trainer.pointer_file import file_lock, read_json_lenient, write_json_atomic

_POINTER_FILE = os.path.join(CONFIG.data_dir, "checkpoints.json")

# CKPT_PREFIX lets a campaign train into isolated pointer keys (e.g. "v2_sft",
# "v2_rl") without ever touching the live default pointers ("sft", "rl") that
# the running webapp reads.  The default empty string is fully backward-compatible.
_PREFIX = os.environ.get("CKPT_PREFIX", "")

SFT = _PREFIX + "sft"  # the supervised-fine-tuned adapter (a *training* checkpoint)
RL = _PREFIX + "rl"    # the RL-refined adapter (a *training* checkpoint)

# Tinker distinguishes two kinds of saved weights:
#   * a "training"/state checkpoint (from save_state) -- used to *resume training*
#     (e.g. RL picks up where SFT left off). Path looks like ".../weights/...".
#   * a "sampler" checkpoint (from save_weights_for_sampler) -- required to
#     *generate text* (evaluation, play). Path looks like ".../sampler_weights/...".
# A training checkpoint CANNOT be used for sampling, so we save and remember both.
SFT_SAMPLER = _PREFIX + "sft_sampler"  # SFT weights prepared for sampling (eval/play)
RL_SAMPLER = _PREFIX + "rl_sampler"    # RL weights prepared for sampling (eval/play)

# The key under which the append-only registry lives inside the JSON file.
REGISTRY = "registry"


# --------------------------------------------------------------------------- #
# Flat pointers (legacy, still used for training-state resume + eval fallback)
# --------------------------------------------------------------------------- #
def save_pointer(name: str, path: str) -> None:
    """Record ``name -> path`` (e.g. "rl" -> "tinker://.../final")."""
    with _file_lock():
        data = _read_all()
        data[name] = path
        _write_all(data)
    print(f"checkpoint pointer saved: {name} -> {path}")


def load_pointer(name: str) -> str | None:
    """Return the saved path for ``name``, or ``None`` if we never saved one."""
    return _read_all().get(name)


# --------------------------------------------------------------------------- #
# Checkpoint-kind validators (state vs sampler) -- shared, fail-closed
# --------------------------------------------------------------------------- #
class CheckpointKindError(SystemExit):
    """A checkpoint of the wrong *kind* was fed to a loader (fail closed).

    Tinker (and River) save two kinds of weights: *state* checkpoints
    (``save_state``, ``.../weights/...``) that resume training, and *sampler*
    checkpoints (``save_weights_for_sampler``, ``.../sampler_weights/...``)
    that generate text. Feeding one where the other belongs fails remotely
    with an opaque provider error -- or worse, half-works while training or
    grading the wrong thing -- so every entry that loads a checkpoint
    validates the kind first and refuses loudly. Subclasses ``SystemExit`` so
    CLI trainer entries exit with exactly the message the inline checks this
    replaced (prodmix_run et al.) printed.
    """


def require_state_checkpoint(path: str | None, source: str) -> str:
    """Fail closed unless ``path`` is a *state* checkpoint (training resume).

    The one shared validator for every path that feeds a URI or
    pointer into a training-state loader (``create_training_client_from_state``
    and friends): RL init/resume, SFT init/resume, and every campaign runner
    that seeds a parent. ``source`` names where the path came from (a pointer
    key, an env var like ``RL_INIT_FROM``, ...) so the refusal says which
    input to fix. Returns ``path`` unchanged when valid, so call sites can
    wrap: ``from_state(require_state_checkpoint(p, src))``.
    """
    if not path:
        raise CheckpointKindError(
            f"{source!r} did not resolve to a checkpoint path; training resume "
            "needs a *state* checkpoint (.../weights/...)."
        )
    if "/sampler_weights/" in path:
        raise CheckpointKindError(
            f"{source!r} points at SAMPLER weights ({path}); training resume "
            "needs a *state* checkpoint (.../weights/...)."
        )
    if not (path.startswith("tinker://") and "/weights/" in path):
        # Positive validation, not just sampler rejection: fireworks:// model
        # pointers, local paths, and malformed URIs would otherwise reach the
        # provider and die with an opaque error mid-run. The accepted shape is
        # the provider's save_state() contract as observed across every
        # persisted state path in this repo's registry, flat pointers, and run
        # status docs: tinker://<run>/weights/<name> (the sampler twin is
        # .../sampler_weights/<name>). If the provider ever emits a new state
        # URI form, widen this predicate alongside a real example.
        raise CheckpointKindError(
            f"{source!r} is not a recognizable training-state checkpoint "
            f"({path}); training resume needs a tinker://.../weights/... path "
            "produced by save_state()."
        )
    return path


def require_sampler_checkpoint(path: str | None, source: str) -> str:
    """Fail closed when ``path`` is a training *state* checkpoint.

    The inverse guard for the sampling/eval side: a state path cannot generate
    text, and handing it to a sampling client fails with an opaque provider
    error long after the eval looked like it started fine. Only paths that
    positively look like state checkpoints (``/weights/`` without
    ``/sampler_weights/``) are refused -- ``fireworks://model#deployment``
    pointers and other schemes without the marker pass through untouched.
    """
    if not path:
        raise CheckpointKindError(
            f"{source!r} did not resolve to a checkpoint path; sampling/eval "
            "needs a *sampler* checkpoint (.../sampler_weights/...)."
        )
    if "/weights/" in path and "/sampler_weights/" not in path:
        raise CheckpointKindError(
            f"{source!r} points at a training STATE checkpoint ({path}); "
            "sampling/eval needs a *sampler* checkpoint "
            "(.../sampler_weights/..., from save_weights_for_sampler)."
        )
    return path


# --------------------------------------------------------------------------- #
# Registry (append-only list of sampler checkpoints + a pinned default)
# --------------------------------------------------------------------------- #
def register_checkpoint(
    stage: str,
    sampler_path: str,
    label: str | None = None,
    metrics: dict | None = None,
    modes: list[str] | None = None,
    *,
    require_existing_default: bool = False,
    expected_default: str | None = None,
) -> str:
    """Append a new sampler checkpoint to the registry and return its id.

    This deliberately does **not** change the default: a fresh training run must
    not silently alter what the deployed engine plays. Promoting a checkpoint to
    default is a separate, explicit action (:func:`set_default`).

    As a safety net, if the registry has *no* default at all (a brand-new file
    with nothing to fall back to), the first registered checkpoint becomes the
    default so the app always has something to play.
    """
    with _file_lock():
        data = _read_all()
        _ensure_registry(data)
        if expected_default is not None and data[REGISTRY].get("default") != expected_default:
            raise RuntimeError(
                "checkpoint registration observed a different serving default: "
                f"{data[REGISTRY].get('default')!r} != {expected_default!r}; "
                "refusing experiment registration"
            )
        if require_existing_default and not data[REGISTRY].get("default"):
            raise RuntimeError(
                "checkpoint registration requires an existing pinned serving "
                "default; refusing to let this experiment initialize/promote "
                "the registry implicitly"
            )
        entry = _make_entry(stage, sampler_path, label, metrics, modes)
        reg = data[REGISTRY]
        reg["checkpoints"].append(entry)
        if not reg.get("default"):
            reg["default"] = entry["id"]
        _write_all(data)
    print(f"checkpoint registered: {entry['id']} ({stage}) -> {sampler_path}")
    return entry["id"]

class RegistrationCollisionError(ValueError):
    """The same sampler URI was re-registered with a different identity claim.

    ``register_checkpoint_once``'s URI-match idempotency exists for *replays*
    of an interrupted campaign finalization -- the second call passes the same
    stage/label/metrics/modes and gets the same id back. A URI hit whose
    ``stage`` or ``modes`` differ is not a replay: it is two callers claiming
    different lineage/serving identities for one set of weights, and silently
    returning the first entry would discard the second caller's claim. That collision raises this error instead.
    """


# Bound the recorded-conflict audit trail per entry: a crash-looping campaign
# must not grow a registry entry without limit.
_MAX_REGISTRATION_CONFLICTS = 20


def _record_registration_conflict(
    data: dict,
    entry: dict,
    stage: str,
    label: str | None,
    metrics: dict | None,
    modes: list[str] | None,
) -> None:
    """Compare a URI-matched re-registration's provenance against the entry.

    Same provenance -> silent idempotent replay (the normal interrupted-
    finalization case). A different ``stage`` -- or a different ``modes``
    claim -- is a lineage/serving-identity collision and raises
    :class:`RegistrationCollisionError` (fail closed; ``None`` means "no
    claim", never a mismatch). Differing ``label``/``metrics`` are tolerated
    (replays legitimately recompute timings) but recorded loudly on the entry
    under ``registration_conflicts`` and printed, instead of vanishing.
    Callers hold the registry lock; this persists any recorded conflict.
    """
    if stage != entry.get("stage"):
        raise RegistrationCollisionError(
            f"Registry collision for sampler URI {entry.get('sampler_path')}: "
            f"already registered as {entry.get('id')} with stage "
            f"{entry.get('stage')!r}, but this caller claims stage {stage!r}. "
            "Refusing to silently discard the second identity -- fix the "
            "caller, or register under a genuinely different sampler path."
        )
    if modes is not None:
        claimed = _validate_modes(modes)
        stored = entry.get("modes")
        if claimed != (list(stored) if stored is not None else None):
            raise RegistrationCollisionError(
                f"Registry collision for {entry.get('id')}: re-registration "
                f"claims modes {claimed!r} but the entry has {stored!r}. A "
                "serving-format claim must not change via a 'replay'; use "
                "annotate/merge_metrics deliberately instead."
            )
    conflict: dict = {}
    if label is not None and label != entry.get("label"):
        conflict["label"] = label
    if metrics is not None and metrics != (entry.get("metrics") or {}):
        stored_metrics = entry.get("metrics") or {}
        diff = sorted(
            k
            for k in set(metrics) | set(stored_metrics)
            if metrics.get(k) != stored_metrics.get(k)
        )
        conflict["metrics_diff_keys"] = diff
    if not conflict:
        return
    conflict["at"] = datetime.now(timezone.utc).isoformat()
    conflict["stage"] = stage
    conflicts = entry.setdefault("registration_conflicts", [])
    conflicts.append(conflict)
    del conflicts[:-_MAX_REGISTRATION_CONFLICTS]
    _write_all(data)
    print(
        f"WARNING: duplicate registration of {entry.get('id')} "
        f"({entry.get('sampler_path')}) with mismatched provenance: "
        f"{ {k: v for k, v in conflict.items() if k not in ('at', 'stage')} }. "
        "Returning the existing entry; conflict recorded under "
        "registration_conflicts."
    )


def register_checkpoint_once(
    stage: str,
    sampler_path: str,
    label: str | None = None,
    metrics: dict | None = None,
    modes: list[str] | None = None,
) -> str:
    """Register ``sampler_path`` once, returning the existing id on replay.

    Campaign finalization can be interrupted after the registry write but
    before its own state commit.  Matching the full sampler URI under the same
    registry lock makes that boundary idempotent without weakening the normal
    append-only ``register_checkpoint`` API.

    Idempotency is for replays, not for merging two different callers: a URI hit with a different ``stage``/``modes`` claim raises
    :class:`RegistrationCollisionError`, and a hit with differing
    ``label``/``metrics`` is recorded on the entry (and printed) instead of
    silently discarded -- see :func:`_record_registration_conflict`.
    """
    with _file_lock():
        data = _read_all()
        _ensure_registry(data)
        reg = data[REGISTRY]
        for entry in reg["checkpoints"]:
            if entry.get("sampler_path") == sampler_path:
                _record_registration_conflict(
                    data, entry, stage, label, metrics, modes
                )
                print(
                    f"checkpoint already registered: {entry['id']} "
                    f"({entry.get('stage')}) -> {sampler_path}"
                )
                return str(entry["id"])
        entry = _make_entry(stage, sampler_path, label, metrics, modes)
        reg["checkpoints"].append(entry)
        if not reg.get("default"):
            reg["default"] = entry["id"]
        _write_all(data)
    print(f"checkpoint registered: {entry['id']} ({stage}) -> {sampler_path}")
    return entry["id"]
def list_checkpoints(include_archived: bool = False) -> list[dict]:
    """Return registry entries (oldest first). A copy, safe to mutate.

    Archived entries (retired experiments and superseded scaling rungs) are
    excluded by default so every "iterate over the checkpoints" surface -- the
    app's pickers, auto-pick rules, bench sweeps -- skips them automatically.
    Pass ``include_archived=True`` to see everything (UI "show archived"
    toggle, identity lookups that must survive later archiving). Lookups by
    exact id (:func:`get_checkpoint`) always ignore the flag, so old run
    records, deep links, and docs keep resolving.
    """
    entries = _load_registry().get("checkpoints", [])
    return [
        dict(e) for e in entries if include_archived or not e.get("archived")
    ]


def get_checkpoint(checkpoint_id: str) -> dict | None:
    """Return the registry entry with this id, or ``None``."""
    for e in _load_registry().get("checkpoints", []):
        if e.get("id") == checkpoint_id:
            return dict(e)
    return None


def get_default_id() -> str | None:
    """Return the id of the pinned default checkpoint, or ``None``."""
    return _load_registry().get("default")


def get_default_checkpoint() -> dict | None:
    """Return the pinned default registry entry, or ``None``."""
    default_id = get_default_id()
    return get_checkpoint(default_id) if default_id else None


class ParityGateError(RuntimeError):
    """A Fireworks promotion was refused because its parity evidence is invalid.

    Raised by :func:`set_default` (via :func:`_check_fireworks_promotion_gate`)
    when a ``fireworks://`` checkpoint is promoted without a passing, complete,
    fresh, and correctly-bound ``metrics.provider_parity`` record. The gate
    fails *closed*: any missing, malformed, mismatched, stale, incomplete, or
    failed evidence stops the promotion before the registry is written, so the
    live engine is never pointed at an unverified Fireworks deployment.
    """


def set_default(checkpoint_id: str) -> None:
    """Promote an existing checkpoint to be the default (explicit action).

    Promotion also *queues* an Elo-ladder rating for the newly served engine
    (see :func:`_arm_elo_ladder`): every checkpoint the app actually plays
    should have a literature-comparable Elo number, and vote11 once shipped
    without one because arming the ladder was a separate manual step someone
    had to remember.

    Promoting a ``fireworks://`` checkpoint additionally passes through a
    provider-parity gate (:func:`_check_fireworks_promotion_gate`) that fails
    *closed*: the promotion is refused with :class:`ParityGateError` unless the
    target entry carries a passing ``metrics.provider_parity`` record whose
    on-disk evidence loads, hashes, and binds to *this* source/target pair.
    Non-Fireworks promotions are unaffected. The gate runs *before* the
    registry write, and the Elo ladder is only armed *after* a successful
    write, so there is no silent grandfathering and no half-armed promotion.

    A checkpoint whose training corpus filled the CoT blend with raw-text
    overflow rows (``fill_strategy: "raw"`` with ``raw_overflow_rows > 0`` in
    its recorded corpus report -- see ``cot_blend.py`` and
    docs/research/RAWTEXT_VERDICT.md) passes through a second fail-closed gate
    (:func:`_check_raw_overflow_promotion_gate`): the structured+raw mixture
    has never been through a training A/B, so promotion is refused with
    :class:`RawOverflowGateError` until a wide bench (>=
    ``RAW_OVERFLOW_MIN_GAMES`` games, always-score policy) has been recorded
    and compared against the parent lineage via
    ``python -m chess_trainer.raw_overflow_bench``. Corpora that never
    triggered the raw fill are unaffected.
    """
    with _file_lock():
        data = _read_all()
        _ensure_registry(data)
        reg = data[REGISTRY]
        entry = next(
            (e for e in reg["checkpoints"] if e.get("id") == checkpoint_id), None
        )
        if entry is None:
            raise KeyError(f"No checkpoint with id {checkpoint_id!r} in the registry.")
        # Fail closed for Fireworks targets *before* touching the default.
        _check_fireworks_promotion_gate(entry, reg["checkpoints"])
        # Fail closed for raw-overflow-trained targets, same contract.
        _check_raw_overflow_promotion_gate(entry)
        reg["default"] = checkpoint_id
        _write_all(data)
    print(f"checkpoint default set: {checkpoint_id}")
    _arm_elo_ladder(entry)


# --------------------------------------------------------------------------- #
# Fireworks promotion gate (registry-lock-held provider-parity verification)
# --------------------------------------------------------------------------- #
#
# A Fireworks checkpoint is served from a *deployment* of an *uploaded model*
# that is a different serving stack from the Tinker sampler the equivalent
# weights were trained/evaluated on. Before the live engine is pointed at such
# a deployment we require positive, machine-checkable proof that the two stacks
# play equivalently: a provider-parity suite that compared an exact source
# checkpoint (Tinker sampler) against an exact target checkpoint (this
# Fireworks deployment) and *passed*.
#
# That proof lives as a ``metrics.provider_parity`` record on the target entry,
# and it is only trusted if it *binds* to reality: the record names the source
# and target checkpoint ids and their current sampler paths (so evidence from a
# now-superseded deployment or a re-pointed source is rejected as stale), and it
# references on-disk JSON artifacts (the parity report and a provenance
# manifest) by path *and* by declared content hash. We reload those artifacts,
# recompute the hash over exactly the declared bytes/canonical form, and only
# then read the verdict. Anything off -> refuse.

# What the parity record must reference, and the field name of each reference's
# declared hash. Both are plain JSON files re-read from deterministic paths.
_PARITY_REPORT_REF = "report"
_PARITY_MANIFEST_REF = "manifest"


def _check_fireworks_promotion_gate(entry: dict, checkpoints: list[dict]) -> None:
    """Refuse to promote a Fireworks checkpoint without valid parity evidence.

    Non-Fireworks targets (``entry["sampler_path"]`` not ``fireworks://...``)
    return immediately: backward-compatible, no new requirement. For a
    Fireworks target this reloads and cross-checks the ``metrics.provider_parity``
    record and raises :class:`ParityGateError` on the first problem it finds.
    """
    target_path = entry.get("sampler_path") or ""
    if not target_path.startswith("fireworks://"):
        return  # non-Fireworks promotion: unchanged, backward compatible.

    parity = (entry.get("metrics") or {}).get("provider_parity")
    if not isinstance(parity, dict):
        raise ParityGateError(
            f"Refusing to promote Fireworks checkpoint {entry.get('id')!r}: no "
            "metrics.provider_parity evidence record. A Fireworks deployment may "
            "only become the default after a passing provider-parity suite."
        )

    # --- verdict must be an explicit, positive pass -------------------------
    passed = parity.get("passed")
    verdict = parity.get("verdict")
    if passed is not True:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: provider_parity.passed is "
            f"{passed!r} (must be exactly True)."
        )
    if str(verdict).lower() not in ("pass", "equivalent", "parity"):
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: provider_parity.verdict "
            f"{verdict!r} is not an equivalence pass."
        )

    # --- source binding: exact id + its *current* sampler_path --------------
    source_id = parity.get("source_checkpoint_id")
    source_path_declared = parity.get("source_sampler_path")
    if not source_id or not source_path_declared:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: provider_parity is missing "
            "source_checkpoint_id / source_sampler_path binding."
        )
    source_entry = next(
        (c for c in checkpoints if c.get("id") == source_id), None
    )
    if source_entry is None:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: parity source checkpoint "
            f"{source_id!r} is not in the registry."
        )
    if source_entry.get("sampler_path") != source_path_declared:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: parity source_sampler_path "
            f"{source_path_declared!r} does not match the current sampler_path of "
            f"{source_id!r} ({source_entry.get('sampler_path')!r}); evidence is stale."
        )

    # --- target binding: exact id + current Fireworks path incl. deployment -
    target_id = parity.get("target_checkpoint_id")
    target_path_declared = parity.get("target_sampler_path")
    if not target_id or not target_path_declared:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: provider_parity is missing "
            "target_checkpoint_id / target_sampler_path binding."
        )
    if target_id != entry.get("id"):
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: parity target_checkpoint_id "
            f"{target_id!r} does not name the checkpoint being promoted."
        )
    if target_path_declared != target_path:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: parity target_sampler_path "
            f"{target_path_declared!r} does not match the current Fireworks path "
            f"{target_path!r} (deployment pointer moved); evidence is stale."
        )
    # A Fireworks serving pointer must name a deployment (the '#deployment'
    # suffix); parity run against a bare model id would not prove the *serving*
    # stack is equivalent.
    if "#" not in target_path:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: Fireworks target path "
            f"{target_path!r} has no '#deployment' suffix to prove parity against."
        )

    # --- suite identity: version + hash both required -----------------------
    if not parity.get("suite_version") or not parity.get("suite_hash"):
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: provider_parity is missing "
            "suite_version / suite_hash."
        )

    # --- referenced artifacts: load, hash, verify ---------------------------
    report = _load_parity_reference(entry, parity, _PARITY_REPORT_REF)
    manifest = _load_parity_reference(entry, parity, _PARITY_MANIFEST_REF)

    # --- report must agree on suite + both exact checkpoint bindings ---------
    report_bindings = {
        "source.checkpoint_id": (report.get("source") or {}).get("checkpoint_id"),
        "source.sampler_path": (report.get("source") or {}).get("sampler_path"),
        "target.checkpoint_id": (report.get("target") or {}).get("checkpoint_id"),
        "target.sampler_path": (report.get("target") or {}).get("sampler_path"),
        "suite.version": (report.get("suite") or {}).get("version"),
        "suite.hash": (report.get("suite") or {}).get("hash"),
    }
    for field, actual, expected in (
        ("source.checkpoint_id", report_bindings["source.checkpoint_id"], source_id),
        ("source.sampler_path", report_bindings["source.sampler_path"], source_path_declared),
        ("target.checkpoint_id", report_bindings["target.checkpoint_id"], target_id),
        ("target.sampler_path", report_bindings["target.sampler_path"], target_path_declared),
        ("suite.version", report_bindings["suite.version"], parity.get("suite_version")),
        ("suite.hash", report_bindings["suite.hash"], parity.get("suite_hash")),
    ):
        if actual != expected:
            raise ParityGateError(
                f"Refusing to promote {entry.get('id')!r}: parity report {field}="
                f"{actual!r} disagrees with the bound value {expected!r}."
            )

    # --- export manifest binds the actual source sampler/model/deployment ----
    manifest_source = (manifest.get("source") or {}).get("tinker_sampler_checkpoint")
    fw = manifest.get("fireworks") or {}
    target_pointer = target_path_declared.removeprefix("fireworks://")
    model, deployment = target_pointer.split("#", 1)
    if manifest.get("input_manifest_complete") is not True:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: export provenance is incomplete."
        )
    if manifest_source != source_path_declared:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: provenance source sampler "
            "does not match the parity source."
        )
    if fw.get("model") != model or fw.get("deployment") != deployment:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: provenance model/deployment "
            "does not match the Fireworks target pointer."
        )
    if manifest.get("pointer") != target_path_declared:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: provenance pointer does not "
            "match the Fireworks target path."
        )

    # --- report body: complete legal-move marker + a positive, passing score
    if report.get("legal_scores_complete") is not True:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: parity report is missing the "
            "legal_scores_complete marker (the legal-move scoring did not finish)."
        )
    if report.get("passed") is not True:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: parity report passed="
            f"{report.get('passed')!r}; the suite itself did not pass."
        )
    if str(report.get("verdict")).lower() not in ("pass", "equivalent", "parity"):
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: parity report verdict "
            f"{report.get('verdict')!r} is not an equivalence pass (score drift)."
        )

    print(
        f"provider-parity gate: OK for {entry.get('id')} "
        f"(source {source_id}, suite {parity.get('suite_version')})."
    )


def _load_parity_reference(entry: dict, parity: dict, ref_name: str) -> dict:
    """Load and hash-verify one JSON artifact referenced by the parity record.

    ``parity[ref_name]`` must be an object ``{"path": ..., "sha256": ...,
    "hash_mode": "bytes"|"canonical"}``. The file is read from that
    deterministic path and hashed exactly as declared -- ``bytes`` over the raw
    file bytes, ``canonical`` over ``json.dumps(obj, sort_keys, separators)``
    UTF-8 -- and the digest must equal the declared ``sha256``. Any missing,
    malformed, or mismatched piece raises :class:`ParityGateError`.
    """
    ref = parity.get(ref_name)
    if not isinstance(ref, dict):
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: provider_parity is missing "
            f"the {ref_name!r} reference."
        )
    path = ref.get("path")
    declared = ref.get("sha256")
    mode = ref.get("hash_mode")
    if not path or not declared or mode not in ("bytes", "canonical"):
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: {ref_name!r} reference is "
            f"malformed (need path, sha256, hash_mode in bytes|canonical); got {ref!r}."
        )
    if not os.path.exists(path):
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: {ref_name!r} artifact not "
            f"found at {path!r}."
        )
    with open(path, "rb") as f:
        raw = f.read()
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: {ref_name!r} artifact at "
            f"{path!r} is not valid JSON ({exc})."
        ) from exc
    if not isinstance(obj, dict):
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: {ref_name!r} artifact at "
            f"{path!r} is not a JSON object."
        )
    if mode == "bytes":
        digest = hashlib.sha256(raw).hexdigest()
    else:  # canonical
        canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if digest != declared:
        raise ParityGateError(
            f"Refusing to promote {entry.get('id')!r}: {ref_name!r} artifact at "
            f"{path!r} hash mismatch (declared {declared!r}, got {digest!r}, "
            f"mode {mode!r}); evidence tampered or stale."
        )
    return obj


# --------------------------------------------------------------------------- #
# Raw-overflow promotion gate (first-trained-mixture wide-bench verification)
# --------------------------------------------------------------------------- #
#
# The corpus builder's CoT blend tops up a short commentary slice with raw
# prose chunks by default (``COT_FILL=raw`` in cot_blend.py, per the raw-text
# A/B verdict in docs/research/RAWTEXT_VERDICT.md). That verdict swapped the
# FULL slice at continuation scale; a *mixture* of structured + raw rows inside
# one blend has never been through a training A/B. So the first checkpoint
# trained on a shortfall-triggered corpus must not silently become the live
# engine: we require recorded wide-bench evidence (>= RAW_OVERFLOW_MIN_GAMES
# games under the shipped always-score policy, compared against the parent
# lineage) before ``set_default`` will accept it.
#
# The evidence lives as ``metrics.raw_overflow_bench`` on the entry, normally
# written by ``python -m chess_trainer.raw_overflow_bench`` after the bench.
# Like the parity gate, it must *bind* to reality: the record names this
# checkpoint id and its current sampler path, so evidence recorded for a
# different (or since re-pointed) checkpoint is rejected as stale.

RAW_OVERFLOW_MIN_GAMES = 50
_RAW_OVERFLOW_EVIDENCE_KEY = "raw_overflow_bench"


class RawOverflowGateError(RuntimeError):
    """A promotion was refused because the corpus used untrained raw overflow.

    Raised by :func:`set_default` (via
    :func:`_check_raw_overflow_promotion_gate`) when the target checkpoint's
    recorded corpus report shows the CoT blend was topped up with raw-text
    overflow rows but the entry carries no valid, bound, passing
    ``metrics.raw_overflow_bench`` record. The gate fails *closed*: the
    previous default stays live until the wide-bench comparison exists.
    """


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _find_raw_overflow_marker(node) -> dict | None:
    """Return the first corpus/blend report dict that used raw-overflow fill.

    Walks the (JSON-shaped) metrics tree recursively because trainers nest the
    blend report differently (``metrics.prodmix.corpus_report.cot``, campaign
    arm lists, ...). A marker is any dict with ``fill_strategy == "raw"`` and
    ``raw_overflow_rows > 0`` -- a build that *enabled* raw fill but never ran
    short (0 overflow rows) trained on a pure structured slice and needs no
    gate.
    """
    if isinstance(node, dict):
        if node.get("fill_strategy") == "raw":
            try:
                rows = int(node.get("raw_overflow_rows") or 0)
            except (TypeError, ValueError):
                rows = 0
            if rows > 0:
                return node
        for value in node.values():
            found = _find_raw_overflow_marker(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = _find_raw_overflow_marker(value)
            if found is not None:
                return found
    return None


def _check_raw_overflow_promotion_gate(entry: dict) -> None:
    """Refuse to promote a raw-overflow-trained checkpoint without bench proof.

    Checkpoints whose metrics carry no raw-overflow marker return immediately:
    backward compatible, no new requirement. Applies to every provider (the
    corpus, not the serving stack, is what is unproven here).
    """
    metrics = entry.get("metrics") or {}
    marker = _find_raw_overflow_marker(metrics)
    if marker is None:
        return

    ckpt_id = entry.get("id")
    rows = marker.get("raw_overflow_rows")
    hint = (
        "Run a wide bench (>= "
        f"{RAW_OVERFLOW_MIN_GAMES} games, always-score policy), compare its "
        "match score against the parent lineage, then record it with "
        f"`python -m chess_trainer.raw_overflow_bench {ckpt_id} --games N "
        "--match M --always-score --parent-id ID --parent-match P`."
    )

    evidence = metrics.get(_RAW_OVERFLOW_EVIDENCE_KEY)
    if not isinstance(evidence, dict):
        raise RawOverflowGateError(
            f"Refusing to promote {ckpt_id!r}: its training corpus topped up "
            f"the CoT blend with {rows} raw-text overflow rows "
            "(fill_strategy='raw'), a structured+raw mixture no training A/B "
            f"has validated, and there is no metrics.{_RAW_OVERFLOW_EVIDENCE_KEY} "
            f"evidence record. {hint}"
        )

    # --- verdict must be an explicit, positive pass -------------------------
    if evidence.get("passed") is not True:
        raise RawOverflowGateError(
            f"Refusing to promote {ckpt_id!r}: raw_overflow_bench.passed is "
            f"{evidence.get('passed')!r} (must be exactly True). {hint}"
        )
    if str(evidence.get("verdict")).lower() != "pass":
        raise RawOverflowGateError(
            f"Refusing to promote {ckpt_id!r}: raw_overflow_bench.verdict "
            f"{evidence.get('verdict')!r} is not a pass. {hint}"
        )

    # --- binding: evidence must name *this* entry and its current path ------
    if evidence.get("checkpoint_id") != ckpt_id:
        raise RawOverflowGateError(
            f"Refusing to promote {ckpt_id!r}: raw_overflow_bench is bound to "
            f"checkpoint {evidence.get('checkpoint_id')!r}, not this entry; "
            f"stale or copied evidence. {hint}"
        )
    if evidence.get("sampler_path") != entry.get("sampler_path"):
        raise RawOverflowGateError(
            f"Refusing to promote {ckpt_id!r}: raw_overflow_bench was recorded "
            f"for sampler path {evidence.get('sampler_path')!r} but the entry "
            f"now points at {entry.get('sampler_path')!r}; the weights moved "
            f"since the bench. {hint}"
        )

    # --- the bench itself must be wide enough and the shipped policy --------
    games = evidence.get("games")
    if not _is_number(games) or games < RAW_OVERFLOW_MIN_GAMES:
        raise RawOverflowGateError(
            f"Refusing to promote {ckpt_id!r}: raw_overflow_bench.games is "
            f"{games!r} (need a wide bench of >= {RAW_OVERFLOW_MIN_GAMES}). "
            f"{hint}"
        )
    if evidence.get("always_score") is not True:
        raise RawOverflowGateError(
            f"Refusing to promote {ckpt_id!r}: raw_overflow_bench.always_score "
            f"is {evidence.get('always_score')!r} -- the bench must use the "
            f"shipped always-score policy. {hint}"
        )
    if not _is_number(evidence.get("match_score")):
        raise RawOverflowGateError(
            f"Refusing to promote {ckpt_id!r}: raw_overflow_bench.match_score "
            f"is {evidence.get('match_score')!r} (not a number). {hint}"
        )

    # --- the comparison against the parent lineage must have been made ------
    has_parent_cmp = _is_number(evidence.get("parent_match_score"))
    note = evidence.get("note")
    if not has_parent_cmp and not (isinstance(note, str) and note.strip()):
        raise RawOverflowGateError(
            f"Refusing to promote {ckpt_id!r}: raw_overflow_bench records no "
            "parent-lineage comparison (parent_match_score) and no note "
            "explaining why none exists. {0}".format(hint)
        )


# The Elo Ladder workflow's arm file (the disarmed-launcher contract: the
# workflow does nothing unless this file exists, and consumes it at launch).
_ELO_ARM_FILE = os.path.join(CONFIG.data_dir, ".arm-elo-ladder")


def _arm_elo_ladder(entry: dict) -> None:
    """Queue an Elo-ladder run for a just-promoted checkpoint, if it needs one.

    This only *arms* the existing disarmed launcher (writes the arm file the
    "Elo Ladder" workflow reads); it never starts a process itself, so the
    one-run-at-a-time budget and the no-auto-start-on-reboot contract both
    stay with the workflow restart that a human (or agent) performs next.

    Skipped -- with a printed reason -- when the checkpoint already has an
    ``elo_ladder`` rating, when another ladder run is already armed (one at a
    time), or when the provider is one the ladder cannot rate yet.
    """
    ckpt_id = entry.get("id")
    if (entry.get("metrics") or {}).get("elo_ladder"):
        print(f"elo ladder: {ckpt_id} already rated -- not arming.")
        return
    sampler_path = entry.get("sampler_path") or ""
    if sampler_path.startswith("river://"):
        print(f"elo ladder: {ckpt_id} is a river:// checkpoint (unsupported) -- not arming.")
        return
    provider = "fireworks" if sampler_path.startswith("fireworks://") else "tinker"
    if os.path.exists(_ELO_ARM_FILE):
        try:
            pending = open(_ELO_ARM_FILE).read().strip()
        except OSError:
            pending = "?"
        print(
            f"elo ladder: already armed for {pending!r} -- one run at a time; "
            f"re-promote or arm {ckpt_id} manually after it finishes."
        )
        return
    tmp = _ELO_ARM_FILE + ".tmp"
    with open(tmp, "w") as f:
        f.write(f"{ckpt_id} {provider}\n")
    os.replace(tmp, _ELO_ARM_FILE)
    print(
        f"elo ladder: ARMED for {ckpt_id} (provider={provider}). "
        'Restart the "Elo Ladder" workflow to start the rating run.'
    )


def annotate_checkpoint(
    checkpoint_id: str,
    label: str | None = None,
    metrics: dict | None = None,
    merge: bool = False,
) -> dict:
    """Update the label and/or metrics of an existing registry entry in-place.

    Used after a training run to attach richer metadata (benchmark results,
    corpus description, hyperparams) to an entry that was registered with a
    generic label by the training loop.  The id and sampler_path are unchanged.

    ``metrics`` REPLACES the entry's metrics by default. Callers that only
    want to add a key must pass ``merge=True`` (or use :func:`merge_metrics`)
    -- reading the old metrics, merging by hand and passing the result back is
    a read-modify-write cycle *outside* the lock, and concurrent campaign
    lanes annotating sibling arms lose each other's updates that way.
    """
    with _file_lock():
        data = _read_all()
        _ensure_registry(data)
        for e in data[REGISTRY]["checkpoints"]:
            if e.get("id") == checkpoint_id:
                if label is not None:
                    e["label"] = label
                if metrics is not None:
                    if merge:
                        merged = dict(e.get("metrics") or {})
                        merged.update(metrics)
                        e["metrics"] = merged
                    else:
                        e["metrics"] = metrics
                _write_all(data)
                print(f"checkpoint annotated: {checkpoint_id}")
                return dict(e)
    raise KeyError(f"No checkpoint with id {checkpoint_id!r}")

def merge_metrics(checkpoint_id: str, patch: dict) -> dict:
    """Merge ``patch`` into an entry's metrics atomically (read+write under
    the file lock). Unlike ``annotate_checkpoint`` -- which *replaces* metrics
    and forces every caller to hand-merge outside the lock (a lost-update
    race between concurrent bench lanes) -- this merges in one locked cycle.
    """
    with _file_lock():
        data = _read_all()
        _ensure_registry(data)
        for e in data[REGISTRY]["checkpoints"]:
            if e.get("id") == checkpoint_id:
                merged = dict(e.get("metrics") or {})
                merged.update(patch)
                e["metrics"] = merged
                _write_all(data)
                print(f"checkpoint metrics merged: {checkpoint_id} ({sorted(patch)})")
                return dict(e)
    raise KeyError(f"No checkpoint with id {checkpoint_id!r}")
def explain_default_id() -> str | None:
    """Which checkpoint answers "explain this move" when none is requested.

    ``EXPLAIN_CHECKPOINT_ID`` overrides. Otherwise, among explain-capable
    servable entries, prefer the **best-grounded** one measured by the
    explain-quality bench (``metrics.explain_quality.grounded_claim_rate``,
    ties broken by newest) -- capability alone says nothing about whether the
    prose is grounded, and the commentary-blend checkpoints qualify by modes
    while producing annotator waffle. Entries never scored fall back to the
    legacy rule (newest "mixf*" stage, then any mix-format entry) and only
    win when *no* entry has a groundedness score. Shared by the webapp's
    auto-pick and the archive CLI's refusal check so they can never disagree.
    """
    env = os.environ.get("EXPLAIN_CHECKPOINT_ID", "").strip()
    if env:
        return env
    scored: dict | None = None
    scored_rate = -1.0
    frontier: dict | None = None
    fallback: dict | None = None
    fireworks_serving = os.environ.get("FIREWORKS_SERVING", "0") == "1"
    for e in list_checkpoints():
        stage = (e.get("stage") or "").lower()
        created = e.get("created") or ""
        if not fireworks_serving and str(e.get("sampler_path") or "").startswith(
            "fireworks://"
        ):
            # A fireworks:// mix checkpoint has no live deployment to answer
            # (serving retired) — auto-picking it would 503 every explain
            # request. FIREWORKS_SERVING=1 re-admits them.
            continue
        if not is_explain_capable(e):
            continue
        q = explain_quality(e)
        rate = q.get("grounded_claim_rate") if q else None
        if isinstance(rate, (int, float)):
            if rate > scored_rate or (
                rate == scored_rate and created > ((scored or {}).get("created") or "")
            ):
                scored, scored_rate = e, float(rate)
        if stage.startswith("mixf"):
            if frontier is None or created > (frontier.get("created") or ""):
                frontier = e
        else:
            if fallback is None or created > (fallback.get("created") or ""):
                fallback = e
    best = scored if scored is not None else (frontier if frontier is not None else fallback)
    return best["id"] if best else None
def remove_checkpoint(checkpoint_id: str) -> dict:
    """Drop a registry entry (a deliberate maintenance/pruning action).

    The registry is normally append-only, but noisy intermediate training
    checkpoints accumulate and clutter the player's dropdown. Pruning is an
    explicit, guarded operation: you cannot remove the pinned ``default`` (that
    would leave the live app with nothing known-good to play), and the id must
    exist. Flat pointers (``rl``/``rl_sampler`` etc.) are untouched, so training
    resume and eval are unaffected. Returns the removed entry.
    """
    with _file_lock():
        data = _read_all()
        _ensure_registry(data)
        reg = data[REGISTRY]
        if checkpoint_id == reg.get("default"):
            raise ValueError(
                f"Refusing to remove {checkpoint_id!r}: it is the pinned default. "
                "Promote another checkpoint first (set_default)."
            )
        for i, e in enumerate(reg["checkpoints"]):
            if e.get("id") == checkpoint_id:
                removed = reg["checkpoints"].pop(i)
                _write_all(data)
                print(f"checkpoint removed: {checkpoint_id}")
                return removed
    raise KeyError(f"No checkpoint with id {checkpoint_id!r} in the registry.")


def resolve_sampler_path(prefer: str = RL_SAMPLER) -> tuple[str | None, str | None]:
    """Registry-aware lookup of a sampler checkpoint for eval/play.

    Returns ``(path, source)`` where ``source`` describes where the path came
    from (useful for logging), or ``(None, None)`` if nothing is available.

    Order of preference:
      1. the flat pointer named ``prefer`` (the *latest* trained weights of that
         stage -- what evaluate/play usually want),
      2. the SFT sampler pointer as a fallback (unless ``prefer`` already is it),
      3. the registry default entry (the pinned, known-good checkpoint).
    """
    path = load_pointer(prefer)
    if path:
        return path, prefer
    if prefer != SFT_SAMPLER:
        path = load_pointer(SFT_SAMPLER)
        if path:
            return path, SFT_SAMPLER
    entry = get_default_checkpoint()
    if entry and entry.get("sampler_path"):
        return entry["sampler_path"], f"registry:{entry['id']}"
    return None, None


def resolve_eval_checkpoint(
    spec: str | None, purpose: str = "eval"
) -> tuple[str, dict]:
    """Resolve what an eval instrument grades -- registry-first, stamped.

    Flat pointers are overwritten by whatever trained last, so an eval that
    silently reads one can grade a different model than the promoted one while
    looking authoritative. Eval tools (native_eval, cot_eval)
    resolve their checkpoints through THIS helper and stamp the returned
    provenance dict into their output, so a result always says what it graded.

    ``spec`` grammar:
      * ``None`` / ``""`` / ``"default"``  -> the registry's pinned default;
      * a registry checkpoint id           -> that exact entry;
      * ``"pointer:<name>"``               -> EXPLICIT flat-pointer override;
      * a raw URI (contains ``://``)       -> explicit path override;
      * a bare flat-pointer name           -> REFUSED. That silent authority
        is the bug this helper closes; say ``pointer:<name>`` to mean it.

    Returns ``(sampler_path, provenance)``; fails closed (``SystemExit``) on
    anything unresolvable or on a training-state path.
    """
    spec = (spec or "").strip()
    if not spec or spec == "default":
        entry = get_default_checkpoint()
        if not entry or not entry.get("sampler_path"):
            raise SystemExit(
                f"No registry default checkpoint available for {purpose}; "
                "register + promote one, or pass an explicit registry id, "
                "'pointer:<name>', or a sampler URI."
            )
        path = require_sampler_checkpoint(
            entry["sampler_path"], f"registry default {entry['id']}"
        )
        return path, {
            "resolution": "registry_default",
            "checkpoint_id": entry["id"],
            "stage": entry.get("stage"),
            "sampler_path": path,
        }
    if spec.startswith("pointer:"):
        name = spec[len("pointer:") :].strip()
        path = load_pointer(name) if name else None
        if not path:
            raise SystemExit(
                f"Flat pointer {name!r} is empty; nothing for {purpose} to grade."
            )
        path = require_sampler_checkpoint(path, f"pointer:{name}")
        return path, {
            "resolution": "pointer_override",
            "pointer": name,
            "sampler_path": path,
            "warning": (
                "flat pointer: overwritten by whatever trained last; not a "
                "registry-audited lineage"
            ),
        }
    if "://" in spec:
        path = require_sampler_checkpoint(spec, "explicit path override")
        return path, {"resolution": "path_override", "sampler_path": path}
    entry = get_checkpoint(spec)
    if entry is not None:
        if not entry.get("sampler_path"):
            raise SystemExit(
                f"Registry entry {spec!r} has no sampler_path; nothing for "
                f"{purpose} to grade."
            )
        path = require_sampler_checkpoint(entry["sampler_path"], f"registry {spec}")
        provenance = {
            "resolution": "registry_id",
            "checkpoint_id": entry["id"],
            "stage": entry.get("stage"),
            "sampler_path": path,
        }
        if entry.get("archived"):
            provenance["archived"] = True
        return path, provenance
    hint = ""
    if load_pointer(spec):
        hint = (
            f" {spec!r} matches a flat pointer, but flat pointers are not an "
            f"eval authority (they move under you); pass 'pointer:{spec}' to "
            "grade it explicitly -- the override is stamped into the output."
        )
    raise SystemExit(
        f"Cannot resolve eval checkpoint spec {spec!r}: not 'default', not a "
        f"registry id, not 'pointer:<name>', not a URI.{hint}"
    )


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _make_entry(
    stage: str,
    sampler_path: str,
    label: str | None = None,
    metrics: dict | None = None,
    modes: list[str] | None = None,
) -> dict:
    """Build one registry entry with a stable id and a created timestamp."""
    checkpoint_id = f"{stage}-{uuid.uuid4().hex[:8]}"
    entry = {
        "id": checkpoint_id,
        "label": label or checkpoint_id,
        "stage": stage,
        "sampler_path": sampler_path,
        "created": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics or {},
    }
    if modes is not None:
        entry["modes"] = _validate_modes(modes)
    return entry


# The prompt/answer formats a checkpoint was trained on. "terse" = bare
# " e2e4\n" move completions (the always-score serving format); "cot" =
# reason-then-<move> traces (the explain / reasoning format); "dense" =
# enumerate-and-score; "value" = position-scoring only (no move generation).
# "perception" is an INPUT format rather than an answer format (task #437):
# the prompt carries the engine-free board diagram / attack-map block from
# :mod:`chess_trainer.perception`, so it composes with terse and cot.
KNOWN_MODES = ("terse", "cot", "dense", "value", "perception")


def _validate_modes(modes: list[str]) -> list[str]:
    out: list[str] = []
    for m in modes:
        m = str(m).strip().lower()
        if m not in KNOWN_MODES:
            raise ValueError(f"unknown checkpoint mode {m!r} (known: {KNOWN_MODES})")
        if m not in out:
            out.append(m)
    if not out:
        raise ValueError("modes must be a non-empty list")
    return out


def modes_from_env(var: str, default: str = "terse") -> list[str]:
    """Parse a comma-separated modes list from env ``var`` (validated).

    The standard way for a generic trainer (sft_train, fireworks_sft,
    river_io, rl_train milestones) to receive its corpus's formats from the
    orchestrator that *knows* the corpus composition. Empty/unset -> the
    ``default`` (a plain terse corpus unless stated otherwise).
    """
    raw = os.environ.get(var, "").strip() or default
    return _validate_modes([m for m in raw.split(",") if m.strip()])


def entry_modes(entry: dict) -> list[str]:
    """The formats this registry entry supports, explicit field first.

    New registrations should pass ``modes=[...]`` explicitly (the campaign
    knows its corpus composition — e.g. every ~8% CoT blend is
    ``["terse", "cot"]`` even though its stage name says nothing about it).
    For entries registered before the field existed, fall back to inference:
    corpus row counts when recorded, else the historical stage-name
    conventions (mix* dual-format; cot/r1z CoT-only; dense; value).
    """
    explicit = entry.get("modes")
    if explicit:
        return [str(m).lower() for m in explicit]
    metrics = entry.get("metrics")
    corpus = metrics.get("corpus") if isinstance(metrics, dict) else None
    if not isinstance(corpus, dict):
        corpus = {}
    terse_rows = corpus.get("terse_rows") or 0
    cot_rows = corpus.get("cot_rows") or 0
    if terse_rows and cot_rows:
        return ["terse", "cot"]
    stage = (entry.get("stage") or "").lower()
    if "value" in stage:
        return ["value"]
    if "dense" in stage:
        return ["dense"]
    if "cot" in stage or "r1z" in stage:
        return ["cot"]
    if stage.startswith("mix"):
        return ["terse", "cot"]
    return ["terse"]


def is_perception(entry: dict | None) -> bool:
    """True when this checkpoint was trained on perception-block prompts.

    Serving MUST render the prompt the checkpoint was trained on: feeding a
    perception checkpoint a plain prompt (or the reverse) is a silent format
    mismatch that looks like a strength regression. The webapp serves several
    checkpoints from one process, so it asks per checkpoint rather than
    trusting a process-wide flag."""
    return bool(entry) and "perception" in entry_modes(entry)


def is_explain_capable(entry: dict) -> bool:
    """True when the entry can answer the CoT "explain" prompt AND play terse.

    Dual-format checkpoints only: a terse-only model produces garbage on the
    CoT prompt, and a CoT-only model can't serve the terse play path."""
    modes = set(entry_modes(entry))
    return "terse" in modes and "cot" in modes


def _ensure_registry(data: dict) -> bool:
    """Make sure ``data`` has a registry, migrating from flat pointers once.

    Returns ``True`` if ``data`` was changed (so callers can persist it). The
    migration seeds the default from whatever sampler pointer the file already
    had (RL preferred, else SFT), so the *live default is preserved* on day one.
    """
    if isinstance(data.get(REGISTRY), dict):
        return False

    reg = {"checkpoints": [], "default": None}
    seed = None
    if data.get(RL_SAMPLER):
        seed = (RL, data[RL_SAMPLER])
    elif data.get(SFT_SAMPLER):
        seed = (SFT, data[SFT_SAMPLER])
    if seed:
        stage, path = seed
        entry = _make_entry(stage, path, label=f"{stage.upper()} (migrated)")
        reg["checkpoints"].append(entry)
        reg["default"] = entry["id"]
    data[REGISTRY] = reg
    return True


def _load_registry() -> dict:
    """Read the registry, running (and persisting) the one-time migration."""
    with _file_lock():
        data = _read_all()
        if _ensure_registry(data):
            _write_all(data)
    return data[REGISTRY]


def _file_lock():
    """Serialize read-modify-write cycles on the pointer file across processes.

    Several trainer lanes (plus the web server's one-time migration) can touch
    ``checkpoints.json`` concurrently. An unlocked read-modify-write lets two
    writers interleave and silently drop each other's registry entries, so every
    mutation holds an advisory lock for its whole read -> modify -> write
    cycle. This delegates to the shared :func:`pointer_file.file_lock` helper
    so both pointer files (checkpoints.json, datasets.json) stay protected by
    the same battle-tested lock.
    """
    return file_lock(_POINTER_FILE)


def _read_all() -> dict:
    """Read the pointer file, tolerating a valid-prefix-plus-garbage tail.

    A pre-atomic-write version of this module could leave trailing "extra
    data" after the JSON document (shorter rewrite over a longer file), which
    crashed every reader with ``JSONDecodeError`` right after a 19h run.
    ``read_json_lenient`` recovers the valid prefix with a loud warning; a
    fully unparseable file still raises rather than silently wiping pointers.
    """
    return read_json_lenient(_POINTER_FILE, label="checkpoints.json")


def _write_all(data: dict) -> None:
    """Atomically replace the pointer file (write temp, fsync, rename).

    Readers -- the live web server included -- must never observe a torn or
    half-written JSON file, and a crash mid-write must not destroy the previous
    contents. ``os.replace`` guarantees readers see either the old or the new
    file, never a mix.
    """
    write_json_atomic(_POINTER_FILE, data)

def unarchive_checkpoints(checkpoint_ids: list[str]) -> list[dict]:
    """Clear the ``archived`` flag on the given entries (reversal path)."""
    if not checkpoint_ids:
        return []
    with _file_lock():
        data = _read_all()
        _ensure_registry(data)
        by_id = {e.get("id"): e for e in data[REGISTRY]["checkpoints"]}
        updated: list[dict] = []
        for cid in checkpoint_ids:
            entry = by_id.get(cid)
            if entry is None:
                raise KeyError(f"No checkpoint with id {cid!r} in the registry.")
            entry.pop("archived", None)
            entry.pop("archived_reason", None)
            updated.append(dict(entry))
        _write_all(data)
    for e in updated:
        print(f"checkpoint unarchived: {e['id']}")
    return updated

def archive_checkpoints(
    checkpoint_ids: list[str], reason: str | None = None
) -> list[dict]:
    """Soft-retire registry entries: hide from UI/sweeps, keep them resolvable.

    The registry is append-only by design, so retirement is a flag
    (``archived: true`` plus an optional ``archived_reason``), never deletion:
    :func:`get_checkpoint` by exact id still resolves, so run JSONs, the
    walkthrough, and research deep links keep working. The whole batch is
    validated and applied under one registry lock -- either every id archives
    or none does. The pinned default and the current explain default can never
    be archived (the live app must always have something known-good to play
    and to explain with). Returns the updated entries.
    """
    if not checkpoint_ids:
        return []
    protected = {
        get_default_id(): "the pinned default",
        explain_default_id(): "the explain default",
    }
    with _file_lock():
        data = _read_all()
        _ensure_registry(data)
        reg = data[REGISTRY]
        by_id = {e.get("id"): e for e in reg["checkpoints"]}
        updated: list[dict] = []
        for cid in checkpoint_ids:
            why = protected.get(cid)
            if why:
                raise ValueError(
                    f"Refusing to archive {cid!r}: it is {why}. "
                    "Promote/repoint first, then archive."
                )
            entry = by_id.get(cid)
            if entry is None:
                raise KeyError(f"No checkpoint with id {cid!r} in the registry.")
            entry["archived"] = True
            if reason:
                entry["archived_reason"] = reason
            updated.append(dict(entry))
        _write_all(data)
    for e in updated:
        print(f"checkpoint archived: {e['id']}" + (f" ({reason})" if reason else ""))
    return updated

def explain_quality(entry: dict) -> dict | None:
    """The entry's ``explain_quality`` bench record, or ``None`` if unscored."""
    q = (entry.get("metrics") or {}).get("explain_quality")
    return q if isinstance(q, dict) else None

def explain_quality_summary(entry: dict) -> dict | None:
    """Compact, UI-facing view of explanation quality for one entry.

    ``None`` when the checkpoint was never scored (the UI shows "unscored").
    ``flagged`` is True when the grounded-claim rate is measured and below
    :func:`explain_grounded_min` -- or when the bench found *no verifiable
    claims at all* (nothing checkable is as untrustworthy as wrong claims).
    """
    q = explain_quality(entry)
    if q is None:
        return None
    grounded = q.get("grounded_claim_rate")
    flagged = grounded is None or grounded < explain_grounded_min()
    return {
        "groundedRate": grounded,
        "hedgingRate": q.get("hedging_rate"),
        "avgReasonChars": q.get("avg_reason_chars"),
        "flagged": flagged,
    }

def explain_grounded_min() -> float:
    """Grounded-claim-rate threshold below which explanations are flagged as
    waffle in the picker (``EXPLAIN_GROUNDED_MIN`` overrides; default 0.6 --
    genuine explainers measure ~0.9, annotator-waffle checkpoints far lower).
    """
    try:
        return float(os.environ.get("EXPLAIN_GROUNDED_MIN", "0.6"))
    except ValueError:
        return 0.6
