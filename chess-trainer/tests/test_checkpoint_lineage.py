"""Checkpoint lineage is enforced end-to-end, not just in prodmix.

Four invariants, one file:

1. **Kind** -- training resume only loads STATE checkpoints; sampling/eval only
   loads SAMPLER checkpoints. One shared validator pair in ``checkpoints``,
   used by rl_train/sft_train/campaign runners instead of inline copies.
2. **Eval authority** -- eval instruments resolve through the registry; flat
   pointers work only as explicit ``pointer:<name>`` overrides, stamped into
   the resolution provenance. Bare pointer names fail closed.
3. **Live promotion** -- a running webapp picks up ``set_default()`` without a
   restart; health and the checkpoint listing agree on what is live.
4. **Registration collisions** -- ``register_checkpoint_once`` stays idempotent
   for true replays, raises on identity conflicts (stage/modes), and records
   label/metrics mismatches instead of silently discarding them.
"""

from __future__ import annotations

import pytest

from chess_trainer import checkpoints
from chess_trainer.config import CONFIG

STATE = "tinker://run-a:train:0/weights/chess-sft-final"
SAMPLER = "tinker://run-a:train:0/sampler_weights/chess-sampler-0042"


# --------------------------------------------------------------------------- #
# 1. Shared kind validators
# --------------------------------------------------------------------------- #
def test_state_validator_accepts_state_and_returns_it():
    assert checkpoints.require_state_checkpoint(STATE, "rl") == STATE


def test_state_validator_rejects_sampler_with_prodmix_message():
    with pytest.raises(checkpoints.CheckpointKindError) as ei:
        checkpoints.require_state_checkpoint(SAMPLER, "rl")
    msg = str(ei.value)
    assert "SAMPLER weights" in msg and "*state* checkpoint" in msg
    assert "'rl'" in msg  # names the input to fix


def test_state_validator_rejects_empty():
    with pytest.raises(checkpoints.CheckpointKindError):
        checkpoints.require_state_checkpoint(None, "RL_INIT_FROM=missing")


def test_kind_error_exits_like_the_inline_checks_it_replaced():
    # Trainer entries are CLIs: the shared validator must exit with the
    # message (SystemExit), not stack-trace, exactly like prodmix's old
    # inline check.
    assert issubclass(checkpoints.CheckpointKindError, SystemExit)


def test_sampler_validator_rejects_state():
    with pytest.raises(checkpoints.CheckpointKindError) as ei:
        checkpoints.require_sampler_checkpoint(STATE, "eval")
    assert "STATE checkpoint" in str(ei.value)


def test_sampler_validator_accepts_sampler_and_foreign_schemes():
    assert checkpoints.require_sampler_checkpoint(SAMPLER, "eval") == SAMPLER
    # fireworks:// (and other non-tinker) serving pointers carry no
    # /weights/ marker and must pass through untouched.
    fw = "fireworks://accounts/x/models/y#deploy"
    assert checkpoints.require_sampler_checkpoint(fw, "eval") == fw


def test_rl_init_from_refuses_sampler_before_touching_provider(monkeypatch):
    from chess_trainer import rl_train

    monkeypatch.delenv("RL_RESUME", raising=False)
    monkeypatch.setenv("RL_INIT_FROM", SAMPLER)

    def _boom():
        raise AssertionError("must refuse before creating a service client")

    monkeypatch.setattr(rl_train, "make_service_client", _boom)
    with pytest.raises(checkpoints.CheckpointKindError):
        rl_train._make_training_client(CONFIG)


def test_rl_resume_refuses_sampler_pointer(monkeypatch):
    from chess_trainer import rl_train

    monkeypatch.setenv("RL_RESUME", "1")
    monkeypatch.delenv("RL_INIT_FROM", raising=False)
    checkpoints.save_pointer(checkpoints.RL, SAMPLER)

    def _boom():
        raise AssertionError("must refuse before creating a service client")

    monkeypatch.setattr(rl_train, "make_service_client", _boom)
    with pytest.raises(checkpoints.CheckpointKindError):
        rl_train._make_training_client(CONFIG)


def test_no_inline_sampler_guards_remain_outside_checkpoints():
    """The state-vs-sampler rule must live in exactly one place.

    Every trainer/campaign runner used to carry its own copy of the inline
    `if "/sampler_weights/" in src: raise SystemExit(...)` block; a new lane
    cloned from one of them would silently miss whichever fix landed last.
    """
    import pathlib

    import chess_trainer

    pkg = pathlib.Path(chess_trainer.__file__).parent
    offenders = [
        str(path.relative_to(pkg))
        for path in pkg.rglob("*.py")
        if path.name != "checkpoints.py"
        and '"/sampler_weights/" in' in path.read_text()
    ]
    assert offenders == [], f"inline sampler-kind checks left: {offenders}"


# --------------------------------------------------------------------------- #
# 2. Registry-first eval resolution
# --------------------------------------------------------------------------- #
def test_eval_resolution_default_and_registry_id():
    a = checkpoints.register_checkpoint("sft", SAMPLER)
    for spec in (None, "", "default"):
        path, prov = checkpoints.resolve_eval_checkpoint(spec)
        assert path == SAMPLER
        assert prov["resolution"] == "registry_default"
        assert prov["checkpoint_id"] == a
    path, prov = checkpoints.resolve_eval_checkpoint(a)
    assert path == SAMPLER
    assert prov["resolution"] == "registry_id" and prov["stage"] == "sft"


def test_eval_resolution_without_default_fails_closed():
    with pytest.raises(SystemExit):
        checkpoints.resolve_eval_checkpoint("default", purpose="unit test")


def test_eval_resolution_bare_pointer_name_is_refused_with_guidance():
    checkpoints.save_pointer("v9_rl_sampler", SAMPLER)
    with pytest.raises(SystemExit) as ei:
        checkpoints.resolve_eval_checkpoint("v9_rl_sampler")
    # The refusal must say how to mean it explicitly.
    assert "pointer:v9_rl_sampler" in str(ei.value)


def test_eval_resolution_pointer_override_is_stamped():
    checkpoints.save_pointer("v9_rl_sampler", SAMPLER)
    path, prov = checkpoints.resolve_eval_checkpoint("pointer:v9_rl_sampler")
    assert path == SAMPLER
    assert prov["resolution"] == "pointer_override"
    assert prov["pointer"] == "v9_rl_sampler"
    assert "warning" in prov  # the stamp says it is not registry-audited


def test_eval_resolution_empty_pointer_fails_closed():
    with pytest.raises(SystemExit):
        checkpoints.resolve_eval_checkpoint("pointer:never_saved")


def test_eval_resolution_uri_override_is_stamped():
    path, prov = checkpoints.resolve_eval_checkpoint(SAMPLER)
    assert path == SAMPLER
    assert prov == {"resolution": "path_override", "sampler_path": SAMPLER}


def test_eval_resolution_rejects_training_state_paths_everywhere():
    checkpoints.save_pointer("v9_rl", STATE)
    with pytest.raises(checkpoints.CheckpointKindError):
        checkpoints.resolve_eval_checkpoint("pointer:v9_rl")
    with pytest.raises(checkpoints.CheckpointKindError):
        checkpoints.resolve_eval_checkpoint(STATE)


# --------------------------------------------------------------------------- #
# 4. Registration collisions (numbered per the module docstring)
# --------------------------------------------------------------------------- #
def test_register_once_replay_is_idempotent_and_quiet():
    a = checkpoints.register_checkpoint_once(
        "sft", SAMPLER, label="prod", metrics={"m": 1}, modes=["terse"]
    )
    b = checkpoints.register_checkpoint_once(
        "sft", SAMPLER, label="prod", metrics={"m": 1}, modes=["terse"]
    )
    assert a == b
    assert "registration_conflicts" not in checkpoints.get_checkpoint(a)


def test_register_once_none_claims_are_not_conflicts():
    a = checkpoints.register_checkpoint_once(
        "sft", SAMPLER, label="x", metrics={"m": 1}, modes=["terse"]
    )
    b = checkpoints.register_checkpoint_once("sft", SAMPLER)
    assert a == b
    assert "registration_conflicts" not in checkpoints.get_checkpoint(a)


def test_register_once_stage_conflict_is_fatal_and_appends_nothing():
    a = checkpoints.register_checkpoint_once("sft", SAMPLER)
    with pytest.raises(checkpoints.RegistrationCollisionError):
        checkpoints.register_checkpoint_once("rl", SAMPLER)
    assert len(checkpoints.list_checkpoints(include_archived=True)) == 1
    assert checkpoints.get_checkpoint(a)["stage"] == "sft"


def test_register_once_modes_conflict_is_fatal():
    checkpoints.register_checkpoint_once("sft", SAMPLER, modes=["terse"])
    with pytest.raises(checkpoints.RegistrationCollisionError):
        checkpoints.register_checkpoint_once("sft", SAMPLER, modes=["terse", "cot"])


def test_register_once_metrics_conflict_recorded_not_fatal(capsys):
    a = checkpoints.register_checkpoint_once("sft", SAMPLER, metrics={"m": 1})
    b = checkpoints.register_checkpoint_once(
        "sft", SAMPLER, label="late", metrics={"m": 2, "n": 3}
    )
    assert a == b
    entry = checkpoints.get_checkpoint(a)
    assert entry["metrics"] == {"m": 1}  # first claim stays authoritative
    (conflict,) = entry["registration_conflicts"]
    assert conflict["metrics_diff_keys"] == ["m", "n"]
    assert conflict["label"] == "late"
    assert "mismatched provenance" in capsys.readouterr().out
    # The recorded conflict is durable, not just in-memory.
    assert "registration_conflicts" in checkpoints.get_checkpoint(a)


# --------------------------------------------------------------------------- #
# 3. Live promotion reaches a running server
# --------------------------------------------------------------------------- #
@pytest.fixture()
def webapp_client(monkeypatch, tmp_path):
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from chess_trainer.webapp import server

    # set_default arms the Elo ladder via an arm file; keep that in tmp like
    # the promotion-gate tests do.
    monkeypatch.setattr(checkpoints, "_ELO_ARM_FILE", str(tmp_path / ".arm-elo"))
    with fastapi_testclient.TestClient(server.app) as client:
        yield client


def test_running_server_picks_up_promotion_without_restart(webapp_client):
    a = checkpoints.register_checkpoint("sft", "tinker://x/sampler_weights/ckpt-a")
    b = checkpoints.register_checkpoint("rl", "tinker://x/sampler_weights/ckpt-b")

    h = webapp_client.get("/engine/health").json()
    assert h["defaultCheckpoint"] == a and h["engineReady"] is True

    checkpoints.set_default(b)  # promotion happens UNDER the live server

    h2 = webapp_client.get("/engine/health").json()
    assert h2["defaultCheckpoint"] == b and h2["engineReady"] is True

    listing = webapp_client.get("/engine/checkpoints").json()
    assert listing["default"] == b
    flags = {e["id"]: e["isDefault"] for e in listing["checkpoints"]}
    assert flags[b] and not flags[a]


def test_first_registration_wakes_an_empty_server_without_restart(webapp_client):
    # Startup with an empty registry: not ready, explains why.
    h = webapp_client.get("/engine/health").json()
    assert h["engineReady"] is False and h["defaultCheckpoint"] is None

    # First registration seeds the default; the running server notices and
    # clears the stale "no checkpoints" startup error on its own.
    a = checkpoints.register_checkpoint("sft", SAMPLER)
    h2 = webapp_client.get("/engine/health").json()
    assert h2["engineReady"] is True
    assert h2["defaultCheckpoint"] == a
    assert h2["error"] is None


# --------------------------------------------------------------------------- #
# 1b. Every training-state loader wraps the kind guard (AST invariant)
# --------------------------------------------------------------------------- #
def test_every_training_state_loader_is_guarded():
    """Static invariant: ``create_training_client_from_state*`` never receives
    a bare argument.

    The state argument must be an inline ``require_state_checkpoint(...)``
    call, so no init/resume/probe/warm-up/live-bench path can feed an
    unvalidated URI to the provider. Subprocess probe snippets (loader calls
    inside string literals) must carry the guard inside the same snippet.
    """
    import ast
    import pathlib

    import chess_trainer

    LOADER = "create_training_client_from_state"
    GUARD = "require_state_checkpoint"
    pkg = pathlib.Path(chess_trainer.__file__).parent
    violations = []
    for path in sorted(pkg.rglob("*.py")):
        rel = path.relative_to(pkg)
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = (
                    func.attr if isinstance(func, ast.Attribute)
                    else func.id if isinstance(func, ast.Name)
                    else None
                )
                if not (name and name.startswith(LOADER)):
                    continue
                argv = list(node.args) + [kw.value for kw in node.keywords]
                first = argv[0] if argv else None
                guarded = isinstance(first, ast.Call) and (
                    (isinstance(first.func, ast.Attribute) and first.func.attr == GUARD)
                    or (isinstance(first.func, ast.Name) and first.func.id == GUARD)
                )
                if not guarded:
                    violations.append(f"{rel}:{node.lineno} bare {name}(...)")
            elif (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and LOADER + "(" in node.value
                and GUARD + "(" not in node.value
            ):
                violations.append(f"{rel}:{node.lineno} probe string without {GUARD}")
    assert violations == [], (
        "unguarded training-state loaders:\n" + "\n".join(violations)
    )


def test_state_guard_positively_validates_the_uri():
    """Not just sampler rejection: foreign schemes, local paths, and malformed
    URIs fail closed before they can reach a provider."""
    good = "tinker://run:0/weights/x"
    assert checkpoints.require_state_checkpoint(good, "SRC") == good
    for bad in (
        "fireworks://accounts/a/models/m#accounts/a/deployments/d",
        "s3://bucket/weights/x",
        "artifacts/local/state.bin",
        "tinker://run:0/other/x",
    ):
        with pytest.raises(SystemExit, match="not a recognizable training-state"):
            checkpoints.require_state_checkpoint(bad, "SRC")
