"""The shared shipped-policy factory (task #500): one construction of the
serving knob set, consumed by the webapp, the wide bench and the Elo ladder,
with divergence stamped on any bench that measures something else."""

import dataclasses

import chess
import pytest

from chess_trainer import engine_policy


def _clear_policy_env(monkeypatch):
    for k in (
        "ENGINE_ALWAYS_SCORE", "ENGINE_OPENING_VARIANCE",
        "ENGINE_OPENING_PLIES", "ENGINE_OPENING_MARGIN",
        "ENGINE_SEARCH", "ENGINE_ENSEMBLE",
    ):
        monkeypatch.delenv(k, raising=False)


# --------------------------------------------------------------------------- #
# shipped_config: the serving defaults
# --------------------------------------------------------------------------- #
def test_shipped_defaults_are_always_score_plus_opening_variance(monkeypatch):
    _clear_policy_env(monkeypatch)
    cfg = engine_policy.shipped_config()
    assert cfg.always_score is True
    assert cfg.opening_variance is True
    assert cfg.search is False and cfg.ensemble is False


def test_shipped_config_follows_env(monkeypatch):
    _clear_policy_env(monkeypatch)
    monkeypatch.setenv("ENGINE_ALWAYS_SCORE", "0")
    monkeypatch.setenv("ENGINE_OPENING_VARIANCE", "0")
    cfg = engine_policy.shipped_config()
    assert cfg.always_score is False
    assert cfg.opening_variance is False


@pytest.mark.parametrize("val,expect", [
    ("1", True), ("true", True), ("yes", True),
    ("0", False), ("false", False), ("no", False), ("off", False), ("", False),
])
def test_opening_variance_reader_semantics(monkeypatch, val, expect):
    monkeypatch.setenv("ENGINE_OPENING_VARIANCE", val)
    assert engine_policy.opening_variance_enabled() is expect


def test_webapp_reads_the_same_knob(monkeypatch):
    # The server constant and the factory must be the same reader -- the
    # whole point of task #500 is that they cannot diverge.
    _clear_policy_env(monkeypatch)
    from chess_trainer.webapp import server

    report = server.shipped_policy_report()
    cfg = engine_policy.shipped_config()
    for key, val in engine_policy.config_stamp(cfg).items():
        assert report[key] == val, key


# --------------------------------------------------------------------------- #
# divergence + bench stamp
# --------------------------------------------------------------------------- #
def test_divergence_empty_at_parity(monkeypatch):
    _clear_policy_env(monkeypatch)
    cfg = engine_policy.shipped_config()
    assert engine_policy.divergence(cfg, cfg) == []


def test_divergence_names_the_knob(monkeypatch):
    _clear_policy_env(monkeypatch)
    shipped = engine_policy.shipped_config()
    measured = dataclasses.replace(shipped, always_score=False,
                                   opening_variance=False)
    div = engine_policy.divergence(measured, shipped)
    assert any(d.startswith("always_score: off (shipped: on)") for d in div)
    assert any(d.startswith("opening_variance: off") for d in div)


def test_divergence_skips_inert_knobs(monkeypatch):
    # opening_plies differs, but neither side plays opening variance -- the
    # knob is inert and reporting it would be noise.
    _clear_policy_env(monkeypatch)
    base = dataclasses.replace(engine_policy.shipped_config(),
                               opening_variance=False)
    other = dataclasses.replace(base, opening_plies=base.opening_plies + 4)
    assert engine_policy.divergence(other, base) == []
    # ...but it IS reported once either side actually uses it.
    live = dataclasses.replace(other, opening_variance=True)
    assert any("opening_plies" in d for d in engine_policy.divergence(live, base))


def test_bench_policy_stamp_shipped_flag(monkeypatch):
    _clear_policy_env(monkeypatch)
    shipped = engine_policy.shipped_config()
    stamp = engine_policy.bench_policy_stamp(shipped, "the shipped policy",
                                             shipped=shipped)
    assert stamp["shipped"] is True and stamp["divergence"] == []
    assert stamp["always_score"] == shipped.always_score

    diverged = dataclasses.replace(shipped, always_score=False)
    stamp = engine_policy.bench_policy_stamp(diverged, "plain greedy",
                                             shipped=shipped)
    assert stamp["shipped"] is False
    assert any("always_score" in d for d in stamp["divergence"])

    # Notes the config cannot encode also flip the shipped flag.
    stamp = engine_policy.bench_policy_stamp(
        shipped, "argmax + vote half", shipped=shipped,
        notes=("sampled half: retired vote policy",))
    assert stamp["shipped"] is False
    assert "sampled half: retired vote policy" in stamp["divergence"]


# --------------------------------------------------------------------------- #
# batch_always_score_policy: the ladder consumes the factory
# --------------------------------------------------------------------------- #
def test_batch_policy_forwards_opening_variance(monkeypatch):
    from chess_trainer import evaluate

    seen = []

    def fake_constrained(client, board, tokenizer=None, opening_variance=False,
                         **kw):
        seen.append(opening_variance)
        return next(iter(board.legal_moves))

    monkeypatch.setattr(evaluate, "constrained_terse_argmax", fake_constrained)
    cfg = dataclasses.replace(engine_policy.shipped_config(),
                              always_score=True, opening_variance=True)
    policy = engine_policy.batch_always_score_policy("client", "tok", cfg)
    moves = policy([chess.Board(), chess.Board()])
    assert seen == [True, True]
    assert all(pm.from_model and not pm.forfeit and pm.move is not None
               for pm in moves)

    seen.clear()
    cfg_off = dataclasses.replace(cfg, opening_variance=False)
    engine_policy.batch_always_score_policy("client", "tok", cfg_off)(
        [chess.Board()])
    assert seen == [False]


# --------------------------------------------------------------------------- #
# wide_bench mode resolution: shipped by default, legacy on any explicit flag
# --------------------------------------------------------------------------- #
def test_bare_env_resolves_to_shipped_policy(monkeypatch):
    _clear_policy_env(monkeypatch)
    from chess_trainer.wide_bench import resolve_bench_mode

    mode = resolve_bench_mode({})
    assert mode.defaulted is True
    assert mode.argmax is True and mode.opening_variance is True
    assert mode.skip_sampled is True and not mode.rescue and not mode.vote_rescue


def test_bare_env_follows_serving_knobs(monkeypatch):
    # If the operator globally turned always-score off, a bare bench measures
    # what a server launched in the same env would play.
    _clear_policy_env(monkeypatch)
    monkeypatch.setenv("ENGINE_ALWAYS_SCORE", "0")
    from chess_trainer.wide_bench import resolve_bench_mode

    mode = resolve_bench_mode({})
    assert mode.defaulted is True
    assert mode.argmax is False and mode.opening_variance is False


def test_any_explicit_flag_keeps_legacy_semantics():
    from chess_trainer.wide_bench import resolve_bench_mode

    legacy = resolve_bench_mode({"WIDE_BENCH_ARGMAX": "0"})
    assert legacy.defaulted is False
    assert legacy.argmax is False and legacy.opening_variance is False
    assert legacy.skip_sampled is False  # the old greedy+sampled pair bench

    argmax = resolve_bench_mode({"WIDE_BENCH_ARGMAX": "1"})
    assert argmax.argmax is True and argmax.opening_variance is False
    assert argmax.skip_sampled is True

    ovar = resolve_bench_mode({"WIDE_BENCH_ARGMAX": "1",
                               "WIDE_BENCH_OPENING_VARIANCE": "1"})
    assert ovar.argmax and ovar.opening_variance

    rescue = resolve_bench_mode({"WIDE_BENCH_RESCUE": "1",
                                 "WIDE_BENCH_SKIP_SAMPLED": "1"})
    assert rescue.rescue and rescue.skip_sampled and not rescue.argmax

    h2h = resolve_bench_mode({"WIDE_BENCH_RESCUE": "1",
                              "WIDE_BENCH_VOTE_RESCUE": "1"})
    assert h2h.rescue and h2h.vote_rescue and not h2h.skip_sampled


def test_empty_string_env_counts_as_unset(monkeypatch):
    _clear_policy_env(monkeypatch)
    from chess_trainer.wide_bench import resolve_bench_mode

    mode = resolve_bench_mode({"WIDE_BENCH_ARGMAX": "", "WIDE_BENCH_RESCUE": " "})
    assert mode.defaulted is True and mode.argmax is True
