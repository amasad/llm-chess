"""Task #441: the serving router is off by default and routes by the shared rule."""

from __future__ import annotations

import chess
import pytest

from chess_trainer import phase_router as pr


def test_router_is_off_by_default(monkeypatch):
    monkeypatch.delenv(pr.ROUTER_FLAG, raising=False)
    assert pr.router_enabled() is False
    assert pr.serving_spec() is None


def test_parse_spec_roundtrip():
    spec = pr.parse_spec("opening=A,middlegame=B,endgame=C,fallback=G")
    assert spec.fallback == "G"
    assert spec.target("opening") == "A"
    assert spec.target("endgame") == "C"
    assert pr.parse_spec(spec.encode()) == spec


def test_partial_spec_falls_back_to_the_generalist():
    spec = pr.parse_spec("endgame=C,fallback=G")
    assert spec.target("endgame") == "C"
    assert spec.target("opening") == "G"
    assert spec.target("middlegame") == "G"
    assert spec.distinct_targets() == ["G", "C"]


def test_spec_without_fallback_is_rejected():
    with pytest.raises(ValueError, match="fallback"):
        pr.parse_spec("opening=A,endgame=C")


def test_spec_with_unknown_phase_is_rejected():
    with pytest.raises(ValueError, match="unknown router spec key"):
        pr.parse_spec("lategame=A,fallback=G")


def test_route_uses_the_shared_phase_rule():
    spec = pr.parse_spec("opening=A,middlegame=B,endgame=C,fallback=G")
    assert pr.route(chess.Board(), spec) == ("opening", "A")
    assert pr.route(chess.Board("8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 40"),
                    spec) == ("endgame", "C")
    late = chess.Board(chess.STARTING_FEN.replace(" 0 1", " 0 30"))
    assert pr.route(late, spec) == ("middlegame", "B")


def test_serving_spec_reads_env_ids(monkeypatch):
    monkeypatch.setenv(pr.ROUTER_FLAG, "1")
    monkeypatch.setenv("ENGINE_PHASE_CKPT_OPENING", "op-1")
    monkeypatch.setenv("ENGINE_PHASE_CKPT_ENDGAME", "eg-1")
    monkeypatch.setenv("ENGINE_PHASE_CKPT_FALLBACK", "gen-1")
    spec = pr.serving_spec()
    assert spec is not None
    assert spec.targets() == {"opening": "op-1", "middlegame": "gen-1",
                              "endgame": "eg-1"}


def test_serving_spec_refuses_a_no_op_router(monkeypatch):
    """Every phase pointing at the same checkpoint is not routing."""
    monkeypatch.setenv(pr.ROUTER_FLAG, "1")
    for p in pr.PHASES:
        monkeypatch.setenv(f"ENGINE_PHASE_CKPT_{p.upper()}", "same")
    monkeypatch.setenv("ENGINE_PHASE_CKPT_FALLBACK", "same")
    assert pr.serving_spec() is None


def test_serving_spec_from_registry(monkeypatch):
    monkeypatch.setenv(pr.ROUTER_FLAG, "1")
    for p in pr.PHASES:
        monkeypatch.delenv(f"ENGINE_PHASE_CKPT_{p.upper()}", raising=False)
    monkeypatch.delenv("ENGINE_PHASE_CKPT_FALLBACK", raising=False)
    entries = [
        {"id": "op-old", "created": "2026-01-01",
         "metrics": {"phase_specialist": {"phase": "opening", "campaign": "c"}}},
        {"id": "op-new", "created": "2026-02-01",
         "metrics": {"phase_specialist": {"phase": "opening", "campaign": "c"}}},
        {"id": "eg-1", "created": "2026-02-01",
         "metrics": {"phase_specialist": {"phase": "endgame", "campaign": "c"}}},
        {"id": "gen-1", "created": "2026-02-01",
         "metrics": {"phase_specialist": {"phase": "general", "campaign": "c"}}},
        {"id": "unrelated", "created": "2026-03-01", "metrics": {}},
    ]
    monkeypatch.setattr("chess_trainer.checkpoints.list_checkpoints",
                        lambda *a, **k: entries)
    spec = pr.serving_spec()
    assert spec is not None
    assert spec.fallback == "gen-1"
    assert spec.target("opening") == "op-new"      # newest wins
    assert spec.target("middlegame") == "gen-1"    # unspecialised -> fallback


def test_registry_spec_without_a_generalist_is_none(monkeypatch):
    monkeypatch.setenv(pr.ROUTER_FLAG, "1")
    for p in pr.PHASES:
        monkeypatch.delenv(f"ENGINE_PHASE_CKPT_{p.upper()}", raising=False)
    monkeypatch.delenv("ENGINE_PHASE_CKPT_FALLBACK", raising=False)
    monkeypatch.setattr(
        "chess_trainer.checkpoints.list_checkpoints",
        lambda *a, **k: [{"id": "eg-1", "created": "2026-02-01",
                          "metrics": {"phase_specialist": {"phase": "endgame"}}}])
    assert pr.serving_spec() is None


def test_routed_clients_build_one_client_per_distinct_target(monkeypatch):
    spec = pr.parse_spec("opening=A,middlegame=G,endgame=C,fallback=G")
    built: list[str] = []

    class FakeClient:
        def __init__(self, path):
            self.path = path

        def get_tokenizer(self):
            return f"tok:{self.path}"

    def fake_make_client(path):
        built.append(path)
        return FakeClient(path)

    monkeypatch.setattr("chess_trainer.elo_ladder._make_client", fake_make_client)
    monkeypatch.setattr("chess_trainer.checkpoints.get_checkpoint",
                        lambda cid: {"id": cid, "sampler_path": f"tinker://{cid}"})
    routed = pr.RoutedClients(spec)
    routed.warm()
    assert sorted(built) == ["tinker://A", "tinker://C", "tinker://G"]

    _, tok, phase, target = routed.for_board(chess.Board())
    assert (phase, target, tok) == ("opening", "A", "tok:tinker://A")
    routed.for_board(chess.Board("8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 40"))
    assert routed.route_counts["opening"] == 1
    assert routed.route_counts["endgame"] == 1
    # No client was rebuilt by dispatch.
    assert len(built) == 3
    assert routed.routing_metrics()["share_by_phase"]["opening"] == 0.5


def test_routed_clients_reject_an_unknown_id(monkeypatch):
    monkeypatch.setattr("chess_trainer.checkpoints.get_checkpoint", lambda cid: None)
    routed = pr.RoutedClients(pr.parse_spec("fallback=nope,endgame=x"))
    with pytest.raises(SystemExit, match="not found"):
        routed.warm()


def test_server_routing_disabled_by_default(monkeypatch):
    """The off-by-default serving path must not raise (regression: a rebase
    once dropped the module-level ``_PHASE_ROUTER`` state, so every unpinned
    move NameError'd even with routing off)."""
    from chess_trainer.webapp import server

    monkeypatch.delenv("ENGINE_PHASE_ROUTER", raising=False)
    monkeypatch.setattr(server, "_PHASE_ROUTER", {"resolved": False, "spec": None})
    assert server._phase_router_spec() is None
    # Unpinned request: no routing, no phase, and above all no exception.
    assert server._route_checkpoint(chess.Board(), None) == (None, None)
    # A pinned id always wins without consulting the router.
    assert server._route_checkpoint(chess.Board(), "pinned-id") == ("pinned-id", None)
