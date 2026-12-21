"""Task #441: the phase-pool builder -- the piece the whole campaign rests on.

If the pools are mislabelled or short, the four arms differ in more than the
one variable the experiment is meant to isolate, and every downstream number
is meaningless. These tests pin the two ways that can happen quietly.
"""

from __future__ import annotations

import json

import chess
import pytest

from chess_trainer import game_phase
from chess_trainer import phasespec_run as ps
from chess_trainer import public_data_pipeline as general
from chess_trainer.run_status import RunStatus


class _NullStatus:
    def update(self, *a, **k):
        pass


def _cache_rows(n: int) -> list[str]:
    """A synthetic general-cache tail: alternating full-material, mid and
    bare-king positions so all three phases are reachable."""
    fens = [
        chess.STARTING_FEN,                                  # opening-ish
        "r2q1rk1/pp2ppbp/2np1np1/8/2B1P3/2N2N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
        "8/5pk1/6p1/8/8/6P1/5PK1/8 w - - 0 1",               # endgame
    ]
    rows = []
    for i in range(n):
        fen = fens[i % len(fens)]
        board = chess.Board(fen)
        # Vary the position slightly so resample_counters (seeded on the board
        # fields) does not hand every row the same clock.
        if i % len(fens) == 0 and i % 6 == 3:
            board.push_uci("e2e4")
            fen = board.fen()
        rows.append(json.dumps({
            "prompt": f"p{i}", "completion": "e2e4",
            "best_move": "e2e4", "fen": fen,
        }))
    return rows


@pytest.fixture
def tiny_campaign(tmp_path, monkeypatch):
    """Point every phasespec path at a tmp dir and shrink the budget."""
    art = tmp_path / "artifacts"
    art.mkdir()
    monkeypatch.setattr(ps, "ART", str(art))
    monkeypatch.setattr(ps, "ARM_ROWS", 4)
    monkeypatch.setattr(ps, "MAX_SCAN", 10_000)
    monkeypatch.setattr(ps, "GEN_OFFSET", 0)
    monkeypatch.setattr(ps, "CAMPAIGN_PATH", str(tmp_path / "campaign.json"))
    monkeypatch.setattr(ps, "POOL_PATH",
                        {p: str(art / f"pool_{p}.jsonl") for p in game_phase.PHASES})
    monkeypatch.setattr("chess_trainer.dataset_registry.pull", lambda *a, **k: False)
    monkeypatch.setattr("chess_trainer.dataset_registry.push", lambda *a, **k: True)
    cache = tmp_path / "cache.jsonl"
    cache.write_text("\n".join(_cache_rows(600)) + "\n")
    monkeypatch.setattr(ps, "_general_cache_path", lambda: str(cache))
    return tmp_path


def test_pools_are_labelled_by_the_shared_rule(tiny_campaign):
    report = ps._build_pools(_NullStatus())
    assert report["rows_per_pool"] == 4
    assert report["scan_end_row"] == report["scanned_rows"]
    for phase in game_phase.PHASES:
        rows = [json.loads(l) for l in open(ps.POOL_PATH[phase]) if l.strip()]
        assert len(rows) == 4, phase
        # Every row in a pool must label as that pool's phase under the SAME
        # function the serving router calls -- including the counters it was
        # written with, not the corpus's normalised ones.
        for r in rows:
            assert game_phase.phase_of_fen(r["fen"]) == phase, (phase, r["fen"])


def test_pools_are_disjoint_across_phases(tiny_campaign):
    """A position has exactly one phase, so no FEN may appear in two pools.
    (Within a pool a FEN can repeat -- the corpus itself repeats positions.)"""
    ps._build_pools(_NullStatus())
    owner: dict[str, str] = {}
    for phase in game_phase.PHASES:
        for line in open(ps.POOL_PATH[phase]):
            if not line.strip():
                continue
            fen = json.loads(line)["fen"]
            assert owner.setdefault(fen, phase) == phase, (fen, owner[fen], phase)


def test_pool_labels_use_resampled_counters_not_the_corpus_zeros(tiny_campaign):
    """The corpus normalises counters to '0 1'. If the builder labelled the raw
    FEN, positions would be bucketed by a clock that is always ply 0 and the
    later-phase arms would be starved -- silently. The stored row must carry
    the very counters its label was computed from."""
    ps._build_pools(_NullStatus())
    resampled = 0
    for phase in game_phase.PHASES:
        for line in open(ps.POOL_PATH[phase]):
            if not line.strip():
                continue
            fen = json.loads(line)["fen"]
            # resample_counters is deterministic per board, so re-running it
            # on a stored row is a fixed point iff the row was written from it.
            assert general.resample_counters(fen) == fen, fen
            if fen.rsplit(" ", 2)[-2:] != ["0", "1"]:
                resampled += 1
    assert resampled, "no row carries resampled counters"


def test_a_short_pool_is_refused_not_silently_shrunk(tiny_campaign, monkeypatch):
    monkeypatch.setattr(ps, "ARM_ROWS", 100_000)
    with pytest.raises(SystemExit, match="Pool scan exhausted"):
        ps._build_pools(_NullStatus())
    # And it left no half-written pool behind for a later run to trust.
    for phase in game_phase.PHASES:
        assert not __import__("os").path.exists(ps.POOL_PATH[phase] + ".tmp")


def test_build_refuses_when_counter_resampling_is_off(tiny_campaign, monkeypatch):
    monkeypatch.setenv("PUBLIC_REALISTIC_COUNTERS", "0")
    with pytest.raises(SystemExit, match="phase rule reads ply"):
        ps._build_pools(_NullStatus())


def test_generalist_corpus_is_the_union_of_the_specialist_pools(
        tiny_campaign, monkeypatch):
    ps._build_pools(_NullStatus())
    arms = [(a, p, ph, ps.ARM_ROWS if ph else ps.ARM_ROWS * 3,
             str(tiny_campaign / f"{a}.jsonl"))
            for a, p, ph in [*ps.SPECIALISTS, ps.GEN_ARM]]
    monkeypatch.setattr(ps, "ARMS", arms)
    monkeypatch.setattr(ps, "GEN_ROWS", ps.ARM_ROWS * 3)
    monkeypatch.setattr("chess_trainer.cot_blend.blend_cot_slice",
                        lambda path, **k: {"cot_fraction": 0.08})

    report = ps._build_corpora(_NullStatus())
    assert report["rows_generalist"] == ps.ARM_ROWS * 3

    def _fens(path):
        return sorted(json.loads(l)["fen"] for l in open(path) if l.strip())

    union = sorted(f for _, _, ph, _, c in arms if ph for f in _fens(c))
    gen = _fens(next(c for _, _, ph, _, c in arms if ph is None))
    assert gen == union


# --------------------------------------------------------------------------- #
# Resumable trainer deaths. A four-arm, ~11.7k-step campaign will lose a Tinker
# session at some point; what matters is that it costs minutes, not the arm.
# --------------------------------------------------------------------------- #
def _arm_env(tmp_path, monkeypatch, returncodes):
    """Run ``_train_arm`` against a stub trainer that returns ``returncodes``
    in order, writing a finished status file on its successful exit."""
    monkeypatch.setattr(ps, "ART", str(tmp_path))
    monkeypatch.setattr(ps, "RUN_ID", "t")
    monkeypatch.setattr(ps, "BATCH", 8)
    monkeypatch.setattr(ps.checkpoints, "list_checkpoints", lambda **k: [])
    monkeypatch.setattr(ps.time, "sleep", lambda s: None)
    status_path = tmp_path / "phasespec_op_sft_status.json"
    calls: list[dict] = []

    class _Proc:
        def __init__(self, rc):
            self.returncode = rc

    def _run(cmd, env=None, **k):
        calls.append(env or {})
        rc = returncodes[len(calls) - 1]
        if rc == 0:
            status_path.write_text(json.dumps({
                "done": True, "checkpoint_id": "phop_x", "sampler_path": "tinker://s",
            }))
        return _Proc(rc)

    monkeypatch.setattr(ps.subprocess, "run", _run)
    return calls


def test_a_wedged_trainer_is_resumed_not_treated_as_failure(tmp_path, monkeypatch):
    calls = _arm_env(tmp_path, monkeypatch, [ps.sft_train.WEDGE_EXIT, -9, 0])
    status = ps._train_arm("op", "phop_", "corpus.jsonl", 10, 0, 10, _NullStatus())
    assert status["checkpoint_id"] == "phop_x"
    assert len(calls) == 3, "both a wedge exit and a signal death must resume"


def test_each_arm_checkpoints_often_enough_to_resume(tmp_path, monkeypatch):
    calls = _arm_env(tmp_path, monkeypatch, [0])
    ps._train_arm("op", "phop_", "corpus.jsonl", 10, 0, 10, _NullStatus())
    # Without a mid-run cadence a resumable death still costs the whole arm.
    assert int(calls[0]["SFT_CHECKPOINT_EVERY"]) > 0


def test_a_real_trainer_failure_still_stops_the_campaign(tmp_path, monkeypatch):
    calls = _arm_env(tmp_path, monkeypatch, [1, 0])
    with pytest.raises(SystemExit, match="exited with 1"):
        ps._train_arm("op", "phop_", "corpus.jsonl", 10, 0, 10, _NullStatus())
    assert len(calls) == 1, "a real failure must not be retried"
