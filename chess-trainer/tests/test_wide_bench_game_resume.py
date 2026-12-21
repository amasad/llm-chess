"""Per-game wide-bench resume -- a reboot mid-half must not redo played games.

The whole-half cache (save_bench_half) only lands when a full 50-game half
finishes; a platform restart at game 23/50 used to throw away ~1 hour of
inference. The per-game JSONL cache makes any wide bench reboot-proof at game
granularity, for every mode (plain, rescue, h2h, argmax + divergence stats).
"""

import json
import os
from dataclasses import asdict

from chess_trainer import campaign_resume as cr
from chess_trainer import wide_bench
from chess_trainer.completion_benchmark import GameOutcome
from chess_trainer.evaluate import ArgmaxLegalStats


# ---------------------------------------------------------------------------
# campaign_resume: per-game JSONL cache helpers
# ---------------------------------------------------------------------------
def test_bench_games_roundtrip_keyed_by_name(tmp_path):
    p = str(tmp_path / "g.jsonl")
    assert cr.load_bench_games(p, "river://sess-A/sampler_weights/ck1") == []
    cr.append_bench_game(p, "river://sess-A/sampler_weights/ck1", {"result": "win"})
    cr.append_bench_game(p, "river://sess-A/sampler_weights/ck1", {"result": "loss"})
    # Same weights under a fresh session UUID: still a hit, order preserved.
    games = cr.load_bench_games(p, "river://sess-B/sampler_weights/ck1")
    assert [g["result"] for g in games] == ["win", "loss"]
    # Different checkpoint name: miss.
    assert cr.load_bench_games(p, "river://sess-B/sampler_weights/ck2") == []


def test_bench_games_torn_trailing_line_dropped(tmp_path, capsys):
    p = str(tmp_path / "g.jsonl")
    cr.append_bench_game(p, "x/ck", {"result": "win"})
    cr.append_bench_game(p, "x/ck", {"result": "draw"})
    with open(p, "a") as f:
        f.write('{"result": "lo')  # reboot mid-append
    games = cr.load_bench_games(p, "x/ck")
    assert [g["result"] for g in games] == ["win", "draw"]
    assert "torn trailing" in capsys.readouterr().out


def test_bench_games_corrupt_header_is_miss_and_clear(tmp_path):
    p = str(tmp_path / "g.jsonl")
    with open(p, "w") as f:
        f.write("not json\n")
    assert cr.load_bench_games(p, "x/ck") == []
    cr.clear_bench_games(p)
    assert not os.path.exists(p)
    cr.clear_bench_games(p)  # idempotent


# ---------------------------------------------------------------------------
# _bench_policy: replay cached games, resume at first unplayed game
# ---------------------------------------------------------------------------
class _RS:
    def update(self, **kw):
        pass


def _outcome(i, result="loss"):
    return GameOutcome(result=result, plies=10 + i, forfeit_ply=None,
                       scored_moves=5, blunders=1, severe_blunders=0,
                       model_moves=5, fallback_moves=0)


def _run_half(monkeypatch, tmp_path, games, cache, played, stats=None,
              interrupt_after=None):
    """Drive _bench_policy with a fake game player; record which indices ran."""
    monkeypatch.setenv("BENCH_BLUNDERS", "0")
    monkeypatch.setattr(wide_bench, "stockfish_opponent", lambda e, s: None)

    def fake_play(policy, opponent, model_is_white, max_plies, scorer):
        idx = fake_play.calls
        fake_play.calls += 1
        assert model_is_white == ((idx + fake_play.base) % 2 == 0)
        played.append(idx + fake_play.base)
        if stats is not None:
            stats.plies += 3
            stats.score_calls += 9
        return _outcome(idx + fake_play.base)

    fake_play.calls = 0
    fake_play.base = 0

    def wrapped(policy, opponent, *, model_is_white, max_plies, scorer):
        # Simulated reboot: kill the run BEFORE the (interrupt_after+1)-th
        # game plays, so exactly interrupt_after games landed in the cache.
        if interrupt_after is not None and fake_play.calls >= interrupt_after:
            raise KeyboardInterrupt
        return fake_play(policy, opponent, model_is_white, max_plies, scorer)

    monkeypatch.setattr(wide_bench, "play_completion_game", wrapped)
    # base = games already in cache (replayed, not played)
    fake_play.base = len(cr.load_bench_games(cache, "x/ck"))
    return wide_bench._bench_policy(
        None, None, games, 0, None, _RS(), 0, "greedy",
        game_cache=cache, ckpt="x/ck", argmax_stats=stats)


def test_mid_half_resume_skips_played_games(tmp_path, monkeypatch):
    cache = str(tmp_path / "wb.greedy.json.games.jsonl")
    played1 = []
    try:
        _run_half(monkeypatch, tmp_path, 6, cache, played1, interrupt_after=4)
    except KeyboardInterrupt:
        pass
    assert played1 == [0, 1, 2, 3]  # 4 games landed, then "reboot"
    assert len(cr.load_bench_games(cache, "x/ck")) == 4

    played2 = []
    report = _run_half(monkeypatch, tmp_path, 6, cache, played2)
    assert played2 == [4, 5]  # resumed at first unplayed game, colours aligned
    assert report.games == 6
    assert report.game_plies == [10, 11, 12, 13, 14, 15]
    assert report.losses == 6


def test_argmax_stats_restored_from_snapshot(tmp_path, monkeypatch):
    cache = str(tmp_path / "wb.greedy.json.games.jsonl")
    stats1 = ArgmaxLegalStats()
    played1 = []
    try:
        _run_half(monkeypatch, tmp_path, 5, cache, played1, stats=stats1,
                  interrupt_after=3)
    except KeyboardInterrupt:
        pass
    assert stats1.score_calls == 27  # 3 games * 9

    stats2 = ArgmaxLegalStats()  # fresh object, as after a real reboot
    played2 = []
    _run_half(monkeypatch, tmp_path, 5, cache, played2, stats=stats2)
    assert played2 == [3, 4]
    assert stats2.score_calls == 27 + 2 * 9  # snapshot restored + new games
    assert stats2.plies == 5 * 3


def test_completed_half_replays_fully_without_playing(tmp_path, monkeypatch):
    cache = str(tmp_path / "wb.greedy.json.games.jsonl")
    for i in range(3):
        cr.append_bench_game(cache, "x/ck", asdict(_outcome(i)))
    played = []
    report = _run_half(monkeypatch, tmp_path, 3, cache, played)
    assert played == []
    assert report.games == 3


def test_outcome_record_roundtrip_ignores_extras():
    out = _outcome(0)
    rec = asdict(out)
    rec["argmax_stats"] = {"plies": 3}
    rec = json.loads(json.dumps(rec))
    assert wide_bench._outcome_from_record(rec) == out
