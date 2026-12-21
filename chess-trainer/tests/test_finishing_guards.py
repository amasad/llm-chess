"""Finishing guards (task #386): the shipped picker must convert won games.

The Lichess audit (94 games, Stockfish depth 12 on all 3,802 of our moves)
found the engine reached a winning position in 75 games and won 57% of them:
mate-in-one was available 59 times and played 26 times, a won game was
stalemated, and positions with a forced mate were repeated away. These tests
pin the one-ply serving-side safety net that answers those facts -- mate
delivery, mate avoidance, the widened "clearly winning" test, and the
experimental hang filter -- over the model's *own* scored legal moves.
"""

from __future__ import annotations

import json
import os

import chess
import pytest

from chess_trainer.evaluate import (
    GUARD_ARMS,
    apply_guard_arm,
    finishing_guard_keep,
    finishing_guard_label,
    finishing_guard_report,
    find_mate_in_one,
    material_balance,
    _move_gives_draw,
    _move_hangs_piece,
    _move_is_mate,
    _opponent_reply_count,
    winning_for_side_to_move,
)
from chess_trainer.lichess_bot import _winning_now

from tests.test_draw_guard import _drawn_game_board


# --- step 1: mate delivery ---------------------------------------------------
def test_mate_in_one_is_found_and_played():
    # Back-rank mate available at level material: Ra8#.
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    assert find_mate_in_one(board) == chess.Move.from_uci("a1a8")
    candidates = [m.uci() for m in board.legal_moves]
    keep = finishing_guard_keep(board, candidates)
    assert keep is not None
    assert [candidates[i] for i in keep] == ["a1a8"]


def test_mate_delivery_beats_a_drawing_alternative():
    # The audit's worst case: a forced mate on the board *and* a draw
    # available (50-move clock at 99, so any quiet move lets black claim).
    # Mate must win the ranking outright, whatever the model scored highest.
    board = chess.Board("7k/8/6K1/8/8/8/8/1Q6 w - - 99 80")
    mate, quiet = "b1b8", "b1a1"
    assert _move_is_mate(board, chess.Move.from_uci(mate))
    assert _move_gives_draw(board, chess.Move.from_uci(quiet))
    candidates = [quiet, mate]
    keep = finishing_guard_keep(board, candidates)
    assert keep is not None
    assert [candidates[i] for i in keep] == [mate]


def test_the_real_repetition_position_still_avoids_the_draw():
    # End to end through the composed guards, on the game that motivated the
    # draw guard: 36.Qf5+ (c8f5) claimed threefold while up Q+R+N.
    board = _drawn_game_board()
    candidates = [m.uci() for m in board.legal_moves]
    keep = finishing_guard_keep(board, candidates)
    assert keep is not None
    assert "c8f5" not in [candidates[i] for i in keep]


def test_every_candidate_mates_leaves_the_ranking_alone():
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    assert finishing_guard_keep(board, ["a1a8"]) is None


# --- step 1: mate avoidance --------------------------------------------------
def test_moves_that_allow_mate_in_one_are_dropped():
    # Rh1-h2?? allows Ra1#; g3 gives the king luft and does not.
    board = chess.Board("r5k1/5ppp/8/8/8/8/5PP1/6KR w - - 0 1")
    assert find_mate_in_one(board) is None
    candidates = ["g2g3", "h1h2"]
    keep = finishing_guard_keep(board, candidates)
    assert keep is not None
    assert [candidates[i] for i in keep] == ["g2g3"]


def test_mate_avoidance_steps_aside_when_every_move_allows_mate():
    board = chess.Board("r5k1/5ppp/8/8/8/8/5PP1/6KR w - - 0 1")
    assert finishing_guard_keep(board, ["h1h2"]) is None


def test_mate_guard_env_toggle(monkeypatch):
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    candidates = [m.uci() for m in board.legal_moves]
    monkeypatch.setenv("ENGINE_MATE_GUARD", "0")
    # Mate delivery is off; the draw stage is all that is left and nothing
    # here draws, so the ranking is untouched.
    assert finishing_guard_keep(board, candidates) is None


def test_quiet_position_is_untouched():
    # The guards must be invisible in ordinary play: no stage narrows the set,
    # so the argmax ranks exactly what it would have without them.
    board = chess.Board()
    assert finishing_guard_keep(board, [m.uci() for m in board.legal_moves]) is None


# --- step 2: the widened winning test ---------------------------------------
def test_forced_mate_counts_as_winning_at_level_material():
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    winning, reason = winning_for_side_to_move(board)
    assert winning and "mate" in reason


def test_confined_opponent_counts_as_winning_below_the_material_gate(monkeypatch):
    # Black has two legal replies (Kh7, h4-h3). No mate is available, and the
    # material gate is pushed out of reach, so only the mating-attack term of
    # the test can fire.
    board = chess.Board("7k/5K2/8/8/7p/8/8/1R6 w - - 0 1")
    monkeypatch.setenv("ENGINE_DRAW_GUARD_MATERIAL", "100")
    assert find_mate_in_one(board) is None
    assert _opponent_reply_count(board) == 2
    winning, reason = winning_for_side_to_move(board)
    assert winning and "mating attack" in reason
    monkeypatch.setenv("ENGINE_DRAW_GUARD_CONFINE", "0")
    # Isolate the confine term from the #542 terms (R vs p is +4 material,
    # which the soft-material term would happily call "ahead").
    monkeypatch.setenv("ENGINE_DRAW_GUARD_SOFT_MATERIAL", "off")
    monkeypatch.setenv("ENGINE_DRAW_GUARD_PAWN_RACE", "0")
    assert winning_for_side_to_move(board) == (False, "")


def test_material_gate_still_fires():
    board = chess.Board("3r3k/1p6/8/8/8/8/1Q3PPP/6K1 w - - 0 1")
    assert material_balance(board) >= 4
    winning, reason = winning_for_side_to_move(board)
    assert winning and "material" in reason


def test_not_winning_in_a_normal_position():
    assert winning_for_side_to_move(chess.Board()) == (False, "")


# --- task #542: the repetition-averse terms ----------------------------------
def test_ahead_on_material_counts_as_winning():
    # A pawn up, nothing else special: the audited repetition draws from
    # >= +300cp all happened at -1..+2 material, far below the +4 gate.
    board = chess.Board("6k1/5pp1/7p/8/8/6PP/5PP1/6K1 w - - 0 1")
    assert 1 <= material_balance(board) < 4
    winning, reason = winning_for_side_to_move(board)
    assert winning and "ahead on material" in reason


def test_soft_material_term_can_be_disabled(monkeypatch):
    board = chess.Board("6k1/5pp1/7p/8/8/6PP/5PP1/6K1 w - - 0 1")
    monkeypatch.setenv("ENGINE_DRAW_GUARD_SOFT_MATERIAL", "off")
    assert winning_for_side_to_move(board) == (False, "")


def test_level_material_is_not_winning_by_default():
    # The default soft threshold is 1: dead-level positions keep their right
    # to a draw (a repetition can be the correct result at equality).
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1")
    assert material_balance(board) == 0
    assert winning_for_side_to_move(board) == (False, "")


def test_pawn_race_counts_as_winning_when_material_says_behind(monkeypatch):
    # The position-101 shape: nominally a pawn down, but our passer is on the
    # 7th rank with nothing comparable for the opponent.
    monkeypatch.setenv("ENGINE_DRAW_GUARD_SOFT_MATERIAL", "off")
    board = chess.Board("6k1/2P5/5pp1/8/8/8/8/6K1 w - - 0 1")
    assert material_balance(board) == -1
    winning, reason = winning_for_side_to_move(board)
    assert winning and "pawn race" in reason
    monkeypatch.setenv("ENGINE_DRAW_GUARD_PAWN_RACE", "0")
    assert winning_for_side_to_move(board) == (False, "")


def test_pawn_race_needs_a_two_rank_edge(monkeypatch):
    # Both sides have a passer on the 7th: a dead race is not "won".
    monkeypatch.setenv("ENGINE_DRAW_GUARD_SOFT_MATERIAL", "off")
    board = chess.Board("6k1/2P5/8/8/8/8/2p5/6K1 w - - 0 1")
    assert winning_for_side_to_move(board) == (False, "")


def test_pawn_race_does_not_fire_when_clearly_behind(monkeypatch):
    # A runaway passer does not outweigh a whole piece: the -2 material
    # floor keeps a real drawing resource in a lost position.
    monkeypatch.setenv("ENGINE_DRAW_GUARD_SOFT_MATERIAL", "off")
    board = chess.Board("6k1/2P5/8/8/8/2nn4/8/6K1 w - - 0 1")
    assert material_balance(board) <= -2.0 - 1.0
    assert winning_for_side_to_move(board) == (False, "")


def test_being_in_check_disables_the_confinement_probe():
    board = chess.Board("7k/8/8/8/8/8/8/K5qr w - - 0 1")
    assert board.is_check()
    assert _opponent_reply_count(board) is None
    assert winning_for_side_to_move(board)[0] is False


# --- step 2: the draw stage under a non-material win -------------------------
def test_stalemating_move_is_dropped_while_winning(monkeypatch):
    # The audit's stalemated won game: Qf7 takes the black king's last square
    # without checking; Qf4 keeps the mating attack alive. The material gate
    # is pushed out of reach and the confinement term switched off, so this
    # proves the *forced-mate* signal alone (Qf8# is on the board) drives the
    # draw stage.
    monkeypatch.setenv("ENGINE_DRAW_GUARD_MATERIAL", "100")
    monkeypatch.setenv("ENGINE_DRAW_GUARD_CONFINE", "0")
    board = chess.Board("7k/8/6K1/8/8/8/8/5Q2 w - - 0 1")
    stalemate = chess.Move.from_uci("f1f7")
    board.push(stalemate)
    assert board.is_stalemate()
    board.pop()
    candidates = ["f1f7", "f1f4"]
    keep = finishing_guard_keep(board, candidates)
    assert keep is not None
    assert [candidates[i] for i in keep] == ["f1f4"]


# --- step 4: the experimental hang filter ------------------------------------
_HANG_FEN = "4k3/8/8/2p5/8/8/3Q4/4K3 w - - 0 1"  # Qd4?? drops the queen to c5


def test_hang_filter_is_off_by_default():
    board = chess.Board(_HANG_FEN)
    assert _move_hangs_piece(board, chess.Move.from_uci("d2d4"))
    assert finishing_guard_keep(board, ["d2d4", "d2d3"]) is None


def test_hang_filter_drops_the_hanging_move_when_enabled(monkeypatch):
    monkeypatch.setenv("ENGINE_HANG_GUARD", "1")
    board = chess.Board(_HANG_FEN)
    candidates = ["d2d4", "d2d3"]
    keep = finishing_guard_keep(board, candidates)
    assert keep is not None
    assert [candidates[i] for i in keep] == ["d2d3"]


def test_hang_filter_steps_aside_when_every_candidate_hangs(monkeypatch):
    monkeypatch.setenv("ENGINE_HANG_GUARD", "1")
    board = chess.Board(_HANG_FEN)
    assert finishing_guard_keep(board, ["d2d4"]) is None


def test_hang_filter_exempts_checks(monkeypatch):
    # Qd8+ hangs the queen to the king but is a check: one ply cannot price
    # the compensation, so the filter leaves it in the ranking.
    monkeypatch.setenv("ENGINE_HANG_GUARD", "1")
    board = chess.Board(_HANG_FEN)
    qd8 = chess.Move.from_uci("d2d8")
    assert board.gives_check(qd8) and _move_hangs_piece(board, qd8)
    assert finishing_guard_keep(board, ["d2d8", "d2d3"]) is None


def test_hang_filter_nets_out_an_even_trade():
    # exd5 is met by cxd5: a pawn for a pawn is not a hang.
    board = chess.Board("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1")
    assert not _move_hangs_piece(board, chess.Move.from_uci("e4d5"))


def test_hang_filter_ignores_king_moves():
    board = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    assert not _move_hangs_piece(board, chess.Move.from_uci("e1e2"))


# --- flags, arms and disclosure ----------------------------------------------
def test_guard_arms_pin_every_flag(monkeypatch):
    monkeypatch.setenv("ENGINE_HANG_GUARD", "1")  # stray env from the shell
    apply_guard_arm("baseline")
    report = finishing_guard_report()
    assert report["mate_guard"] is False
    assert report["hang_guard"] is False
    assert report["draw_guard"] is True
    assert report["draw_guard_confine"] == 0  # material-only, pre-#386 policy
    apply_guard_arm("guards")
    assert finishing_guard_report()["mate_guard"] is True
    assert finishing_guard_report()["hang_guard"] is False
    apply_guard_arm("hang")
    assert finishing_guard_report()["hang_guard"] is True
    for name in GUARD_ARMS:
        assert set(GUARD_ARMS[name]) == set(GUARD_ARMS["guards"]), (
            "every arm must pin every flag")


def test_unknown_guard_arm_fails_loudly():
    with pytest.raises(SystemExit):
        apply_guard_arm("no-such-arm")


def test_policy_label_names_the_live_guards(monkeypatch):
    monkeypatch.setenv("ENGINE_MATE_GUARD", "1")
    monkeypatch.setenv("ENGINE_DRAW_GUARD", "1")
    monkeypatch.setenv("ENGINE_HANG_GUARD", "0")
    # The #542 terms are part of the label: the ladder's rung cache keys on
    # it, and a rating earned under a different winning test must never be
    # silently reused.
    monkeypatch.setenv("ENGINE_DRAW_GUARD_SOFT_MATERIAL", "off")
    monkeypatch.setenv("ENGINE_DRAW_GUARD_PAWN_RACE", "0")
    assert finishing_guard_label() == " + finishing guards (mate, draw)"
    monkeypatch.setenv("ENGINE_HANG_GUARD", "1")
    assert finishing_guard_label() == " + finishing guards (mate, draw, hang)"
    monkeypatch.setenv("ENGINE_MATE_GUARD", "0")
    monkeypatch.setenv("ENGINE_DRAW_GUARD", "0")
    monkeypatch.setenv("ENGINE_HANG_GUARD", "0")
    assert finishing_guard_label() == " + finishing guards (none)"


def test_policy_label_names_the_repetition_averse_terms(monkeypatch):
    monkeypatch.setenv("ENGINE_MATE_GUARD", "1")
    monkeypatch.setenv("ENGINE_DRAW_GUARD", "1")
    monkeypatch.setenv("ENGINE_HANG_GUARD", "0")
    monkeypatch.setenv("ENGINE_DRAW_GUARD_SOFT_MATERIAL", "1")
    monkeypatch.setenv("ENGINE_DRAW_GUARD_PAWN_RACE", "1")
    assert finishing_guard_label() == \
        " + finishing guards (mate, draw/soft1/race)"


# --- step 3: the Lichess bridge shares the winning test ----------------------
def test_bridge_draw_offer_test_matches_the_picker():
    won = chess.Board("3r3k/1p6/8/8/8/8/1Q3PPP/6K1 w - - 0 1")
    assert _winning_now(won)[0] is True          # decline the offer
    level = chess.Board("3r3k/8/8/8/8/8/3R4/6K1 w - - 99 80")
    assert _winning_now(level)[0] is False       # accept if claimable


# --- task #545: the replayed audit pins the #542 trade-off -------------------
# docs/research/DRAW_GUARD_REPLAY.json is the committed replay of every
# audited drawn game (evals from the audit cache, no network here): the
# winning test must keep firing on the 4 thrown-away >= +300cp wins and stay
# silent on the 28 draws that RESCUED lost positions -- with the one
# documented exception, position-112 (+1 material but -333cp), the audited cost
# of the soft-material term. If someone turns ENGINE_DRAW_GUARD_SOFT_MATERIAL
# off or loosens the pawn-race floor, one of these assertions fails.
_REPLAY_REPORT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "docs", "research", "DRAW_GUARD_REPLAY.json")
_KNOWN_LOST_FIRE = {"position-112"}  # the documented #542 cost, and only it


@pytest.fixture()
def _default_guard_env(monkeypatch):
    """Run the winning test under the *code defaults* (what ships), not
    whatever guard flags the launching shell happens to export. Clear every
    flag the winning test reads, not just a named arm's set."""
    for flag in (
        "ENGINE_DRAW_GUARD_MATERIAL",
        "ENGINE_DRAW_GUARD_CONFINE",
        "ENGINE_DRAW_GUARD_SOFT_MATERIAL",
        "ENGINE_DRAW_GUARD_PAWN_RACE",
        *GUARD_ARMS["repdraw"],
    ):
        monkeypatch.delenv(flag, raising=False)


def _replay_rows():
    with open(_REPLAY_REPORT, encoding="utf-8") as fh:
        report = json.load(fh)
    rows = report["drawing_plies"]
    assert rows, "replay report has no drawing plies"
    return report, rows


def test_replay_report_summary_matches_its_rows():
    report, rows = _replay_rows()
    cp_bar = report["winning_cp"]
    s = report["summary"]
    winners = [r for r in rows if r["cp"] is not None and r["cp"] >= cp_bar]
    lost = [r for r in rows if r["cp"] is not None and r["cp"] <= -cp_bar]
    assert s["winning_draw_plies"] == len(winners) == 4
    assert s["winning_fired_after"] == sum(r["fires_after"] for r in winners)
    assert s["lost_draw_plies"] == len(lost) == 28
    assert s["lost_fired_after"] == sum(r["fires_after"] for r in lost) == 1


def test_winning_test_still_fires_on_the_audited_thrown_away_wins(
        _default_guard_env):
    report, rows = _replay_rows()
    cp_bar = report["winning_cp"]
    winners = [r for r in rows if r["cp"] is not None and r["cp"] >= cp_bar]
    assert len(winners) == 4
    for r in winners:
        fired, reason = winning_for_side_to_move(chess.Board(r["fen"]))
        assert fired, (
            f"{r['game_id']} ply {r['ply']} (cp {r['cp']:+d}): the winning "
            f"test went silent on an audited thrown-away win -- the #542 "
            f"repetition fix regressed")


def test_winning_test_stays_silent_on_the_lost_position_draws(
        _default_guard_env):
    report, rows = _replay_rows()
    cp_bar = report["winning_cp"]
    lost = [r for r in rows if r["cp"] is not None and r["cp"] <= -cp_bar]
    assert len(lost) == 28
    fired_ids = set()
    for r in lost:
        fired, reason = winning_for_side_to_move(chess.Board(r["fen"]))
        if fired:
            fired_ids.add(r["game_id"])
            assert r["game_id"] in _KNOWN_LOST_FIRE, (
                f"{r['game_id']} ply {r['ply']} (cp {r['cp']:+d}, "
                f"mat {r['material']:+.0f}): the winning test now refuses a "
                f"draw that SAVED a lost position ({reason!r}) -- the guard "
                f"got looser than the audited #542 trade-off")
    # The documented exception must stay exceptional: exactly one game, the
    # one the audit priced in.
    assert fired_ids == _KNOWN_LOST_FIRE


def test_live_winning_test_matches_the_pinned_replay(_default_guard_env):
    # Full ratchet: the committed fires_after column IS the current default
    # behaviour on every audited drawing ply, not just the two cp tails.
    _, rows = _replay_rows()
    for r in rows:
        fired, _ = winning_for_side_to_move(chess.Board(r["fen"]))
        assert fired == r["fires_after"], (
            f"{r['game_id']} ply {r['ply']} (cp {r['cp']!s}): winning test "
            f"now says {fired}, replay pinned {r['fires_after']} -- rerun "
            f"chess_trainer.draw_guard_replay and re-audit the trade-off")


# --- task #400: guard fires are counted, snapshotable, and restorable --------
def test_guard_fire_counts_snapshot_and_restore(capsys):
    from chess_trainer import evaluate as ev

    ev.restore_guard_fire_counts(None)
    assert ev.guard_fire_counts() == {}
    ev._guard_log("draw-guard", "x")
    ev._guard_log("draw-guard", "y")
    ev._guard_log("mate-guard", "z")
    capsys.readouterr()
    snap = ev.guard_fire_counts()
    assert snap == {"draw-guard": 2, "mate-guard": 1}
    # A reaped bench restores the snapshot and keeps counting from there.
    ev.restore_guard_fire_counts(None)
    assert ev.guard_fire_counts() == {}
    ev.restore_guard_fire_counts(snap)
    ev._guard_log("hang-guard", "w")
    capsys.readouterr()
    assert ev.guard_fire_counts() == {
        "draw-guard": 2, "hang-guard": 1, "mate-guard": 1}
    ev.restore_guard_fire_counts(None)  # leave a clean slate for other tests
