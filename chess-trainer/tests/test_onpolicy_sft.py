"""Unit tests for the on-policy SFT campaign (task #375) -- the pure logic:
FEN keying/dedup, Lichess SAN replay extraction, self-play harvesting with a
stub policy, fixed-budget corpus assembly, label legality, and the verdict
rule. No network, no Tinker, no Stockfish."""

import json

import chess
import pytest

from chess_trainer import onpolicy_sft_run as osp


def test_fen_key_counter_blind():
    a = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    b = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 7 42"
    assert osp.fen_key(a) == osp.fen_key(b)
    c = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"
    assert osp.fen_key(a) != osp.fen_key(c)


def test_positions_from_san_our_turns_only():
    fens = osp.positions_from_san("e4 e5 Nf3 Nc6", "black")
    # black to move after e4 and after Nf3
    assert len(fens) == 2
    assert all(f.split()[1] == "b" for f in fens)
    fens_w = osp.positions_from_san("e4 e5 Nf3 Nc6", "white")
    assert len(fens_w) == 2
    assert all(f.split()[1] == "w" for f in fens_w)


def test_positions_from_san_corrupt_tail_keeps_prefix():
    fens = osp.positions_from_san("e4 e5 Zz9", "white")
    assert len(fens) == 2  # start + after e5; corrupt move stops the replay


def test_selfplay_game_records_every_ply_and_stays_legal():
    played = []

    def policy(board):
        mv = next(iter(board.legal_moves))
        played.append(mv)
        return mv

    recs = osp.selfplay_game(policy, game_idx=7, max_plies=10)
    assert len(recs) == 10 == len(played)
    assert recs[0]["fen"] == chess.STARTING_FEN
    assert [r["ply"] for r in recs] == list(range(10))
    assert all(r["source"] == "selfplay" and r["game"] == 7 for r in recs)
    # each recorded fen is the position BEFORE the recorded ply's move
    b = chess.Board()
    for r, mv in zip(recs, played):
        assert r["fen"] == b.fen()
        b.push(mv)


def test_build_arm_corpora_fixed_budget(monkeypatch):
    monkeypatch.setattr(osp, "TOTAL", 100)
    monkeypatch.setattr(osp, "UPWEIGHT", 2)
    terse = [json.dumps({"t": i}) for i in range(100)]
    slice_lines = [json.dumps({"s": i}) for i in range(10)]
    cot = [json.dumps({"c": i}) for i in range(8)]
    corpora = osp.build_arm_corpora(slice_lines, terse, cot)
    assert len(corpora["ctl"]) == len(corpora["onp"]) == 100
    # ctl: 92 terse + 8 cot; onp: 72 terse + 20 slice(x2) + 8 cot
    assert sum(1 for l in corpora["ctl"] if '"t"' in l) == 92
    assert sum(1 for l in corpora["onp"] if '"t"' in l) == 72
    assert sum(1 for l in corpora["onp"] if '"s"' in l) == 20
    assert sum(1 for l in corpora["ctl"] if '"c"' in l) == 8
    assert sum(1 for l in corpora["onp"] if '"c"' in l) == 8
    # onp's terse rows are a prefix of ctl's (single-variable A/B)
    tc = [l for l in corpora["ctl"] if '"t"' in l]
    to = [l for l in corpora["onp"] if '"t"' in l]
    assert set(to) < set(tc)


def test_build_arm_corpora_refuses_oversized_slice(monkeypatch):
    monkeypatch.setattr(osp, "TOTAL", 100)
    monkeypatch.setattr(osp, "UPWEIGHT", 1)
    with pytest.raises(AssertionError):
        osp.build_arm_corpora([json.dumps({"s": i}) for i in range(60)],
                              [json.dumps({"t": i}) for i in range(100)], [])


class _FakeResult:
    def __init__(self, move):
        self.move = move


class _FakeEngine:
    def __init__(self, move_for):
        self._move_for = move_for
        self.games = []

    def play(self, board, limit, game=None):
        self.games.append(game)
        return _FakeResult(self._move_for(board))


def test_label_positions_legal_labels_and_fresh_game():
    eng = _FakeEngine(lambda b: next(iter(b.legal_moves)))
    fens = [chess.STARTING_FEN,
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"]
    rows = [json.loads(r) for r in osp.label_positions(fens, eng)]
    assert len(rows) == 2
    for row, fen in zip(rows, fens):
        b = chess.Board(fen)
        assert chess.Move.from_uci(row["best_move"]) in b.legal_moves
        assert row["fen"] == fen
        assert row["best_move"] in row["completion"]
    # fresh-game sentinel per call, all distinct (ucinewgame each analyse)
    assert len(eng.games) == 2 and eng.games[0] is not eng.games[1]


def test_label_positions_skips_terminal_and_illegal():
    mate = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
    eng = _FakeEngine(lambda b: chess.Move.from_uci("a1a8"))  # illegal
    assert osp.label_positions([mate, chess.STARTING_FEN], eng) == []


def test_verdict_rule():
    def deltas(gm=0.0, gc=0.0, sm=0.0, sc=0.0):
        return {"greedy": {"match_score": gm, "completion_rate": gc},
                "sampled": {"match_score": sm, "completion_rate": sc}}

    v, _, w = osp.verdict_from_deltas(deltas(sm=0.2), 0.1)
    assert (v, w) == ("WIN", "onp")
    v, _, w = osp.verdict_from_deltas(deltas(gc=-0.2), 0.1)
    assert (v, w) == ("REGRESS", "ctl")
    v, _, w = osp.verdict_from_deltas(deltas(sm=0.2, gc=-0.2), 0.1)
    assert (v, w) == ("MIXED", None)
    v, _, w = osp.verdict_from_deltas(deltas(sm=0.1, gc=0.05), 0.1)
    assert (v, w) == ("NEUTRAL", None)


def test_extract_fen_from_line():
    row = json.dumps({"prompt": "x", "fen": "8/8/8/8/8/8/8/K6k w - - 0 1"})
    assert osp._extract_fen_from_line(row) == "8/8/8/8/8/8/8/K6k w - - 0 1"
    # fallback path (different key spacing)
    row2 = json.dumps({"fen": "8/8/8/8/8/8/8/K6k b - - 0 1"},
                      separators=(",", ":"))
    assert osp._extract_fen_from_line(row2) == "8/8/8/8/8/8/8/K6k b - - 0 1"
