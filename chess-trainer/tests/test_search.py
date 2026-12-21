"""Two-ply self-search (task #439): the value rule, the budget, the fallback,
and -- the part that must never regress -- the finishing guards still deciding
the root before search ever ranks anything.

Everything here is offline: the pure functions take a score vector, and the
one end-to-end test drives ``constrained_terse_argmax`` with a fake Tinker
client that decodes the move out of the teacher-forced prompt, so a single
fake answers *any* position (root and child alike).
"""

from __future__ import annotations

import math

import chess
import pytest

from chess_trainer import chess_core, evaluate, move_cost, search


# --------------------------------------------------------------------------- #
# Threat terms
# --------------------------------------------------------------------------- #
def test_forced_reply_is_not_a_threat():
    # One legal reply: the opponent expressed no preference, so there is no
    # information -- every variant must read zero, or search would flee checks.
    terms = search.threat_terms([-0.3], replies=4, gives_check=True)
    assert set(terms) == set(search.THREAT_VARIANTS)
    assert all(v == 0.0 for v in terms.values())


def test_sharper_opponent_reply_reads_as_a_bigger_threat():
    flat = search.threat_terms([-1.0, -1.1, -1.2, -1.3],
                               replies=4, gives_check=False)
    sharp = search.threat_terms([-0.1, -4.0, -4.5, -5.0],
                                replies=4, gives_check=False)
    for variant in ("margin_top2", "margin_topj", "peak", "neg_entropy"):
        assert sharp[variant] > flat[variant], variant


def test_check_exempt_variant_zeroes_out_on_checks():
    scores = [-0.1, -4.0, -4.5]
    plain = search.threat_terms(scores, replies=4, gives_check=False)
    checking = search.threat_terms(scores, replies=4, gives_check=True)
    assert plain["margin_top2_check_exempt"] == pytest.approx(3.9)
    assert checking["margin_top2_check_exempt"] == 0.0
    # ... and only that variant changes.
    assert checking["margin_top2"] == plain["margin_top2"]


def test_recapture_exempt_discounts_the_forced_recapture():
    # Candidate captured on d5; the opponent's shout is the recapture c6xd5.
    # Sharpness that comes from the recapture is not danger: with it excluded
    # the remaining replies are flat, so the exempt variant reads ~0 while
    # every other margin variant reads the full 3.9 nats.
    scores = [-0.1, -4.0, -4.1]
    ucis = ["c6d5", "g8f6", "e7e6"]
    terms = search.threat_terms(scores, replies=4, gives_check=False,
                                reply_ucis=ucis,
                                recapture_square=chess.parse_square("d5"))
    assert terms["margin_top2"] == pytest.approx(3.9)
    assert terms["margin_top2_recapture_exempt"] == pytest.approx(0.1)


def test_recapture_exempt_still_sees_a_real_threat():
    # The recapture exists but a *different* reply stands clear of the rest:
    # excluding the recapture must not excuse that.
    scores = [-0.1, -0.3, -4.0]
    ucis = ["c6d5", "d8h4", "e7e6"]   # d8h4 is the real threat
    terms = search.threat_terms(scores, replies=4, gives_check=False,
                                reply_ucis=ucis,
                                recapture_square=chess.parse_square("d5"))
    assert terms["margin_top2_recapture_exempt"] == pytest.approx(3.7)


def test_recapture_exempt_is_plain_top2_for_non_captures():
    scores = [-0.1, -4.0, -4.5]
    ucis = ["e7e5", "g8f6", "b8c6"]
    terms = search.threat_terms(scores, replies=4, gives_check=False,
                                reply_ucis=ucis, recapture_square=None)
    assert (terms["margin_top2_recapture_exempt"]
            == terms["margin_top2"] == pytest.approx(3.9))


def test_recapture_exempt_zeroes_when_only_recaptures_remain():
    terms = search.threat_terms([-0.1, -4.0], replies=4, gives_check=False,
                                reply_ucis=["c6d5", "e6d5"],
                                recapture_square=chess.parse_square("d5"))
    assert terms["margin_top2_recapture_exempt"] == 0.0
    assert terms["margin_top2"] == pytest.approx(3.9)


def test_expand_candidate_wires_the_recapture_square():
    # 1.e4 d5 2.exd5: black's sharpest reply is the recapture Qxd5. The plain
    # margin reads it as a threat; the recapture-exempt variant discounts it.
    board = chess.Board()
    for u in ("e2e4", "d7d5"):
        board.push_uci(u)

    after = board.copy()
    after.push_uci("e4d5")
    reply_scores = {u: -5.0 for u in chess_core.legal_moves_sorted(after)}
    reply_scores["d8d5"] = -0.1        # the recapture, near-forced
    table = {after.fen(): reply_scores}

    def scorer(b):
        ucis = chess_core.legal_moves_sorted(b)
        by = table.get(b.fen(), {})
        return ucis, [by.get(u, -5.0) for u in ucis]

    exp = search.expand_candidate(board, "e4d5", 0, -0.5, scorer, replies=4)
    assert exp.threats["margin_top2"] == pytest.approx(4.9)
    assert exp.threats["margin_top2_recapture_exempt"] == pytest.approx(0.0)


def test_peak_and_entropy_are_bounded():
    terms = search.threat_terms([-1.0, -1.0, -1.0], replies=3,
                                gives_check=False)
    assert terms["peak"] == pytest.approx(1 / 3)
    assert terms["neg_entropy"] == pytest.approx(0.0)  # perfectly flat
    assert terms["margin_top2"] == 0.0


# --------------------------------------------------------------------------- #
# The value rule
# --------------------------------------------------------------------------- #
def _exp(uci, index, root_score, threat, **kw):
    e = search.Expansion(uci=uci, index=index, root_score=root_score)
    e.threats = {v: threat for v in search.THREAT_VARIANTS}
    e.n_replies = 20
    for k, v in kw.items():
        setattr(e, k, v)
    return e


def test_lambda_zero_reproduces_the_one_ply_argmax():
    # The null arm lives inside the parameter space: with no threat weight the
    # ranking is exactly the root score order, whatever the threats say.
    knobs = search.SearchKnobs(lam=0.0)
    exps = [_exp("a", 0, -0.5, 9.0), _exp("b", 1, -2.0, 0.0)]
    idx, _ = search.rank_expansions(exps, knobs=knobs, fallback_index=0)
    assert idx == 0


def test_threat_flips_the_pick_when_it_outweighs_the_root_deficit():
    knobs = search.SearchKnobs(lam=1.0, variant="margin_topj")
    # "a" is 0.5 nats better at the root but hands the opponent a 3-nat
    # preference; "b" costs 0.5 nats and leaves the opponent indifferent.
    exps = [_exp("a", 0, -0.5, 3.0), _exp("b", 1, -1.0, 0.0)]
    idx, values = search.rank_expansions(exps, knobs=knobs, fallback_index=0)
    assert idx == 1
    assert values[0] == pytest.approx(-3.0) and values[1] == pytest.approx(-0.5)


def test_mate_wins_outright_whatever_the_scores_say():
    knobs = search.SearchKnobs(lam=1.0)
    mate = _exp("m", 1, -9.0, 0.0, terminal="checkmate")
    exps = [_exp("a", 0, -0.1, 0.0), mate]
    idx, values = search.rank_expansions(exps, knobs=knobs, fallback_index=0)
    assert idx == 1
    assert values[1] == math.inf


def test_ties_keep_the_one_ply_pick():
    # Search must only ever change a move on positive evidence.
    knobs = search.SearchKnobs(lam=1.0)
    exps = [_exp("a", 0, -0.5, 0.0), _exp("b", 1, -0.5, 0.0)]
    idx, _ = search.rank_expansions(exps, knobs=knobs, fallback_index=0)
    assert idx == 0


def test_empty_expansion_set_falls_back():
    idx, values = search.rank_expansions(
        [], knobs=search.SearchKnobs(), fallback_index=3
    )
    assert idx == 3 and values == []


# --------------------------------------------------------------------------- #
# two_ply_index: budget, fallback, determinism
# --------------------------------------------------------------------------- #
def _scorer_from(table):
    """A fake scorer: ``table[fen] -> {uci: score}``; unknown positions score
    every legal reply flat (so they carry no threat)."""

    def scorer(board):
        ucis = chess_core.legal_moves_sorted(board)
        by_uci = table.get(board.fen(), {})
        return ucis, [by_uci.get(u, -5.0) for u in ucis]

    return scorer


def test_budget_exhausted_returns_the_one_ply_pick():
    board = chess.Board()
    ucis = chess_core.legal_moves_sorted(board)
    scores = [-5.0] * len(ucis)
    scores[ucis.index("e2e4")] = -0.5
    idx, tel = search.two_ply_index(
        board, ucis, scores, scorer=_scorer_from({}),
        knobs=search.SearchKnobs(max_calls=1),
    )
    assert ucis[idx] == "e2e4"
    assert not tel.searched
    assert "budget" in tel.reason


def test_scorer_failure_degrades_to_one_ply_without_raising():
    board = chess.Board()
    ucis = chess_core.legal_moves_sorted(board)
    scores = [-5.0] * len(ucis)
    scores[ucis.index("d2d4")] = -0.4

    def boom(_board):
        raise RuntimeError("provider exploded")

    idx, tel = search.two_ply_index(board, ucis, scores, scorer=boom,
                                    knobs=search.SearchKnobs(concurrency=1))
    assert ucis[idx] == "d2d4"
    assert not tel.searched
    assert "fallback to one-ply" in tel.reason


def test_single_candidate_short_circuits():
    board = chess.Board()
    idx, tel = search.two_ply_index(board, ["e2e4"], [-0.5],
                                    scorer=_scorer_from({}))
    assert idx == 0 and not tel.searched and tel.calls == 0


def test_search_expands_and_reports_its_price():
    board = chess.Board()
    ucis = chess_core.legal_moves_sorted(board)
    scores = [-5.0] * len(ucis)
    scores[ucis.index("e2e4")] = -0.5
    scores[ucis.index("d2d4")] = -0.6
    scores[ucis.index("g1f3")] = -0.7
    idx, tel = search.two_ply_index(
        board, ucis, scores, scorer=_scorer_from({}),
        knobs=search.SearchKnobs(candidates=3, concurrency=1, max_calls=0),
    )
    assert tel.searched and tel.expanded == 3
    assert tel.calls == 3 * 20  # 20 legal replies to each first move
    # Flat replies everywhere -> no threat -> the one-ply pick survives.
    assert ucis[idx] == "e2e4"


def test_hanging_a_queen_is_avoided_when_the_opponent_answers_sharply():
    # White's queen is on h5 and can grab f5; the model, playing black, then
    # shouts about one reply. Search should decline the poisoned pawn.
    board = chess.Board("rnbqkb1r/ppppp1pp/5n2/5p1Q/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1")
    ucis = chess_core.legal_moves_sorted(board)
    assert "h5f5" in ucis and "h5h4" in ucis
    scores = [-5.0] * len(ucis)
    scores[ucis.index("h5f5")] = -0.5   # top at the root: grabs the f5 pawn
    scores[ucis.index("h5h4")] = -0.9   # quiet retreat

    after = board.copy()
    after.push_uci("h5f5")
    reply_scores = {u: -6.0 for u in chess_core.legal_moves_sorted(after)}
    reply_scores["e7e6"] = -0.05        # the model shouts "take the queen"
    table = {after.fen(): reply_scores}

    idx, tel = search.two_ply_index(
        board, ucis, scores, scorer=_scorer_from(table),
        knobs=search.SearchKnobs(candidates=3, lam=1.0, concurrency=1),
    )
    assert tel.searched
    assert ucis[idx] != "h5f5"          # search declined the poisoned pawn


def test_expanded_child_keeps_the_move_history_in_its_prompt():
    """The reply prompt must carry the game's move history.

    ``render_prompt`` rebuilds "Moves so far: ..." from ``board.move_stack``,
    so expanding onto a stack-less copy silently scored every reply under a
    "Moves so far: (none)" prompt -- a shape the engine never uses in play.
    A probe run on bare FENs cannot see this (no history on either side); only
    a board with real history can, which is why this test plays moves first.
    """
    board = chess.Board()
    for u in ("e2e4", "e7e5", "g1f3", "b8c6"):
        board.push_uci(u)

    seen: list[str] = []

    def scorer(b):
        seen.append(chess_core.render_prompt(b))
        ucis = chess_core.legal_moves_sorted(b)
        return ucis, [-1.0] * len(ucis)

    exp = search.expand_candidate(board, "f1b5", 0, -0.5, scorer, replies=4)

    assert exp.n_replies > 0 and len(seen) == 1
    assert "Moves so far: e2e4 e7e5 g1f3 b8c6 f1b5" in seen[0]
    assert "Moves so far: (none)" not in seen[0]
    # And the root board is never mutated by the expansion.
    assert len(board.move_stack) == 4


# --------------------------------------------------------------------------- #
# Flags and the policy label
# --------------------------------------------------------------------------- #
def test_search_is_off_by_default(monkeypatch):
    monkeypatch.delenv("ENGINE_SEARCH", raising=False)
    assert not search.search_enabled()
    assert search.search_policy_label() == ""


def test_policy_label_carries_every_knob_that_changes_the_move(monkeypatch):
    monkeypatch.setenv("ENGINE_SEARCH", "1")
    monkeypatch.setenv("ENGINE_SEARCH_CANDIDATES", "4")
    monkeypatch.setenv("ENGINE_SEARCH_LAMBDA", "0.5")
    monkeypatch.setenv("ENGINE_SEARCH_VARIANT", "peak")
    label = search.search_policy_label()
    assert "K=4" in label and "lambda=0.5" in label and "peak" in label

    # ... and the ladder's shipped-policy label carries it, so a searched
    # rating can never be merged with a one-ply rating.
    from chess_trainer.elo_ladder import _shipped_policy_label

    assert "2-ply self-search" in _shipped_policy_label(terse=True)
    monkeypatch.setenv("ENGINE_SEARCH", "0")
    assert "2-ply self-search" not in _shipped_policy_label(terse=True)


# --------------------------------------------------------------------------- #
# End-to-end through the serving picker: guards first, search second
# --------------------------------------------------------------------------- #
class _CharTok:
    """Char-ord tokenizer: the fake client can decode the move back out of the
    teacher-forced token ids, so one fake answers every position."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class _Future:
    def __init__(self, lps):
        self._lps = lps

    def result(self):
        return self._lps


class _DecodingClient:
    """Scores whatever move it is asked about, from a ``{fen_or_None: {uci:
    score}}`` table. Counts calls so the test can assert the search price."""

    def __init__(self, table, default=-5.0):
        self.table = table
        self.default = default
        self.calls = 0

    def get_tokenizer(self):
        return _CharTok()

    def compute_logprobs(self, model_input):
        self.calls += 1
        text = "".join(chr(i) for i in model_input.to_ints())
        uci = text.strip().split()[-1]
        # The completion span is the tail; put the whole score on its last
        # token so the caller's sum() over the span recovers it exactly.
        score = self.table.get(uci, self.default)
        lps = [0.0] * len(model_input.to_ints())
        lps[-1] = score
        return _Future(lps)


def test_mate_in_one_still_short_circuits_the_search(monkeypatch):
    monkeypatch.setenv("ENGINE_SEARCH", "1")
    board = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    # The model prefers a pointless rook shuffle; the mate guard must still win.
    client = _DecodingClient({"a1a8": -9.0, "a1a7": -0.1})
    move = evaluate.constrained_terse_argmax(client, board,
                                             tokenizer=_CharTok())
    assert move.uci() == "a1a8"
    # Guards narrowed the root to a single candidate, so search never ran:
    # one scoring pass over the legal set and nothing more.
    assert client.calls == board.legal_moves.count()


def test_search_only_reorders_moves_the_guards_allowed(monkeypatch):
    monkeypatch.setenv("ENGINE_SEARCH", "1")
    monkeypatch.setenv("ENGINE_SEARCH_CANDIDATES", "2")
    monkeypatch.setenv("ENGINE_SEARCH_LAMBDA", "1.0")
    # White is up a queen with a claimable 50-move draw available: the draw
    # guard drops the drawing move. Search must not resurrect it, however
    # attractive the leaf looks.
    board = chess.Board("7k/8/6K1/8/8/8/8/1Q6 w - - 99 80")
    drawing = [m.uci() for m in board.legal_moves
               if evaluate._move_gives_draw(board, m)]
    assert drawing
    client = _DecodingClient({u: -0.1 for u in drawing})
    move = evaluate.constrained_terse_argmax(client, board,
                                             tokenizer=_CharTok())
    assert move.uci() not in drawing


def test_search_costs_more_calls_than_one_ply_and_the_meter_says_so(monkeypatch):
    board = chess.Board()
    n_legal = board.legal_moves.count()

    monkeypatch.delenv("ENGINE_SEARCH", raising=False)
    move_cost.reset()
    one_ply_client = _DecodingClient({"e2e4": -0.5})
    evaluate.constrained_terse_argmax(one_ply_client, board,
                                      tokenizer=_CharTok())
    one_ply = move_cost.snapshot()
    assert one_ply["moves"] == 1
    assert one_ply["calls_per_move"] == pytest.approx(n_legal)
    assert one_ply["searched_moves"] == 0
    assert one_ply["tokens_per_move"] > 0

    monkeypatch.setenv("ENGINE_SEARCH", "1")
    monkeypatch.setenv("ENGINE_SEARCH_CANDIDATES", "3")
    move_cost.reset()
    search_client = _DecodingClient({"e2e4": -0.5, "d2d4": -0.6, "g1f3": -0.7})
    evaluate.constrained_terse_argmax(search_client, board,
                                      tokenizer=_CharTok())
    searched = move_cost.snapshot()
    assert searched["searched_moves"] == 1
    # 20 root moves + 3 expansions x 20 replies = 4x the one-ply price.
    assert searched["calls_per_move"] == pytest.approx(4 * n_legal)
    move_cost.reset()


def test_opening_variance_wins_over_search_inside_the_window(monkeypatch):
    # Inside the opening window the point is to spread play over near-best
    # moves; searching a move we then randomise away is wasted spend.
    monkeypatch.setenv("ENGINE_SEARCH", "1")
    monkeypatch.setenv("ENGINE_OPENING_PLIES", "12")
    board = chess.Board()
    move_cost.reset()
    client = _DecodingClient({"e2e4": -0.5})
    evaluate.constrained_terse_argmax(client, board, tokenizer=_CharTok(),
                                      opening_variance=True)
    assert client.calls == board.legal_moves.count()  # one ply only
    assert move_cost.snapshot()["searched_moves"] == 0
    move_cost.reset()
