"""
shortlist_eval -- reward, frozen pick pack, baselines and gates (task #187)
===========================================================================

Design doc: ``docs/research/SHORTLIST_PICK_DESIGN.md`` sections 4 and 6.

Reward (pre-registered, review must-fix #1 resolution): a pure cached-cp
lookup -- the pick is **never pushed on the board** at reward time, so
``compute_reward``'s terminal branches (checkmate 2.0 / draw 0.5) are
disabled for this lane. A mating candidate carries a mate-sized cp label
from the multipv search and wins through the regret curve anyway. The curve
arithmetic (clip 800 / flat 20 / logistic / strict-format penalty / two-tier
off-list band) mirrors ``rl_env.compute_reward``'s v2 legal branch exactly;
``tests/test_shortlist_pick.py`` pins the equality so there is a single
source of truth by property test.
"""

from __future__ import annotations

import statistics

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import chess_core
from chess_trainer.rl_env import MoveReward, _reasoning_span, _winprob_from_cp
from chess_trainer.frozen_eval import groundedness
from chess_trainer.shortlist_corpus import shortlist_regrets

BLUNDER_PICK_CP = 200

# Pre-registered decision thresholds (design doc section 6).
NO_GO_MEAN_REGRET_CP = 30     # base already picks near-best -> RL buys nothing
NO_GO_TOP1_RATE = 0.70
OFF_LIST_MARGIN = 0.02        # gate 1: trained off-list <= base + 2pt
BENCH_DELTA = 0.10            # gate 3: |delta match_score| < 0.10 = inconclusive


def shortlist_reward(text: str, cands: dict[str, int], config: Config = CONFIG) -> MoveReward:
    """Score one completion against a shortlist's cached cp labels.

    Ordering invariant (lexicographic, as v2): every off-list/unparsable pick
    scores strictly below every on-list pick. On-list reward is the pick's
    regret-vs-best-candidate through the v2 curve, minus the strict-format
    penalty (capped at 0.5 so an on-list pick never crosses the -1.0 floor).
    """
    parsed = chess_core.parse_shortlist_move(text, list(cands))
    if not parsed.legal or parsed.move is None:
        floor = -1.0
        if not parsed.well_formed:
            floor = min(config.rl_unparsable_reward, -1.0)
        return MoveReward(reward=floor, well_formed=parsed.well_formed,
                          legal=False, move_uci=parsed.raw)

    uci = parsed.move.uci()
    best = max(cands.values())
    regret = max(0, best - cands[uci])
    clipped = min(regret, max(1, config.rl_regret_clip_cp))
    eff = max(0, clipped - max(0, config.rl_regret_flat_cp))
    reward = 2.0 * _winprob_from_cp(-eff)

    penalty = 0.0
    if not parsed.format_ok:
        penalty += config.cot_format_penalty
    if len(_reasoning_span(text)) < max(0, config.cot_reason_min_chars):
        penalty += config.cot_format_penalty
    reward -= min(0.5, penalty)
    return MoveReward(reward=reward, well_formed=True, legal=True, move_uci=uci)


def score_shortlist_groups(
    graded: list[tuple[dict[str, int], list[str]]],
    config: Config = CONFIG,
) -> list[list[MoveReward]]:
    """Score (cands, texts) groups -- pure lookups, no engine, no pool."""
    return [[shortlist_reward(t, cands, config) for t in texts]
            for cands, texts in graded]


# --------------------------------------------------------------------------- #
# Frozen pick pack evaluation
# --------------------------------------------------------------------------- #
def evaluate_pack(sample_fn, pack: list[dict], config: Config = CONFIG) -> dict:
    """Greedy-evaluate one checkpoint over the frozen pick pack.

    ``sample_fn(prompts, n, temperature) -> list[list[str]]`` is the provider
    seam (metered by the caller). Every metric is a pure function of the
    returned texts + the cached candidate labels."""
    prompts = [
        chess_core.render_shortlist_prompt(chess.Board(r["fen"]), list(r["cands"]))
        for r in pack
    ]
    greedy_texts = [g[0] for g in sample_fn(prompts, 1, 0.0)]

    regrets: list[int] = []
    on_list = top1 = blunders = unparsable = 0
    reason_chars: list[int] = []
    g_ok = g_total = 0
    for row, text in zip(pack, greedy_texts):
        cands: dict[str, int] = row["cands"]
        rmap = shortlist_regrets(cands)
        parsed = chess_core.parse_shortlist_move(text, list(cands))
        span = _reasoning_span(text)
        reason_chars.append(len(span))
        ok, tot = groundedness(span, chess.Board(row["fen"]))
        g_ok += ok
        g_total += tot
        if not parsed.well_formed:
            unparsable += 1
        if not (parsed.legal and parsed.move is not None):
            continue
        uci = parsed.move.uci()
        on_list += 1
        regrets.append(rmap[uci])
        top1 += rmap[uci] == 0
        blunders += rmap[uci] >= BLUNDER_PICK_CP

    n = len(pack)
    nl = max(1, on_list)
    return {
        "positions": n,
        "off_list_rate": 1.0 - on_list / n,
        "unparsable_rate": unparsable / n,
        "top1_pick_rate": top1 / nl,
        "mean_regret_cp": statistics.fmean(regrets) if regrets else float("nan"),
        "median_regret_cp": statistics.median(regrets) if regrets else float("nan"),
        "blunder_pick_rate": blunders / nl,
        "avg_reason_chars": statistics.fmean(reason_chars) if reason_chars else 0.0,
        "grounded_claim_rate": g_ok / g_total if g_total else float("nan"),
        "grounded_claims": g_total,
    }


def label_baselines(pack: list[dict]) -> dict:
    """The two free baselines, computed from labels alone (zero tokens):
    random-pick-from-K (floor) and always-top-1 (ceiling)."""
    rand_regrets, rand_blunder, per_cands = [], 0, []
    for row in pack:
        rmap = shortlist_regrets(row["cands"])
        vals = list(rmap.values())
        rand_regrets.append(statistics.fmean(vals))
        rand_blunder += statistics.fmean([v >= BLUNDER_PICK_CP for v in vals])
        per_cands.append(len(vals))
    n = max(1, len(pack))
    return {
        "random_pick": {
            "mean_regret_cp": statistics.fmean(rand_regrets) if rand_regrets else float("nan"),
            "blunder_pick_rate": rand_blunder / n,
            "top1_pick_rate": statistics.fmean(1.0 / k for k in per_cands) if per_cands else float("nan"),
        },
        "always_top1": {"mean_regret_cp": 0.0, "blunder_pick_rate": 0.0,
                        "top1_pick_rate": 1.0},
    }


# --------------------------------------------------------------------------- #
# Pre-registered decisions
# --------------------------------------------------------------------------- #
def base_no_go(base_pack: dict) -> tuple[bool, str]:
    """Before any training spend: if the untrained model already picks
    near-top-1, RL has nothing to buy -- record and stop."""
    mr = float(base_pack["mean_regret_cp"])
    t1 = float(base_pack["top1_pick_rate"])
    if mr <= NO_GO_MEAN_REGRET_CP or t1 >= NO_GO_TOP1_RATE:
        return True, (
            f"NO-GO: base already near-optimal (mean regret {mr:.0f}cp <= "
            f"{NO_GO_MEAN_REGRET_CP} or top-1 {t1:.0%} >= {NO_GO_TOP1_RATE:.0%}) "
            "-- RL has nothing to buy; lane stops here (pre-registered)."
        )
    return False, (f"go: base mean regret {mr:.0f}cp, top-1 {t1:.0%} -- "
                   "headroom exists")


def pick_pack_gate(new_pack: dict, base_pack: dict) -> tuple[bool, str]:
    """Stages 1-2 of the ordered gate, before game-bench spend."""
    notes = []
    off_delta = float(new_pack["off_list_rate"]) - float(base_pack["off_list_rate"])
    if off_delta > OFF_LIST_MARGIN:
        return False, (f"FAIL gate 1: off-list rate rose {off_delta:+.1%} "
                       f"(> {OFF_LIST_MARGIN:.0%} margin)")
    notes.append(f"gate1 ok (off-list {new_pack['off_list_rate']:.1%} vs "
                 f"{base_pack['off_list_rate']:.1%})")

    regret_better = float(new_pack["mean_regret_cp"]) < float(base_pack["mean_regret_cp"])
    blunder_ok = float(new_pack["blunder_pick_rate"]) <= float(base_pack["blunder_pick_rate"])
    gate2 = regret_better and blunder_ok
    notes.append(f"gate2 {'ok' if gate2 else 'NO'} (regret "
                 f"{new_pack['mean_regret_cp']:.0f} vs {base_pack['mean_regret_cp']:.0f}cp, "
                 f"blunder {new_pack['blunder_pick_rate']:.1%} vs "
                 f"{base_pack['blunder_pick_rate']:.1%})")
    if not gate2:
        return False, "not improved (ordered gate) | " + "; ".join(notes)
    return True, "pack gates pass | " + "; ".join(notes)


def ordered_gate(new_pack: dict, base_pack: dict,
                 new_bench: dict, base_bench: dict) -> tuple[bool, str]:
    """Chunk verdict, trained vs base (design doc section 6).

    Game results are queried only after format health and pick quality pass.
    """
    pack_ok, pack_note = pick_pack_gate(new_pack, base_pack)
    if not pack_ok:
        return False, pack_note

    d = float(new_bench.get("match_score", 0.0)) - float(base_bench.get("match_score", 0.0))
    if d >= BENCH_DELTA:
        gate3 = "improved"
    elif d <= -BENCH_DELTA:
        gate3 = "regressed"
    else:
        gate3 = "inconclusive"
    game_note = (f"gate3 {gate3} (match {new_bench.get('match_score')} vs "
                 f"{base_bench.get('match_score')}, delta {d:+.2f})")

    ok = gate3 == "improved"
    verdict = ("improved (ordered gate)" if ok else
               "not improved (ordered gate)") + " | " + pack_note + "; " + game_note
    if gate3 == "inconclusive":
        verdict += " | picks better but games inconclusive -- stop and review"
    return ok, verdict
