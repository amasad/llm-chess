"""The commentary-PLACEMENT A/B: geometry, row identity and the decision rule.

Placement is a fragile thing to measure -- three arms that are supposed to
differ only in *where* the commentary sits are one stray reshuffle, one
off-by-one budget or one extra row away from being three copies of the same
experiment. These tests pin the parts that would fail silently:

* the front-weighted schedule really decays (and spends the same budget),
* the arms are permutations of ONE multiset of rows,
* the trainer is told not to reshuffle (without that, all three arms ARE the
  interleaved control),
* the pre-registered rule -- including the one place it deliberately differs
  from the dose sweep's: a broken CoT interface is reported, not disqualifying.
"""

import json
import os
import subprocess
import sys

import pytest

from chess_trainer import cotorder_run as c
from chess_trainer import sft_train

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))

THR = c._noise_threshold(50)  # ~0.20: SE of the difference (task #500)


def _arm(sampled, *, argmax=None, guard_ok=True, games=50):
    if argmax is None:
        argmax = sampled + 0.10
    return {
        "checkpoint_id": "ckpt", "sampler_path": "tinker://s",
        "wide_bench": {
            "games": games,
            "sampled": {"match_score": sampled, "completion_rate": 0.98,
                        "blunder_rate": 0.21, "severe_blunder_rate": 0.07},
            "greedy": {"match_score": sampled - 0.2, "completion_rate": 0.7,
                       "blunder_rate": 0.18, "median_forfeit_ply": 90},
        },
        "wide_bench_argmax": {
            "games": 50,
            "greedy": {"match_score": argmax, "completion_rate": 1.0,
                       "blunder_rate": 0.16, "severe_blunder_rate": 0.05},
        },
        "cot_interface": {"greedy_legal_rate": 0.95, "greedy_format_ok_rate": 0.99,
                          "sampled_legal_rate": 0.99, "grounded_claim_rate": 0.82,
                          "avg_reason_chars": 250.0, "mean_regret_cp": 600.0},
        "cot_guard": {"ok": guard_ok}, "cot_guard_ok": guard_ok,
    }


# --------------------------------------------------------------------------- #
# Geometry: same budget, different position
# --------------------------------------------------------------------------- #
def test_the_budget_is_the_settled_dose_and_the_split_is_exact():
    assert c.FRACTION == pytest.approx(0.08), "this campaign moves POSITION"
    assert c.COT_BUDGET + c.TERSE_ROWS == c.TOTAL
    assert c.COT_BUDGET == round(c.FRACTION * c.TOTAL)


def test_the_staged_arm_spends_exactly_the_same_step_budget():
    # Two phases, one exposure: a staged arm that trained more steps than the
    # control would confound placement with budget.
    assert c.STAGE_STEPS + c.TERSE_STEPS == c.STEPS_TOTAL
    assert c.STEPS[c.MIXED] == c.STEPS[c.FRONT] == c.STEPS_TOTAL
    assert c.STEPS[c.STAGE_A] + c.STEPS[c.STAGED] == c.STEPS_TOTAL
    # One epoch of the corpus, exactly -- ordering is only defined over rows
    # that actually get trained.
    assert c.STEPS_TOTAL * c.BATCH >= c.TOTAL
    assert (c.STEPS_TOTAL - 1) * c.BATCH < c.TOTAL


def test_frontload_places_the_whole_budget_once_each():
    pos = c.frontload_positions(1000, 80)
    assert len(pos) == len(set(pos)) == 80
    assert min(pos) >= 0 and max(pos) < 1000
    assert pos == sorted(pos)


def test_frontload_density_decays_and_averages_the_same_dose():
    total, n = c.TOTAL, c.COT_BUDGET
    pos = set(c.frontload_positions(total, n))
    flags = [i in pos for i in range(total)]
    deciles = c.segment_shares(flags, segments=10)
    # Starts at ~2x the dose, ends at ~0, and never climbs.
    assert deciles[0] > 1.7 * c.FRACTION
    assert deciles[-1] < 0.3 * c.FRACTION
    assert all(a >= b - 1e-9 for a, b in zip(deciles, deciles[1:])), deciles
    # ... while spending exactly the control's budget.
    assert sum(flags) == n
    assert sum(deciles) / len(deciles) == pytest.approx(c.FRACTION, abs=0.005)


def test_the_three_orderings_are_genuinely_different_positions():
    total, n = 10_000, 800
    front = set(c.frontload_positions(total, n))
    mixed = [i % (total // n) == 0 for i in range(total)]      # uniform
    staged = [i < n for i in range(total)]                     # block first
    com = {
        "mixed": c.centre_of_mass(mixed),
        "front": c.centre_of_mass([i in front for i in range(total)]),
        "staged": c.centre_of_mass(staged),
    }
    assert com["staged"] < com["front"] < com["mixed"], com
    assert com["mixed"] > 0.45, "the control really is spread across the run"


def test_segment_shares_weights_tokens_not_just_rows():
    flags = [True, False, False, False]            # 25% of rows
    assert c.segment_shares(flags, segments=1) == [0.25]
    # A commentary row costs ~2.8x a terse row, so its TOKEN share is bigger.
    tok = c.segment_shares(flags, segments=1, cot_weight=2.8, terse_weight=1.0)
    assert tok[0] > 0.4


def test_empty_and_degenerate_schedules_do_not_explode():
    assert c.frontload_positions(0, 10) == []
    assert c.frontload_positions(100, 0) == []
    assert c.frontload_positions(5, 9) == [0, 1, 2, 3, 4]
    assert c.centre_of_mass([False, False]) is None


# --------------------------------------------------------------------------- #
# Row identity: the arms must be permutations of ONE multiset
# --------------------------------------------------------------------------- #
def _rows(n, kind):
    return [json.dumps({"prompt": f"{kind} {i}\nReasoning:" if kind == "cot"
                        else f"{kind} {i}\nMove:",
                        "completion": " e2e4"}) for i in range(n)]


def test_reordering_preserves_the_row_multiset(tmp_path):
    cot, terse = _rows(8, "cot"), _rows(92, "terse")
    mixed = terse[:50] + cot + terse[50:]
    slots = set(c.frontload_positions(100, 8))
    ci, ti = iter(cot), iter(terse)
    front = [next(ci) if i in slots else next(ti) for i in range(100)]
    p_mixed = tmp_path / "mixed.jsonl"
    p_front = tmp_path / "front.jsonl"
    p_a = tmp_path / "a.jsonl"
    p_b = tmp_path / "b.jsonl"
    for p, rows in ((p_mixed, mixed), (p_front, front), (p_a, cot), (p_b, terse)):
        p.write_text("\n".join(rows) + "\n")
    d = c.multiset_digest([str(p_mixed)])
    assert c.multiset_digest([str(p_front)]) == d
    assert c.multiset_digest([str(p_a), str(p_b)]) == d, \
        "the staged arm is its two phase files taken together"


def test_the_digest_catches_a_single_swapped_row(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    rows = _rows(50, "terse")
    a.write_text("\n".join(rows) + "\n")
    b.write_text("\n".join(rows[:-1] + ['{"prompt": "x", "completion": "y"}']) + "\n")
    assert c.multiset_digest([str(a)]) != c.multiset_digest([str(b)])


def test_a_cot_row_is_recognised_by_its_prompt():
    assert c._is_cot_row({"prompt": "...\nReasoning:"})
    assert not c._is_cot_row({"prompt": "...\nMove:"})


def test_build_corpora_end_to_end_through_the_production_builder(
        tmp_path, monkeypatch):
    """The real thing: control built by `cot_blend`, arms derived from it.

    Everything that could quietly break the experiment is exercised here --
    the builder's tail-swap-and-reshuffle, the CoT/terse split, the digest
    equality gate, and the placement profile.
    """
    total, budget = 1000, 80
    monkeypatch.setattr(c, "TOTAL", total)
    monkeypatch.setattr(c, "COT_BUDGET", budget)
    monkeypatch.setattr(c, "TERSE_ROWS", total - budget)
    monkeypatch.setattr(c, "TERSE_POOL", str(tmp_path / "terse_pool.jsonl"))
    monkeypatch.setattr(c, "COT_POOL_PATH", str(tmp_path / "cot_pool.jsonl"))
    monkeypatch.setattr(c, "CAMPAIGN_PATH", str(tmp_path / "campaign.json"))
    monkeypatch.setattr(c, "_corpus_path",
                        lambda arm: str(tmp_path / f"{arm}.jsonl"))
    monkeypatch.setattr(c.dataset_registry, "push",
                        lambda *a, **k: True)
    monkeypatch.setattr(c.dataset_registry, "record_blend",
                        lambda *a, **k: {})
    (tmp_path / "terse_pool.jsonl").write_text(
        "\n".join(_rows(total, "terse")) + "\n")
    (tmp_path / "cot_pool.jsonl").write_text(
        "\n".join(_rows(budget, "cot")) + "\n")

    report = c._build_corpora({}, {}, {})

    assert len(set(report["arm_digests"].values())) == 1, \
        "the arms must be permutations of ONE multiset of rows"
    assert c._count_rows(c._corpus_path(c.MIXED)) == total
    assert c._count_rows(c._corpus_path(c.FRONT)) == total
    assert (c._count_rows(c._corpus_path(c.STAGE_A))
            + c._count_rows(c._corpus_path(c.STAGED))) == total
    # Phase 1 is pure commentary, phase 2 is pure terse.
    a_cot, a_terse = c._split_control(c._corpus_path(c.STAGE_A))
    b_cot, b_terse = c._split_control(c._corpus_path(c.STAGED))
    assert len(a_cot) == budget and not a_terse
    assert len(b_terse) == total - budget and not b_cot
    # ... and the three orderings really are ordered differently.
    com = {a: report["placement"][a]["centre_of_mass"] for a in c.ARM_NAMES}
    assert com[c.STAGED] < com[c.FRONT] < com[c.MIXED], com


def test_build_corpora_refuses_a_budget_the_builder_did_not_honour(
        tmp_path, monkeypatch):
    monkeypatch.setattr(c, "TOTAL", 1000)
    monkeypatch.setattr(c, "COT_BUDGET", 80)
    monkeypatch.setattr(c, "TERSE_ROWS", 920)
    monkeypatch.setattr(c, "TERSE_POOL", str(tmp_path / "terse_pool.jsonl"))
    monkeypatch.setattr(c, "COT_POOL_PATH", str(tmp_path / "cot_pool.jsonl"))
    monkeypatch.setattr(c, "CAMPAIGN_PATH", str(tmp_path / "campaign.json"))
    monkeypatch.setattr(c, "_corpus_path",
                        lambda arm: str(tmp_path / f"{arm}.jsonl"))
    monkeypatch.setattr(c.dataset_registry, "push", lambda *a, **k: True)
    monkeypatch.setattr(c.dataset_registry, "record_blend", lambda *a, **k: {})
    (tmp_path / "terse_pool.jsonl").write_text(
        "\n".join(_rows(1000, "terse")) + "\n")
    (tmp_path / "cot_pool.jsonl").write_text(
        "\n".join(_rows(80, "cot")) + "\n")
    monkeypatch.setattr(c.cot_blend, "blend_cot_slice",
                        lambda *a, **k: {"cot_rows": 40, "total_rows": 1000})
    with pytest.raises(SystemExit, match="permutations of an exact budget"):
        c._build_corpora({}, {}, {})


# --------------------------------------------------------------------------- #
# The trainer contract: no reshuffle, or there is no experiment
# --------------------------------------------------------------------------- #
def test_every_arm_trains_in_file_order():
    for arm in c.TRAIN_ORDER:
        env = dict(c._train_job(arm).env)
        assert env["SFT_SHUFFLE"] == "0", (
            f"{arm} would be reshuffled into the interleaved control")
        assert env["SFT_RESUME"] == "1"


def test_shuffle_is_on_by_default_and_only_off_when_asked(monkeypatch):
    monkeypatch.delenv("SFT_SHUFFLE", raising=False)
    assert sft_train.shuffle_enabled() is True
    monkeypatch.setenv("SFT_SHUFFLE", "1")
    assert sft_train.shuffle_enabled() is True
    monkeypatch.setenv("SFT_SHUFFLE", "0")
    assert sft_train.shuffle_enabled() is False


def test_the_arms_never_share_a_namespace_corpus_or_status_doc():
    jobs = [c._train_job(a) for a in c.TRAIN_ORDER]
    for field in ("arm", "prefix", "status_path", "run_id", "dataset_path"):
        seen = [getattr(j, field) for j in jobs]
        assert len(set(seen)) == len(seen), f"{field} collides: {seen}"


def test_the_staged_phases_train_different_corpora():
    a, b = c._train_job(c.STAGE_A), c._train_job(c.STAGED)
    assert a.dataset_path != b.dataset_path
    assert a.steps == c.STAGE_STEPS and b.steps == c.TERSE_STEPS
    # A 100-step phase must still checkpoint, or a restart redoes it AND phase
    # 2 has no state to continue from.
    assert int(dict(a.env)["SFT_CHECKPOINT_EVERY"]) <= a.steps


def test_module_does_not_inherit_a_stray_blend_default():
    env = dict(os.environ, COT_FRACTION="0.5", COT_FILL="repeat",
               PYTHONPATH="chess-trainer")
    out = subprocess.run(
        [sys.executable, "-c",
         "import os, chess_trainer.cotorder_run;"
         "print('COT_FRACTION' in os.environ, 'COT_FILL' in os.environ)"],
        env=env, capture_output=True, text=True, cwd=_REPO_ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == "False False", out.stdout


# --------------------------------------------------------------------------- #
# The staged continuation must start from a TRAINING state
# --------------------------------------------------------------------------- #
def test_phase_two_continues_from_the_commentary_stage_state():
    state = "tinker://abc:train:0/weights/chess-sft-final"
    got = c._seed_staged_pointer({"state_path": state})
    assert got == state
    from chess_trainer import checkpoints
    assert checkpoints.load_pointer(c.PREFIX[c.STAGED] + "sft") == state


def test_phase_two_refuses_a_sampler_snapshot():
    # The refusal now comes from the shared kind validator, so the
    # message is the one canonical "SAMPLER weights" refusal every trainer uses.
    with pytest.raises(SystemExit, match="SAMPLER weights"):
        c._seed_staged_pointer(
            {"state_path": "tinker://abc:train:0/sampler_weights/x"})


def test_phase_two_refuses_to_start_from_nothing():
    with pytest.raises(SystemExit, match="no training state"):
        c._seed_staged_pointer({})


# --------------------------------------------------------------------------- #
# Token accounting: equal budgets, stated in tokens
# --------------------------------------------------------------------------- #
def test_the_token_budget_is_one_number_every_arm_shares():
    b = c.token_budget(terse_tokens=106.1, cot_tokens=301.4)
    assert b["cot_rows"] == c.COT_BUDGET and b["terse_rows"] == c.TERSE_ROWS
    assert b["row_fraction"] == pytest.approx(c.FRACTION, abs=1e-4)
    # A commentary row costs ~2.8x a terse one, so the token share is ~20%,
    # not 8% -- which is why the arms are matched on tokens.
    assert b["token_share"] > 2 * b["row_fraction"]
    assert b["cot_tokens"] + b["terse_tokens"] == b["total_tokens"]


# --------------------------------------------------------------------------- #
# The pre-registered decision rule
# --------------------------------------------------------------------------- #
def test_a_flat_result_keeps_interleaving_and_closes_the_axis():
    arms = {c.MIXED: _arm(0.55), c.STAGED: _arm(0.54), c.FRONT: _arm(0.58)}
    winner, notes = c._decide(arms, THR)
    assert winner == c.MIXED
    assert any("PLACEMENT IS NEUTRAL" in n for n in notes)
    assert any("CLOSED" in n for n in notes)


def test_an_ordering_that_wins_beyond_noise_is_recommended():
    arms = {c.MIXED: _arm(0.45), c.STAGED: _arm(0.70), c.FRONT: _arm(0.50)}
    winner, notes = c._decide(arms, THR)
    assert winner == c.STAGED
    assert any("beyond the" in n for n in notes)


def test_a_broken_cot_interface_does_not_disqualify_a_placement_win():
    # The deliberate difference from the dose sweep: the staged arm is EXPECTED
    # to lose the CoT interface (1,150 pure-terse steps), and the question is
    # about the terse residue. The failure is reported, not fatal.
    arms = {c.MIXED: _arm(0.45), c.STAGED: _arm(0.70, guard_ok=False),
            c.FRONT: _arm(0.46)}
    winner, notes = c._decide(arms, THR)
    assert winner == c.STAGED
    assert any("reported, not" in n for n in notes)


def test_an_ordering_that_costs_the_shipped_policy_is_not_a_win():
    arms = {c.MIXED: _arm(0.45, argmax=0.72), c.STAGED: _arm(0.70, argmax=0.45),
            c.FRONT: _arm(0.46)}
    winner, notes = c._decide(arms, THR)
    assert winner == c.MIXED
    assert any("shipped-policy" in n for n in notes)


def test_an_unmeasured_arm_cannot_win():
    arms = {c.MIXED: _arm(0.45), c.STAGED: _arm(0.62), c.FRONT: _arm(0.50)}
    arms[c.STAGED]["wide_bench"]["sampled"].pop("match_score")
    winner, _ = c._decide(arms, THR)
    assert winner == c.MIXED


@pytest.mark.parametrize("missing", ["wide_bench", "wide_bench_argmax",
                                     "cot_interface"])
def test_decide_survives_missing_bench_sections(missing):
    arms = {c.MIXED: _arm(0.45), c.STAGED: _arm(0.50), c.FRONT: _arm(0.55)}
    arms[c.FRONT][missing] = {}
    winner, _ = c._decide(arms, THR)
    assert winner in (c.MIXED, c.STAGED, c.FRONT)


# --------------------------------------------------------------------------- #
# Escalation: only the leader, only when 50 games cannot call it
# --------------------------------------------------------------------------- #
def test_the_leader_is_the_best_scoring_placement_arm():
    arms = {c.MIXED: _arm(0.45), c.STAGED: _arm(0.50), c.FRONT: _arm(0.55)}
    assert c.leading_candidate(arms) == c.FRONT


def test_a_margin_inside_the_band_is_escalated():
    arms = {c.MIXED: _arm(0.50), c.STAGED: _arm(0.55), c.FRONT: _arm(0.48)}
    assert c.needs_escalation(arms, THR) is True


def test_a_resolved_margin_is_not_escalated():
    # Clearly ahead: already a win. Clearly behind: already a loss. Neither
    # needs another 100 games.
    ahead = {c.MIXED: _arm(0.40), c.STAGED: _arm(0.70), c.FRONT: _arm(0.41)}
    behind = {c.MIXED: _arm(0.70), c.STAGED: _arm(0.40), c.FRONT: _arm(0.41)}
    assert c.needs_escalation(ahead, THR) is False
    assert c.needs_escalation(behind, THR) is False


def test_escalation_shrinks_the_band_enough_to_matter():
    assert c._noise_threshold(c.ESCALATE_GAMES) < THR * 0.7


def test_an_unmeasured_field_never_forces_an_escalation():
    arms = {c.MIXED: _arm(0.50), c.STAGED: _arm(0.55), c.FRONT: _arm(0.48)}
    arms[c.MIXED]["wide_bench"]["sampled"].pop("match_score")
    assert c.leading_candidate(arms) is None
    assert c.needs_escalation(arms, THR) is False


# --------------------------------------------------------------------------- #
# The verdict document
# --------------------------------------------------------------------------- #
def _report():
    flags = [i % 12 == 0 for i in range(1200)]
    return {
        "total_rows": c.TOTAL, "terse_rows": c.TERSE_ROWS,
        "cot_budget_rows": c.COT_BUDGET,
        "row_multiset_digest": "deadbeef" * 8,
        "placement": {a: {"row_share_by_decile": c.segment_shares(flags),
                          "centre_of_mass": c.centre_of_mass(flags)}
                      for a in c.ARM_NAMES},
        "terse_pool": {"endgame_fraction_estimated": 0.276},
    }


def _acct():
    return {"method": "tokenizer", "sample_rows": 2000,
            "terse_tokens_per_row": 106.1, "cot_tokens_per_row": 301.4,
            "cot_over_terse": 2.84,
            "shared_budget": c.token_budget(106.1, 301.4)}


def _parent_bench():
    return {"wide_bench": {"games": 50,
                           "sampled": {"match_score": 0.62, "completion_rate": 1.0},
                           "greedy": {"match_score": 0.34, "completion_rate": 0.7}},
            "wide_bench_argmax": {"greedy": {"match_score": 0.72,
                                             "completion_rate": 1.0}}}


def _all_arms():
    arms = {c.MIXED: _arm(0.55), c.STAGED: _arm(0.54), c.FRONT: _arm(0.56)}
    arms[c.STAGE_A] = _arm(0.30)
    return arms


def test_verdict_reports_placement_identity_and_the_neutral_call(
        tmp_path, monkeypatch):
    monkeypatch.setattr(c, "VERDICT_PATH", str(tmp_path / "verdict.md"))
    arms = _all_arms()
    winner, notes = c._decide(arms, THR)
    c._write_verdict(_report(), arms, arms[c.MIXED]["cot_interface"],
                     _parent_bench(), _acct(), winner, notes, 50,
                     {"skipped_reason": "resolved"})
    text = (tmp_path / "verdict.md").read_text()
    assert "UNCHANGED" in text and "CLOSED" in text
    assert "SFT_SHUFFLE=0" in text          # the ordering is real
    assert "one row multiset" in text        # the identity proof
    assert "commentary centre of mass" in text
    assert "commentary stage on its own" in text.lower()
    assert "Pre-registered rule" in text
    assert "supply" in text.lower()


def test_verdict_renders_a_placement_win_and_the_escalation_record(
        tmp_path, monkeypatch):
    monkeypatch.setattr(c, "VERDICT_PATH", str(tmp_path / "verdict.md"))
    arms = _all_arms()
    arms[c.STAGED] = _arm(0.80)
    winner, notes = c._decide(arms, THR)
    assert winner == c.STAGED
    c._write_verdict(_report(), arms, arms[c.MIXED]["cot_interface"],
                     _parent_bench(), _acct(), winner, notes,
                     c.ESCALATE_GAMES,
                     {"arm": c.STAGED, "games": c.ESCALATE_GAMES,
                      "from_games": 50, "from_threshold": THR, "margin": 0.10})
    text = (tmp_path / "verdict.md").read_text()
    assert "Recommended ordering: `staged`" in text
    assert "Escalated" in text and str(c.ESCALATE_GAMES) in text


def test_verdict_survives_missing_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(c, "VERDICT_PATH", str(tmp_path / "verdict.md"))
    arms = _all_arms()
    arms[c.FRONT]["wide_bench"]["sampled"].pop("match_score")
    arms[c.STAGED]["cot_interface"] = {}
    arms[c.STAGE_A]["wide_bench_argmax"] = {}
    winner, notes = c._decide(arms, THR)
    c._write_verdict(_report(), arms, {}, {}, _acct(), winner, notes, 50, {})
    assert "--" in (tmp_path / "verdict.md").read_text()


# --------------------------------------------------------------------------- #
# One instance only
# --------------------------------------------------------------------------- #
def test_a_restart_that_left_the_old_campaign_alive_is_cleaned_up():
    table = [
        (99, 1, 450, "bash -c ... python -u -m chess_trainer.cotorder_run"),
        (100, 99, 500, "python -u -m chess_trainer.cotorder_run"),   # older twin
        (101, 100, 550, "python -m chess_trainer.sft_train"),        # its trainer
        (200, 42, 900, "python -u -m chess_trainer.cotorder_run"),   # me
        (300, 1, 400, "python -m chess_trainer.cotdose_run"),        # other lane
        (301, 300, 450, "python -m chess_trainer.sft_train"),        # its trainer
    ]
    victims = c.stale_instances(table, me=200, my_start=900)
    assert victims == [99, 101, 100]
    assert victims.index(101) < victims.index(100)


def test_the_guard_never_kills_its_own_launcher():
    table = [
        (42, 1, 100, "bash -c cd /home/runner/workspace && python -u -m "
                     "chess_trainer.cotorder_run"),
        (60, 1, 200, "python -c import chess_trainer.cotorder_run as c; print(c)"),
        (200, 42, 900, "python -u -m chess_trainer.cotorder_run"),   # me
    ]
    assert c.stale_instances(table, me=200, my_start=900) == []


# --------------------------------------------------------------------------- #
# The verdict's tables have to line up
# --------------------------------------------------------------------------- #
def _table_rows(text):
    """Yield (line_no, cell_count, header_cell_count, line) per markdown row."""
    header = None
    for i, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if not (s.startswith("|") and s.endswith("|")):
            header = None
            continue
        n = len(s.split("|")) - 2
        if header is None:
            header = n
            continue
        yield i, n, header, s


def test_every_verdict_row_lines_up_with_its_header(tmp_path, monkeypatch):
    """A row that skips the parent cell shifts every arm one column left.

    That is not cosmetic: the numbers then get read against the wrong arm,
    and this file is the durable record the next campaign reasons from.
    """
    monkeypatch.setattr(c, "VERDICT_PATH", str(tmp_path / "verdict.md"))
    arms = _all_arms()
    winner, notes = c._decide(arms, THR)
    c._write_verdict(_report(), arms, arms[c.MIXED]["cot_interface"],
                     _parent_bench(), _acct(), winner, notes, 150,
                     {"arm": c.FRONT, "games": 150, "from_games": 50,
                      "from_threshold": THR, "margin": 0.02})
    text = (tmp_path / "verdict.md").read_text()
    bad = [(i, n, h, s) for i, n, h, s in _table_rows(text) if n != h]
    assert not bad, f"misaligned verdict rows: {bad}"


def test_the_parent_column_is_actually_filled_in(tmp_path, monkeypatch):
    """The parent cell must carry the parent's number, not the first arm's."""
    monkeypatch.setattr(c, "VERDICT_PATH", str(tmp_path / "verdict.md"))
    arms = _all_arms()
    parent = _parent_bench()
    parent["wide_bench"]["sampled"]["blunder_rate"] = 0.42
    arms[c.MIXED]["wide_bench"]["sampled"]["blunder_rate"] = 0.11
    winner, notes = c._decide(arms, THR)
    c._write_verdict(_report(), arms, {}, parent, _acct(), winner, notes,
                     50, {})
    row = next(l for l in (tmp_path / "verdict.md").read_text().splitlines()
               if l.startswith("| sampled blunder rate |"))
    cells = [x.strip() for x in row.split("|")[1:-1]]
    assert cells[1] == "42%" and cells[2] == "11%"
