"""Offline tests for the deterministic provider-parity harness (task 299).

The harness (``chess_trainer.provider_parity``) proves a Fireworks deployment
plays like its Tinker twin before the promotion gate will ever serve it. Every
pure piece of the grading pipeline is exercised here with **fake providers** --
no Tinker, no Fireworks, no network. Stockfish is not needed either: cp-loss
vectors are injected directly, exactly as ``grade_position`` consumes them.

Coverage:
* the git-tracked suite validates, hashes, and covers every required stratum;
* two identical score vectors grade to ``equivalent`` with complete provenance;
* a near-tie-only top-move disagreement is handled explicitly -> ``inconclusive``,
  never ``degraded``;
* score drift that flips a decisive move -> substantive disagreement ->
  ``degraded``;
* a missing/non-finite/misaligned legal score fails closed (whole audit
  ``inconclusive``);
* the bootstrap upper bound is deterministic and bounds the mean;
* the evidence binds source/target/suite/provenance and its canonical hash is
  stable and self-consistent with the promotion-gate references.
"""

from __future__ import annotations

import json

import chess
import pytest

from chess_trainer import chess_core
from chess_trainer import provider_parity as pp


# --------------------------------------------------------------------------- #
# Suite validation
# --------------------------------------------------------------------------- #
def test_tracked_suite_loads_hashes_and_covers_all_strata():
    suite = pp.load_suite()
    assert suite["version"]
    assert suite["position_disjoint"] is True
    # Every required stratum has at least one position.
    strata = set()
    for p in suite["positions"]:
        strata.update(p["strata"])
    for s in pp.REQUIRED_STRATA:
        assert s in strata, f"missing coverage for {s}"
    # Position keys are unique.
    keys = [p[suite.get("position_key_field", "fen")] for p in suite["positions"]]
    assert len(keys) == len(set(keys))
    # Pre-registered strict thresholds are present with the mandated values.
    t = suite["thresholds"]
    assert t["top_move_agreement_min"] >= 0.99
    assert t["mean_spearman_min"] >= 0.995
    assert t["centered_max_abs_error_max"] <= 0.05
    assert t["centered_rmse_max"] <= 0.01
    assert t["regret_increase_cp_bootstrap_upper_max"] <= 20.0
    assert t["blunder_prob_increase_bootstrap_upper_max"] <= 0.02
    assert t["blunder_cp_loss"] == 100
    assert t["severe_blunder_cp_loss"] == 300


def test_shared_rendered_inputs_preserve_frozen_history():
    pos = pp.load_suite()["positions"][0]
    board, moves, prompt, completions = pp.render_position_inputs(pos)
    assert board.fen() == pos["fen"]
    assert [m.uci() for m in board.move_stack] == pos["moves_uci"]
    assert "Moves so far: " + " ".join(pos["moves_uci"]) in prompt
    assert "Moves so far: (none)" not in prompt
    assert moves == chess_core.legal_moves_sorted(board)
    assert completions == [
        chess_core.render_completion(chess.Move.from_uci(u)) for u in moves
    ]


def test_suite_hash_tamper_is_rejected(tmp_path):
    suite = pp.load_suite()
    # Flip one position's primary stratum without recomputing the hash.
    suite = json.loads(json.dumps(suite))
    suite["positions"][0]["primary_stratum"] = "tactical"
    bad = tmp_path / "suite.json"
    bad.write_text(json.dumps(suite))
    with pytest.raises(pp.SuiteError, match="hash mismatch"):
        pp.load_suite(str(bad))


def test_suite_replay_mismatch_is_rejected(tmp_path):
    suite = json.loads(json.dumps(pp.load_suite()))
    # Corrupt a FEN so replay no longer reproduces it, then re-hash so only the
    # replay check (not the hash check) can catch it.
    suite["positions"][0]["fen"] = chess.Board().fen()
    body = {k: v for k, v in suite.items() if k != "suite_hash"}
    suite["suite_hash"] = pp.canonical_sha256(body)
    bad = tmp_path / "suite.json"
    bad.write_text(json.dumps(suite))
    with pytest.raises(pp.SuiteError, match="replayed FEN"):
        pp.load_suite(str(bad))


def test_suite_duplicate_position_key_is_rejected(tmp_path):
    suite = json.loads(json.dumps(pp.load_suite()))
    suite["positions"][1]["fen"] = suite["positions"][0]["fen"]
    body = {k: v for k, v in suite.items() if k != "suite_hash"}
    suite["suite_hash"] = pp.canonical_sha256(body)
    bad = tmp_path / "suite.json"
    bad.write_text(json.dumps(suite))
    with pytest.raises(pp.SuiteError):
        pp.load_suite(str(bad))


# --------------------------------------------------------------------------- #
# Tie-aware ranks + Spearman (stdlib implementation)
# --------------------------------------------------------------------------- #
def test_average_ranks_ties():
    assert pp.average_ranks([3.0, 1.0, 1.0, 2.0]) == [4.0, 1.5, 1.5, 3.0]


def test_spearman_monotone_and_reverse():
    assert pp.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert pp.spearman([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)


def test_spearman_undefined_on_constant_vector():
    assert pp.spearman([1, 2, 3], [5, 5, 5]) is None
    assert pp.spearman([1], [1]) is None


# --------------------------------------------------------------------------- #
# Helpers to build a small synthetic suite + grade positions offline
# --------------------------------------------------------------------------- #
def _thresholds():
    return dict(pp.load_suite()["thresholds"])


def _make_pos(pid, fen, primary="middlegame", strata=None):
    return {
        "id": pid,
        "fen": fen,
        "primary_stratum": primary,
        "strata": strata or [primary],
        "moves_uci": [],
    }


def _grade(fen, source_scores, target_scores, cp_loss, thresholds=None, pid="t"):
    pos = _make_pos(pid, fen)
    return pp.grade_position(
        pos, source_scores, target_scores, cp_loss, thresholds or _thresholds()
    )


def _n_legal(fen):
    return len(chess_core.legal_moves_sorted(chess.Board(fen)))


START = chess.Board().fen()


# --------------------------------------------------------------------------- #
# Identical providers -> equivalent
# --------------------------------------------------------------------------- #
def test_identical_scores_grade_equivalent():
    th = _thresholds()
    results = []
    suite = pp.load_suite()
    # Use the first MIN_SAMPLE suite positions with a deterministic score vector
    # that is byte-identical between "source" and "target": perfect parity.
    for pos in suite["positions"][: max(pp.MIN_SAMPLE, 10)]:
        moves = chess_core.legal_moves_sorted(chess.Board(pos["fen"]))
        n = len(moves)
        # A strictly-separated score vector (no ties) so the argmax is decisive.
        scores = [float(n - i) for i in range(n)]
        cp_loss = [0] + [50] * (n - 1)  # best move is the argmax -> zero regret
        results.append(pp.grade_position(pos, scores, list(scores), cp_loss, th))
    agg = pp.aggregate(results, th)
    dec = pp.decide(agg, th, provenance_complete=True)
    assert dec["verdict"] == "equivalent"
    assert dec["passed"] is True
    assert agg["top_move_agreement"] == 1.0
    assert agg["mean_spearman"] == pytest.approx(1.0)
    assert agg["centered_max_abs_error"] == 0.0
    assert agg["centered_rmse"] == 0.0
    assert agg["regret_increase_bootstrap_upper"] == 0.0
    assert agg["blunder_prob_increase_bootstrap_upper"] == 0.0


# --------------------------------------------------------------------------- #
# Near-tie explicit handling -> inconclusive, not degraded
# --------------------------------------------------------------------------- #
def test_near_tie_only_disagreement_is_inconclusive():
    th = _thresholds()
    suite = pp.load_suite()
    results = []
    for i, pos in enumerate(suite["positions"][: max(pp.MIN_SAMPLE, 10)]):
        moves = chess_core.legal_moves_sorted(chess.Board(pos["fen"]))
        n = len(moves)
        if i == 0:
            # Source: top two are within the near-tie band (<=0.05 logprob).
            src = [0.0, -0.01] + [-5.0 - j for j in range(n - 2)]
            # Target flips those two near-equal moves -- a near-tie disagreement.
            tgt = [-0.01, 0.0] + [-5.0 - j for j in range(n - 2)]
            # Both candidate moves are equally good (both zero regret) so this
            # is not a quality failure, only a coin-flip.
            cp = [0, 0] + [80] * (n - 2)
        else:
            src = [float(n - j) for j in range(n)]
            tgt = list(src)
            cp = [0] + [70] * (n - 1)
        results.append(pp.grade_position(pos, src, tgt, cp, th))
    agg = pp.aggregate(results, th)
    # The flip is inside the source near-tie band -> classified near-tie.
    assert results[0].source_near_tie is True
    assert results[0].top_agree is False
    assert agg["near_tie_disagreements"] == [results[0].id]
    assert agg["substantive_disagreements"] == []
    dec = pp.decide(agg, th, provenance_complete=True)
    assert dec["verdict"] == "inconclusive"
    assert dec["passed"] is False


# --------------------------------------------------------------------------- #
# Substantive disagreement / score drift -> degraded
# --------------------------------------------------------------------------- #
def test_decisive_disagreement_is_degraded():
    th = _thresholds()
    suite = pp.load_suite()
    results = []
    for i, pos in enumerate(suite["positions"][: max(pp.MIN_SAMPLE, 10)]):
        moves = chess_core.legal_moves_sorted(chess.Board(pos["fen"]))
        n = len(moves)
        if i == 0:
            # Source strongly prefers move 0 (well outside the near-tie band).
            src = [10.0, 2.0] + [-3.0 - j for j in range(n - 2)]
            # Target strongly prefers a different move -> substantive drift.
            tgt = [2.0, 10.0] + [-3.0 - j for j in range(n - 2)]
            # And the target's move is a blunder (large cp loss) -> quality hit.
            cp = [0, 250] + [40] * (n - 2)
        else:
            src = [float(n - j) for j in range(n)]
            tgt = list(src)
            cp = [0] + [40] * (n - 1)
        results.append(pp.grade_position(pos, src, tgt, cp, th))
    agg = pp.aggregate(results, th)
    assert results[0].source_near_tie is False
    assert results[0].top_agree is False
    assert agg["substantive_disagreements"] == [results[0].id]
    assert agg["agreement_outside_near_tie"] < 1.0
    dec = pp.decide(agg, th, provenance_complete=True)
    assert dec["verdict"] == "degraded"
    assert dec["passed"] is False


def test_centered_score_drift_beyond_tolerance_is_degraded():
    th = _thresholds()
    suite = pp.load_suite()
    results = []
    for i, pos in enumerate(suite["positions"][: max(pp.MIN_SAMPLE, 10)]):
        moves = chess_core.legal_moves_sorted(chess.Board(pos["fen"]))
        n = len(moves)
        src = [float(n - j) for j in range(n)]
        if i == 0:
            # Same ranking (argmax agrees) but the *shape* drifts far beyond the
            # centered tolerance on a non-top move -> centered error failure.
            tgt = list(src)
            tgt[-1] += 5.0
        else:
            tgt = list(src)
        cp = [0] + [30] * (n - 1)
        results.append(pp.grade_position(pos, src, tgt, cp, th))
    agg = pp.aggregate(results, th)
    assert agg["top_move_agreement"] == 1.0  # argmax still agrees everywhere
    assert agg["centered_max_abs_error"] > th["centered_max_abs_error_max"]
    dec = pp.decide(agg, th, provenance_complete=True)
    assert dec["verdict"] == "degraded"
    assert "centered_max_abs_error" in dec["substantive_failed"]


# --------------------------------------------------------------------------- #
# Incomplete legal scores fail closed
# --------------------------------------------------------------------------- #
def test_missing_score_fails_closed():
    n = _n_legal(START)
    with pytest.raises(pp.ScoreError):
        pp._validate_scores([1.0] * (n - 1), n, "source")


def test_nonfinite_score_fails_closed():
    n = _n_legal(START)
    scores = [1.0] * n
    scores[3] = float("nan")
    with pytest.raises(pp.ScoreError):
        pp._validate_scores(scores, n, "source")
    scores[3] = float("inf")
    with pytest.raises(pp.ScoreError):
        pp._validate_scores(scores, n, "source")


def test_misaligned_cp_loss_fails_closed():
    n = _n_legal(START)
    with pytest.raises(pp.ScoreError):
        _grade(START, [float(i) for i in range(n)], [float(i) for i in range(n)],
               [0] * (n - 1))


def test_incomplete_position_forces_inconclusive():
    th = _thresholds()
    suite = pp.load_suite()
    results = []
    for i, pos in enumerate(suite["positions"][: max(pp.MIN_SAMPLE, 10)]):
        moves = chess_core.legal_moves_sorted(chess.Board(pos["fen"]))
        n = len(moves)
        if i == 0:
            # This position could not be scored (a provider ScoreError): record
            # it incomplete, exactly as the runner does.
            results.append(
                pp.PositionResult(
                    id=pos["id"], fen=pos["fen"],
                    primary_stratum=pos["primary_stratum"],
                    strata=list(pos["strata"]), moves_uci=moves,
                    complete_legal_scores=False, error="provider returned None",
                )
            )
        else:
            scores = [float(n - j) for j in range(n)]
            results.append(
                pp.grade_position(pos, scores, list(scores), [0] + [50] * (n - 1), th)
            )
    all_complete = all(r.complete_legal_scores for r in results)
    assert all_complete is False
    # Runner ANDs provenance with all-complete; incomplete evidence -> False.
    dec = pp.decide(pp.aggregate(results, th), th, provenance_complete=all_complete)
    assert dec["verdict"] == "inconclusive"


def test_incomplete_provenance_forces_inconclusive():
    th = _thresholds()
    suite = pp.load_suite()
    results = []
    for pos in suite["positions"][: max(pp.MIN_SAMPLE, 10)]:
        moves = chess_core.legal_moves_sorted(chess.Board(pos["fen"]))
        n = len(moves)
        scores = [float(n - j) for j in range(n)]
        results.append(
            pp.grade_position(pos, scores, list(scores), [0] + [50] * (n - 1), th)
        )
    agg = pp.aggregate(results, th)
    # Everything numerically passes, but provenance is not complete.
    dec = pp.decide(agg, th, provenance_complete=False)
    assert dec["verdict"] == "inconclusive"
    assert dec["checks"]["provenance_complete"] is False


def test_insufficient_sample_forces_inconclusive():
    th = _thresholds()
    suite = pp.load_suite()
    results = []
    for pos in suite["positions"][: pp.MIN_SAMPLE - 1]:  # one short
        moves = chess_core.legal_moves_sorted(chess.Board(pos["fen"]))
        n = len(moves)
        scores = [float(n - j) for j in range(n)]
        results.append(
            pp.grade_position(pos, scores, list(scores), [0] + [50] * (n - 1), th)
        )
    dec = pp.decide(pp.aggregate(results, th), th, provenance_complete=True)
    assert dec["verdict"] == "inconclusive"
    assert dec["checks"]["sufficient_sample"] is False


# --------------------------------------------------------------------------- #
# Deterministic bootstrap bounds
# --------------------------------------------------------------------------- #
def test_bootstrap_is_deterministic_and_bounds_mean():
    deltas = [0.0, 0.0, 10.0, 0.0, 5.0, 0.0, 0.0, 20.0, 0.0, 0.0]
    a = pp.bootstrap_upper_bound(deltas, 4000, 0.95, 299000)
    b = pp.bootstrap_upper_bound(deltas, 4000, 0.95, 299000)
    assert a == b  # byte-identical for a fixed seed
    mean = sum(deltas) / len(deltas)
    assert a >= mean  # one-sided *upper* bound
    assert pp.bootstrap_upper_bound([0.0] * 12, 2000, 0.95, 1) == 0.0


def test_regret_and_blunder_increase_bound_failures_are_degraded():
    th = _thresholds()
    suite = pp.load_suite()
    results = []
    positions = suite["positions"][: max(pp.MIN_SAMPLE + 4, 12)]
    for i, pos in enumerate(positions):
        moves = chess_core.legal_moves_sorted(chess.Board(pos["fen"]))
        n = len(moves)
        # Every position is a within-band near-tie flip: the two providers pick
        # different (near-equal by logprob) top moves, and the target's pick
        # systematically loses far more cp -- a paired regret/blunder increase
        # the bootstrap upper bound must catch even though agreement *outside*
        # the near-tie band stays perfect.
        src = [0.02, 0.0] + [-4.0 - j for j in range(n - 2)]
        tgt = [0.0, 0.02] + [-4.0 - j for j in range(n - 2)]
        cp = [0, 200] + [40] * (n - 2)  # target's move loses 200cp -> blunder
        results.append(pp.grade_position(pos, src, tgt, cp, th))
    agg = pp.aggregate(results, th)
    # Every flip is a within-band near-tie, so top agreement outside the band is
    # perfect, yet the target systematically blunders -> regret/blunder deltas.
    assert agg["mean_regret_delta_cp"] > 0
    assert agg["blunder_prob_delta"] > 0
    assert agg["regret_increase_bootstrap_upper"] > 0
    dec = pp.decide(agg, th, provenance_complete=True)
    # Regret and/or blunder bound failures are substantive quality failures.
    assert dec["verdict"] == "degraded"
    assert any(
        c in dec["substantive_failed"]
        for c in ("regret_increase_bounded", "blunder_prob_increase_bounded")
    )


# --------------------------------------------------------------------------- #
# Evidence binding + canonical hash
# --------------------------------------------------------------------------- #
def _passing_results(th, suite):
    results = []
    for pos in suite["positions"]:
        moves = chess_core.legal_moves_sorted(chess.Board(pos["fen"]))
        n = len(moves)
        scores = [float(n - j) for j in range(n)]
        results.append(
            pp.grade_position(pos, scores, list(scores), [0] + [30] * (n - 1), th)
        )
    return results


def test_evidence_binds_and_hash_is_self_consistent(tmp_path):
    suite = pp.load_suite()
    th = suite["thresholds"]
    results = _passing_results(th, suite)
    agg = pp.aggregate(results, th)
    dec = pp.decide(agg, th, provenance_complete=True)
    assert dec["verdict"] == "equivalent"

    source_entry = {"id": "src-1", "sampler_path": "tinker://run-src/sampler_weights/final"}
    target_entry = {
        "id": "tgt-1",
        "sampler_path": "fireworks://accounts/a/models/ft-x#dep-abc",
        "metrics": {"elo_ladder": 1234},
    }
    manifest_path = tmp_path / "provenance.json"
    manifest_body = {"input_manifest_complete": True, "inputs": ["x"]}
    manifest_path.write_text(json.dumps(manifest_body))
    provenance = {
        "path": str(manifest_path),
        "sha256": pp.canonical_sha256(manifest_body),
        "hash_mode": "canonical",
        "input_manifest_complete": True,
    }

    evidence = pp.build_evidence(
        source_entry=source_entry, target_entry=target_entry, suite=suite,
        suite_path=pp.DEFAULT_SUITE_PATH, provenance=provenance, results=results,
        aggregate_metrics=agg, decision=dec, created_at="2024-01-01T00:00:00+00:00",
        depth=12,
    )
    evidence = pp._finalize_evidence(evidence)

    # Required binding fields present.
    assert evidence["source"]["checkpoint_id"] == "src-1"
    assert evidence["target"]["checkpoint_id"] == "tgt-1"
    assert evidence["target"]["deployment"] == "dep-abc"
    assert evidence["suite"]["version"] == suite["version"]
    assert evidence["suite"]["hash"] == suite["suite_hash"]
    assert evidence["provenance"]["input_manifest_complete"] is True
    assert evidence["status"] == "complete"
    assert evidence["legal_scores_complete"] is True
    assert all(p["complete_legal_scores"] for p in evidence["positions"])
    assert evidence["passed"] is True
    assert evidence["verdict"] == "equivalent"
    assert evidence["audit_impl_version"] == pp.AUDIT_IMPL_VERSION
    assert evidence["created_at"] == "2024-01-01T00:00:00+00:00"

    # Canonical hash is over the body sans the hash field, and reproducible.
    body = {k: v for k, v in evidence.items() if k != "evidence_hash"}
    assert evidence["evidence_hash"] == pp.canonical_sha256(body)

    # Atomic write round-trips byte-for-byte to the same canonical hash.
    out = tmp_path / "tgt-1.json"
    written = pp.write_evidence(evidence, "tgt-1", out_path=str(out))
    reloaded = json.loads(open(written).read())
    body2 = {k: v for k, v in reloaded.items() if k != "evidence_hash"}
    assert reloaded["evidence_hash"] == pp.canonical_sha256(body2)
    assert reloaded["evidence_hash"] == evidence["evidence_hash"]


def test_parity_metrics_record_matches_gate_contract(tmp_path):
    suite = pp.load_suite()
    th = suite["thresholds"]
    results = _passing_results(th, suite)
    agg = pp.aggregate(results, th)
    dec = pp.decide(agg, th, provenance_complete=True)

    source_entry = {"id": "src-1", "sampler_path": "tinker://run-src/sampler_weights/final"}
    target_entry = {"id": "tgt-1", "sampler_path": "fireworks://accounts/a/models/ft-x#dep-abc"}
    manifest_body = {"input_manifest_complete": True}
    manifest_path = tmp_path / "provenance.json"
    manifest_path.write_text(json.dumps(manifest_body))
    provenance = {
        "path": str(manifest_path),
        "sha256": pp.canonical_sha256(manifest_body),
        "hash_mode": "canonical",
        "input_manifest_complete": True,
    }
    evidence = pp._finalize_evidence(
        pp.build_evidence(
            source_entry=source_entry, target_entry=target_entry, suite=suite,
            suite_path=pp.DEFAULT_SUITE_PATH, provenance=provenance, results=results,
            aggregate_metrics=agg, decision=dec,
            created_at="2024-01-01T00:00:00+00:00", depth=12,
        )
    )
    evidence_path = str(tmp_path / "tgt-1.json")
    record = pp.parity_metrics_record(
        evidence=evidence, evidence_path=evidence_path,
        provenance=provenance, suite=suite,
    )
    # Every field the checkpoints promotion gate reads is present and bound.
    assert record["source_checkpoint_id"] == "src-1"
    assert record["source_sampler_path"] == source_entry["sampler_path"]
    assert record["target_checkpoint_id"] == "tgt-1"
    assert record["target_sampler_path"] == target_entry["sampler_path"]
    assert record["suite_version"] == suite["version"]
    assert record["suite_hash"] == suite["suite_hash"]
    assert record["passed"] is True
    assert record["verdict"] == "equivalent"
    assert record["report"]["hash_mode"] == "canonical"
    assert record["report"]["sha256"] == pp.canonical_sha256(evidence)
    assert record["manifest"]["path"] == str(manifest_path)
    assert record["manifest"]["sha256"] == provenance["sha256"]


def test_annotate_target_metrics_merges_without_default(tmp_path):
    target_entry = {"id": "tgt-1", "metrics": {"elo_ladder": 1500, "keep": "me"}}
    record = {"verdict": "equivalent", "passed": True}
    merged = pp.annotate_target_metrics(target_entry, record)
    # Merged, existing metrics preserved, input untouched, no default set.
    assert merged["provider_parity"] == record
    assert merged["elo_ladder"] == 1500
    assert merged["keep"] == "me"
    assert "provider_parity" not in (target_entry.get("metrics") or {})
    assert "default" not in merged


def test_annotate_source_metrics_keeps_prior_copy_audits():
    source = {
        "id": "src",
        "metrics": {
            "keep": "me",
            "provider_copy_audits": {"old": {"verdict": "equivalent"}},
        },
    }
    record = {
        "target_checkpoint_id": "new",
        "target_sampler_path": "fireworks://m#d",
        "suite_version": "v1",
        "suite_hash": "abc",
        "verdict": "degraded",
        "passed": False,
        "created_at": "2026-07-29T00:00:00Z",
        "report": {"path": "r", "sha256": "1", "hash_mode": "canonical"},
        "manifest": {"path": "m", "sha256": "2", "hash_mode": "canonical"},
    }
    merged = pp.annotate_source_metrics(source, record)
    assert merged["keep"] == "me"
    assert merged["provider_copy_audits"]["old"]["verdict"] == "equivalent"
    assert merged["provider_copy_audits"]["new"]["verdict"] == "degraded"
    assert "provider_copy_audits" in source["metrics"]
    assert "new" not in source["metrics"]["provider_copy_audits"]


# --------------------------------------------------------------------------- #
# Expensive-audit progress: exact resume only, stale/tampered data fails closed
# --------------------------------------------------------------------------- #
def _progress_fixture():
    suite = pp.load_suite()
    pos = suite["positions"][0]
    _board, moves, prompt, completions = pp.render_position_inputs(pos)
    result = pp.PositionResult(
        id=pos["id"],
        fen=pos["fen"],
        primary_stratum=pos["primary_stratum"],
        strata=list(pos["strata"]),
        moves_uci=moves,
        rendered_prompt=prompt,
        rendered_completions=completions,
        complete_legal_scores=False,
        error="interrupted provider call",
    )
    source = {"id": "src", "sampler_path": "tinker://src/sampler"}
    target = {"id": "tgt", "sampler_path": "fireworks://m#deployment/d"}
    provenance = {"path": "manifest.json", "sha256": "abc"}
    binding = pp.progress_binding(
        source_entry=source,
        target_entry=target,
        suite=suite,
        provenance=provenance,
        depth=12,
    )
    return suite, result, source, target, provenance, binding


def test_audit_progress_round_trips_exact_binding(tmp_path):
    suite, result, _source, _target, _provenance, binding = _progress_fixture()
    path = tmp_path / "audit.progress.json"
    pp.write_progress(
        str(path),
        binding=binding,
        created_at="2026-07-29T00:00:00Z",
        results=[result],
    )
    created, loaded = pp.load_progress(
        str(path), binding=binding, suite=suite
    )
    assert created == "2026-07-29T00:00:00Z"
    assert loaded[result.id].to_dict() == result.to_dict()


def test_audit_progress_rejects_stale_source_deployment_or_depth(tmp_path):
    suite, result, source, target, provenance, binding = _progress_fixture()
    path = tmp_path / "audit.progress.json"
    pp.write_progress(
        str(path), binding=binding, created_at="now", results=[result]
    )
    for stale in (
        pp.progress_binding(
            source_entry={**source, "sampler_path": "tinker://src/NEW"},
            target_entry=target, suite=suite, provenance=provenance, depth=12,
        ),
        pp.progress_binding(
            source_entry=source,
            target_entry={**target, "sampler_path": "fireworks://m#deployment/NEW"},
            suite=suite, provenance=provenance, depth=12,
        ),
        pp.progress_binding(
            source_entry=source, target_entry=target, suite=suite,
            provenance=provenance, depth=13,
        ),
    ):
        with pytest.raises(RuntimeError, match="stale provider parity progress"):
            pp.load_progress(str(path), binding=stale, suite=suite)


def test_audit_progress_rejects_tamper(tmp_path):
    suite, result, _source, _target, _provenance, binding = _progress_fixture()
    path = tmp_path / "audit.progress.json"
    pp.write_progress(
        str(path), binding=binding, created_at="now", results=[result]
    )
    body = json.loads(path.read_text())
    body["positions"][0]["error"] = "tampered"
    path.write_text(json.dumps(body))
    with pytest.raises(RuntimeError, match="progress hash mismatch"):
        pp.load_progress(str(path), binding=binding, suite=suite)
