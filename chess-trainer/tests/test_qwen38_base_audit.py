"""Offline tests for the exact-model gate; no provider or network calls."""

from chess_trainer import qwen38_base_audit as audit


def _row(provider: str, ids=None, *, error=None):
    return audit.provider_result(
        provider,
        "fake catalog",
        ids,
        scoring_surface="fake scoring surface",
        error=error,
    )


def test_exact_match_is_byte_for_byte_only():
    rejected = [
        "Qwen/Qwen3.8-27B-FP8",
        "Qwen/Qwen3.8-27B-Instruct",
        "Qwen/Qwen3.8-27B-Base",
        "accounts/fireworks/models/qwen3p8-max",
        "Qwen/Qwen3.6-27B",
    ]
    assert not audit.exact_model_present(rejected)
    assert audit.exact_model_present(rejected + [audit.TARGET_MODEL])


def test_absence_stops_before_every_smoke_and_benchmark():
    evidence = audit.build_evidence(
        [
            _row("tinker", ["Qwen/Qwen3.6-27B"]),
            _row("river", ["Qwen/Qwen3.8-27B-FP8"]),
            _row("fireworks", ["accounts/fireworks/models/qwen3p8-max"]),
        ],
        checked_at_utc="2026-08-17T00:00:00+00:00",
    )
    assert evidence["availability"] == "unavailable"
    assert evidence["decision"] == "no_go_until_exact_model_is_available"
    assert evidence["substitution_allowed"] is False
    assert evidence["smoke_performed"] is False
    assert evidence["benchmark_performed"] is False
    for provider in evidence["providers"]:
        assert provider["exact_match"] is False
        assert provider["tokenizer"]["status"] == "not_run"
        assert provider["generation"]["status"] == "not_run"
        assert provider["scoring"]["status"] == "not_run"


def test_catalog_error_is_inconclusive_not_unavailable_or_available():
    evidence = audit.build_evidence(
        [
            _row("tinker", ["Qwen/Qwen3.6-27B"]),
            _row("river", None, error="timeout"),
        ],
        checked_at_utc="2026-08-17T00:00:00+00:00",
    )
    assert evidence["availability"] == "inconclusive"
    assert evidence["providers_with_exact_match"] == []
    assert evidence["decision"] == "stop_and_retry_catalog_queries"


def test_exact_catalog_entry_only_advances_to_bounded_smoke():
    evidence = audit.build_evidence(
        [_row("tinker", [audit.TARGET_MODEL])],
        checked_at_utc="2026-08-17T00:00:00+00:00",
    )
    assert evidence["availability"] == "available_pending_smoke"
    assert evidence["providers_with_exact_match"] == ["tinker"]
    assert evidence["smoke_performed"] is False
    assert evidence["providers"][0]["tokenizer"]["status"] == "pending_smoke"
    assert evidence["providers"][0]["nearby_but_rejected"] == []


def test_report_names_rejected_variant_and_no_benchmark():
    evidence = audit.build_evidence(
        [_row("river", ["Qwen/Qwen3.8-27B-FP8"])],
        checked_at_utc="2026-08-17T00:00:00+00:00",
    )
    report = audit.render_report(evidence)
    assert audit.TARGET_MODEL in report
    assert "Qwen/Qwen3.8-27B-FP8" in report
    assert "not run" in report
    assert "no-substitution" in report
    assert "NO-GO" in report


def test_exact_match_report_does_not_claim_absence_or_no_go():
    evidence = audit.build_evidence(
        [_row("tinker", [audit.TARGET_MODEL])],
        checked_at_utc="2026-08-17T00:00:00+00:00",
    )
    report = audit.render_report(evidence)
    assert "Availability gate passed" in report
    assert "exact byte-for-byte match on tinker" in report
    assert "none of the three" not in report
    assert "NO-GO" not in report
    assert "pending smoke" in report
    assert "absent target" not in report
    assert "pending successful bounded target smoke" in report


def test_catalog_error_report_is_inconclusive_not_no_go():
    evidence = audit.build_evidence(
        [_row("river", None, error="timeout")],
        checked_at_utc="2026-08-17T00:00:00+00:00",
    )
    report = audit.render_report(evidence)
    assert "INCONCLUSIVE" in report
    assert "retry catalog discovery" in report
    assert "none of the three" not in report
    assert "NO-GO" not in report
    assert "absent target" not in report
    assert "catalog discovery incomplete" in report