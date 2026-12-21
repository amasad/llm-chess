"""Offline regression tests for the paid full-weight smoke controller."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from chess_trainer import fullweight2m_smoke as smoke


def test_terminate_or_confirm_absent_does_not_reterminate_expired_box():
    class Provider:
        def listing_absent(self, instance_id):
            assert instance_id == "expired"
            return True

        def terminate(self, instance_id):
            raise AssertionError("expired box must not be terminated again")

    evidence = smoke._terminate_or_confirm_absent(
        Provider(), "expired", reason="smoke_complete")
    assert evidence["confirmed_by"] == "lambda_api_listing_absent"
    assert evidence["reason"] == "smoke_complete"


def test_probe_metrics_accepts_finite_positive_export_and_throughput():
    export_started, rows_per_hour = smoke._probe_metrics({
        "export_started": 1_700_000_000.25,
        "ex_per_h": 1536,
    })
    assert export_started == 1_700_000_000.25
    assert rows_per_hour == 1536.0


@pytest.mark.parametrize("status, message", [
    ({"ex_per_h": 1000}, "export_started"),
    ({"export_started": 1.0}, "ex_per_h"),
    ({"export_started": 1.0, "ex_per_h": 0}, "ex_per_h"),
    ({"export_started": 1.0, "ex_per_h": math.nan}, "ex_per_h"),
    ({"export_started": math.inf, "ex_per_h": 1000}, "export_started"),
])
def test_probe_metrics_rejects_ineligible_status(status, message):
    with pytest.raises(smoke.SmokeFailure, match=message):
        smoke._probe_metrics(status)