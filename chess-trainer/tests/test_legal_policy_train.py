import math

from chess_trainer.legal_policy_train import _logical_datums, matched_exposure_summary


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


def _mass(datum):
    return sum(datum.loss_fn_inputs["weights"].to_numpy().tolist())


def test_target_replacement_matches_reference_completion_weight_mass():
    row = {
        "reference": {"prompt": "P", "completion": "ABCDE"},
        "target": {
            "prompt": "Q",
            "actions": [
                {"completion": "XX", "target_prob": 0.25},
                {"completion": "YYYY", "target_prob": 0.75},
            ],
        },
    }
    datums, _, mass = _logical_datums(_Tok(), row, treatment=True)
    assert len(datums) == 2
    assert math.isclose(mass, 5.0, abs_tol=1e-6)
    assert math.isclose(sum(_mass(d) for d in datums), 5.0, abs_tol=1e-6)
    # One common scale preserves the target ratio after accounting for token
    # counts: total action masses are proportional to q * action length.
    assert math.isclose(_mass(datums[1]) / _mass(datums[0]), 6.0, rel_tol=1e-6)


def test_control_ignores_target_and_uses_one_ordinary_datum():
    row = {
        "reference": {"prompt": "P", "completion": "ABC"},
        "target": {
            "prompt": "Q",
            "actions": [{"completion": "ZZ", "target_prob": 1.0}],
        },
    }
    datums, _, mass = _logical_datums(_Tok(), row, treatment=False)
    assert len(datums) == 1
    assert math.isclose(mass, 3.0)
    assert math.isclose(_mass(datums[0]), 3.0)


def test_matched_exposure_summary_counts_same_logical_interfaces():
    rows = [
        {"kind": "commentary", "reference": {}},
        {"kind": "terse", "reference": {}, "target": {"actions": []}},
        {"kind": "terse", "reference": {}},
    ]
    control = matched_exposure_summary(rows, False)
    treatment = matched_exposure_summary(rows, True)
    assert control["logical_examples"] == treatment["logical_examples"] == 3
    assert control["commentary_examples"] == treatment["commentary_examples"] == 1
    assert control["terse_examples"] == treatment["terse_examples"] == 2
    assert control["target_positions"] == 0
    assert treatment["target_positions"] == 1

def test_commentary_weight_scales_only_commentary_rows():
    comm = {"kind": "commentary", "reference": {"prompt": "P", "completion": "ABC"}}
    terse = {"kind": "terse", "reference": {"prompt": "P", "completion": "ABC"}}
    d_c, _, m_c = _logical_datums(_Tok(), comm, treatment=False, commentary_weight=4.0)
    d_t, _, m_t = _logical_datums(_Tok(), terse, treatment=False, commentary_weight=4.0)
    assert math.isclose(_mass(d_c[0]), 12.0)
    assert math.isclose(m_c, 12.0)
    assert math.isclose(_mass(d_t[0]), 3.0)
    assert math.isclose(m_t, 3.0)


def test_commentary_weight_changes_signature(tmp_path):
    from chess_trainer.config import Config
    from chess_trainer.legal_policy_train import _signature

    sched = tmp_path / "s.jsonl"
    sched.write_text('{"kind":"terse","reference":{"prompt":"P","completion":"A"}}\n')
    cfg = Config()
    a = _signature("control", str(sched), "tinker://x", cfg, 4, 1.0)
    b = _signature("control", str(sched), "tinker://x", cfg, 4, 4.0)
    assert a != b
