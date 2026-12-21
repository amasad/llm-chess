"""Registry mode declarations: entry_modes / is_explain_capable / modes_from_env.

Every trainer now passes an explicit ``modes`` list at registration (the
campaign knows its corpus composition), so the explain picker no longer relies
on stage-name or corpus-count inference for NEW checkpoints — that inference
is exactly what hid the commscale blend from the explain selector. Inference
remains only as a fallback for entries registered before the field existed.

Registry writes here land in the per-test temp file installed by the autouse
``_isolate_checkpoint_registry`` fixture in conftest.py.
"""

from __future__ import annotations

import os
import re

import pytest

from chess_trainer import checkpoints
from chess_trainer.checkpoints import entry_modes, is_explain_capable


# --------------------------------------------------------------------------- #
# explicit modes win
# --------------------------------------------------------------------------- #
def test_explicit_modes_beat_stage_and_corpus_inference():
    entry = {
        "stage": "cot_rl",  # inference would say ["cot"]
        "metrics": {"corpus": {"terse_rows": 100, "cot_rows": 0}},
        "modes": ["terse", "cot"],
    }
    assert entry_modes(entry) == ["terse", "cot"]
    assert is_explain_capable(entry)


def test_explicit_terse_only_is_not_explain_capable():
    entry = {"stage": "mix_sft", "modes": ["terse"]}  # stage would infer dual
    assert entry_modes(entry) == ["terse"]
    assert not is_explain_capable(entry)


# --------------------------------------------------------------------------- #
# corpus-count inference (legacy entries without the field)
# --------------------------------------------------------------------------- #
def test_corpus_counts_infer_dual_format():
    entry = {
        "stage": "prodv3_sft",  # says nothing about the blend
        "metrics": {"corpus": {"terse_rows": 147200, "cot_rows": 12800}},
    }
    assert entry_modes(entry) == ["terse", "cot"]
    assert is_explain_capable(entry)


def test_corpus_counts_terse_only():
    entry = {"stage": "sft", "metrics": {"corpus": {"terse_rows": 1000, "cot_rows": 0}}}
    assert entry_modes(entry) == ["terse"]
    assert not is_explain_capable(entry)


# --------------------------------------------------------------------------- #
# stage-name fallback (oldest entries: no modes, no corpus counts)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "stage,expected",
    [
        ("mixf2_sft", ["terse", "cot"]),
        ("mix_sft", ["terse", "cot"]),
        ("cot_rl", ["cot"]),
        ("r1z_rl", ["cot"]),
        ("dense_sft", ["dense"]),
        ("value_sft", ["value"]),
        ("rl", ["terse"]),
        ("scale10m_sft", ["terse"]),
    ],
)
def test_stage_name_fallback(stage, expected):
    entry = {"stage": stage, "metrics": {}}
    assert entry_modes(entry) == expected


# --------------------------------------------------------------------------- #
# registration round-trip + validation
# --------------------------------------------------------------------------- #
def test_register_checkpoint_persists_validated_modes():
    cid = checkpoints.register_checkpoint(
        "prodv9_sft", "tinker://x/blend", modes=["Terse", "cot", "terse"]
    )
    entry = checkpoints.get_checkpoint(cid)
    assert entry["modes"] == ["terse", "cot"]  # normalized, deduped, ordered
    assert is_explain_capable(entry)


def test_register_checkpoint_once_replay_keeps_modes():
    a = checkpoints.register_checkpoint_once("rl", "tinker://x/once", modes=["terse"])
    b = checkpoints.register_checkpoint_once("rl", "tinker://x/once", modes=["terse"])
    assert a == b
    assert checkpoints.get_checkpoint(a)["modes"] == ["terse"]


@pytest.mark.parametrize("bad", [["prose"], [], ["terse", "chatty"]])
def test_unknown_or_empty_modes_are_rejected(bad):
    with pytest.raises(ValueError):
        checkpoints.register_checkpoint("sft", "tinker://x/bad", modes=bad)


def test_modes_from_env(monkeypatch):
    monkeypatch.delenv("SFT_MODES", raising=False)
    assert checkpoints.modes_from_env("SFT_MODES") == ["terse"]
    monkeypatch.setenv("SFT_MODES", "terse,cot")
    assert checkpoints.modes_from_env("SFT_MODES") == ["terse", "cot"]
    monkeypatch.setenv("SFT_MODES", " Cot ")
    assert checkpoints.modes_from_env("SFT_MODES") == ["cot"]
    monkeypatch.setenv("SFT_MODES", "junk")
    with pytest.raises(ValueError):
        checkpoints.modes_from_env("SFT_MODES")


# --------------------------------------------------------------------------- #
# end-to-end: a fresh blend registration reaches the explain picker unaided
# --------------------------------------------------------------------------- #
def test_new_blend_checkpoint_is_explain_pickable_without_backfill(monkeypatch):
    monkeypatch.delenv("EXPLAIN_CHECKPOINT_ID", raising=False)
    # A terse-only entry alone offers no explain default...
    checkpoints.register_checkpoint("sft", "tinker://x/terse", modes=["terse"])
    assert checkpoints.explain_default_id() is None
    # ...but a blend registration (non-"mix*" stage name — the commscale
    # failure shape) is picked up purely from its declared modes.
    blend = checkpoints.register_checkpoint(
        "commscale_sft", "tinker://x/commscale", modes=["terse", "cot"]
    )
    assert checkpoints.explain_default_id() == blend


# --------------------------------------------------------------------------- #
# sft_train derives modes from the corpus rows themselves
# --------------------------------------------------------------------------- #
def _terse_row():
    return {"prompt": "p", "completion": " e2e4\n"}


def _cot_row():
    return {"prompt": "p", "completion": " Because ...\n<move>e2e4</move>"}


def test_corpus_modes_blend_registers_dual(monkeypatch):
    from chess_trainer import sft_train

    monkeypatch.delenv("SFT_MODES", raising=False)
    # A blended (~8% CoT) corpus is dual-format with no orchestrator help.
    assert sft_train.corpus_modes([_terse_row()] * 20 + [_cot_row()] * 2) == [
        "terse", "cot",
    ]
    assert sft_train.corpus_modes([_terse_row()]) == ["terse"]
    assert sft_train.corpus_modes([_cot_row()]) == ["cot"]
    assert sft_train.corpus_modes([]) == ["terse"]  # degenerate: safe default


def test_corpus_modes_env_override(monkeypatch):
    from chess_trainer import sft_train

    monkeypatch.setenv("SFT_MODES", "terse,cot")
    assert sft_train.corpus_modes([_terse_row()]) == ["terse", "cot"]


def test_blend_report_modes_feed_registration(monkeypatch):
    """End-to-end shape of the blend lanes: cot_blend's report declares the
    corpus modes and a registration with them is explain-pickable."""
    monkeypatch.delenv("EXPLAIN_CHECKPOINT_ID", raising=False)
    report_modes = ["terse", "cot"]  # what blend_cot_slice reports for a blend
    cid = checkpoints.register_checkpoint(
        "newlane_sft", "tinker://x/newlane", modes=report_modes
    )
    assert checkpoints.explain_default_id() == cid


# --------------------------------------------------------------------------- #
# guard: every registration call site must declare modes explicitly
# --------------------------------------------------------------------------- #
def test_every_register_call_site_declares_modes():
    """Grep-level guard: any ``register_checkpoint(_once)`` call in the package
    (checkpoints.py's own definitions excluded) must pass ``modes=`` — directly
    or via ``checkpoints.modes_from_env(...)``. This is what keeps a future
    lane from silently falling back to stage-name inference (the commscale
    explain-picker failure mode)."""
    pkg = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "chess_trainer"
    )
    offenders: list[str] = []
    for root, _dirs, files in os.walk(pkg):
        if "__pycache__" in root:
            continue
        for name in files:
            if not name.endswith(".py") or name == "checkpoints.py":
                continue
            path = os.path.join(root, name)
            with open(path) as f:
                src = f.read()
            for m in re.finditer(r"register_checkpoint(?:_once)?\s*\(", src):
                # Scan the balanced-paren call expression for a modes= kwarg.
                depth, i = 0, m.end() - 1
                while i < len(src):
                    if src[i] == "(":
                        depth += 1
                    elif src[i] == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    i += 1
                call = src[m.start(): i + 1]
                if "modes=" not in call:
                    line = src[: m.start()].count("\n") + 1
                    offenders.append(f"{os.path.relpath(path, pkg)}:{line}")
    assert not offenders, (
        "register_checkpoint call sites missing an explicit modes= declaration "
        f"(pass modes=[...] or checkpoints.modes_from_env(...)): {offenders}"
    )
