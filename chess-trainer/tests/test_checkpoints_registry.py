"""Guard test: the shipped checkpoint registry file must be valid JSON.

A malformed ``checkpoints.example.json`` breaks *every* code path that loads a
checkpoint — the trainer resume, the webapp's checkpoint dropdown, and every
benchmark. This has regressed once when a rebase merge split a flat pointer across
the closing brace, so we pin it with a cheap strict-parse test.
"""

from __future__ import annotations

import json
import os

from chess_trainer import checkpoints

# The shipped registry lives at <repo>/chess-trainer/checkpoints.example.json.
# Resolve it relative to this test file so the check is independent of the CWD
# (the code's own _POINTER_FILE is relative to the workspace root, but pytest
# runs from the chess-trainer/ package dir).
_REGISTRY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "checkpoints.example.json",
)


def test_checkpoints_json_is_valid_and_well_formed():
    path = _REGISTRY_PATH
    assert os.path.exists(path), f"registry file missing: {path}"

    # Strict parse: raises (and fails the test) on any trailing "Extra data".
    with open(path) as f:
        data = json.load(f)

    assert isinstance(data, dict), "registry root must be a JSON object"

    # The append-only registry must be present and internally consistent.
    reg = data.get(checkpoints.REGISTRY)
    assert isinstance(reg, dict), "missing 'registry' object"
    entries = reg.get("checkpoints")
    assert isinstance(entries, list) and entries, "registry has no checkpoints"

    ids = [e["id"] for e in entries]
    assert len(ids) == len(set(ids)), f"duplicate checkpoint ids: {ids}"

    default = reg.get("default")
    assert default in ids, f"default {default!r} not among registered ids {ids}"

    # Every entry needs a sampler path to be selectable/playable.
    for e in entries:
        assert e.get("sampler_path"), f"checkpoint {e.get('id')} has no sampler_path"


# --------------------------------------------------------------------------- #
# Archiving (soft retirement) semantics
# --------------------------------------------------------------------------- #
def _seed(n=3, stage="rl"):
    ids = []
    for i in range(n):
        ids.append(checkpoints.register_checkpoint(stage, f"tinker://x/{stage}{i}"))
    return ids


def test_archive_hides_from_listing_but_keeps_get_by_id():
    ids = _seed(3)
    checkpoints.archive_checkpoints([ids[1]], reason="closed lane")
    listed = [e["id"] for e in checkpoints.list_checkpoints()]
    assert ids[1] not in listed and ids[0] in listed and ids[2] in listed
    # include_archived re-includes it; exact-id lookup always resolves.
    all_ids = [e["id"] for e in checkpoints.list_checkpoints(include_archived=True)]
    assert ids[1] in all_ids
    entry = checkpoints.get_checkpoint(ids[1])
    assert entry and entry["archived"] and entry["archived_reason"] == "closed lane"


def test_archive_refuses_default_and_explain_default(monkeypatch):
    ids = _seed(2)  # first registered becomes default
    import pytest
    with pytest.raises(ValueError, match="pinned default"):
        checkpoints.archive_checkpoints([ids[0]])
    mix_id = checkpoints.register_checkpoint("mixf_sft", "tinker://x/mix")
    assert checkpoints.explain_default_id() == mix_id
    with pytest.raises(ValueError, match="explain default"):
        checkpoints.archive_checkpoints([mix_id])
    # EXPLAIN_CHECKPOINT_ID override wins.
    monkeypatch.setenv("EXPLAIN_CHECKPOINT_ID", ids[1])
    assert checkpoints.explain_default_id() == ids[1]


def test_archive_batch_is_all_or_nothing():
    ids = _seed(3)
    import pytest
    with pytest.raises(KeyError):
        checkpoints.archive_checkpoints([ids[1], "nope-00000000"])
    # The valid id in the failed batch must not have been archived.
    assert not (checkpoints.get_checkpoint(ids[1]) or {}).get("archived")


def test_unarchive_restores_entry():
    ids = _seed(2)
    checkpoints.archive_checkpoints([ids[1]], reason="oops")
    checkpoints.unarchive_checkpoints([ids[1]])
    entry = checkpoints.get_checkpoint(ids[1])
    assert "archived" not in entry and "archived_reason" not in entry
    assert ids[1] in [e["id"] for e in checkpoints.list_checkpoints()]


def test_explain_default_skips_archived_mix():
    _seed(1)
    old_mix = checkpoints.register_checkpoint("mixf_sft", "tinker://x/mix-old")
    new_mix = checkpoints.register_checkpoint("mixf_sft", "tinker://x/mix-new")
    assert checkpoints.explain_default_id() == new_mix
    checkpoints.archive_checkpoints([old_mix])  # allowed: not the explain default
    assert checkpoints.explain_default_id() == new_mix
