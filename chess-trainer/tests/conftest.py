"""Shared pytest fixtures and offline fakes for the chess-trainer tests.

The guiding rule: **tests never call Tinker.** The GPU/sampling service is remote,
stochastic, and costs money, so anything that would hit it is replaced by a
deterministic fake here. Stockfish *is* used for real (it is local and, at a fixed
depth with a single thread, deterministic), just at a shallow depth to stay fast.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import chess
import pytest

# Make the `chess_trainer` package importable no matter where pytest is invoked.
ROOT = Path(__file__).resolve().parent.parent  # -> chess-trainer/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_trainer import checkpoints  # noqa: E402
from chess_trainer import dataset_registry  # noqa: E402
from chess_trainer import stockfish_engine as sf  # noqa: E402
from chess_trainer.config import Config  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_checkpoint_registry(monkeypatch, tmp_path):
    """Redirect the checkpoint registry to a per-test temp file.

    Some code paths under test (e.g. campaign finalization calling
    ``register_checkpoint_once``) write straight through to the pointer file.
    Left at its default, that appends test residue into the git-tracked
    ``artifacts/checkpoints.json`` — which has had to be reverted by hand.
    Tests that want a specific registry location can still monkeypatch
    ``checkpoints._POINTER_FILE`` themselves (this fixture runs first).
    """
    monkeypatch.setattr(
        checkpoints, "_POINTER_FILE", str(tmp_path / "checkpoints.test.json")
    )


@pytest.fixture(autouse=True)
def _isolate_dataset_registry(monkeypatch, tmp_path):
    """Redirect the dataset registry to a temp file and disable its backend.

    Same failure class as the checkpoint registry above: ``datasets.json`` is
    git-tracked, and any test that touches dataset code without remembering to
    monkeypatch ``_REGISTRY_FILE`` would append committable junk pointers.
    The object-storage backend is forced off for the same reason as the game
    records fixture below — the bucket id is live in this environment, so a
    forgotten fake would push test slices into shared storage. Tests that
    exercise mirroring re-enable it explicitly against a fake bucket (and can
    still monkeypatch either knob; this fixture runs first).
    """
    monkeypatch.setattr(
        dataset_registry, "_REGISTRY_FILE", str(tmp_path / "datasets.test.json")
    )
    monkeypatch.setenv("DATASET_OBJECT_STORAGE", "0")


@pytest.fixture(autouse=True)
def _isolate_cot_blend_ledger(monkeypatch, tmp_path):
    """Redirect the CoT blend repeat-factor ledger to a per-test temp file.

    The ledger accumulates how many rows of a CoT slice a campaign has already
    blended, so left at its default every test that blends a corpus would both
    write into ``artifacts/`` and inflate the next test's repeat factor until
    the guard fires on an innocent build. Same reasoning as the registry and
    run-status fixtures above.
    """
    monkeypatch.setenv("COT_BLEND_LEDGER", str(tmp_path / "cot_blend_ledger.json"))


@pytest.fixture(autouse=True)
def _isolate_consumption_ledger(monkeypatch, tmp_path):
    """Redirect the consumption ledger (and its id blobs) to a temp dir.

    The ledger is git-tracked and append-only, and every corpus build now gates
    against it, so leaving it at its default would have tests both committing
    phantom training runs and refusing each other's builds as "already
    consumed". Object-storage mirroring is off for the same reason as the game
    records fixture below: the bucket id is live in this environment.
    """
    monkeypatch.setenv("CONSUMPTION_LEDGER",
                       str(tmp_path / "consumption_ledger.jsonl"))
    monkeypatch.setenv("CONSUMPTION_LEDGER_IDS_DIR",
                       str(tmp_path / "consumption_ids"))
    monkeypatch.setenv("CONSUMPTION_LEDGER_OBJECT_STORAGE", "0")
    # The legacy report scan reads the real artifacts tree, which would resolve
    # every synthetic corpus build to production's high-water mark.
    monkeypatch.setenv("CONSUMPTION_SCAN_REPORTS", "0")
    from chess_trainer import consumption_ledger

    consumption_ledger.reset_cache()
    yield
    consumption_ledger.reset_cache()


@pytest.fixture(autouse=True)
def _isolate_run_status_dir(monkeypatch, tmp_path):
    """Redirect run docs, bench logs and lane files to a per-test temp dir.

    ``artifacts/runs/`` is git-tracked (it is the paper's source data), so a
    test that launches a lane or writes a status doc leaves committable
    residue behind -- lane logs and pid files for runs that never existed.
    Same reasoning as the registry fixture above; tests that need the real
    directory can still pass ``dir=`` explicitly.
    """
    # Not created here: several tests assert their tmp_path holds exactly the
    # one file they wrote. Writers makedirs() on demand.
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path / "runs"))


# Captured before pytest imports any test module, so it predates the campaign
# drivers those modules import (see _isolate_campaign_env).
_PRISTINE_PRODMIX = {k: v for k, v in os.environ.items()
                     if k.startswith("PRODMIX_")}


@pytest.fixture(autouse=True)
def _isolate_campaign_env():
    """Undo campaign-driver environment mutations between tests.

    Campaign drivers namespace prodmix's shared corpus/campaign helpers by
    writing ``PRODMIX_*`` at *import* time -- it cannot wait until main(),
    because those helpers read env when they are imported. A test module that
    imports one therefore reconfigures every later test in the same process,
    and because the import happens during collection the damage predates any
    fixture: a campaign that disables the endgame slice made the prodmix
    entrypoint test read a 0% default and fail, but only when run after that
    module, never on its own.
    """
    def _reset_prodmix() -> None:
        for key in [k for k in os.environ if k.startswith("PRODMIX_")]:
            if key not in _PRISTINE_PRODMIX:
                del os.environ[key]
        os.environ.update(_PRISTINE_PRODMIX)

    # Also reset on the way IN: collection imports every test module before the
    # first test runs, so the leak can predate this fixture's first teardown.
    _reset_prodmix()
    saved = dict(os.environ)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)
        _reset_prodmix()


@pytest.fixture(autouse=True)
def _no_game_record_mirroring(monkeypatch):
    """Never let a test upload finished-game records to the real bucket.

    The bucket id is present in the workspace environment, so anything that
    exercises the webapp's game recording would otherwise write live objects
    into shared object storage. Tests that *want* the mirror re-enable it
    against a fake bucket.
    """
    monkeypatch.setenv("GAME_RECORDS_OBJECT_STORAGE", "0")


@pytest.fixture(scope="session")
def engine():
    """One real Stockfish process shared across the test session."""
    with sf.open_engine() as e:
        yield e


@pytest.fixture
def fast_config() -> Config:
    """A Config with a shallow Stockfish depth so reward tests run quickly."""
    cfg = Config()
    cfg.teacher_depth = 6
    cfg.rl_reward_depth = 6  # reward scoring uses this depth
    return cfg


class FakeSample:
    """Mimics ``tinker_io.Sample``: the only field the RL code reads is ``.text``.

    We still populate token_ids/logprobs so the object is a faithful stand-in for
    anything that inspects them.
    """

    def __init__(self, text: str):
        self.text = text
        self.token_ids = [0]
        self.logprobs = [0.0]


_FEN_RE = re.compile(r"^FEN:\s*(.+)$", re.MULTILINE)


def board_from_prompt(prompt: str) -> chess.Board:
    """Recover the board a prompt describes, by reading its ``FEN:`` line.

    Lets an offline fake sampler choose a *legal* move without a tokenizer or any
    model, keeping rollout tests deterministic.
    """
    m = _FEN_RE.search(prompt)
    assert m, f"no FEN line in prompt: {prompt!r}"
    return chess.Board(m.group(1).strip())


def make_fake_sample_moves(move_picker):
    """Build a drop-in replacement for ``tinker_io.sample_moves``.

    ``move_picker(board) -> uci_str`` decides what move the "model" emits for the
    position in the prompt. The returned function matches sample_moves' signature
    ``(client, tokenizer, prompt, num_samples, params) -> list[Sample]``.
    """

    def fake(sampling_client, tokenizer, prompt, num_samples, sampling_params):
        board = board_from_prompt(prompt)
        uci = move_picker(board)
        return [FakeSample(uci) for _ in range(num_samples)]

    return fake
