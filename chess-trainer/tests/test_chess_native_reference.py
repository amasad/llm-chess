"""Free deterministic contract checks, not evidence that any weights ran."""

import ast
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import pytest

from chess_trainer import chess_native_reference as ref


def test_tokenization_layout():
    tokens = ref.tokenize_fen(chess.STARTING_FEN)
    text = "".join(ref.CHARACTERS[i] for i in tokens)
    assert text == (
        "wrnbqkbnrpppppppp" + "." * 32 + "PPPPPPPPRNBQKBNR"
        "KQkq..0..1.."
    )
    assert tokens.dtype == np.uint8
    assert len(tokens) == 77
    assert ref.tokenize_fen("8/8/8/8/8/8/8/8 b Q - 99 123").shape == (77,)
    with pytest.raises(ValueError):
        ref.tokenize_fen("8/8/8/8/8/8/8/8 b - - 0 1000")


def test_actions_and_sequences():
    assert len(ref.MOVE_TO_ACTION) == 1968
    assert list(ref.MOVE_TO_ACTION.values()) == list(range(1968))
    for u in ("e1g1", "e8c8", "e5d6", "a7a8q", "a7b8n", "h2g1b"):
        assert u in ref.MOVE_TO_ACTION
    for board in ref.smoke_boards():
        moves, rows = ref.action_sequences(board)
        assert rows.shape == (len(moves), 79)
        assert rows.dtype == np.int32
        assert [ref.MOVE_TO_ACTION[m.uci()] for m in moves] == sorted(
            ref.MOVE_TO_ACTION[m.uci()] for m in board.legal_moves
        )
        assert (rows[:, -1] == 0).all()
        assert list(rows[:, -2]) == [ref.MOVE_TO_ACTION[m.uci()] for m in moves]


def test_270m_label_uses_pinned_architecture_and_bounded_smoke_pack():
    assert ref.MODEL_ARCHITECTURES["270M"] == {
        "num_layers": 16, "embedding_dim": 1024, "num_heads": 8,
    }
    assert len(ref.smoke_boards(model="270M")) == 2
    with pytest.raises(ValueError, match="unsupported native model"):
        ref.load_native(Path("."), Path("."), model="136M")


def test_decoding_is_expectation_not_mode_and_not_white_perspective():
    # Action0 has modal low bucket but high expectation; action1 fixed near 0.4.
    probs = np.zeros((2, 128))
    probs[0, [0, 126, 127]] = [0.4, 0.3, 0.3]
    probs[1, 51] = 1
    with np.errstate(divide="ignore"):
        logs = np.log(probs)
    values = ref.expected_values(logs, 2)
    assert values[0] > values[1]
    assert values[1] == (51.5 / 128)
    with pytest.raises(ValueError, match="normalized"):
        ref.expected_values(probs, 2)
    for bad in (np.full((2, 128), np.nan), np.full((2, 128), np.inf)):
        with pytest.raises(ValueError):
            ref.expected_values(bad, 2)


def test_picker_uniform_tie_and_board_history():
    def uniform(rows):
        return np.full((len(rows), 79, 128), -np.log(128))
    policy = ref.ReferencePolicy(uniform)
    for board in ref.smoke_boards():
        before = (board.fen(), list(board.move_stack))
        chosen = policy(board)
        assert chosen == min(board.legal_moves, key=lambda m: ref.MOVE_TO_ACTION[m.uci()])
        assert before == (board.fen(), list(board.move_stack))
    board = ref.smoke_boards()[3]
    moves, _ = ref.action_sequences(board)
    values = ref.repetition_scores(board, moves, np.full(len(moves), .9))
    assert values[[m.uci() for m in moves].index("f6g8")] == .5
    assert .9 in values


def test_terminal_and_invalid_output_fail_loud():
    with pytest.raises(ValueError):
        ref.action_sequences(chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1"))
    with pytest.raises(ValueError, match="shape"):
        ref.ReferencePolicy(lambda rows: np.zeros((len(rows), 128)))(chess.Board())


def _upstream_bodies(path, names, scope):
    """Execute pinned algorithm bodies only; no dependency substitution in runtime.

    Annotation imports are irrelevant to this source-contract check. Native JAX
    parity is a separate blocked/explicit smoke, never inferred from this test.
    """
    tree = ast.parse(path.read_text())
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names
            for target in node.targets for t in ast.walk(target)
        ):
            nodes.append(node)
    nodes.insert(0, ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0))
    exec(compile(ast.fix_missing_locations(ast.Module(nodes, [])), str(path), "exec"), scope)
    return scope


def check_upstream_contract(root: Path):
    """Used by the offline CLI test and a normal test when cached source exists."""
    scope = {"np": np, "chess": chess}
    utils = _upstream_bodies(root / "src/utils.py", {
        "_CHESS_FILE", "_compute_all_possible_actions", "MOVE_TO_ACTION",
        "NUM_ACTIONS", "get_uniform_buckets_edges_values",
    }, scope.copy())
    assert utils["_compute_all_possible_actions"]()[0] == ref.MOVE_TO_ACTION
    assert np.array_equal(utils["get_uniform_buckets_edges_values"](128)[1], ref.BUCKET_VALUES)
    tokenizer = _upstream_bodies(root / "src/tokenizer.py", {
        "_CHARACTERS", "_CHARACTERS_INDEX", "_SPACES_CHARACTERS",
        "SEQUENCE_LENGTH", "tokenize",
    }, scope.copy())
    engine = _upstream_bodies(root / "src/engines/engine.py", {
        "get_ordered_legal_moves",
    }, {**scope, "utils": SimpleNamespace(MOVE_TO_ACTION=ref.MOVE_TO_ACTION)})
    neural = _upstream_bodies(root / "src/engines/neural_engines.py", {
        "NeuralEngine", "ActionValueEngine", "_update_scores_with_repetitions",
    }, {
        **scope, "engine": SimpleNamespace(Engine=object, **engine),
        "utils": SimpleNamespace(MOVE_TO_ACTION=ref.MOVE_TO_ACTION),
        "tokenizer": SimpleNamespace(tokenize=tokenizer["tokenize"]),
    })
    captures = []
    def predictor(rows):
        captures.append(rows.copy())
        # Synthetic deterministic outputs exercise expectation/order, NOT weights.
        rng = np.random.default_rng(73)
        logits = rng.normal(size=(len(rows), 79, 128))
        return logits - np.log(np.exp(logits).sum(axis=-1, keepdims=True))
    upstream = neural["ActionValueEngine"](ref.BUCKET_VALUES, predictor)
    ours = ref.ReferencePolicy(predictor)
    for board in ref.smoke_boards():
        before = (board.fen(), list(board.move_stack))
        assert np.array_equal(tokenizer["tokenize"](board.fen()), ref.tokenize_fen(board.fen()))
        result = ours.analyse(board)
        upstream.analyse(board)
        assert np.array_equal(captures[-1], captures[-2])
        assert result.move == upstream.play(board)
        assert before == (board.fen(), list(board.move_stack))


def test_pinned_upstream_bodies():
    import os
    root = os.environ.get("CHESS_NATIVE_UPSTREAM")
    if not root:
        pytest.skip("Set CHESS_NATIVE_UPSTREAM to hash-verified pinned source for source parity")
    from chess_trainer.chess_native_reference_assets import verify_upstream
    verify_upstream(Path(root))
    check_upstream_contract(Path(root))


def test_smoke_supervisor_enforces_cpu_and_deadline(tmp_path, monkeypatch):
    seen = {}
    class Process:
        def wait(self, *, timeout):
            seen["timeout"] = timeout
            return 0
    def spawn(command, **kwargs):
        seen["command"], seen["options"] = command, kwargs
        return Process()
    monkeypatch.setattr(ref.os, "sched_getaffinity", lambda pid: {3, 4, 5, 6})
    monkeypatch.setattr(ref.subprocess, "Popen", spawn)
    ref.supervised_smoke(tmp_path, tmp_path, tmp_path / "result.json")
    assert "os.sched_setaffinity(0,[3, 4])" in seen["command"][2]
    assert seen["timeout"] == 900
    assert seen["options"]["start_new_session"] is True
    assert seen["options"]["env"]["JAX_PLATFORMS"] == "cpu"


def test_smoke_supervisor_forwards_explicit_model(tmp_path, monkeypatch):
    seen = {}
    class Process:
        def wait(self, *, timeout):
            return 0
    monkeypatch.setattr(ref.os, "sched_getaffinity", lambda pid: {1, 2})
    monkeypatch.setattr(
        ref.subprocess, "Popen",
        lambda command, **kwargs: (seen.update(command=command) or Process()),
    )
    ref.supervised_smoke(tmp_path, tmp_path, tmp_path / "result.json", model="270M")
    assert seen["command"][-2:] == ["--model", "270M"]


def test_smoke_timeout_kills_group_and_cannot_leave_success(tmp_path, monkeypatch):
    import json
    waits, signals = [], []
    class Process:
        pid = 1234
        def wait(self, timeout=None):
            waits.append(timeout)
            if timeout:
                raise ref.subprocess.TimeoutExpired("native-smoke", timeout)
            return -9
        def poll(self):
            return None
    monkeypatch.setattr(ref.subprocess, "Popen", lambda *a, **kw: Process())
    monkeypatch.setattr(ref.os, "killpg", lambda pid, sig: signals.append((pid, sig)))
    out = tmp_path / "result.json"
    with pytest.raises(ref.subprocess.TimeoutExpired):
        ref.supervised_smoke(tmp_path, tmp_path, out)
    assert waits == [900, 5, None]
    assert signals == [(1234, ref.signal.SIGTERM), (1234, ref.signal.SIGKILL)]
    assert json.loads(out.read_text())["passed"] is False