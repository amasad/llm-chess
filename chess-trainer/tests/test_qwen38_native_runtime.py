import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import chess
import pytest

from chess_trainer.qwen38_hf_eval import MODEL_ID, MODEL_REVISION
from chess_trainer import qwen38_native_runtime as runtime_module
from chess_trainer.qwen38_native_runtime import (
    GeneratedPresencePenalty,
    NATIVE_EOS_TOKEN_IDS,
    NativeRuntime,
    native_messages,
    parse_native_completion,
    validate_interface_snapshot,
)


def _manifest(root, *, revision=MODEL_REVISION):
    files = []
    for name in ("README.md", "chat_template.jinja", "generation_config.json"):
        data = (root / name).read_bytes()
        files.append(
            {
                "path": name,
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
            }
        )
    return {"model_id": MODEL_ID, "model_revision": revision, "files": files}


def test_interface_snapshot_verifies_all_three_files(tmp_path, monkeypatch):
    for name in ("README.md", "chat_template.jinja", "generation_config.json"):
        (tmp_path / name).write_text(name)
    path = tmp_path / "interface.json"
    manifest = _manifest(tmp_path)
    monkeypatch.setattr(
        runtime_module,
        "INTERFACE_HASHES",
        {entry["path"]: entry["sha256"] for entry in manifest["files"]},
    )
    path.write_text(json.dumps(manifest))

    result = validate_interface_snapshot(tmp_path, path)

    assert result["files_verified"] == 3
    assert result["manifest_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_interface_snapshot_fails_closed_on_revision_and_hash(tmp_path, monkeypatch):
    for name in ("README.md", "chat_template.jinja", "generation_config.json"):
        (tmp_path / name).write_text(name)
    path = tmp_path / "interface.json"
    path.write_text(json.dumps(_manifest(tmp_path, revision="wrong")))
    with pytest.raises(RuntimeError, match="revision"):
        validate_interface_snapshot(tmp_path, path)

    manifest = _manifest(tmp_path)
    monkeypatch.setattr(
        runtime_module,
        "INTERFACE_HASHES",
        {entry["path"]: entry["sha256"] for entry in manifest["files"]},
    )
    manifest["files"][0]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError, match="pinned hash"):
        validate_interface_snapshot(tmp_path, path)


def test_native_messages_include_history_only_when_present():
    board = chess.Board()
    start = native_messages(board)
    assert "FEN: " + board.fen() in start[0]["content"]
    assert "Moves so far:" not in start[0]["content"]
    assert "legal" not in start[0]["content"].lower()

    board.push_uci("e2e4")
    board.push_uci("e7e5")
    text = native_messages(board)[0]["content"]
    assert "Moves so far: e2e4 e7e5" in text
    assert "<move>uci</move>" in text


def test_native_parse_requires_exact_untrimmed_final_after_thinking():
    good = parse_native_completion(
        "brief thought</think><move>e2e4</move>", thinking=True
    )
    assert good == {
        "thinking": "brief thought",
        "text_after_think": "<move>e2e4</move>",
        "final_answer": "<move>e2e4</move>",
        "move_uci": "e2e4",
        "format_ok": True,
    }
    separated = parse_native_completion(
        "brief thought</think>\n<move>e2e4</move><|endoftext|>", thinking=True
    )
    assert separated["format_ok"]
    assert separated["text_after_think"].startswith("\n")
    assert not parse_native_completion("<move>e2e4</move>", thinking=True)[
        "format_ok"
    ]
    malformed = parse_native_completion("<move>e2e4", thinking=False)
    assert malformed["final_answer"] is None
    assert malformed["text_after_think"] == "<move>e2e4"


class _Tensor:
    def __init__(self, values):
        self.values = values
        self.shape = (1, len(values))

    def __getitem__(self, key):
        if isinstance(key, tuple):
            row, part = key
            assert row == 0
            return _Tensor(self.values[part])
        if isinstance(key, slice):
            return _Tensor(self.values[key])
        if key == 0:
            return _Tensor(self.values)
        return self.values[key]

    def tolist(self):
        return list(self.values)

    def to(self, _device):
        return self


class _Inference:
    def __enter__(self):
        return None

    def __exit__(self, *_args):
        return False


class _Torch:
    class cuda:
        @staticmethod
        def manual_seed_all(_seed):
            pass

    @staticmethod
    def manual_seed(_seed):
        pass

    @staticmethod
    def inference_mode():
        return _Inference()


class _Tokenizer:
    eos_token_id = 248044

    def apply_chat_template(self, *_args, **_kwargs):
        return "native prompt"

    def __call__(self, _prompt, **_kwargs):
        return {"input_ids": _Tensor([10, 11]), "attention_mask": _Tensor([1, 1])}

    def decode(self, ids, **_kwargs):
        assert ids == [25, 248046]
        return "<move>e2e4</move><|im_end|>"


class _Model:
    def generate(self, **kwargs):
        self.kwargs = kwargs
        return _Tensor([10, 11, 25, 248046])


def test_native_generation_uses_dual_eos_without_string_stop():
    runtime = NativeRuntime.__new__(NativeRuntime)
    runtime.tokenizer = _Tokenizer()
    runtime.model = _Model()
    runtime.torch = _Torch()
    runtime.device = "fake"
    calls = []
    runtime.before_call = lambda: calls.append("gate")
    result = runtime.generate(
        chess.Board(),
        {
            "id": "native_direct_greedy",
            "interface": "native_direct",
            "sampled": False,
            "max_new_tokens": 128,
            "presence_penalty": 0.0,
            "reasoning_effort": "low",
        },
        7,
    )

    assert calls == ["gate"]
    assert runtime.model.kwargs["eos_token_id"] == NATIVE_EOS_TOKEN_IDS
    assert "stopping_criteria" not in runtime.model.kwargs
    assert runtime.model.kwargs["min_p"] == 0.0
    assert runtime.model.kwargs["repetition_penalty"] == 1.0
    assert result["stop_reason"] == "eos"


class _Vector:
    def __init__(self, values):
        self.values = values

    def numel(self):
        return len(self.values)

    def unique(self):
        return sorted(set(self.values))


class _InputRows:
    shape = (1, 5)

    def __getitem__(self, key):
        row, part = key
        assert row == 0
        return _Vector([7, 6, 8, 8, 9][part])


class _Selection:
    def __init__(self, parent, row, token_ids):
        self.parent = parent
        self.row = row
        self.token_ids = token_ids

    def __isub__(self, amount):
        for token_id in self.token_ids:
            self.parent.values[self.row][token_id] -= amount
        return self


class _Scores:
    def __init__(self, values):
        self.values = [list(row) for row in values]

    def clone(self):
        return _Scores(self.values)

    def __getitem__(self, key):
        row, token_ids = key
        return _Selection(self, row, token_ids)

    def __setitem__(self, key, value):
        # Augmented assignment writes its already-applied selection back.
        assert isinstance(value, _Selection)


def test_presence_penalty_uses_unique_generated_tokens_only():
    scores = _Scores([[0.0] * 12])
    adjusted = GeneratedPresencePenalty(prompt_length=2, penalty=1.5)(
        _InputRows(), scores
    )

    # Prompt-only token 7 is untouched; generated 8 (despite repetition) and 9
    # each receive one additive presence penalty.
    assert adjusted.values[0][7] == 0.0
    assert adjusted.values[0][8] == -1.5
    assert adjusted.values[0][9] == -1.5
    assert scores.values[0][8] == 0.0


TEMPLATE = (
    Path(__file__).resolve().parents[1]
    / "docs/research/qwen38_native/upstream/chat_template.jinja"
)


@pytest.fixture
def preflight_imports(monkeypatch):
    """No torch, weights, GPU, or network required for image-drift regressions."""
    modules = {
        "jinja2": SimpleNamespace(__version__="3.1.0"),
        "PIL": SimpleNamespace(__version__="10.0.0"),
        "transformers": SimpleNamespace(),
        "transformers.models.qwen3_5.modeling_qwen3_5": SimpleNamespace(
            Qwen3_5ForConditionalGeneration=object
        ),
        "transformers.image_utils": SimpleNamespace(),
        "accelerate": SimpleNamespace(),
    }
    calls = []

    def load(name):
        calls.append(name)
        result = modules[name]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(runtime_module.importlib, "import_module", load)
    monkeypatch.setattr(runtime_module, "validate_transformers_install",
                        lambda module: calls.append("revision"))
    monkeypatch.setattr(runtime_module, "validate_native_template",
                        lambda path: calls.append("template") or {"ok": True})
    return modules, calls


def test_preflight_checks_versions_concrete_model_and_template(preflight_imports):
    modules, calls = preflight_imports
    result = runtime_module.native_environment_preflight(TEMPLATE)
    assert result["dependencies"] == {"Jinja2": "3.1.0", "Pillow": "10.0.0"}
    assert set(modules) <= set(calls)
    assert "revision" in calls
    assert calls[-1] == "template"


@pytest.mark.parametrize("module,distribution,version", [
    ("jinja2", "Jinja2", "3.0.3"),
    ("PIL", "Pillow", "9.5.0"),
    ("PIL", "Pillow", "10.0.0rc1"),
    ("jinja2", "Jinja2", "invalid"),
])
def test_preflight_rejects_old_or_invalid_versions(
    preflight_imports, module, distribution, version
):
    modules, calls = preflight_imports
    modules[module].__version__ = version
    with pytest.raises(RuntimeError, match=distribution):
        runtime_module.native_environment_preflight(TEMPLATE)
    assert "template" not in calls


@pytest.mark.parametrize("module", [
    "jinja2", "PIL", "transformers.models.qwen3_5.modeling_qwen3_5",
    "transformers.image_utils", "accelerate",
])
def test_preflight_fails_closed_on_missing_or_broken_import(preflight_imports, module):
    modules, _ = preflight_imports
    modules[module] = ImportError("broken guest image")
    with pytest.raises(RuntimeError, match="broken guest image"):
        runtime_module.native_environment_preflight(TEMPLATE)


def test_preflight_rejects_wrong_transformers_revision(preflight_imports, monkeypatch):
    def wrong_revision(_module):
        raise RuntimeError("Transformers revision mismatch")

    monkeypatch.setattr(runtime_module, "validate_transformers_install", wrong_revision)
    with pytest.raises(RuntimeError, match="revision mismatch"):
        runtime_module.native_environment_preflight(TEMPLATE)


def test_pinned_native_template_renders_both_modes_without_download(monkeypatch):
    from transformers.utils import chat_template_utils

    render = chat_template_utils.render_jinja_template
    modes = []

    def tracked_render(**kwargs):
        modes.append(kwargs["enable_thinking"])
        return render(**kwargs)

    monkeypatch.setattr(chat_template_utils, "render_jinja_template", tracked_render)
    assert runtime_module.validate_native_template(TEMPLATE)["modes_checked"] == [
        "direct", "thinking"
    ]
    assert modes == [False, True]


def test_native_template_rejects_changed_bytes(tmp_path):
    path = tmp_path / "chat_template.jinja"
    path.write_text("not the pinned template")
    with pytest.raises(RuntimeError, match="hash mismatch"):
        runtime_module.validate_native_template(path)


def test_native_template_rejects_broken_renderer(monkeypatch):
    from transformers.utils import chat_template_utils

    monkeypatch.setattr(chat_template_utils, "render_jinja_template",
                        lambda **kwargs: (["wrong prompt"], []))
    with pytest.raises(RuntimeError, match="incompatible"):
        runtime_module.validate_native_template(TEMPLATE)


def test_runtime_preflight_stops_before_snapshot_or_model_load(monkeypatch, tmp_path):
    def fail(_path):
        raise RuntimeError("image drift")

    monkeypatch.setattr(runtime_module, "native_environment_preflight", fail)
    monkeypatch.setattr(runtime_module, "validate_local_snapshot",
                        lambda *args: pytest.fail("snapshot read before preflight"))
    with pytest.raises(RuntimeError, match="image drift"):
        NativeRuntime(tmp_path, tmp_path / "p.json", tmp_path / "i.json",
                      lambda: pytest.fail("model load"))


def test_bootstrap_keeps_dependency_pins_and_preflight_before_download():
    import re
    from packaging.version import Version

    setup = (Path(__file__).resolve().parents[1]
             / "gpu_box/qwen38_native_setup.sh").read_text()
    for name, minimum in runtime_module.NATIVE_DEPENDENCY_MINIMUMS.items():
        pin = re.search(rf'"{name.lower()}>=([^"]+)"', setup)
        assert pin, f"missing explicit {name} install"
        assert Version(pin[1]) >= Version(minimum)
    blocks = re.findall(r'<<PY\n(.*?)\nPY', setup, re.DOTALL)
    assert "native_environment_preflight(" in blocks[0]
    assert "upstream/chat_template.jinja" in blocks[0]
    assert "snapshot_download(" in blocks[1]
    assert "set -euo pipefail" in setup


@pytest.mark.parametrize("preflight_exit", [0, 23])
def test_bootstrap_only_reaches_download_after_preflight_success(
    tmp_path, preflight_exit
):
    """Run the actual shell with fake executables; never install or download."""
    import os
    import subprocess
    import sys

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "python3"
    stub.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "from pathlib import Path\n"
        "if sys.argv[1:3] == ['-m', 'venv']:\n"
        "    bins = Path(sys.argv[-1]) / 'bin'\n"
        "    bins.mkdir(parents=True)\n"
        "    for name in ('pip', 'python'):\n"
        "        (bins / name).symlink_to(Path(__file__).resolve())\n"
        "elif Path(sys.argv[0]).name == 'python':\n"
        "    script = sys.stdin.read()\n"
        "    if 'receipt = native_environment_preflight(' in script:\n"
        "        print('preflight executed', flush=True)\n"
        "        sys.exit(int(os.environ['PREFLIGHT_EXIT']))\n"
        "    if 'snapshot_download(' in script:\n"
        "        print('download reached', flush=True)\n"
        "        sys.exit(90)\n"
        "    sys.exit(91)\n"
    )
    stub.chmod(0o755)
    setup = Path(__file__).resolve().parents[1] / "gpu_box/qwen38_native_setup.sh"
    result = subprocess.run(
        ["bash", str(setup)],
        env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}",
             "ROOT": str(tmp_path / "run"), "SRC": str(setup.parent.parent),
             "PREFLIGHT_EXIT": str(preflight_exit)},
        capture_output=True, text=True, timeout=10,
    )
    assert "preflight executed" in result.stdout
    assert ("download reached" in result.stdout) == (preflight_exit == 0)
    assert result.returncode == (90 if preflight_exit == 0 else preflight_exit)