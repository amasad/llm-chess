"""``if __name__ == "__main__"`` must be the last thing a module does.

``python -m chess_trainer.<mod>`` executes the module top to bottom, so any
helper defined *below* the guard does not exist yet when ``main()`` runs. This
is not theoretical: a one-line helper stranded under the guard in the Lichess
bridge would have raised ``NameError`` during ``Challenger`` start-up (the
outgoing-challenge path seeds today's bot-game budget, which calls that
helper) — while every import-based test kept passing, because importing the
module defines the helper before anyone calls it.

Two checks: the structural invariant across every module, and a runtime
reproduction for the bridge that executes the module in `__main__` order and
then exercises the start-up path that tripped over it.
"""

import ast
import pathlib

import pytest

PKG = pathlib.Path(__file__).resolve().parents[1] / "chess_trainer"


def _main_guard_index(tree: ast.Module) -> int | None:
    for i, node in enumerate(tree.body):
        if isinstance(node, ast.If) and "__main__" in ast.dump(node.test):
            return i
    return None


def test_main_guard_is_the_last_top_level_statement():
    offenders = {}
    for path in sorted(PKG.rglob("*.py")):
        tree = ast.parse(path.read_text())
        idx = _main_guard_index(tree)
        if idx is None or idx == len(tree.body) - 1:
            continue
        stranded = [
            getattr(n, "name", type(n).__name__) for n in tree.body[idx + 1:]
        ]
        offenders[path.relative_to(PKG.parent).as_posix()] = stranded
    assert not offenders, (
        "these modules define things after their __main__ guard, so those names "
        "do not exist when the module is run with `python -m`: " + repr(offenders)
    )


def test_lichess_bridge_startup_path_runs_in_main_order(monkeypatch, tmp_path):
    """Execute the bridge exactly as `python -m` would — module body up to the
    guard, nothing below it — and then run the Challenger start-up path.
    """
    monkeypatch.setenv("RUN_STATUS_DIR", str(tmp_path / "runs"))
    source = (PKG / "lichess_bot.py").read_text()
    tree = ast.parse(source)
    idx = _main_guard_index(tree)
    assert idx is not None, "the bridge is expected to be runnable with -m"

    # Everything the interpreter would have defined by the time main() runs.
    truncated = ast.Module(body=tree.body[:idx], type_ignores=[])
    ns: dict = {"__name__": "chess_trainer.lichess_bot", "__file__": str(PKG / "lichess_bot.py")}
    exec(compile(truncated, str(PKG / "lichess_bot.py"), "exec"), ns)  # noqa: S102

    class _StubStatus:
        def update(self, **kw):
            pass

    class _StubBot:
        username = "ourbot"
        games: dict = {}
        status = _StubStatus()

    for name in ("_request", "_stream_ndjson", "_post_quietly"):
        ns[name] = lambda *a, **kw: pytest.fail("startup must not touch the live API")

    challenger = ns["Challenger"](_StubBot())  # calls _seed_bot_games_today()
    assert challenger.bot_games_today == {}
