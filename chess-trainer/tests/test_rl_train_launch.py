"""Guard against the RL trainer crashing on launch (``python -m chess_trainer.rl_train``).

Background: a mode-collapse commit once appended helper functions
(``_classify_candidates``, ``_surprisal``, ``group_advantages``,
``_is_passive_dominated``) *below* the module's ``if __name__ == "__main__": main()``
guard. Importing the module still worked, so every existing test passed -- but
running it as ``python -m`` executed the guard, called ``main()``, and hit a
``NameError`` because those names weren't defined yet.

This whole class of bug is invisible to import-only tests (importing the module
never triggers ``__main__``). These tests reproduce the ordering invariant
directly: every module-level name ``main()`` depends on must already be defined
by the time the ``__main__`` guard runs, top-to-bottom, as the interpreter would.
"""

from __future__ import annotations

import ast
import inspect

from chess_trainer import rl_train


def _module_level_defs(tree: ast.Module) -> dict[str, int]:
    """Map each top-level function/class name to the source line it's defined on."""
    defs: dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            defs[node.name] = node.lineno
    return defs


def _main_guard_lineno(tree: ast.Module) -> int:
    """Line of the top-level ``if __name__ == "__main__":`` guard (must exist)."""
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and isinstance(test.left, ast.Name)
            and test.left.id == "__name__"
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value == "__main__"
        ):
            return node.lineno
    raise AssertionError("rl_train has no `if __name__ == \"__main__\":` guard")


def _source_tree() -> ast.Module:
    return ast.parse(inspect.getsource(rl_train))


def test_all_helpers_defined_before_main_guard():
    """Every top-level def must appear *before* the ``__main__`` guard.

    Running the module top-to-bottom, the guard calls ``main()``; any helper
    defined after the guard doesn't exist yet at that point. This is exactly the
    original bug (helpers appended below the guard -> NameError at launch).
    """
    tree = _source_tree()
    defs = _module_level_defs(tree)
    guard_line = _main_guard_lineno(tree)

    defined_after_guard = {name: line for name, line in defs.items() if line > guard_line}
    assert not defined_after_guard, (
        "these top-level definitions come after the `if __name__ == \"__main__\"` "
        f"guard and would be undefined when main() runs: {defined_after_guard}"
    )


def test_names_main_references_are_defined_at_launch():
    """Simulate top-to-bottom execution: every module-level name ``main()``
    references must be bound before the ``__main__`` guard fires.

    Stronger than the ordering check above -- it only flags names ``main`` actually
    uses, so it stays meaningful even if unrelated helpers move around.
    """
    tree = _source_tree()
    defs = _module_level_defs(tree)
    guard_line = _main_guard_lineno(tree)

    referenced = set(rl_train.main.__code__.co_names)
    missing = {
        name: defs[name]
        for name in referenced
        if name in defs and defs[name] > guard_line
    }
    assert not missing, (
        "main() references these module-level names that are defined *after* the "
        f"__main__ guard (NameError at launch): {missing}"
    )
