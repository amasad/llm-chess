"""Entrypoint regression for prodmix_run: executing the module the way
``python -m`` does must define every helper main() needs *before* the
``if __name__ == "__main__"`` guard fires (a task-merge weave once stranded
the endgame-slice helpers below the guard, which would NameError any fresh
endgame-enabled campaign launch)."""
import os
import pathlib

SRC = pathlib.Path(__file__).resolve().parents[1] / "chess_trainer" / "prodmix_run.py"

REQUIRED = [
    "main",
    "_build_corpus",
    "_build_endgame_slice",
    "_eg_slice_key",
    "_prior_endgame_keys",
    "_write_verdict",
    "_run_wide_bench",
]


def test_main_guard_is_last_and_helpers_precede_it(monkeypatch):
    monkeypatch.setenv("PRODMIX_NAME", "entrytest")
    monkeypatch.setenv("PRODMIX_TOTAL_ROWS", "1000")
    monkeypatch.setenv("GENERAL_OFFSET_ROWS", "0")
    monkeypatch.setenv("RESUME_FROM_POINTER", "entrytest_parent")
    src = SRC.read_text()
    # execute exactly as `python -m` would, but with __name__ != "__main__"
    # so main() is not invoked; symbol-resolution order is what we test.
    g = {"__name__": "prodmix_entrypoint_test"}
    exec(compile(src, str(SRC), "exec"), g)
    for sym in REQUIRED:
        assert sym in g and callable(g[sym]), f"missing helper at exec time: {sym}"
    # the __main__ guard must be the last executable statement in the file
    tail = [ln for ln in src.rstrip().splitlines() if ln.strip()][-2:]
    assert tail[0].startswith('if __name__ == "__main__"'), tail
    assert tail[1].strip() == "main()", tail
    # endgame recipe defaults on for non-legacy names
    assert g["EG_FRACTION"] == 0.30
