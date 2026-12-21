"""The data-freshness ledger: what has been trained on, and what that forbids.

Freshness used to be reconstructed by hand from verdict documents, and it kept
being reconstructed wrong -- a stale positional offset, cumulative slice keys
that re-serve their predecessors' rows, and no cheap way to even ask. These
tests pin the properties that make that impossible: consumption is recorded at
the training boundary, records are immutable and union on read, and a build
that would repeat a consumed row stops unless the repeat is declared.

The autouse ``_isolate_consumption_ledger`` fixture (conftest) points the
ledger at a temp file with mirroring off, so nothing here touches the real
artifact or object storage.
"""

import ast
import json
import os

import pytest

from chess_trainer import consumption_ledger as cl
from chess_trainer import cot_blend, dataset_registry


def _row(fen):
    return {"fen": fen, "prompt": "p", "completion": "c"}


def _fens(n, tag="a"):
    return [f"{tag}{i}/8/8/8/8/8/8/K6k w - - 0 1" for i in range(n)]


# --------------------------------------------------------------------------- #
# lanes: the grouping that makes cumulative keys accountable
# --------------------------------------------------------------------------- #
def test_versioned_keys_share_one_lane():
    """v1..v9 of a slice are supersets of each other, not separate supplies."""
    assert cl.set_lane("rawtext_chunks_v4") == cl.set_lane("rawtext_chunks_v1")
    assert cl.set_lane("commentary_cot_cp15_v9") == "commentary_cot_cp15"
    assert cl.set_lane("prodmix_dataset_s160000") == "prodmix_dataset"


def test_lane_keeps_recipe_suffixes():
    """cp15/mp40 are different *recipes*; collapsing them would over-count."""
    assert cl.set_lane("commentary_cot_cp15") != cl.set_lane("commentary_cot_cp30")
    assert "mp40" in cl.set_lane("mixfrontier2_cot_gpt_cp15_mp40_s20000")


# --------------------------------------------------------------------------- #
# records: append-only, immutable, union on read
# --------------------------------------------------------------------------- #
def test_record_is_appended_and_readable():
    cl.record(run="r1", kind=cl.KIND_SFT, rows=10,
              intervals=[{"lane": "L", "start": 0, "rows": 100}])
    cl.record(run="r2", kind=cl.KIND_SFT, rows=10,
              intervals=[{"lane": "L", "start": 100, "rows": 50}])
    runs = [r["run"] for r in cl.records()]
    assert runs == ["r1", "r2"]
    assert cl.high_water("L")["ledger_end_row"] == 150


def test_same_run_recorded_twice_counts_once():
    """Records are content-addressed, so a re-run/backfill cannot double-count."""
    a = cl.record(run="r", kind=cl.KIND_SFT, sets=[{"key": "k", "rows": 5}])
    b = cl.record(run="r", kind=cl.KIND_SFT, sets=[{"key": "k", "rows": 5}])
    assert a["record_id"] == b["record_id"]
    assert len(cl.records()) == 1
    assert cl.consumed("k")["consumed_rows"] == 5


def test_ids_union_but_counts_add():
    """The only honest merge: identities dedupe, count-only records cannot."""
    ids = cl.row_ids([_row(f) for f in _fens(4)], cl.SCHEME_FEN)
    cl.record(run="ids-a", kind=cl.KIND_SFT,
              sets=[{"key": "k_v1", "scheme": cl.SCHEME_FEN, "rows": 4, "ids": ids}])
    cl.record(run="ids-b", kind=cl.KIND_SFT,
              sets=[{"key": "k_v2", "scheme": cl.SCHEME_FEN, "rows": 4, "ids": ids}])
    info = cl.consumed("k_v2")
    assert info["consumed_rows"] == 4           # same rows, recorded twice
    assert info["exact"] is True

    cl.record(run="count-only", kind=cl.KIND_SFT, sets=[{"key": "k_v2", "rows": 6}])
    info = cl.consumed("k_v2")
    assert info["consumed_rows"] == 10          # 4 identified + 6 believed
    assert info["exact"] is False
    assert info["aggregate_only_rows"] == 6


# --------------------------------------------------------------------------- #
# the positional lane
# --------------------------------------------------------------------------- #
def test_high_water_takes_the_max_of_ledger_and_reports(monkeypatch):
    """Pre-ledger campaigns only left reports; their marks still count."""
    lane = cl.general_lane()
    monkeypatch.setattr(cl, "scan_reports", lambda: (
        [{"source": "some_report.json", "end_row": 7_000, "start_row": 0}], 1))
    cl.record(run="r", kind=cl.KIND_SFT,
              intervals=[{"lane": lane, "start": 0, "rows": 3_000}])
    hw = cl.high_water(lane)
    assert hw["end_row"] == 7_000
    assert hw["ledger_end_row"] == 3_000
    assert hw["source"] == "some_report.json"


def test_report_evidence_does_not_leak_across_lanes(monkeypatch):
    """A corpus report's ``general_offset`` names no lane -- only the pool."""
    monkeypatch.setattr(cl, "scan_reports", lambda: (
        [{"source": "r.json", "end_row": 9_000_000, "start_row": 0}], 1))
    assert cl.high_water("some_other_lane")["end_row"] == 0
    assert cl.high_water(cl.general_lane())["end_row"] == 9_000_000


def test_stale_constant_is_raised_to_the_mark(capsys):
    cl.record(run="prior", kind=cl.KIND_SFT,
              intervals=[{"lane": "L", "start": 0, "rows": 60_600_000}])
    offset, ev = cl.resolve_offset(25_060_000, rows=160_000, lane="L")
    assert offset == 60_600_000
    assert ev["requested_offset"] == 25_060_000
    assert ev["declared_repeat_rows"] == 0
    assert "stale" in capsys.readouterr().out


def test_offset_past_the_mark_is_left_alone():
    cl.record(run="prior", kind=cl.KIND_SFT,
              intervals=[{"lane": "L", "start": 0, "rows": 1_000}])
    offset, ev = cl.resolve_offset(5_000, rows=100, lane="L")
    assert offset == 5_000
    assert ev["margin_rows"] == 4_000


def test_pinning_below_the_mark_is_permitted_and_quantified():
    cl.record(run="prior", kind=cl.KIND_SFT,
              intervals=[{"lane": "L", "start": 0, "rows": 1_000}])
    offset, ev = cl.resolve_offset(600, rows=1_000, lane="L", pin=True)
    assert offset == 600
    assert ev["pinned"] is True
    assert ev["declared_repeat_rows"] == 400     # [600, 1000) is re-trained


def test_disjointness_refuses_an_overlapping_interval():
    cl.record(run="prior", kind=cl.KIND_SFT,
              intervals=[{"lane": "L", "start": 0, "rows": 1_000}])
    with pytest.raises(SystemExit, match="Disjointness FAILED"):
        cl.disjointness_evidence(500, 100, lane="L")


# --------------------------------------------------------------------------- #
# the set lanes: "how many unused rows?" in one call, and the gate
# --------------------------------------------------------------------------- #
def test_unused_rows_answers_in_one_call(monkeypatch):
    monkeypatch.setattr(cl, "_pool_rows", lambda key: 124_368)
    cl.record(run="ab", kind=cl.KIND_SFT, sets=[{"key": "s_v1", "rows": 19_134}])
    cl.record(run="prod", kind=cl.KIND_SFT, sets=[{"key": "s_v4", "rows": 94_901}])
    out = cl.unused_rows("s_v4")
    assert out["consumed_rows"] == 114_035
    assert out["unused_rows"] == 10_333
    assert out["exact"] is False                 # counts, not identities


def test_identity_overlap_is_refused(monkeypatch):
    monkeypatch.setattr(cl, "_pool_rows", lambda key: 1_000)
    rows = [_row(f) for f in _fens(10)]
    ids = cl.row_ids(rows, cl.SCHEME_FEN)
    cl.record(run="prior", kind=cl.KIND_SFT,
              sets=[{"key": "s_v1", "scheme": cl.SCHEME_FEN,
                     "rows": len(ids), "ids": ids}])
    with pytest.raises(SystemExit, match="already-consumed"):
        cl.assert_fresh("s_v2", ids)


def test_pigeonhole_catches_a_cumulative_key_against_aggregate_history(monkeypatch):
    """The commentary failure: the lane is ~98% spent, but nothing recorded ids.

    Pointing a build at the newest cumulative key re-serves rows earlier runs
    trained on, and no identity check can see it -- only the counts can.
    """
    monkeypatch.setattr(cl, "_pool_rows", lambda key: 163_318)
    cl.record(run="prior", kind=cl.KIND_SFT, sets=[{"key": "c_v5", "rows": 160_000}])
    rows = [_row(f) for f in _fens(12_800, tag="fresh")]
    rep = cl.check_fresh("c_v9", cl.row_ids(rows, cl.SCHEME_FEN))
    assert rep["identity_repeat_rows"] == 0
    assert rep["pigeonhole_repeat_rows"] == 12_800 - 3_318
    assert rep["ok"] is False
    with pytest.raises(SystemExit, match="repeats by supply"):
        cl.assert_fresh("c_v9", cl.row_ids(rows, cl.SCHEME_FEN))


def test_declaring_the_repeat_permits_it_and_records_the_count(monkeypatch):
    """Repeating is sometimes correct; repeating *unknowingly* never is."""
    monkeypatch.setattr(cl, "_pool_rows", lambda key: 100)
    rows = [_row(f) for f in _fens(10)]
    ids = cl.row_ids(rows, cl.SCHEME_FEN) * 3        # 3 passes, deliberate
    with pytest.raises(SystemExit):
        cl.assert_fresh("s_v1", ids)
    rep = cl.assert_fresh("s_v1", ids, declared_repeats=20)
    assert rep["internal_repeat_rows"] == 20
    assert rep["fresh_rows"] == 10
    assert rep["ok"] is True


def test_unknown_key_is_not_silently_declared_fresh(monkeypatch):
    """No pool size means no pigeonhole limb -- and the report must say so."""
    monkeypatch.setattr(cl, "_pool_rows", lambda key: None)
    rep = cl.check_fresh("never-seen", cl.row_ids([_row(f) for f in _fens(5)],
                                                  cl.SCHEME_FEN))
    assert rep["pool_rows"] is None
    assert rep["unused_rows_before"] is None
    assert rep["pigeonhole_repeat_rows"] == 0
    assert rep["fresh_rows"] == 5


# --------------------------------------------------------------------------- #
# the trainer boundary: builders declare, completed runs record
# --------------------------------------------------------------------------- #
def test_declaration_alone_consumes_nothing(tmp_path):
    corpus = str(tmp_path / "corpus.jsonl")
    cl.declare(corpus, intervals=[{"lane": "L", "start": 0, "rows": 500}])
    assert os.path.exists(cl.manifest_path(corpus))
    assert cl.records() == []
    assert cl.high_water("L")["end_row"] == 0


def test_trainer_promotes_the_declaration(tmp_path):
    corpus = str(tmp_path / "corpus.jsonl")
    ids = cl.row_ids([_row(f) for f in _fens(3)], cl.SCHEME_FEN)
    cl.declare(corpus,
               intervals=[{"lane": "L", "start": 100, "rows": 400}],
               sets=[{"key": "s_v1", "scheme": cl.SCHEME_FEN, "rows": 3, "ids": ids}])
    rec = cl.record_training_run("run-1", kind=cl.KIND_SFT,
                                 dataset_path=corpus, rows=403)
    assert rec is not None
    assert cl.high_water("L")["end_row"] == 500
    assert cl.consumed_ids("s_v1") == set(ids)
    assert rec["lower_bound"] is False


def test_undeclared_corpus_still_records_a_lower_bound(tmp_path):
    corpus = str(tmp_path / "mystery.jsonl")
    rec = cl.record_training_run("run-2", kind=cl.KIND_RL,
                                 dataset_path=corpus, rows=77)
    assert rec["lower_bound"] is True
    assert rec["rows"] == 77


def test_recording_never_raises(tmp_path, monkeypatch):
    """A completed run's cost is sunk; a ledger failure must not destroy it."""
    def boom(*a, **k):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(cl, "record", boom)
    assert cl.record_training_run("run-3", kind=cl.KIND_SFT, rows=1) is None


def test_ids_survive_a_round_trip_through_the_blob(tmp_path):
    """Large id sets live beside the ledger, not inside it (git stays small)."""
    ids = cl.row_ids([_row(f) for f in _fens(50)], cl.SCHEME_FEN)
    cl.record(run="blobby", kind=cl.KIND_SFT,
              sets=[{"key": "s_v1", "scheme": cl.SCHEME_FEN,
                     "rows": 50, "ids": ids}])
    line = json.loads(open(cl.ledger_path()).read().strip().split("\n")[-1])
    assert "ids" not in line["sets"][0]           # not inlined
    assert line["sets"][0]["id_rows"] == 50
    cl.reset_cache()
    assert cl.consumed_ids("s_v1") == set(ids)


# --------------------------------------------------------------------------- #
# row identity
# --------------------------------------------------------------------------- #
def test_identity_schemes_are_namespaced():
    """A FEN and a raw chunk that hash alike must not collide across lanes."""
    a = cl.row_id({"fen": "x"}, cl.SCHEME_FEN)
    b = cl.row_id({"id": "x"}, cl.SCHEME_OPAQUE)
    assert a and b and a != b


def test_rows_without_identity_are_skipped_not_faked():
    ids = cl.row_ids([{"fen": "k"}, {"no": "identity"}, "not json"], cl.SCHEME_FEN)
    assert len(ids) == 1


# --------------------------------------------------------------------------- #
# end to end through the shared blend: build -> gate -> declare -> train
# --------------------------------------------------------------------------- #
@pytest.fixture
def blend_env(tmp_path, monkeypatch):
    """A corpus plus a local CoT slice, with the dataset registry in tmp."""
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE",
                        str(tmp_path / "datasets.json"))
    for var in ("COT_FILL", "COT_MAX_REPEATS", "COT_PAD_KEY",
                "CONSUMPTION_DECLARE_REPEATS"):
        monkeypatch.delenv(var, raising=False)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(
        json.dumps({"prompt": f"t{i}", "completion": "x"}) for i in range(1000)
    ) + "\n")
    key = "tiny_cot_slice_v1"
    (tmp_path / f"cot_slice_{key}.jsonl").write_text("\n".join(
        json.dumps({"fen": f, "prompt": "c", "completion": "y"})
        for f in _fens(20, tag="c")
    ) + "\n")
    return str(corpus), key


def test_a_fresh_blend_reports_its_freshness(blend_env):
    corpus, key = blend_env
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.008)
    assert rep["slice_repeated_rows"] == 0
    assert rep["slice_fresh_rows"] == rep["cot_rows"] == 8


def test_a_blend_that_repeats_consumed_rows_is_refused(blend_env):
    """Failure #2 from the plan: a cumulative key re-serving trained rows."""
    corpus, key = blend_env
    cl.record(run="prior", kind=cl.KIND_SFT,
              sets=[{"key": key, "scheme": cl.SCHEME_FEN, "rows": 20,
                     "ids": cl.row_ids([_row(f) for f in _fens(20, tag="c")],
                                       cl.SCHEME_FEN)}])
    with pytest.raises(SystemExit, match="already-consumed"):
        cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.008)


def test_the_deliberate_repeat_fill_is_a_declaration(blend_env):
    """COT_FILL=repeat is intentional (shrinking damages the CoT interface)."""
    corpus, key = blend_env
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08,
                                    fill="repeat")
    assert rep["cot_rows"] == 80 and rep["repeats"] == 4
    assert rep["slice_declared_repeats"] == 60
    assert rep["slice_fresh_rows"] == 20


def test_the_blend_declares_and_the_trainer_records(blend_env):
    corpus, key = blend_env
    cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.008)
    assert cl.consumed(key)["consumed_rows"] == 0      # built, not trained

    cl.record_training_run("run-x", kind=cl.KIND_SFT, dataset_path=corpus,
                           rows=1000)
    assert cl.consumed(key)["consumed_rows"] == 8
    assert cl.consumed(key)["exact"] is True

    # ...and now the same build is no longer allowed to repeat those rows.
    with pytest.raises(SystemExit, match="already-consumed"):
        cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.008)


# --------------------------------------------------------------------------- #
# the positional half: resolving an offset is not recording it
# --------------------------------------------------------------------------- #
CAMPAIGN_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                            "chess_trainer")


RESOLVERS = {"resolve_offset", "campaign_offset", "next_offset"}
DECLARERS = {"declare", "declare_general", "declare_reused"}


def _ledger_calls(node: ast.AST, helpers=()) -> tuple[set[str], list[int]]:
    """(ledger functions called under ``node``, line numbers of declarations).

    ``helpers`` are module-level functions that themselves declare on every
    exit; calling one counts as declaring, so a campaign may factor its
    declaration into a shared helper without going dark to this audit.
    """
    called: set[str] = set()
    declares: list[int] = []
    for n in ast.walk(node):
        if not isinstance(n, ast.Call):
            continue
        f = n.func
        if isinstance(f, ast.Name) and f.id in helpers:
            declares.append(n.lineno)
        if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                and f.value.id in ("consumption_ledger", "cl")):
            continue
        called.add(f.attr)
        if f.attr in DECLARERS:
            declares.append(n.lineno)
        elif f.attr == "campaign_offset" and any(k.arg == "corpora"
                                                 for k in n.keywords):
            declares.append(n.lineno)
    return called, declares


def _returns_before(fn, line: int) -> list[int]:
    return sorted(n.lineno for n in ast.walk(fn)
                  if isinstance(n, ast.Return) and n.lineno < line)


def _functions(tree) -> dict:
    return {f.name: f for f in tree.body
            if isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef))}


def _declaring_helpers(fns: dict) -> set[str]:
    """Module functions that declare on every exit, to a fixpoint."""
    found: set[str] = set()
    while True:
        grown = {name for name, fn in fns.items()
                 if name not in found and _covers(fn, found)}
        if not grown:
            return found
        found |= grown


def _covers(fn, helpers=()) -> bool:
    """``fn`` declares, and cannot return before it does."""
    _, declares = _ledger_calls(fn, helpers)
    return bool(declares) and not _returns_before(fn, min(declares))


def _campaign_modules():
    for name in sorted(os.listdir(CAMPAIGN_DIR)):
        if name.endswith(".py"):
            yield name, ast.parse(open(os.path.join(CAMPAIGN_DIR, name)).read())


def test_every_campaign_that_resolves_an_offset_also_declares_it():
    """Fix the class, not the instance.

    A campaign that resolves its start offset but never declares the interval
    leaves the trainer nothing to promote: the run completes, the rows are
    spent, and the ledger's mark never moves -- so the next campaign reads
    them again. That is the whole failure this module exists to prevent, and
    it is invisible unless something checks every campaign at once.
    """
    offenders = []
    for name, tree in _campaign_modules():
        called, declares = _ledger_calls(tree, _declaring_helpers(_functions(tree)))
        if called & RESOLVERS and not declares:
            offenders.append(name)
    assert not offenders, (
        "these campaigns resolve a general-pool offset but never declare the "
        f"interval, so training on them advances nothing: {offenders}"
    )


def test_no_builder_can_return_before_it_declares():
    """The resume path is where the gate quietly stops working.

    Co-presence of a resolve and a declare in one module proves nothing: the
    reuse branch ("corpus already built; skipping") returns *first*, so the
    declaration never runs, the trainer writes a lower-bound record, and the
    rows in that corpus stay invisible to the next campaign. Every exit from a
    declaring builder must therefore be preceded by a declaration -- including
    the early one nobody thinks of as a build.
    """
    offenders = []
    for name, tree in _campaign_modules():
        for fn in _functions(tree).values():
            # Direct declarations only. A campaign's main() legitimately
            # returns early when the arm file is absent or the recipe opts out
            # of the slice entirely -- nothing is built, so nothing is spent.
            _, declares = _ledger_calls(fn)
            if not declares:
                continue
            early = _returns_before(fn, min(declares))
            if early:
                offenders.append(f"{name}:{fn.name} returns at {early} "
                                 f"before declaring at {min(declares)}")
    assert not offenders, (
        "these builders can return before declaring what they consumed:\n  "
        + "\n  ".join(offenders)
    )


def test_a_phase_that_resolves_an_offset_cannot_be_skipped_undeclared():
    """A resolving phase must be covered, in itself or in every caller.

    The previous rule only inspected functions that already declared, so a
    phase that resolved an offset and left the declaration to a *later* phase
    was invisible: restart that campaign with its intermediate artifacts
    already on disk and it returns early, the later phase's declaration is
    never reached, and training proceeds on an undeclared corpus.
    """
    offenders = []
    for name, tree in _campaign_modules():
        fns = _functions(tree)
        helpers = _declaring_helpers(fns)
        for fname, fn in fns.items():
            called, _ = _ledger_calls(fn, helpers)
            if not (called & RESOLVERS) or _covers(fn, helpers):
                continue
            # Not self-covered: every module-level caller must cover it.
            callers = [c for c, cf in fns.items() if c != fname and any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id == fname for n in ast.walk(cf))]
            uncovered = [c for c in callers if not _covers(fns[c], helpers)]
            if not callers or uncovered:
                offenders.append(
                    f"{name}:{fname} resolves an offset but neither it nor its "
                    f"caller(s) {uncovered or callers or ['<none>']} declare "
                    "before returning")
    assert not offenders, "\n  ".join(["undeclared resolve paths:"] + offenders)


def test_a_campaign_build_then_train_advances_the_high_water_mark(tmp_path):
    """The reviewer's case: a representative non-prodmix campaign, no scanning.

    Mirrors what every patched campaign driver now does at the top of its
    corpus build -- resolve the constant against the ledger, declaring the
    block it is about to read -- and then completes training on it.
    """
    lane = cl.general_lane()
    cl.record(run="prior-campaign", kind=cl.KIND_SFT,
              intervals=[{"lane": lane, "start": 0, "rows": 1_000_000}])
    assert cl.high_water()["end_row"] == 1_000_000

    corpus = str(tmp_path / "arm_dataset.jsonl")
    stale_constant = 400_000                      # correct once, long rotted
    offset = cl.campaign_offset(stale_constant, rows=250_000,
                                label="representative_run", corpora=[corpus])
    assert offset == 1_000_000                    # the ledger wins, not the constant

    # Declared but not trained: a corpus that gets thrown away burns nothing.
    assert cl.high_water()["end_row"] == 1_000_000

    open(corpus, "w").write("")
    cl.record_training_run("representative-run", kind=cl.KIND_SFT,
                           dataset_path=corpus, rows=250_000)
    hw = cl.high_water()
    assert hw["end_row"] == 1_250_000, hw
    assert hw["source"].startswith("ledger:")     # from the ledger, not a report


def test_every_arm_of_a_multi_arm_campaign_declares_the_block(tmp_path):
    """Arms cut from one block share it; recording it twice must not stack."""
    arms = [str(tmp_path / f"arm_{a}.jsonl") for a in ("ctl", "treat")]
    cl.campaign_offset(0, rows=100_000, label="two_arm_run", corpora=arms)
    for i, arm in enumerate(arms):
        open(arm, "w").write("")
        cl.record_training_run(f"arm-{i}", kind=cl.KIND_SFT, dataset_path=arm,
                               rows=100_000)
    assert cl.high_water()["end_row"] == 100_000  # max, not 200_000


def test_a_corpus_built_before_the_ledger_still_advances_the_mark(tmp_path):
    """The resume case: a corpus on disk with no sidecar, resumed into training.

    This is how the gate silently fails. The corpus predates the ledger (or its
    sidecar was never written), the builder's reuse branch returns early, and
    the completed trainer has only provenance to record -- so the rows the file
    actually holds never advance the mark and the next campaign reads them.
    """
    corpus = str(tmp_path / "legacy_dataset.jsonl")
    open(corpus, "w").write("")
    assert cl.load_manifest(corpus) is None            # nothing declared
    prior_report = {"general_offset": 7_000_000, "total_rows": 500_000}

    # What every builder's reuse branch now does before returning.
    recovered = cl.declare_reused(corpus, prior_report, rows=500_000,
                                  label="legacy_run")
    assert recovered == 7_000_000

    cl.record_training_run("resumed-run", kind=cl.KIND_SFT, dataset_path=corpus,
                           rows=500_000)
    hw = cl.high_water()
    assert hw["end_row"] == 7_500_000, hw
    assert hw["source"].startswith("ledger:")


def test_a_resumed_build_keeps_its_recorded_offset(tmp_path):
    """Never re-resolve a resumed build to today's mark.

    The rows in an existing corpus were read at the old offset. Declaring the
    current mark instead would mis-state history *and* burn fresh supply the
    corpus never touched.
    """
    cl.record(run="someone-else", kind=cl.KIND_SFT,
              intervals=[{"lane": cl.general_lane(), "start": 0,
                          "rows": 9_000_000}])
    corpus = str(tmp_path / "resumed.jsonl")
    offset = cl.campaign_offset(0, rows=100_000, label="resumed_run",
                                corpora=[corpus],
                                report={"general_offset": 1_000_000})
    assert offset == 1_000_000                         # not the 9M mark
    iv = cl.load_manifest(corpus)["intervals"]
    assert [(i["start"], i["end"]) for i in iv] == [(1_000_000, 1_100_000)]


def test_declared_repeats_are_not_charged_to_the_lane_as_supply(tmp_path):
    """A repeat is not supply.

    ``rows`` counts rows *emitted*, and the deliberate fill repeats on purpose,
    so emitted overshoots the supply consumed by exactly the repeats. Charging
    that overshoot to the lane as unidentified consumption would exhaust the
    lane on paper while the rows are still sitting there.
    """
    key = "repeaty_slice_v1"
    ids = cl.row_ids([_row(f) for f in _fens(20, tag="r")], cl.SCHEME_FEN)
    cl.record(run="deliberate-repeat", kind=cl.KIND_SFT,
              sets=[{"key": key, "scheme": cl.SCHEME_FEN, "rows": 80,
                     "declared_repeats": 60, "ids": ids}])

    info = cl.consumed(key)
    assert info["identified_rows"] == 20
    assert info["repeated_rows"] == 60
    assert info["aggregate_only_rows"] == 0
    assert info["consumed_rows"] == 20                 # not 80, and not 60+20
    assert info["exact"] is True
    assert cl.unused_rows(key, pool_rows=100)["unused_rows"] == 80


def test_restored_phase_pools_still_advance_the_mark(tmp_path, monkeypatch):
    """The pool phase can be skipped entirely -- it must still declare.

    Phase pools are pulled from object storage or found already on disk, so a
    restarted campaign returns from the pool phase without scanning anything.
    The scan those pools came from is real consumption -- the phase filter
    reads a block of the general cache and throws most of it away -- and if the
    resume exit declares nothing, the completed arms record only a lower bound
    and the next campaign reads the same block again.
    """
    from chess_trainer import phasespec_run as ps

    corpora = [str(tmp_path / f"arm_{i}.jsonl") for i in range(2)]
    for c in corpora:
        open(c, "w").write("")
    monkeypatch.setattr(ps, "ARMS", [(f"a{i}", None, None, 10, c)
                                     for i, c in enumerate(corpora)])
    pool_report = {"general_offset": 4_000_000, "scanned_rows": 2_500_000}
    monkeypatch.setattr(ps, "_read_json", lambda p: {"pool_report": pool_report})
    monkeypatch.setattr(ps, "_pools_ready", lambda: True)

    assert ps._build_pools(None) is pool_report      # the resume exit
    for c in corpora:                                # every arm, not just one
        iv = cl.load_manifest(c)["intervals"]
        assert [(i["start"], i["end"]) for i in iv] == [(4_000_000, 6_500_000)]

    cl.record_training_run("phasespec-resumed", kind=cl.KIND_SFT,
                           dataset_path=corpora[0], rows=10)
    assert cl.high_water()["end_row"] == 6_500_000
