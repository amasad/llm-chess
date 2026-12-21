"""The verdict-gated cleanup of finished-campaign intermediates.

The dangerous failure here is deleting a file something still needs, so most
of these tests are about what the sweep REFUSES to touch: evidence, live
campaigns, and any local cache a ``datasets.json`` pointer names.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from chess_trainer import artifact_gc, dataset_registry


# --------------------------------------------------------------------------- #
# Fixtures: a fake artifacts/ + docs/research/ tree
# --------------------------------------------------------------------------- #
@pytest.fixture
def tree(tmp_path, monkeypatch):
    """An artifacts dir, a research dir, and an isolated dataset registry."""
    art = tmp_path / "artifacts"
    research = tmp_path / "research"
    (art / "runs").mkdir(parents=True)
    (art / "cache").mkdir()
    research.mkdir()
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE", str(tmp_path / "datasets.json"))

    class Tree:
        art_dir = str(art)
        research_dir = str(research)

        def write(self, rel: str, text: str = "x", *, age_hours: float = 48.0) -> str:
            p = art / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            old = time.time() - age_hours * 3600
            os.utime(p, (old, old))
            return str(p)

        def scratch_dir(self, rel: str, *, age_hours: float = 48.0) -> str:
            d = art / rel
            d.mkdir(parents=True, exist_ok=True)
            (d / "chunk0.jsonl").write_text("chunk")
            old = time.time() - age_hours * 3600
            os.utime(d, (old, old))
            return str(d)

        def verdict(self, ns: str, *, results: bool = True, md: bool = False) -> None:
            if results:
                (research / f"{ns}_results.json").write_text("{}")
            if md:
                (research / f"{ns.upper()}_VERDICT.md").write_text("# verdict")

        def run_doc(self, run: str, state: str) -> None:
            (art / "runs" / f"{run}.json").write_text(json.dumps({"run": run, "state": state}))

        def alias(self, ns: str, *prefixes: str) -> None:
            monkeypatch.setitem(artifact_gc.ALIASES, ns, prefixes)

        def plan(self, campaigns=None, **kw):
            kw.setdefault("min_age_hours", 24.0)
            return artifact_gc.plan(campaigns, art_dir=self.art_dir,
                                    research_dir=self.research_dir, **kw)

        def sweep(self, campaigns=None, **kw):
            kw.setdefault("min_age_hours", 24.0)
            return artifact_gc.sweep(campaigns, art_dir=self.art_dir,
                                     research_dir=self.research_dir, **kw)

    return Tree()


def _paths(plan):
    return {os.path.basename(i.path) for i in plan.collect}


def _kept(plan):
    return {os.path.basename(i.path): i.keep for i in plan.kept}


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def test_verdict_discovery_reads_results_json_and_verdict_md(tree):
    tree.verdict("commrep", results=True, md=True)
    tree.verdict("cotdose", results=False, md=True)
    found = artifact_gc.verdicted_campaigns(tree.research_dir, tree.art_dir)
    assert set(found) == {"commrep", "cotdose"}
    assert len(found["commrep"]) == 2


def test_verdict_in_artifacts_dir_counts_too(tree):
    tree.write("gpt_harness_results.json", "{}")
    found = artifact_gc.verdicted_campaigns(tree.research_dir, tree.art_dir)
    assert "gpt_harness" in found


def test_campaign_without_a_verdict_is_never_touched(tree):
    tree.write("cotorder_a_dataset.jsonl", "rows")
    tree.write("cotorder_terse_pool.jsonl", "rows")
    assert tree.plan().items == []


# --------------------------------------------------------------------------- #
# What a verdicted campaign gives up
# --------------------------------------------------------------------------- #
def test_collects_per_arm_corpora_pools_slices_and_their_sidecars(tree):
    tree.verdict("commrep")
    tree.write("commrep_rep4_dataset.jsonl", "rows" * 100)
    tree.write("commrep_rep4_dataset.meta.json", "{}")
    tree.write("commrep_rep4_dataset.jsonl.tokcache-1a2b3c4d.pkl", "pickle")
    tree.write("commrep_rep4_dataset.jsonl.tokenize.lock", "")
    tree.write("commrep_terse_pool.jsonl", "rows")
    tree.write("commrep_terse_src.jsonl", "rows")
    tree.write("commrep_slice_commentary_v7_sub3200.jsonl", "rows")
    tree.write("commrep_dataset.jsonl.shard0", "rows")

    got = _paths(tree.plan())
    assert got == {
        "commrep_rep4_dataset.jsonl",
        "commrep_rep4_dataset.meta.json",
        "commrep_rep4_dataset.jsonl.tokcache-1a2b3c4d.pkl",
        "commrep_rep4_dataset.jsonl.tokenize.lock",
        "commrep_terse_pool.jsonl",
        "commrep_terse_src.jsonl",
        "commrep_slice_commentary_v7_sub3200.jsonl",
        "commrep_dataset.jsonl.shard0",
    }


def test_collects_per_campaign_scratch_chunk_directories(tree):
    tree.verdict("mix_enriched")
    tree.scratch_dir("cache/mix_enriched_cot_chunks")
    got = _paths(tree.plan())
    assert got == {"mix_enriched_cot_chunks"}


def test_evidence_and_bookkeeping_are_out_of_reach(tree):
    tree.verdict("commrep", results=True, md=True)
    keep = [
        tree.write("commrep_results.json", "{}"),
        tree.write("commrep_campaign.json", "{}"),
        tree.write("commrep_corpus_report.json", "{}"),
        tree.write("commrep_shards.json", "{}"),
        tree.write("commrep_rep4_sft_status.json", "{}"),
        tree.write("COMMREP_NOTES.md", "# notes"),
        tree.write("runs/commrep_sft.json", json.dumps({"state": "done"})),
        tree.write("runs/commrep_sft.bench.jsonl", "{}"),
        tree.write("syzygy/KQvK.rtbw", "tb"),
        tree.write("provider_parity/commrep_parity.json", "{}"),
        tree.write("fireworks_exports/commrep_manifest.json", "{}"),
    ]
    result = tree.sweep(apply=True)
    assert result.removed == []
    assert all(os.path.exists(p) for p in keep)


def test_a_verdicted_campaign_does_not_reach_into_another_campaigns_files(tree):
    tree.verdict("commrep")
    tree.write("commrep_rep4_dataset.jsonl", "rows")
    tree.write("cotdose_cot08_dataset.jsonl", "rows")
    assert _paths(tree.plan()) == {"commrep_rep4_dataset.jsonl"}


def test_longest_namespace_wins_so_a_newer_campaign_keeps_its_own_corpus(tree):
    # mix_frontier is closed; mix_frontier2 is a different campaign that has
    # not reported a verdict yet (only a campaign doc).
    tree.verdict("mix_frontier")
    tree.write("mix_frontier2_campaign.json", json.dumps({"state": "done"}))
    tree.write("mix_frontier_dataset.jsonl", "rows")
    tree.write("mix_frontier2_dataset.jsonl", "rows")
    assert _paths(tree.plan()) == {"mix_frontier_dataset.jsonl"}


def test_a_campaign_whose_files_use_another_prefix_is_reachable_via_alias(tree):
    # phase_router_results.json <-> phasespec_*_dataset.jsonl
    tree.verdict("phase_router")
    tree.alias("phase_router", "phasespec")
    tree.write("phasespec_op_dataset.jsonl", "rows")
    tree.write("phasespec_shards.json", "{}")
    tree.scratch_dir("cache/phasespec_cot_chunks")
    result = tree.plan()
    assert _paths(result) == {"phasespec_op_dataset.jsonl", "phasespec_cot_chunks"}
    assert {i.campaign for i in result.collect} == {"phase_router"}


def test_an_alias_prefix_also_carries_the_liveness_guard(tree):
    # The campaign is `perception`; its lanes report as `percctl_sft`.
    tree.verdict("perception")
    tree.alias("perception", "percctl", "percprc")
    tree.write("perception_ctl_dataset.jsonl", "rows")
    tree.run_doc("percctl_sft", "running")
    result = tree.plan()
    assert result.collect == []
    assert "percctl_sft is running" in _kept(result)["perception_ctl_dataset.jsonl"]


def test_a_one_off_prefix_can_be_passed_instead_of_editing_the_table(tree):
    tree.verdict("cotorder")
    tree.write("cotord_a_dataset.jsonl", "rows")
    assert tree.plan().items == []
    assert _paths(tree.plan(["cotorder"], prefixes=["cotord"])) == {
        "cotord_a_dataset.jsonl"}


def test_a_prefix_without_a_single_campaign_is_refused(tree):
    tree.verdict("cotorder")
    with pytest.raises(SystemExit, match="only makes sense for one campaign"):
        tree.plan(prefixes=["cotord"])


def test_the_shipped_alias_table_points_at_real_campaign_namespaces():
    # An alias whose campaign never persists a verdict is dead configuration.
    known = set(artifact_gc.verdicted_campaigns())
    assert known, "no verdicts found -- check RESEARCH/ART defaults"
    assert set(artifact_gc.ALIASES) <= known


# --------------------------------------------------------------------------- #
# Guards
# --------------------------------------------------------------------------- #
def test_a_local_cache_named_by_a_datasets_json_pointer_is_spared(tree):
    tree.verdict("endgame")
    tree.write("cache/endgame_seed1022_wb0.750.jsonl", "rows")
    tree.write("cache/endgame_seed1022_wb0.750.meta.json", "{}")
    tree.write("endgame_scratch_pool.jsonl", "rows")
    dataset_registry._put_entry("endgame_seed1022_wb0.750", rows=1,
                                exhausted=False, params={})

    result = tree.plan()
    assert _paths(result) == {"endgame_scratch_pool.jsonl"}
    kept = _kept(result)
    assert set(kept) == {"endgame_seed1022_wb0.750.jsonl",
                         "endgame_seed1022_wb0.750.meta.json"}
    assert all("datasets.json pointer" in why for why in kept.values())


def test_per_arm_corpora_are_still_collected_when_only_the_sized_key_exists(tree):
    # Campaigns register a corpus as `<stem>_s<rows>`, not `<stem>`: the local
    # file is not the pointer's cache, so it goes -- and is re-pullable.
    tree.verdict("commrep")
    tree.write("commrep_rep4_dataset.jsonl", "rows")
    dataset_registry._put_entry("commrep_rep4_dataset_s160000", rows=160000,
                                exhausted=False, params={})
    result = tree.plan()
    assert _paths(result) == {"commrep_rep4_dataset.jsonl"}
    assert result.collect[0].mirrored is True


def test_unmirrored_intermediates_are_flagged_as_rebuild_only(tree):
    tree.verdict("commrep")
    tree.write("commrep_terse_pool.jsonl", "rows")
    assert tree.plan().collect[0].mirrored is False


def test_an_armed_launcher_protects_the_whole_campaign(tree):
    tree.verdict("mix_deep")
    tree.write("mix_deep_dataset.jsonl", "rows")
    tree.write(".arm-mix-deep", "")
    result = tree.plan()
    assert result.collect == []
    assert "armed launcher" in _kept(result)["mix_deep_dataset.jsonl"]


def test_an_in_progress_campaign_doc_protects_a_re_run(tree):
    tree.verdict("commrep")
    tree.write("commrep_dataset.jsonl", "rows")
    tree.write("commrep_campaign.json", json.dumps({"state": "in_progress"}))
    result = tree.plan()
    assert result.collect == []
    assert "in_progress" in _kept(result)["commrep_dataset.jsonl"]


@pytest.mark.parametrize("state,collected", [("running", False), ("resuming", False),
                                             ("done", True), ("failed", True)])
def test_an_unfinished_run_doc_protects_the_campaign(tree, state, collected):
    tree.verdict("cotdose")
    tree.write("cotdose_cot08_dataset.jsonl", "rows")
    tree.run_doc("cotdose_cot08_sft", state)
    assert bool(tree.plan().collect) is collected


def test_recently_touched_files_are_left_for_the_next_sweep(tree):
    tree.verdict("commrep")
    tree.write("commrep_fresh_dataset.jsonl", "rows", age_hours=1.0)
    tree.write("commrep_old_dataset.jsonl", "rows", age_hours=48.0)
    result = tree.plan(min_age_hours=24.0)
    assert _paths(result) == {"commrep_old_dataset.jsonl"}
    assert "min-age" in _kept(result)["commrep_fresh_dataset.jsonl"]
    # A campaign cleaning up after itself waives the guard.
    assert len(tree.plan(min_age_hours=0.0).collect) == 2


def test_explicitly_protected_paths_survive(tree):
    tree.verdict("commrep")
    keep = tree.write("commrep_shared_pool.jsonl", "rows")
    tree.write("commrep_arm_dataset.jsonl", "rows")
    result = tree.plan(protect=[keep])
    assert _paths(result) == {"commrep_arm_dataset.jsonl"}
    assert "explicitly protected" in _kept(result)[os.path.basename(keep)]


def test_asking_for_a_campaign_with_no_verdict_is_refused(tree):
    tree.write("cotorder_a_dataset.jsonl", "rows")
    with pytest.raises(SystemExit, match="No persisted verdict"):
        tree.plan(["cotorder"])


# --------------------------------------------------------------------------- #
# Applying
# --------------------------------------------------------------------------- #
def test_dry_run_reports_bytes_and_deletes_nothing(tree):
    tree.verdict("commrep")
    path = tree.write("commrep_rep4_dataset.jsonl", "r" * 5000)
    result = tree.sweep()
    assert result.reclaimable_bytes == 5000
    assert result.reclaimed_bytes == 0
    assert result.removed == []
    assert os.path.exists(path)


def test_apply_deletes_and_records_the_space_reclaimed(tree):
    tree.verdict("commrep")
    corpus = tree.write("commrep_rep4_dataset.jsonl", "r" * 4000)
    meta = tree.write("commrep_rep4_dataset.meta.json", "m" * 100)
    scratch = tree.scratch_dir("cache/commrep_cot_chunks")
    result = tree.sweep(apply=True)
    assert not os.path.exists(corpus) and not os.path.exists(meta)
    assert not os.path.exists(scratch)
    assert result.reclaimed_bytes == 4100 + len("chunk")
    assert len(result.removed) == 3
    assert result.errors == []


def test_release_campaign_cleans_only_its_own_namespace(tree, capsys):
    tree.verdict("commrep")
    tree.verdict("cotdose")
    mine = tree.write("commrep_rep4_dataset.jsonl", "r" * 10, age_hours=0.0)
    theirs = tree.write("cotdose_cot08_dataset.jsonl", "r" * 10)
    result = artifact_gc.release_campaign("commrep", art_dir=tree.art_dir,
                                          research_dir=tree.research_dir)
    assert not os.path.exists(mine)
    assert os.path.exists(theirs)
    assert result.reclaimed_bytes == 10
    assert "reclaimed" in capsys.readouterr().out


def test_cli_dry_run_is_the_default(tree, monkeypatch, capsys):
    monkeypatch.setattr(artifact_gc, "ART", tree.art_dir)
    monkeypatch.setattr(artifact_gc, "RESEARCH", tree.research_dir)
    tree.verdict("commrep")
    path = tree.write("commrep_rep4_dataset.jsonl", "r" * 2048)

    assert artifact_gc.main([]) == 0
    out = capsys.readouterr().out
    assert "commrep_rep4_dataset.jsonl" in out and "Dry run" in out
    assert os.path.exists(path)

    assert artifact_gc.main(["--apply", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["applied"] is True and payload["reclaimed_bytes"] == 2048
    assert not os.path.exists(path)


def test_render_says_so_when_there_is_nothing_to_do(tree):
    assert "Nothing to collect" in artifact_gc.render(
        tree.plan(), min_age_hours=24.0, show_kept=True)


def test_human_sizes_read_like_a_du_listing():
    assert artifact_gc.human(512) == "512 B"
    assert artifact_gc.human(2048) == "2.0 KB"
    assert artifact_gc.human(196 * 1024 * 1024) == "196.0 MB"
