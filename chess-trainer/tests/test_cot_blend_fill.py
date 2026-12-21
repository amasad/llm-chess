"""The CoT blend's behaviour when the budget outgrows the unique supply.

Human commentary is finite (~160k unique rows), so any corpus past ~2M rows
asks for more blend rows than exist. That used to resolve itself silently
through ``min(slice_rows, budget)`` -- the blend just shrank. Task #403 made
the choice explicit: repeat (capped), shrink, or pad, always reported and
recorded.
"""

import json
import os

import pytest

from chess_trainer import cot_blend, dataset_registry


def _rows(n, tag="u"):
    return [json.dumps({"prompt": f"{tag}{i}", "completion": "x"}) for i in range(n)]


def _raw_rows(n, words=10):
    # Completion-only LM chunks: trivial prompt, `words` words of prose.
    return [json.dumps({"prompt": "Chess text:\n",
                        "completion": " ".join(f"w{i}_{j}" for j in range(words)),
                        "source": "pgn"})
            for i in range(n)]


class _WordTok:
    """Whitespace stand-in for the model tokenizer: one token per word."""

    def encode(self, text, add_special_tokens=False):
        return text.split()

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [t.split() for t in texts]}


# --------------------------------------------------------------------------- #
# fill_cot_budget: the policy, in isolation
# --------------------------------------------------------------------------- #
def test_supply_covers_budget_uses_unique_rows_only():
    rows, rep = cot_blend.fill_cot_budget(
        _rows(100), 40, strategy="repeat", max_repeats=4)
    assert len(rows) == 40 and len(set(rows)) == 40
    assert rep["fill_strategy"] == "unique"
    assert rep["shortfall_rows"] == 0 and rep["repeats"] == 1


def test_repeat_fills_the_whole_budget():
    rows, rep = cot_blend.fill_cot_budget(
        _rows(10), 40, strategy="repeat", max_repeats=4)
    assert len(rows) == 40
    assert len(set(rows)) == 10
    assert rep["fill_strategy"] == "repeat"
    assert rep["repeats"] == 4 and rep["repeat_capped"] is False
    assert rep["unique_cot_rows"] == 10 and rep["shortfall_rows"] == 30


def test_repeat_is_capped_and_says_so():
    rows, rep = cot_blend.fill_cot_budget(
        _rows(10), 100, strategy="repeat", max_repeats=4)
    assert len(rows) == 40  # capped: the remaining 60 rows stay terse
    assert rep["repeats"] == 4 and rep["repeat_capped"] is True


def test_shrink_keeps_only_the_unique_rows():
    rows, rep = cot_blend.fill_cot_budget(
        _rows(10), 40, strategy="shrink", max_repeats=4)
    assert rows == _rows(10)
    assert rep["fill_strategy"] == "shrink" and rep["shortfall_rows"] == 30


def test_pad_tops_up_from_the_second_slice():
    rows, rep = cot_blend.fill_cot_budget(
        _rows(10), 40, strategy="pad", max_repeats=4,
        pad_rows=_rows(50, tag="p"), pad_key="gpt_slice")
    assert len(rows) == 40 and len(set(rows)) == 40
    assert rep["fill_strategy"] == "pad"
    assert rep["pad_rows"] == 30 and rep["pad_key"] == "gpt_slice"


def test_pad_without_a_key_is_a_hard_failure():
    with pytest.raises(SystemExit):
        cot_blend.fill_cot_budget(_rows(10), 40, strategy="pad", max_repeats=4,
                                  pad_rows=_rows(50), pad_key=None)


def test_pad_short_of_the_shortfall_is_a_hard_failure():
    with pytest.raises(SystemExit):
        cot_blend.fill_cot_budget(_rows(10), 40, strategy="pad", max_repeats=4,
                                  pad_rows=_rows(5), pad_key="tiny")


def test_raw_overflow_is_token_accounted_not_row_matched():
    # 10 unique CoT rows (2 words each = 2 tokens) short of a 40-row budget:
    # the 30-row shortfall's token target is 30 x 2 = 60 tokens, which 10-word
    # raw chunks cover in 6 chunks, not 30 rows.
    unique = _rows(10)  # prompt "u<i>" + completion "x" = 2 word-tokens
    rows, rep = cot_blend.fill_cot_budget(
        unique, 40, strategy="raw", max_repeats=4,
        raw_pool=_raw_rows(100), raw_key="rawtext_chunks_v1",
        tokenizer=_WordTok())
    assert rep["fill_strategy"] == "raw"
    assert rep["unique_cot_rows"] == 10 and rep["shortfall_rows"] == 30
    assert rep["raw_target_tokens"] == 60
    assert rep["raw_overflow_rows"] == 5  # 5x12-token chunks: closest to 60
    assert rep["raw_overflow_tokens"] == 60
    assert rows[:10] == unique            # structured rows kept whole, no repeats
    assert len(rows) == 10 + rep["raw_overflow_rows"]
    assert rep["repeats"] == 1 and rep["pad_rows"] == 0


def test_raw_pool_too_small_is_a_hard_failure():
    with pytest.raises(SystemExit, match="too small"):
        cot_blend.fill_cot_budget(
            _rows(10), 400, strategy="raw", max_repeats=4,
            raw_pool=_raw_rows(2), raw_key="rawtext_chunks_v1",
            tokenizer=_WordTok())


def test_raw_without_a_pool_is_a_hard_failure():
    with pytest.raises(SystemExit, match="COT_FILL=raw"):
        cot_blend.fill_cot_budget(_rows(10), 40, strategy="raw", max_repeats=4,
                                  raw_pool=None, raw_key=None,
                                  tokenizer=_WordTok())


def test_raw_empty_pool_is_a_hard_failure():
    with pytest.raises(SystemExit, match="EMPTY"):
        cot_blend.fill_cot_budget(_rows(10), 40, strategy="raw", max_repeats=4,
                                  raw_pool=[], raw_key="rawtext_chunks_v1",
                                  tokenizer=_WordTok())


def test_raw_with_ample_supply_never_touches_the_pool():
    rows, rep = cot_blend.fill_cot_budget(
        _rows(100), 40, strategy="raw", max_repeats=4,
        raw_pool=None, raw_key=None)  # no pool needed, no tokenizer loaded
    assert rep["fill_strategy"] == "unique" and rep["raw_overflow_rows"] == 0
    assert len(rows) == 40


def test_unknown_strategy_is_a_hard_failure():
    with pytest.raises(SystemExit):
        cot_blend.fill_cot_budget(_rows(10), 40, strategy="pretend",
                                  max_repeats=4)


# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("strategy", ["repeat", "shrink", "pad"])
def test_an_empty_slice_fails_loudly_for_every_strategy(strategy):
    # No strategy can fill a budget from nothing; the corpus must never
    # silently ship pure terse (and repeat must not divide by zero).
    with pytest.raises(SystemExit, match="EMPTY"):
        cot_blend.fill_cot_budget([], 10, strategy=strategy, max_repeats=4,
                                  pad_rows=_rows(10), pad_key="pad_slice")


# --------------------------------------------------------------------------- #
# blend_cot_slice: end to end on a real corpus file
# --------------------------------------------------------------------------- #
@pytest.fixture
def blend_env(tmp_path, monkeypatch):
    """A corpus + a local CoT slice, with the registry pointed at tmp."""
    monkeypatch.setattr(dataset_registry, "_REGISTRY_FILE",
                        str(tmp_path / "datasets.json"))
    monkeypatch.delenv("COT_FILL", raising=False)
    monkeypatch.delenv("COT_MAX_REPEATS", raising=False)
    monkeypatch.delenv("COT_PAD_KEY", raising=False)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("\n".join(_rows(1000, tag="t")) + "\n")
    key = "tiny_cot_slice"
    (tmp_path / f"cot_slice_{key}.jsonl").write_text(
        "\n".join(_rows(20, tag="c")) + "\n")
    # The default fill strategy (COT_FILL=raw) pulls the raw-overflow slice.
    # The suite runs with dataset object storage disabled (conftest guard),
    # so give the build a local pre-pulled copy rather than depending on a
    # live-bucket download of the real slice.
    (tmp_path / f"raw_overflow_{cot_blend.DEFAULT_RAW_KEY}.jsonl").write_text(
        "\n".join(_raw_rows(200, words=40)) + "\n")
    return str(corpus), key, tmp_path


def _cot_rows_in(path):
    with open(path) as f:
        return [ln for ln in f if '"prompt": "c' in ln]


def test_blend_repeat_hits_the_full_budget(blend_env):
    corpus, key, _ = blend_env
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08,
                                    fill="repeat")
    assert rep["budget_rows"] == 80
    assert rep["unique_supply_rows"] == 20
    assert rep["cot_rows"] == 80 and rep["unique_cot_rows"] == 20
    assert rep["fill_strategy"] == "repeat" and rep["repeats"] == 4
    assert len(_cot_rows_in(corpus)) == 80
    assert cot_blend._count_rows(corpus) == 1000  # fixed budget preserved


def test_blend_shrink_leaves_the_remainder_terse(blend_env):
    corpus, key, _ = blend_env
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08,
                                    fill="shrink")
    assert rep["budget_rows"] == 80 and rep["cot_rows"] == 20
    assert rep["fill_strategy"] == "shrink"
    assert rep["cot_fraction"] == 0.02
    assert len(_cot_rows_in(corpus)) == 20
    assert cot_blend._count_rows(corpus) == 1000


def test_blend_records_supply_vs_budget_in_the_registry(blend_env):
    corpus, key, _ = blend_env
    cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08, fill="repeat")
    entry = dataset_registry.get_entry("blend:corpus")
    assert entry is not None
    params = entry["params"]
    assert params["unique_supply_rows"] == 20
    assert params["budget_rows"] == 80
    assert params["fill_strategy"] == "repeat"
    assert params["cot_key"] == key


def test_blend_reports_no_shortfall_when_supply_is_ample(blend_env, capsys):
    corpus, key, tmp_path = blend_env
    (tmp_path / f"cot_slice_{key}.jsonl").write_text(
        "\n".join(_rows(500, tag="c")) + "\n")
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08)
    assert rep["fill_strategy"] == "unique" and rep["shortfall_rows"] == 0
    assert rep["cot_rows"] == 80
    assert "SHORTFALL" not in capsys.readouterr().out


def test_blend_fill_strategy_comes_from_the_environment(blend_env, monkeypatch):
    corpus, key, _ = blend_env
    monkeypatch.setenv("COT_FILL", "repeat")
    monkeypatch.setenv("COT_MAX_REPEATS", "2")
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08)
    assert rep["fill_strategy"] == "repeat"
    assert rep["repeats"] == 2 and rep["repeat_capped"] is True
    assert rep["cot_rows"] == 40  # x2 cap: the rest of the budget stays terse


def test_the_shipped_default_tops_up_with_raw_text(blend_env, monkeypatch):
    # The raw-text A/B (docs/research/RAWTEXT_VERDICT.md) settled this: a
    # shortfall tops up with raw prose chunks, not repeated rows (the repeat
    # ceiling from COMMREP_VERDICT.md stops binding at ~100x raw supply).
    assert cot_blend.DEFAULT_FILL_STRATEGY == "raw"
    corpus, key, tmp_path = blend_env
    monkeypatch.setattr(cot_blend, "_tokenizer", lambda: _WordTok())
    (tmp_path / f"raw_overflow_{cot_blend.DEFAULT_RAW_KEY}.jsonl").write_text(
        "\n".join(_raw_rows(500)) + "\n")
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08)
    assert rep["fill_strategy"] == "raw"
    assert rep["requested_fill"] == "raw"
    assert rep["raw_key"] == cot_blend.DEFAULT_RAW_KEY
    assert rep["cot_rows"] == 20                # structured only
    assert rep["raw_overflow_rows"] > 0


def test_blend_raw_swaps_the_full_budget_tail_for_fewer_rows(blend_env, monkeypatch):
    corpus, key, tmp_path = blend_env
    monkeypatch.setattr(cot_blend, "_tokenizer", lambda: _WordTok())
    (tmp_path / f"raw_overflow_{cot_blend.DEFAULT_RAW_KEY}.jsonl").write_text(
        "\n".join(_raw_rows(500)) + "\n")
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08,
                                    fill="raw")
    # 80-row budget, 20 unique (2 tokens each): 60-row shortfall = 120-token
    # target = 10 raw chunks of 12 tokens.
    assert rep["budget_rows"] == 80 and rep["unique_supply_rows"] == 20
    assert rep["cot_rows"] == 20 and rep["structured_rows"] == 20
    assert rep["raw_overflow_rows"] == 10
    assert rep["raw_overflow_tokens"] == 120 == rep["raw_target_tokens"]
    # Corpus row count changed: 1000 - 80 + (20 + 10).
    assert rep["total_rows"] == 950 == cot_blend._count_rows(corpus)
    assert rep["cot_fraction"] == round(20 / 950, 4)
    # Provenance: token shares split structured vs raw overflow.
    share = rep["slice_token_share"]
    assert share["raw_overflow"] > 0 and share["structured"] > 0
    assert share["repeat_copies"] == 0.0
    assert abs(share["structured"] + share["raw_overflow"] - 1.0) < 0.01
    # The rows landed in the corpus: 20 CoT + 10 raw chunks.
    assert len(_cot_rows_in(corpus)) == 20
    with open(corpus) as f:
        n_raw = sum(1 for ln in f if '"Chess text:' in ln)
    assert n_raw == 10
    # Raw overflow must NOT widen the interface list (SFT_MODES gotcha).
    assert rep["modes"] == ["terse", "cot"]


def test_blend_raw_records_provenance_in_the_registry(blend_env, monkeypatch):
    corpus, key, tmp_path = blend_env
    monkeypatch.setattr(cot_blend, "_tokenizer", lambda: _WordTok())
    (tmp_path / f"raw_overflow_{cot_blend.DEFAULT_RAW_KEY}.jsonl").write_text(
        "\n".join(_raw_rows(500)) + "\n")
    cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08, fill="raw")
    params = dataset_registry.get_entry("blend:corpus")["params"]
    assert params["fill_strategy"] == "raw"
    assert params["raw_key"] == cot_blend.DEFAULT_RAW_KEY
    assert params["raw_overflow_rows"] == 10
    assert params["structured_rows"] == 20
    assert params["slice_token_share"]["raw_overflow"] > 0


def test_blend_raw_key_comes_from_the_environment(blend_env, monkeypatch):
    corpus, key, tmp_path = blend_env
    monkeypatch.setattr(cot_blend, "_tokenizer", lambda: _WordTok())
    monkeypatch.setenv("COT_RAW_KEY", "my_raw_slice")
    (tmp_path / "raw_overflow_my_raw_slice.jsonl").write_text(
        "\n".join(_raw_rows(500)) + "\n")
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08,
                                    fill="raw")
    assert rep["raw_key"] == "my_raw_slice"


def test_repeat_fill_stays_available_behind_the_knob(blend_env, monkeypatch):
    corpus, key, _ = blend_env
    monkeypatch.setenv("COT_FILL", "repeat")
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08)
    assert rep["fill_strategy"] == "repeat" and rep["cot_rows"] == 80
    assert rep["total_rows"] == 1000
    assert rep["repeat_copy_rows"] == 60
    assert rep["slice_token_share"]["repeat_copies"] == 0.75


def test_an_empty_slice_file_fails_the_whole_build(blend_env):
    corpus, key, tmp_path = blend_env
    (tmp_path / f"cot_slice_{key}.jsonl").write_text("")
    with pytest.raises(SystemExit, match="EMPTY"):
        cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08)
    # The corpus is left untouched -- no half-blended bytes on disk.
    assert cot_blend._count_rows(corpus) == 1000
    assert len(_cot_rows_in(corpus)) == 0


def test_blend_opt_out_still_works(blend_env):
    corpus, key, _ = blend_env
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.0)
    assert rep["opted_out"] and rep["cot_rows"] == 0
    assert not os.path.exists(str(blend_env[2] / "recorded"))


# --------------------------------------------------------------------------- #
# The repeat-factor guard (task #482): repetition nobody asked for
# --------------------------------------------------------------------------- #
# The 5x scale corpus blended per shard. Five 2M-row shards, each with a
# budget its unique supply covered, so every shard truthfully reported
# fill=unique / repeats=1 / shortfall=0 -- and the same rows went into all
# five. The guard counts campaign-wide emission so that case is visible.
def test_repeat_factor_is_reported_even_when_nothing_repeats(blend_env, capsys):
    corpus, key, _ = blend_env
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.01)
    assert rep["repeat_factor"] == 0.5  # 10 of 20 unique rows
    assert rep["campaign_parts"] == 1
    assert "repeat factor" in capsys.readouterr().out


def test_shards_of_one_corpus_accumulate_into_one_campaign(blend_env):
    """The exact 5x-scale failure: per-shard 'unique', campaign-wide repeats."""
    _, key, tmp_path = blend_env
    slice_src = (tmp_path / f"cot_slice_{key}.jsonl").read_text()
    factors = []
    for i in range(5):
        shard = tmp_path / f"corpus.jsonl.shard{i}"
        shard.write_text("\n".join(_rows(250, tag="t")) + "\n")
        # blend_cot_slice writes its slice copy next to the corpus
        (tmp_path / f"cot_slice_{key}.jsonl").write_text(slice_src)
        if i < 2:
            rep = cot_blend.blend_cot_slice(str(shard), cot_key=key,
                                            fraction=0.08)
            # Each shard on its own looks innocent: supply covers the budget.
            assert rep["fill_strategy"] == "unique" and rep["repeats"] == 1
            factors.append(rep["repeat_factor"])
        else:
            with pytest.raises(SystemExit, match="REFUSING to repeat"):
                cot_blend.blend_cot_slice(str(shard), cot_key=key,
                                          fraction=0.08)
            break
    assert factors == [1.0, 2.0]  # 20/20, then 40/20 -- refused at the third


def test_rebuilding_the_same_shard_does_not_double_count(blend_env):
    corpus, key, tmp_path = blend_env
    slice_src = (tmp_path / f"cot_slice_{key}.jsonl").read_text()
    first = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.02)
    # Rebuild the identical corpus part: same path, so it replaces its own
    # contribution instead of stacking on it.
    (tmp_path / "corpus.jsonl").write_text("\n".join(_rows(1000, tag="t")) + "\n")
    (tmp_path / f"cot_slice_{key}.jsonl").write_text(slice_src)
    again = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.02)
    assert first["repeat_factor"] == again["repeat_factor"] == 1.0
    assert again["campaign_parts"] == 1


def test_two_campaigns_in_different_directories_do_not_collide(blend_env, tmp_path):
    _, key, home = blend_env
    slice_src = (home / f"cot_slice_{key}.jsonl").read_text()
    other = tmp_path / "elsewhere"
    other.mkdir()
    (other / "corpus.jsonl").write_text("\n".join(_rows(1000, tag="t")) + "\n")
    (other / f"cot_slice_{key}.jsonl").write_text(slice_src)
    a = cot_blend.blend_cot_slice(str(home / "corpus.jsonl"), cot_key=key,
                                  fraction=0.02)
    b = cot_blend.blend_cot_slice(str(other / "corpus.jsonl"), cot_key=key,
                                  fraction=0.02)
    assert a["campaign_parts"] == b["campaign_parts"] == 1
    assert a["campaign"] != b["campaign"]


def test_an_explicit_repeat_fill_declares_its_own_ceiling(blend_env):
    """COT_FILL=repeat is a documented, deliberate choice -- not silence."""
    corpus, key, _ = blend_env
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.08,
                                    fill="repeat", max_repeats=4)
    assert rep["repeats"] == 4 and rep["repeat_factor"] == 4.0
    assert rep["max_repeat_factor"] == 4.0  # raised by the explicit request


def test_the_ceiling_can_be_raised_deliberately_and_is_recorded(blend_env,
                                                                monkeypatch):
    corpus, key, _ = blend_env
    monkeypatch.setenv("COT_MAX_REPEAT_FACTOR", "8")
    rep = cot_blend.blend_cot_slice(corpus, cot_key=key, fraction=0.30,
                                    fill="shrink")
    assert rep["max_repeat_factor"] == 8.0
    assert rep["repeat_factor"] == 1.0  # shrink emits each unique row once


def test_raw_overflow_rows_are_not_counted_as_repeats(blend_env, monkeypatch):
    corpus, key, tmp_path = blend_env
    raw_key = "tiny_raw"
    (tmp_path / f"raw_overflow_{raw_key}.jsonl").write_text(
        "\n".join(_raw_rows(400)) + "\n")
    rep = cot_blend.blend_cot_slice(
        corpus, cot_key=key, fraction=0.30, fill="raw", raw_key=raw_key,
        tokenizer=_WordTok())
    assert rep["raw_overflow_rows"] > 0
    # 20 unique structured rows shown once: one pass, no repetition.
    assert rep["repeat_factor"] == 1.0
