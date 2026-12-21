"""Per-rung resume cache for the Elo ladder (silent mid-run reap recovery).

The registry annotation only lands when the whole ladder finishes; the rung
sidecar makes a relaunched ladder replay only the missing rungs. These tests
pin the cache's keying rules: same-checkpoint + same-policy records are
restored, anything else is a miss.
"""

from chess_trainer import campaign_resume
from chess_trainer.elo_ladder import load_cached_rungs

CKPT = "tinker://sess:train:0/sampler_weights/chess-sft-sampler-abc"
POLICY = "shipped greedy + rescue"


def _rec(key, policy=POLICY, score=0.5):
    return {"policy": policy, "rung_key": key, "level": {"score": score}}


def test_roundtrip_same_ckpt_and_policy(tmp_path):
    p = str(tmp_path / "elo.rungs.jsonl")
    campaign_resume.append_bench_game(p, CKPT, _rec("1320"))
    campaign_resume.append_bench_game(p, CKPT, _rec("sf-weak-2", score=0.8))
    got = load_cached_rungs(p, CKPT, POLICY)
    assert set(got) == {"1320", "sf-weak-2"}
    assert got["sf-weak-2"]["score"] == 0.8


def test_resume_keys_on_trailing_ckpt_name(tmp_path):
    # Resumed sessions re-save the sampler under a fresh session UUID; the
    # trailing checkpoint name is the stable key.
    p = str(tmp_path / "elo.rungs.jsonl")
    campaign_resume.append_bench_game(p, CKPT, _rec("1320"))
    other_session = "tinker://newsess:train:0/sampler_weights/chess-sft-sampler-abc"
    assert set(load_cached_rungs(p, other_session, POLICY)) == {"1320"}


def test_different_policy_is_skipped(tmp_path):
    p = str(tmp_path / "elo.rungs.jsonl")
    campaign_resume.append_bench_game(p, CKPT, _rec("1320", policy="old vote policy"))
    campaign_resume.append_bench_game(p, CKPT, _rec("1500"))
    assert set(load_cached_rungs(p, CKPT, POLICY)) == {"1500"}


def test_different_ckpt_is_a_miss(tmp_path):
    p = str(tmp_path / "elo.rungs.jsonl")
    campaign_resume.append_bench_game(p, CKPT, _rec("1320"))
    assert load_cached_rungs(p, "tinker://x/sampler_weights/other-ckpt", POLICY) == {}


def test_missing_cache_is_empty(tmp_path):
    assert load_cached_rungs(str(tmp_path / "nope.jsonl"), CKPT, POLICY) == {}
