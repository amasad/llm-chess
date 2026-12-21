"""
rehearsal -- the mass-covering anchor's static sample corpus
============================================================

Two vote-preserving RL attempts (see VOTE_RL_CAMPAIGN.md) eroded the shipped
sampled policy (70% -> 55% completion by 16 steps) while greedy climbed: every
rollout-based proxy still let GRPO sharpen the distribution. The literature
verdict (.agents/memory/rl-diversity-literature.md) is that the obvious fix --
a reverse-KL penalty to the initial policy -- is *mode-seeking* and therefore
the wrong anchor. The supported lever is **mass-covering** (forward-KL),
implemented *generator-based*:

    1. Pre-sample outputs from the frozen warm-start policy ONCE, keeping only
       (prompt, completion) pairs the reference already handles well (legal
       move, low centipawn loss vs Stockfish's best -- the DPH-RL split: hard
       positions train penalty-free through the normal GRPO path).
    2. During RL, blend a plain NLL (cross-entropy) loss on those *static*
       samples into every step. No online reference inference: it is just a
       mixed, down-weighted SFT term, which fits the Tinker loss API directly.

This module owns step 1 (the corpus builder + its deterministic cache, mirrored
to object storage per the dataset_registry pattern) and the datum helpers step 2
needs (see rl_train for the wiring).

Build the corpus once, before a campaign::

    CKPT_PREFIX=vote3_ PYTHONPATH=chess-trainer python -m chess_trainer.rehearsal
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import chess

from chess_trainer.config import Config, CONFIG
from chess_trainer import checkpoints, chess_core, dataset_registry, rl_env
from chess_trainer import stockfish_engine as sf
from chess_trainer.pointer_file import dumps_safe, write_json_atomic


# --------------------------------------------------------------------------- #
# Deterministic cache identity (the dataset_registry pattern)
# --------------------------------------------------------------------------- #
def corpus_key(config: Config = CONFIG) -> str:
    """The deterministic cache key for a rehearsal corpus: every parameter that
    changes the corpus' content is in the key, so a workspace can pull exactly
    the slice it would otherwise build."""
    return (
        f"rehearsal_{config.rl_rehearsal_source}"
        f"_n{config.rl_rehearsal_size}"
        f"_cp{config.rl_rehearsal_max_cp_loss}"
    )


def corpus_path(config: Config = CONFIG) -> str:
    """Where the corpus lives locally: an explicit override, or the default
    derived from the cache key (so path and object-storage key always agree)."""
    return config.rl_rehearsal_path or os.path.join(
        config.data_dir, f"{corpus_key(config)}.jsonl"
    )


def _meta_path(jsonl_path: str) -> str:
    return jsonl_path.replace(".jsonl", ".meta.json")


# --------------------------------------------------------------------------- #
# Pure selection logic (unit-testable, no Tinker)
# --------------------------------------------------------------------------- #
def min_keep_reward(config: Config = CONFIG) -> float:
    """The cp-loss reward corresponding to `rl_rehearsal_max_cp_loss`.

    `rl_env.compute_reward` maps a legal move's centipawn loss through
    ``2 * winprob(-cp_loss)``; a pair is "handled well" when its reward clears
    the value that margin maps to. Deriving the threshold from the margin keeps
    the knob in interpretable centipawns while reusing the reward code path as
    the single source of truth for the squash."""
    return 2.0 * rl_env._winprob_from_cp(-config.rl_rehearsal_max_cp_loss)


def select_pairs(
    positions: list[rl_env.RLPosition],
    texts: list[str],
    rewards: list[rl_env.MoveReward],
    config: Config = CONFIG,
) -> list[dict]:
    """Keep only the (prompt, completion) pairs the reference handled *well*.

    A pair survives when its sampled completion was legal and its cp-loss reward
    is at or above the margin-derived threshold (checkmates trivially clear it).
    This is the DPH-RL split: the rehearsal anchor only holds the policy to the
    reference on positions the reference already gets right; everywhere else RL
    explores penalty-free.
    """
    if not (len(positions) == len(texts) == len(rewards)):
        raise ValueError(
            f"misaligned corpus build: {len(positions)} positions, "
            f"{len(texts)} texts, {len(rewards)} rewards"
        )
    floor = min_keep_reward(config)
    kept: list[dict] = []
    for pos, text, mr in zip(positions, texts, rewards):
        if not mr.legal or mr.reward < floor:
            continue
        kept.append(
            {
                "fen": pos.board.fen(),
                "prompt": pos.prompt,
                "completion": text,
                "move": mr.move_uci,
                "reward": round(mr.reward, 4),
            }
        )
    return kept


def rehearsal_slice(pairs: list, step: int, batch: int) -> list:
    """The deterministic slice of the corpus rehearsed at RL step ``step``.

    Round-robins through the corpus with wrap-around, so every pair is rehearsed
    with the same frequency and a resumed run replays the same schedule.
    """
    if not pairs or batch <= 0:
        return []
    n = len(pairs)
    start = (step * batch) % n
    doubled = pairs + pairs  # cheap wrap-around
    return doubled[start : start + min(batch, n)]


def build_rehearsal_datums(tokenizer, pairs: list[dict], weight: float) -> list:
    """Turn rehearsal pairs into cross-entropy datums with a down-weighted mask.

    The scaled ``weights`` vector is what makes this the *blend*: with Tinker's
    ``cross_entropy`` loss the per-token loss is multiplied by its weight, so a
    corpus pair contributes ``weight * NLL`` alongside the step's GRPO loss.
    """
    from chess_trainer.tinker_io import build_sft_datum

    return [
        build_sft_datum(tokenizer, p["prompt"], p["completion"], weight=weight)
        for p in pairs
    ]


# --------------------------------------------------------------------------- #
# Corpus I/O
# --------------------------------------------------------------------------- #
def load_corpus(path: str) -> list[dict]:
    """Load a built corpus. Missing/empty files raise -- a rehearsal-enabled RL
    run must never silently train without its anchor."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"rehearsal corpus not found: {path} -- build it first "
            "(python -m chess_trainer.rehearsal) or pull it from object storage."
        )
    pairs: list[dict] = []
    with open(path) as f:
        for line in f:
            if line.strip():
                pairs.append(json.loads(line))
    if not pairs:
        raise ValueError(f"rehearsal corpus is empty: {path}")
    return pairs


def _write_corpus(path: str, pairs: list[dict], params: dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for p in pairs:
            f.write(dumps_safe(p) + "\n")
    os.replace(tmp, path)
    write_json_atomic(
        _meta_path(path), {"rows": len(pairs), "exhausted": False, "params": params}
    )


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #
def build_corpus(
    config: Config = CONFIG,
    *,
    sampling_client=None,
    tokenizer=None,
    move_sampler=None,
    seed: int = 0,
) -> list[dict]:
    """Sample the frozen warm-start policy and keep the pairs it handles well.

    Positions come from the reference's *own* games (on-policy for the
    reference, via :func:`rl_env.generate_onpolicy_positions`), so the anchor
    holds the policy where the reference actually plays. One completion is drawn
    per position at the shipped sampled temperature; pairs are filtered by
    :func:`select_pairs`. ``move_sampler`` is the injectable test seam
    (``prompts -> texts``); production samples through Tinker.
    """
    if move_sampler is None:
        move_sampler = rl_env._make_default_move_sampler(
            sampling_client, tokenizer, config, temperature=config.eval_sampled_temperature
        )

    def _harvest(wave_seed: int, n: int) -> tuple[list, list[str]]:
        """Generate one wave's positions and sample its completions.

        This is the latency-bound half of a wave (Tinker round-trips dominate;
        the weak-opponent Stockfish moves are cheap), so it is what the pipeline
        overlaps. Each in-flight wave gets its *own* engine handle -- a UCI
        engine is a single stateful subprocess and must never be shared across
        threads. Determinism per seed is untouched: a wave depends only on its
        own ``wave_seed`` (fresh rng inside generate_onpolicy_positions).
        """
        with sf.open_engine() as engine:
            positions = rl_env.generate_onpolicy_positions(
                sampling_client,
                tokenizer,
                engine,
                config,
                n=min(256, target),
                seed=wave_seed,
                move_sampler=move_sampler,
            )
            if not positions:
                return [], []
            texts = move_sampler([p.prompt for p in positions])
        return positions, texts

    target = config.rl_rehearsal_size
    pairs: list[dict] = []
    # Keep harvesting fresh waves until the corpus is full (the reference is
    # mostly-legal and low-cp-loss on its own positions, so this converges
    # quickly), with a hard cap so a weak reference can't loop forever.
    max_waves = 40
    prefetch = max(1, config.rl_rehearsal_prefetch)
    t0 = time.monotonic()
    waves_done = 0
    # Pipeline: up to `prefetch` waves generate/sample concurrently while the
    # main thread grades finished waves with the (already-parallel) Stockfish
    # pool. Waves are consumed strictly in seed order (seed, seed+1, ...), so
    # the selected pairs -- content and order -- are identical to the serial
    # build; a wave prefetched past the point the target is reached is simply
    # discarded. `prefetch=1` restores the serial loop exactly.
    with sf.EnginePool(size=config.rl_score_workers) as pool, ThreadPoolExecutor(
        max_workers=prefetch
    ) as executor:
        futures = {
            w: executor.submit(_harvest, seed + w, target)
            for w in range(min(prefetch, max_waves))
        }
        next_wave = len(futures)
        wave = 0
        while len(pairs) < target and wave < max_waves:
            positions, texts = futures.pop(wave).result()
            if not positions:
                break
            t_grade = time.monotonic()
            graded = rl_env.score_batch(
                pool, [(p.board, [t]) for p, t in zip(positions, texts)], config
            )
            rewards = [g[0] for g in graded]
            new = select_pairs(positions, texts, rewards, config)
            pairs.extend(new)
            wave += 1
            waves_done = wave
            print(
                f"rehearsal wave {wave}: {len(new)}/{len(positions)} pairs kept "
                f"({len(pairs)}/{target} total, grade {time.monotonic() - t_grade:.0f}s, "
                f"elapsed {time.monotonic() - t0:.0f}s)"
            )
            # Top the pipeline back up only while more waves may be needed.
            if len(pairs) < target and next_wave < max_waves:
                futures[next_wave] = executor.submit(_harvest, seed + next_wave, target)
                next_wave += 1
        # Abandon any prefetched-but-unneeded waves without blocking on them.
        for f in futures.values():
            f.cancel()
    elapsed = time.monotonic() - t0
    print(
        f"rehearsal corpus build: {len(pairs)} pairs in {waves_done} waves, "
        f"{elapsed / 60.0:.1f} min total "
        f"({elapsed / max(1, waves_done):.0f}s/wave, prefetch={prefetch})"
    )
    if not pairs:
        raise RuntimeError(
            "rehearsal corpus build produced zero pairs -- the reference policy "
            "never played a legal, low-cp-loss move. Refusing to write an empty anchor."
        )
    return pairs[:target]


def ensure_corpus(config: Config = CONFIG, *, seed: int = 0) -> str:
    """Make sure the rehearsal corpus exists locally; return its path.

    Resolution order (the dataset object-storage pattern): an existing local
    file is authoritative; otherwise pull the deterministic key from object
    storage; otherwise build from the frozen reference sampler and push the
    result back so the next workspace skips the build.
    """
    path = corpus_path(config)
    key = corpus_key(config)
    if os.path.exists(path):
        return path
    if dataset_registry.pull(key, path, _meta_path(path)):
        return path

    sampler_path = checkpoints.load_pointer(config.rl_rehearsal_sampler)
    if not sampler_path:
        raise SystemExit(
            f"rehearsal sampler pointer {config.rl_rehearsal_sampler!r} not found in "
            "checkpoints.json -- cannot sample the frozen reference."
        )
    print(f"Building rehearsal corpus from {config.rl_rehearsal_sampler}: {sampler_path}")
    # Resilient client: corpus building samples thousands of prompts through
    # batch_sample_moves, so a hung Tinker session recovers instead of stalling.
    from chess_trainer.tinker_io import ResilientSamplingClient

    sampling_client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()
    pairs = build_corpus(
        config, sampling_client=sampling_client, tokenizer=tokenizer, seed=seed
    )
    params = {
        "sampler_pointer": config.rl_rehearsal_sampler,
        "sampler_path": sampler_path,
        "size": config.rl_rehearsal_size,
        "max_cp_loss": config.rl_rehearsal_max_cp_loss,
        "temperature": config.eval_sampled_temperature,
        "seed": seed,
    }
    _write_corpus(path, pairs, params)
    print(f"Rehearsal corpus written: {path} ({len(pairs)} pairs)")
    dataset_registry.push(
        key, path, _meta_path(path), rows=len(pairs), exhausted=False, params=params
    )
    return path


def rebuild_corpus_from_sampler(
    sampler_path: str,
    out_path: str,
    config: Config = CONFIG,
    *,
    seed: int = 0,
) -> str:
    """Re-anchor: rebuild the rehearsal corpus from an *explicit* sampler path.

    The iterated campaign mode (ReST / iterative-RLHF pattern) rebuilds the
    anchor between RL chunks from the *current* chunk checkpoint, so the
    rehearsal signal tracks the moving policy instead of dragging it back to
    the run-start reference. Unlike :func:`ensure_corpus`, this writes to an
    explicit path and is NOT mirrored to object storage: the corpus is specific
    to one mid-campaign checkpoint, never a reusable deterministic slice. An
    existing file at ``out_path`` is reused (crash-safe resume of a campaign).
    """
    if os.path.exists(out_path):
        print(f"Re-anchored rehearsal corpus already exists, reusing: {out_path}")
        return out_path
    print(f"Re-anchoring rehearsal corpus from sampler: {sampler_path}")
    # Resilient client: same hung-session watchdog as ensure_corpus above.
    from chess_trainer.tinker_io import ResilientSamplingClient

    sampling_client = ResilientSamplingClient(model_path=sampler_path)
    tokenizer = sampling_client.get_tokenizer()
    pairs = build_corpus(
        config, sampling_client=sampling_client, tokenizer=tokenizer, seed=seed
    )
    params = {
        "sampler_path": sampler_path,
        "size": config.rl_rehearsal_size,
        "max_cp_loss": config.rl_rehearsal_max_cp_loss,
        "temperature": config.eval_sampled_temperature,
        "seed": seed,
        "reanchored": True,
    }
    _write_corpus(out_path, pairs, params)
    print(f"Re-anchored rehearsal corpus written: {out_path} ({len(pairs)} pairs)")
    return out_path


if __name__ == "__main__":
    ensure_corpus()
