"""
config -- one place for every knob
----------------------------------

Every other module imports its settings from here so that experiments are
reproducible and there is a single, well-documented list of everything you can
change. Values can be overridden with environment variables (handy for cheap
"smoke runs" versus full runs) but they all have sensible defaults.

Why a dataclass instead of scattered constants?
    Because it lets us print the whole configuration at the top of every run.
    When you look back at a training log weeks later, the first thing you want to
    know is "what settings produced this?" -- so we make that impossible to lose.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict


# ---------------------------------------------------------------------------
# Small helpers for reading environment variables with the right type.
# We keep these tiny and explicit rather than pulling in a settings library --
# the goal is that a reader can see exactly where every value comes from.
# ---------------------------------------------------------------------------
def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw is not None and raw != "" else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw is not None and raw != "" else default


# The Stockfish binary is installed at the system level. We resolve it once here.
# `shutil.which` finds it on PATH; we fall back to a common name so the value is
# never empty (a clear error later is better than a confusing None).
def _find_stockfish() -> str:
    import shutil

    return os.environ.get("STOCKFISH_PATH") or shutil.which("stockfish") or "stockfish"


@dataclass
class Config:
    """The full configuration for a training/eval run.

    Grouped into sections so the RL knobs don't drown out the basics.
    """

    # --- Model ------------------------------------------------------------
    # The base model we fine-tune. A *small dense* model is plenty for chess and
    # keeps Tinker token costs low. You can swap this for any model Tinker
    # supports by changing this one string (that is the whole point of Tinker's
    # design). Base vs. instruct both work with our plain-text prompt format.
    model_name: str = field(default_factory=lambda: _env_str("MODEL_NAME", "Qwen/Qwen3-8B"))

    # LoRA rank: how many trainable parameters the low-rank adapter gets. Higher
    # = more capacity (and cost); 32 is a good default for a focused task.
    lora_rank: int = field(default_factory=lambda: _env_int("LORA_RANK", 32))

    # --- Where files go ---------------------------------------------------
    # All artifacts (datasets, logs, checkpoints-pointers) live under here.
    data_dir: str = field(default_factory=lambda: _env_str("DATA_DIR", "chess-trainer/artifacts"))

    # --- Stockfish (teacher + referee) -----------------------------------
    stockfish_path: str = field(default_factory=_find_stockfish)
    # How hard Stockfish "thinks" when we ask it for the best move while building
    # the dataset. Depth is more reproducible than wall-clock time.
    teacher_depth: int = field(default_factory=lambda: _env_int("TEACHER_DEPTH", 12))
    # Depth used to *score RL rewards* (baseline + after-move evals). RL only needs
    # the relative ranking of moves within a GRPO group, which is far cheaper to
    # get right than an exact evaluation, so this is shallower than teacher_depth.
    # Every reward eval runs at this depth, so it is a direct wall-clock lever.
    rl_reward_depth: int = field(default_factory=lambda: _env_int("RL_REWARD_DEPTH", 8))

    # --- Data pipeline ----------------------------------------------------
    # Number of self-play games to generate for the supervised dataset, and how
    # many plies (half-moves) to keep per game. More games = more diverse
    # positions = a better student, at the cost of generation time.
    num_games: int = field(default_factory=lambda: _env_int("NUM_GAMES", 200))
    max_plies: int = field(default_factory=lambda: _env_int("MAX_PLIES", 60))
    # Temperature for the *game-generating* engine: a little randomness produces
    # varied openings instead of the same game 200 times.
    gen_skill: int = field(default_factory=lambda: _env_int("GEN_SKILL", 5))

    # --- SFT (stage 1) ----------------------------------------------------
    sft_batch_size: int = field(default_factory=lambda: _env_int("SFT_BATCH_SIZE", 64))
    sft_learning_rate: float = field(default_factory=lambda: _env_float("SFT_LR", 2e-4))
    sft_epochs: int = field(default_factory=lambda: _env_int("SFT_EPOCHS", 1))
    # How many batches may be in flight against Tinker at once. The old loop was
    # fully sequential (submit forward_backward + optim_step, block on both, only
    # then build the next batch), so every step paid the full service round-trip
    # with zero overlap. Tinker executes queued calls strictly in order, so keeping
    # a few batches queued is bit-for-bit identical training -- it just hides the
    # submission latency. 1 restores the sequential behavior.
    sft_pipeline_depth: int = field(default_factory=lambda: _env_int("SFT_PIPELINE_DEPTH", 3))

    # --- SFT diversity variant (a broader, higher-entropy prior) ----------
    # By default the dataset teaches exactly one label per position (Stockfish's
    # single best move), which makes the SFT policy sharply peaked -- a low-entropy
    # starting point that is easy for RL to collapse. When
    # `sft_diversity_margin_cp > 0`, the dataset instead teaches *every* move within
    # that centipawn margin of the best move (capped at `sft_diversity_max_labels`),
    # one training row each. The model then learns a *distribution* over good moves,
    # a broader prior we can carry into RL to test whether diversity survives or is
    # overridden. 0 disables it (single-best-move behaviour, fully backward-compatible).
    sft_diversity_margin_cp: int = field(
        default_factory=lambda: _env_int("SFT_DIVERSITY_MARGIN_CP", 0)
    )
    sft_diversity_max_labels: int = field(
        default_factory=lambda: _env_int("SFT_DIVERSITY_MAX_LABELS", 3)
    )

    # --- RL (stage 2) -----------------------------------------------------
    # GRPO groups: for each position we sample `group_size` candidate moves and
    # compare them against each other. `rl_batch_size` positions per step.
    rl_batch_size: int = field(default_factory=lambda: _env_int("RL_BATCH_SIZE", 32))
    rl_group_size: int = field(default_factory=lambda: _env_int("RL_GROUP_SIZE", 8))
    rl_learning_rate: float = field(default_factory=lambda: _env_float("RL_LR", 4e-5))
    rl_steps: int = field(default_factory=lambda: _env_int("RL_STEPS", 50))
    # Sampling temperature during RL rollouts -- we need exploration, so > 0.
    rl_temperature: float = field(default_factory=lambda: _env_float("RL_TEMPERATURE", 0.8))
    # How many tokens a single move answer may use. A UCI move is tiny, so this
    # is small -- which also keeps costs down.
    max_move_tokens: int = field(default_factory=lambda: _env_int("MAX_MOVE_TOKENS", 8))

    # --- RL on-policy position sampling -----------------------------------
    # The big fix for the "plays legal moves but forfeits real games" gap: build
    # the RL position pool from *the model's own games* rather than from static
    # opening/early-middlegame positions. When on, each RL step plays the current
    # policy against a weak Stockfish and trains on the positions those games
    # actually visit -- exactly the deep middlegame/endgame spots where full-game
    # play breaks down. Turn it off (RL_ONPOLICY=0) to fall back to the old
    # dataset/random pool.
    rl_onpolicy: bool = field(
        default_factory=lambda: _env_str("RL_ONPOLICY", "1") not in ("0", "false", "False", "")
    )
    # How deep the rollout games go, in plies (half-moves). Positions are taken
    # from `min` plies onward, so the pool spans the whole arc of a game rather
    # than only its opening.
    rl_prefix_min_plies: int = field(default_factory=lambda: _env_int("RL_PREFIX_MIN_PLIES", 6))
    rl_prefix_max_plies: int = field(default_factory=lambda: _env_int("RL_PREFIX_MAX_PLIES", 30))
    # The Stockfish `Skill Level` the rollout opponent plays at (0 = weakest).
    # We want the games to reach realistic positions, not to be a fair fight.
    rl_opponent_skill: int = field(default_factory=lambda: _env_int("RL_OPPONENT_SKILL", 0))
    # How many training positions to harvest from a single rollout game. We spread
    # them across the game's depth and cap the count so one batch spans several
    # games (more diverse) instead of one deep line.
    rl_positions_per_game: int = field(default_factory=lambda: _env_int("RL_POSITIONS_PER_GAME", 4))
    # How many rollout games to play concurrently. Games are stepped in lockstep so
    # that all the model's moves at a given ply go out as one batched (parallel)
    # sampling request instead of one blocking round-trip per move -- the single
    # biggest wall-clock win in position generation.
    # Tinker's own throughput guidance: keep sampling concurrency HIGH (their
    # service accepts up to ~2000 in-flight requests by default) -- submit many
    # requests and let the service parallelize. 32 concurrent games keeps tens of
    # requests in flight per lockstep round at negligible local cost.
    rl_rollout_concurrency: int = field(default_factory=lambda: _env_int("RL_ROLLOUT_CONCURRENCY", 32))
    # How many Stockfish subprocesses grade a step's candidate moves in parallel.
    # More workers use more CPU cores and score faster; the rewards are identical
    # regardless of worker count (single-threaded engines at a fixed depth).
    rl_score_workers: int = field(default_factory=lambda: _env_int("RL_SCORE_WORKERS", 8))
    # Save a resumable checkpoint every N steps (0 = only at the very end). Lets a
    # long single run survive interruption without losing all its progress -- the
    # flat RL pointer is updated each time, so RL_RESUME=1 picks up the latest.
    rl_checkpoint_every: int = field(default_factory=lambda: _env_int("RL_CHECKPOINT_EVERY", 0))
    # Same idea for SFT: save a resumable training-state checkpoint every N steps
    # (0 = only at the very end). A long single-epoch run over a large corpus can
    # take hours; if the workflow process is reaped mid-run, this lets a restart
    # pick up from the last saved step instead of starting over. See sft_train.
    sft_checkpoint_every: int = field(default_factory=lambda: _env_int("SFT_CHECKPOINT_EVERY", 0))
    # Wall-clock safety net for the step-based interval above. A step count is
    # the wrong unit for "how much work am I risking": the same 250 steps is 13
    # minutes on a fast provider pool and 3+ hours on a congested one, and a box
    # that restarts more often than the interval makes a run immortal -- it
    # resumes from the same checkpoint forever and never advances. Checkpoint at
    # least this often in seconds regardless of step count (0 disables).
    sft_checkpoint_max_seconds: int = field(
        default_factory=lambda: _env_int("SFT_CHECKPOINT_MAX_SECONDS", 1800))

    # --- RL chain-of-thought (CoT) experiment (isolated, opt-in) ----------
    # An "R1-Zero"-style experiment: instead of emitting a single terse UCI move,
    # the model reasons step by step and then emits a *delimited* final move
    # (wrapped in <move>...</move>). The SAME verifiable GRPO cp-loss reward grades
    # that final move -- no hand-written reasoning labels. Everything here is OFF by
    # default so the terse pipeline and the deployed engine are untouched; enable
    # with RL_COT=1 and (strongly recommended) an isolated CKPT_PREFIX=cot_ so the
    # experiment's checkpoints never collide with the live/campaign pointers.
    rl_cot: bool = field(
        default_factory=lambda: _env_str("RL_COT", "0") not in ("0", "false", "False", "")
    )
    # Token budget for a full CoT completion (reasoning + the final move tag). Far
    # larger than max_move_tokens, and the dominant cost of the experiment -- keep
    # it bounded so sampling latency stays manageable.
    cot_max_tokens: int = field(default_factory=lambda: _env_int("COT_MAX_TOKENS", 1024))
    # Length control. Completions longer than `cot_length_free_chars` characters
    # start losing a little reward, ramping to the full `cot_length_penalty` at
    # twice that length. This stops the model padding its reasoning to inflate the
    # per-token advantage (the advantage is repeated across every action token, so
    # a longer positive-advantage completion otherwise gets more total gradient).
    # Kept small so a legal move always still outscores an illegal one (-1.0).
    cot_length_free_chars: int = field(default_factory=lambda: _env_int("COT_LENGTH_FREE_CHARS", 240))
    cot_length_penalty: float = field(default_factory=lambda: _env_float("COT_LENGTH_PENALTY", 0.2))
    # Format compliance. An otherwise-legal move that had to be recovered by the
    # fallback scanner (the model never wrapped it in <move></move>) loses this
    # much reward, nudging the model toward the parseable format without ever
    # dropping a legal move below an illegal one.
    cot_format_penalty: float = field(default_factory=lambda: _env_float("COT_FORMAT_PENALTY", 0.3))

    # --- CoT frontier-trace dataset (grounded rejection sampling) ---------
    # The frontier model whose reasoning traces seed the *distilled* CoT SFT
    # dataset (see cot_frontier_pipeline). It reasons from the grounded position
    # without being told the answer; only traces whose move is legal AND within
    # `cot_frontier_max_cp_loss` of Stockfish's best are kept. Requires
    # OPENAI_API_KEY; unused by the templated dataset and the terse pipeline.
    cot_frontier_model: str = field(
        default_factory=lambda: _env_str("COT_FRONTIER_MODEL", "gpt-5.6-luna")
    )
    cot_frontier_max_cp_loss: int = field(
        default_factory=lambda: _env_int("COT_FRONTIER_MAX_CP_LOSS", 40)
    )

    # --- CoT reasoning-aware RL reward (keep the reasoning alive) ----------
    # A move-only RL reward collapses CoT back to a bare move+tag: the shortest
    # path to reward is to stop reasoning. This bonus counteracts that. On a
    # *legal* move only (never illegal -- so it can't reward rambling nonsense),
    # a completion earns up to `cot_reason_bonus` scaled by how much genuine
    # reasoning precedes the <move> tag, reaching the full bonus at
    # `cot_reason_target_chars` characters of reasoning. A collapsed bare-move
    # completion has ~no reasoning span and earns ~0, so GRPO now prefers legal
    # moves that *kept their reasoning*. It is a length-of-reasoning proxy
    # conditioned on legality, not a full process reward. 0.0 disables it (the
    # historical move-only behaviour), so it is fully opt-in.
    cot_reason_bonus: float = field(default_factory=lambda: _env_float("COT_REASON_BONUS", 0.0))
    cot_reason_target_chars: int = field(
        default_factory=lambda: _env_int("COT_REASON_TARGET_CHARS", 120)
    )

    # --- Native Qwen3 thinking mode (evaluation-only experiment) ----------
    # Qwen3 is a *hybrid reasoning* model: driven through its instruct chat
    # template it can emit a native ``<think>...</think>`` trace before the answer.
    # The whole pipeline normally bypasses that -- it treats Qwen3 as a raw
    # base-completion model (plain-text prompts, no chat template). This flag turns
    # on a *separate* sampling path that renders the position through the chat
    # template with thinking enabled and extracts the final move from the
    # post-``</think>`` answer, so we can measure the model's *borrowed* general
    # reasoning against our *taught* custom CoT. It is OFF by default; the terse
    # raw-completion path and the deployed engine are untouched unless you opt in
    # (NATIVE_THINKING=1). See `native_eval.py` and NATIVE_THINKING_EXPERIMENT.md.
    native_thinking: bool = field(
        default_factory=lambda: _env_str("NATIVE_THINKING", "0") not in ("0", "false", "False", "")
    )
    # Token budget for a full native-thinking completion (the reasoning trace plus
    # the final move). Qwen3's think traces are long -- an opening move alone runs
    # ~400 tokens -- so this is much larger than the terse/CoT budgets and is the
    # dominant cost of the experiment. Bounded so a truncated trace still stops.
    native_thinking_max_tokens: int = field(
        default_factory=lambda: _env_int("NATIVE_THINKING_MAX_TOKENS", 1024)
    )
    # Eval-only few-shot prefix (task #191: can the big terse SFT base reason
    # when *prompted*, without training?). When non-empty, this string is
    # prepended verbatim to every rendered terse/CoT prompt in the evaluate
    # move policies -- letting an eval arm show the model worked examples of
    # our grounded-CoT trace format in-context. It is never set from the
    # environment and defaults to "" (byte-for-byte the historical prompts),
    # so training, the server, and every other eval are untouched; the
    # native-eval harness sets it via dataclasses.replace for its arm only.
    prompt_prefix: str = ""

    # --- Dense enumerate-and-score CoT (phase-2 experiment, opt-in) --------
    # Teach the model a structured trace: enumerate ALL legal moves from the
    # FEN (alphabetical UCI order), score each with one coarse A-Z bucket, and
    # commit the argmax inside <move></move>. Merges the value lane's dense
    # within-position ranking signal with raw-text legality (the model writes
    # the move list itself). OFF by default -- the terse pipeline, custom-CoT
    # experiment and the deployed engine are untouched unless you opt in
    # (DENSE_COT=1). Evaluation of a dense checkpoint also sets rl_cot=1 so the
    # shared </move> stop sequence + tag parser apply (see dense_benchmark).
    dense_cot: bool = field(
        default_factory=lambda: _env_str("DENSE_COT", "0") not in ("0", "false", "False", "")
    )
    # Token budget for a full dense completion (the whole scored move list plus
    # the final tag). ~40 legal moves x ~6 tokens/line needs ~300; 768 leaves
    # headroom for verbose positions while staying far below the native
    # thinking budget (1024 for a SINGLE move's trace).
    dense_max_tokens: int = field(default_factory=lambda: _env_int("DENSE_MAX_TOKENS", 768))
    # Stockfish depth used to score every legal move (one multipv search per
    # position) when building the dense corpus. Coarse 26-way buckets tolerate
    # a shallow search; depth 8 labels ~10 positions/sec on this box.
    dense_label_depth: int = field(default_factory=lambda: _env_int("DENSE_LABEL_DEPTH", 8))
    # How many positions (= training rows) the dense corpus targets.
    dense_max_positions: int = field(
        default_factory=lambda: _env_int("DENSE_MAX_POSITIONS", 120000)
    )
    # Held-out positions for the enumeration-accuracy eval axis.
    dense_enum_positions: int = field(default_factory=lambda: _env_int("DENSE_ENUM_POSITIONS", 60))

    # --- Harness-enumerated pick format (opt-in, separate policy class) ----
    # The harness (python-chess) enumerates the legal moves into the prompt and
    # the model only picks one (<move>uci</move>); legality is guaranteed by
    # construction, so RL reward budget goes entirely at strength (cp-loss).
    # A DIFFERENT engine design from the raw-legality lanes: benchmark and
    # report it separately (see pick_benchmark), never merge its numbers with
    # greedy/majority-vote legality, and never serve it as the app default.
    # OFF by default; enable with PICK_FORMAT=1 under an isolated
    # CKPT_PREFIX=pick_ so its checkpoints never collide with the live lanes.
    pick_format: bool = field(
        default_factory=lambda: _env_str("PICK_FORMAT", "0") not in ("0", "false", "False", "")
    )
    # Token budget for a pick completion: one <move>uci</move> tag. Tiny -- the
    # whole point of the format is that the trace tax disappears.
    pick_max_tokens: int = field(default_factory=lambda: _env_int("PICK_MAX_TOKENS", 16))
    # How many rows the pick warm-up SFT corpus targets. Small: the corpus only
    # teaches the *format* (the strength lives in the warm-start weights).
    pick_sft_rows: int = field(default_factory=lambda: _env_int("PICK_SFT_ROWS", 40000))

    # --- Shortlist-pick format (task #187, separate policy class) ----------
    # The ENGINE proposes a top-K multipv shortlist of good candidates; the
    # model reasons (CoT) and picks one. Legality is solved by construction
    # (the harness only ever plays a shortlist member) and reward is the
    # pick's regret among the candidates' cached cp labels. Benchmark and
    # report separately -- never merge with raw-legality numbers.
    # Design doc: docs/research/SHORTLIST_PICK_DESIGN.md.
    shortlist_k: int = field(default_factory=lambda: _env_int("SHORTLIST_K", 4))
    # Multipv depth used EVERYWHERE (corpus labels, frozen pack, in-game
    # harness) so reward, eval and play share one yardstick.
    shortlist_depth: int = field(default_factory=lambda: _env_int("SHORTLIST_DEPTH", 12))

    # --- RL anti-collapse (mode-collapse mitigation) ----------------------
    # The engine collapses onto passive wing-pawn shuffling: once every candidate
    # in a GRPO group is the same kind of passive move, the group's reward variance
    # drops to ~0, the group is skipped ("nothing to learn"), and no gradient pulls
    # the policy back out. These knobs add *exploration pressure* to keep groups
    # diverse enough to carry a gradient. All default OFF, so the production path
    # and the running campaign are byte-for-byte unchanged unless you opt in.

    # Sequence-level entropy bonus added to each candidate's reward *before* GRPO
    # centering (never to the logged task reward). Each candidate gets
    # `rl_entropy_coef * (-sum log p(move))`, so rarer samples score higher: the
    # policy is pushed to keep probability mass spread, and a group that was
    # zero-variance on task reward alone regains a gradient whenever its candidates
    # differ. Reasonable range 0.01-0.05; 0.0 disables it.
    rl_entropy_coef: float = field(default_factory=lambda: _env_float("RL_ENTROPY_COEF", 0.0))
    # Temperature used to sample the GRPO candidate *groups* (the exploration knob).
    # Higher = more diverse candidates per position = fewer fully-collapsed groups.
    # 0.0 falls back to `rl_temperature`. On-policy rollout sampling always uses
    # `rl_temperature`, so the position distribution the model is graded on stays
    # realistic -- only the candidate proposals explore wider.
    rl_explore_temperature: float = field(
        default_factory=lambda: _env_float("RL_EXPLORE_TEMPERATURE", 0.0)
    )
    # Std below which a group's (shaped) reward counts as "collapsed" -- it is
    # skipped for training and tallied in the per-step collapse diagnostics. Kept
    # at the historical 1e-6 skip test; exposed so the diagnosis can be tuned.
    rl_collapse_std_threshold: float = field(
        default_factory=lambda: _env_float("RL_COLLAPSE_STD_THRESHOLD", 1e-6)
    )
    # Opt-in floor on a group's *raw task-reward* std, checked before entropy
    # shaping. The shaped-std check above keeps the anti-collapse rescue (entropy
    # variance gives pathologically-flat passive groups a gradient -- the 8B
    # lesson); this floor is the complementary guard for naturally-diverse bases,
    # where reward-flat groups + entropy variance + GRPO's 1/std normalization
    # otherwise train full-scale trace-rarity noise (r1zero chunk-2 regression).
    # 0 = legacy behavior (never skip on raw std).
    rl_raw_std_floor: float = field(default_factory=lambda: _env_float("RL_RAW_STD_FLOOR", 0.0))

    # --- R1-Zero v2: regret-based reward + two-stage variance allocation ----
    # See chess-trainer/docs/research/R1ZERO_V2_DESIGN.md. All OFF by default so
    # every prior recipe stays byte-for-byte reproducible; the v2 campaign
    # enables RL_REGRET_REWARD=1 under an isolated CKPT_PREFIX.
    #
    # Reward curve: a legal move's centipawn loss is clipped at
    # `rl_regret_clip_cp`, then a flat zone of `rl_regret_flat_cp` is subtracted
    # (engine-equivalent moves and Stockfish depth noise all score 1.0) before
    # the logistic squash. Unparsable output (no move-like token at all) sits a
    # notch below parsable-but-illegal (`rl_unparsable_reward` < -1.0) -- the
    # two-tier illegal band preserves the lexicographic legality floor.
    rl_regret_reward: bool = field(
        default_factory=lambda: _env_str("RL_REGRET_REWARD", "0") not in ("0", "false", "False", "")
    )
    rl_regret_flat_cp: int = field(default_factory=lambda: _env_int("RL_REGRET_FLAT_CP", 20))
    rl_regret_clip_cp: int = field(default_factory=lambda: _env_int("RL_REGRET_CLIP_CP", 800))
    rl_unparsable_reward: float = field(
        default_factory=lambda: _env_float("RL_UNPARSABLE_REWARD", -1.1)
    )
    # Reasoning-presence folded into strict format enforcement (replaces the
    # length-target reason bonus): a legal CoT move whose reasoning span before
    # <move> is shorter than this many chars takes the format penalty.
    cot_reason_min_chars: int = field(default_factory=lambda: _env_int("COT_REASON_MIN_CHARS", 20))
    # Two-stage advantages (regret_group_advantages): quality normalized within
    # the LEGAL subset only; illegal candidates pinned `rl_illegal_adv_gap`
    # below the worst legal advantage (never variance-scaled); the entropy
    # tie-break is capped at +/- `rl_adv_entropy_cap` so it can never reorder
    # across the legality gap; final legal advantages clipped to
    # +/- `rl_adv_clip`. Group skip gates on the LEGAL-subset spread
    # (`rl_legal_spread_floor`); a spread-flat group still trains legality-only
    # when its legal fraction is below `rl_legal_frac_skip`.
    rl_illegal_adv_gap: float = field(default_factory=lambda: _env_float("RL_ILLEGAL_ADV_GAP", 1.0))
    rl_adv_entropy_cap: float = field(default_factory=lambda: _env_float("RL_ADV_ENTROPY_CAP", 0.25))
    rl_adv_clip: float = field(default_factory=lambda: _env_float("RL_ADV_CLIP", 3.0))
    rl_legal_spread_floor: float = field(
        default_factory=lambda: _env_float("RL_LEGAL_SPREAD_FLOOR", 0.02)
    )
    rl_legal_frac_skip: float = field(default_factory=lambda: _env_float("RL_LEGAL_FRAC_SKIP", 0.75))
    # River multi-prompt batching: how many prompts to pack into one
    # session.sample request (the SDK accepts a list; sending singletons was
    # the prior campaign's throughput bug). 1 = legacy singleton behavior.
    river_sample_batch: int = field(default_factory=lambda: _env_int("RIVER_SAMPLE_BATCH", 8))

    # --- RL outcome/completion-aware reward (break the completion wall) ----
    # The per-move cp-loss reward grades each move *locally* (how close to
    # Stockfish's best) and never rewards *finishing a game*. Across every
    # campaign that left greedy full-game completion stuck near 0-5%: more steps of
    # the same per-move recipe plateau or regress. This lever adds a *completion-
    # aware* term that credits a move for leading into a position the model can
    # sustain **legally, greedily, to a game end** -- exactly the thing completion
    # is gated on. It is measured by a short greedy self-continuation from the
    # position after the candidate move (the model plays its own follow-up moves
    # against the weak rollout opponent), so the training signal is aligned with
    # how completion is actually measured (greedy vs Stockfish skill 0). All OFF by
    # default, so the terse pipeline and every prior campaign stay byte-for-byte
    # reproducible; enable with RL_OUTCOME_REWARD=1 under an isolated CKPT_PREFIX.
    rl_outcome_reward: bool = field(
        default_factory=lambda: _env_str("RL_OUTCOME_REWARD", "0") not in ("0", "false", "False", "")
    )
    # How much the outcome term counts relative to the per-move cp-loss reward, for
    # a *legal, non-terminal* move: reward = (1-w)*cp_loss_reward + w*outcome_term.
    # Both terms live in [0, 1], so the blend stays in [0, 1] -- always above the
    # -1.0 illegal floor and below the 2.0 checkmate reward, preserving the reward
    # ordering the GRPO machinery relies on. 0.5 gives each half the say.
    rl_outcome_weight: float = field(
        default_factory=lambda: _env_float("RL_OUTCOME_WEIGHT", 0.5)
    )
    # How many plies (half-moves) the greedy self-continuation runs before we call
    # the game "sustained". Longer = a stronger completion signal but more sampling
    # (each continuation ply is a batched greedy model move across all candidates).
    rl_outcome_rollout_plies: int = field(
        default_factory=lambda: _env_int("RL_OUTCOME_ROLLOUT_PLIES", 8)
    )
    # The outcome term (in [0, 1]) for how the continuation ended. Reaching a legal
    # game end scores by result (win > draw > legal loss); merely surviving the
    # whole window without forfeiting scores `survive`; forfeiting on an illegal
    # move partway through scores `survive * (plies_survived / window)` -- so a move
    # after which the model dies *later* still beats one after which it dies *now*.
    # The invariant that matters: every legal continuation outcome outranks an early
    # forfeit, giving GRPO a gradient toward moves that keep the game finishable.
    rl_outcome_win_value: float = field(default_factory=lambda: _env_float("RL_OUTCOME_WIN_VALUE", 1.0))
    rl_outcome_draw_value: float = field(default_factory=lambda: _env_float("RL_OUTCOME_DRAW_VALUE", 0.7))
    rl_outcome_loss_value: float = field(default_factory=lambda: _env_float("RL_OUTCOME_LOSS_VALUE", 0.5))
    rl_outcome_survive_value: float = field(
        default_factory=lambda: _env_float("RL_OUTCOME_SURVIVE_VALUE", 0.6)
    )

    # --- Conversion reward: finish the games we are already winning -------
    # The Lichess conversion audit's finding is not "the engine plays badly" but
    # "the engine fails to *finish*": ~56% of the games it reached +300 in were
    # won, ~60% of its mate-in-one chances taken, and the severe-blunder rate is
    # HIGHEST when it is already crushing. Plain cp-loss cannot express that,
    # because the logistic saturates: from +2000, giving up 400cp (still winning)
    # and giving up 1800cp (now equal) both land near reward 0, so GRPO sees no
    # difference between a slip and a thrown win. This shaping restores exactly
    # that distinction on the *legal* branch, and only there, so the legality
    # floor (-1.0) and the checkmate ceiling (2.0) are untouched:
    #
    #   * a **threshold-crossing penalty** when the position was winning before
    #     the move (>= rl_conversion_winning_cp) and is not after it -- ramped by
    #     how far below the threshold it lands, and applied in full when the move
    #     ends the game in anything but checkmate (the thrown-away stalemate /
    #     repetition draw the audit counts as the worst conversion failure);
    #   * a **mate-progress credit** when Stockfish saw a forced mate before the
    #     move: full credit for shortening it, partial for keeping it, none for
    #     letting it go. Delivering the mate stays strictly better (2.0).
    #
    # Both terms are pure functions of evaluations the reward already has, so
    # they cost no extra engine or sampling work and decompose exactly. OFF by
    # default: with rl_conversion_reward=0 the reward is byte-for-byte the
    # current cp-loss reward.
    rl_conversion_reward: bool = field(
        default_factory=lambda: _env_str("RL_CONVERSION_REWARD", "0")
        not in ("0", "false", "False", "")
    )
    # The "winning" line, in centipawns from the mover's view. Matches the
    # audit's WINNING_CP so training and measurement share one threshold.
    rl_conversion_winning_cp: int = field(
        default_factory=lambda: _env_int("RL_CONVERSION_WINNING_CP", 300)
    )
    # Maximum deduction for dropping out of a won position. Capped below 1.0 so
    # a legal move can never fall to the illegal floor.
    rl_conversion_drop_penalty: float = field(
        default_factory=lambda: _env_float("RL_CONVERSION_DROP_PENALTY", 0.5)
    )
    # Credit for a move that keeps a forced mate on the board (scaled by
    # rl_conversion_mate_stall when the mate distance did not shorten).
    rl_conversion_mate_bonus: float = field(
        default_factory=lambda: _env_float("RL_CONVERSION_MATE_BONUS", 0.5)
    )
    rl_conversion_mate_stall: float = field(
        default_factory=lambda: _env_float("RL_CONVERSION_MATE_STALL", 0.4)
    )
    # Static position pool for the conversion lane: a JSONL of won positions
    # (see chess_trainer.conversion_corpus). When set it overrides both the
    # on-policy harvest and the dataset/random fallbacks -- the whole point of
    # this lane is training on the *won-position* distribution.
    rl_conversion_positions: str = field(
        default_factory=lambda: _env_str("RL_CONVERSION_POSITIONS", "")
    )

    # --- Mass-covering rehearsal anchor (forward-KL, generator-based) ------
    # Both vote-preserving attempts eroded sampled completion (70% -> 55% by 16
    # steps): rollout-based proxies still let GRPO sharpen the distribution. The
    # literature verdict (see .agents/memory/rl-diversity-literature.md): a plain
    # reverse-KL-to-init penalty is mode-seeking -- the WRONG anchor. The
    # supported lever is *mass-covering* rehearsal: pre-sample outputs from the
    # frozen warm-start policy once (positions it already handles well: legal,
    # low cp-loss), then blend an NLL (cross-entropy) loss on those static
    # samples into every RL step. That is generator-based forward-KL -- just a
    # mixed SFT term, no online reference inference. It is applied only on
    # positions the reference handles well (the DPH-RL split); hard positions
    # train penalty-free through the normal GRPO path. Weight 0 disables it and
    # the RL loop is byte-for-byte the current behavior.
    rl_rehearsal_weight: float = field(
        default_factory=lambda: _env_float("RL_REHEARSAL_WEIGHT", 0.0)
    )
    # How many rehearsal (prompt, completion) pairs are mixed into each RL step.
    rl_rehearsal_batch: int = field(default_factory=lambda: _env_int("RL_REHEARSAL_BATCH", 16))
    # Where the rehearsal corpus lives. Empty = the deterministic default path
    # derived from the builder's cache key (see rehearsal.corpus_path).
    rl_rehearsal_path: str = field(default_factory=lambda: _env_str("RL_REHEARSAL_PATH", ""))
    # Builder knobs: which frozen sampler pointer to sample, how many pairs to
    # collect, and the cp-loss margin that defines "the reference handles this
    # position well" (only such pairs are rehearsed -- the DPH-RL data split).
    rl_rehearsal_sampler: str = field(
        default_factory=lambda: _env_str("RL_REHEARSAL_SAMPLER", "scale2m_sft_sampler")
    )
    rl_rehearsal_source: str = field(
        default_factory=lambda: _env_str("RL_REHEARSAL_SOURCE", "scale2m")
    )
    rl_rehearsal_size: int = field(default_factory=lambda: _env_int("RL_REHEARSAL_SIZE", 1000))
    rl_rehearsal_max_cp_loss: int = field(
        default_factory=lambda: _env_int("RL_REHEARSAL_MAX_CP_LOSS", 40)
    )
    # How many harvest waves the corpus builder keeps in flight at once. Waves
    # are still *consumed* strictly in seed order (seed, seed+1, ...), so the
    # corpus content is identical to the serial build -- prefetching only
    # overlaps the latency-bound generation/sampling of the next waves with the
    # CPU-bound Stockfish grading of the current one. 1 = the old serial loop.
    rl_rehearsal_prefetch: int = field(
        default_factory=lambda: _env_int("RL_REHEARSAL_PREFETCH", 3)
    )

    # --- Boundary gating (train on the frontier only) -----------------------
    # Overtraining collapse signature (arXiv:2606.15455): once the policy already
    # solves a position in nearly all of its GRPO rollouts, further gradient there
    # only sharpens the distribution. This gate drops such groups so the training
    # signal lives on the frontier. A group is "solved" when at least
    # `rl_gate_solved_frac` of its candidates score >= `rl_gate_solved_reward`
    # (legal and near-best on the cp-loss scale). OFF by default.
    rl_boundary_gate: bool = field(
        default_factory=lambda: _env_str("RL_BOUNDARY_GATE", "0") not in ("0", "false", "False", "")
    )
    rl_gate_solved_reward: float = field(
        default_factory=lambda: _env_float("RL_GATE_SOLVED_REWARD", 0.9)
    )
    rl_gate_solved_frac: float = field(
        default_factory=lambda: _env_float("RL_GATE_SOLVED_FRAC", 0.9)
    )

    # --- Vote-aware reward (protect the shipped sampled policy) -----------
    # The app ships a best-of-N legal *majority-vote* policy, not greedy. Every
    # cp-loss GRPO campaign so far -- even with the full anti-collapse recipe
    # (entropy from step 0, LR 2e-5, explore T=1.0, on-policy from ply 0) --
    # eroded that vote: sampled completion fell 70% -> 60% -> 55% while greedy
    # barely moved. Those knobs guard *within-group* variance, not the breadth of
    # top-k legal probability mass the vote depends on. This lever grades GRPO
    # candidates by playing their continuations under the **sampled vote policy
    # itself** (best-of-`rl_vote_samples` legal majority vote at
    # `rl_vote_temperature`, exactly how the app and the sampled benchmark play)
    # instead of greedy argmax. A candidate only scores well if the *vote* can
    # carry the game on from it, so sharpening the distribution until the vote
    # starves is directly punished. Reuses the outcome-blend machinery
    # (`rl_outcome_weight`, `rl_outcome_rollout_plies`, the outcome term values).
    # OFF by default: the terse pipeline and all prior campaigns stay
    # byte-for-byte reproducible. Enable with RL_VOTE_REWARD=1 under an isolated
    # CKPT_PREFIX.
    rl_vote_reward: bool = field(
        default_factory=lambda: _env_str("RL_VOTE_REWARD", "0") not in ("0", "false", "False", "")
    )
    # Vote width / temperature for the continuation policy. Defaults mirror the
    # shipped policy knobs (eval_sampled_samples=8, eval_sampled_temperature=0.5)
    # so the training signal measures the same policy the 20+20 gate benchmarks.
    rl_vote_samples: int = field(default_factory=lambda: _env_int("RL_VOTE_SAMPLES", 8))
    rl_vote_temperature: float = field(
        default_factory=lambda: _env_float("RL_VOTE_TEMPERATURE", 0.5)
    )

    # --- Evaluation -------------------------------------------------------
    eval_games: int = field(default_factory=lambda: _env_int("EVAL_GAMES", 20))
    # Games for the cheap greedy full-game completion benchmark (see
    # `completion_benchmark`): the stable, game-level signal we judge on-policy RL
    # changes against, instead of the noisy per-move sampled legal_rate. Kept small
    # so it can run after every RL chunk without much cost.
    completion_games: int = field(default_factory=lambda: _env_int("COMPLETION_GAMES", 10))
    # How many benchmark games to play concurrently (lockstep waves; the model's
    # moves for all waiting games go out as ONE batched sampling call per round).
    # Sequential play costs one network round-trip per ply per game; lockstep
    # divides benchmark wall time by roughly the wave size. Per Tinker's guidance,
    # high in-flight concurrency is what their service is built for.
    completion_concurrency: int = field(
        default_factory=lambda: _env_int("COMPLETION_CONCURRENCY", 16)
    )

    # --- Sampled ("as-shipped") evaluation policy -------------------------
    # Our headline numbers are measured greedily (temperature 0, one sample), but
    # that is NOT the policy players face: the webapp plays by *majority vote* --
    # it draws several samples at a non-zero temperature and plays the most common
    # *legal* move, with a random-legal fallback if every sample is illegal. These
    # knobs let evaluation reproduce that shipped policy so we can report an honest,
    # ChessLLM-comparable number alongside the strict greedy one. The defaults
    # mirror the server's ENGINE_SAMPLES / ENGINE_TEMPERATURE.
    eval_sampled_samples: int = field(default_factory=lambda: _env_int("EVAL_SAMPLED_SAMPLES", 8))
    eval_sampled_temperature: float = field(
        default_factory=lambda: _env_float("EVAL_SAMPLED_TEMPERATURE", 0.5)
    )
    # Safety cap on how long a *sampled* full game may run. The sampled policy never
    # forfeits (it falls back to a random legal move), so a game can only end by a
    # real termination or this cap; a game that hits the cap is scored as a draw
    # (the model survived the whole window). Greedy games ignore this -- an illegal
    # move ends them first.
    completion_max_plies: int = field(default_factory=lambda: _env_int("COMPLETION_MAX_PLIES", 200))

    def summary(self) -> str:
        """A readable, log-friendly dump of every setting."""
        lines = ["Config:"]
        for k, v in asdict(self).items():
            lines.append(f"  {k} = {v}")
        return "\n".join(lines)


# A module-level default instance. Scripts may build their own Config, but most
# just import this one.
CONFIG = Config()


if __name__ == "__main__":
    # Running `python -m chess_trainer.config` prints the resolved configuration.
    print(CONFIG.summary())
