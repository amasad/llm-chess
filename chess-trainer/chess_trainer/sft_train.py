"""
sft_train -- stage 1: supervised fine-tuning (imitation)
─────────────────────────────────────────────────────

This is where a fresh model first learns to *behave*: given a position, emit a
legal, sensible move in our exact format. It learns by copying the
(position -> strong-move) examples that ``data_pipeline`` produced.

The whole training loop is astonishingly small because Tinker does the heavy
lifting on its servers. Our job is only to:

    1. read a batch of examples,
    2. turn each into a Datum (tokens + shifted labels + a mask), and
    3. call forward_backward + optim_step.

Everything else -- shuffling, batching, logging -- is plain Python you have seen
a hundred times. That is the point: once the data is right, training is a loop.

Run it (after building a dataset)::

    python -m chess_trainer.sft_train

Cheap smoke run first (tiny dataset, tiny model budget is set via env)::

    NUM_GAMES=5 MAX_PLIES=12 python -m chess_trainer.data_pipeline
    SFT_BATCH_SIZE=8 python -m chess_trainer.sft_train

Two knobs worth knowing about, both read from the environment:

``SFT_MAX_STEPS``
    Train at most this many steps of the corpus and then finish *normally*
    (drain, save, register a checkpoint) -- 0, the default, means one full
    epoch. A shuffled corpus's first N batches have the same composition as
    the whole file, so this is how a fixed-budget campaign holds several arms
    to one example budget without rebuilding their corpora.
``SFT_PIPELINE_DEPTH``
    How many forward_backward/optim_step pairs stay in flight (default 3). It
    changes no math -- same batches, same order, same gradients -- only how
    much service latency the loop hides, so it is safe to raise mid-run. When
    the provider is slow because each round trip is slow (rather than because
    it is out of capacity), raising it is the single biggest throughput lever
    there is: 3 -> 12 has been worth ~4.5x.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
import sys
import time
import uuid
from collections import deque

from tinker import types

from chess_trainer.config import Config, CONFIG
from chess_trainer import checkpoints, consumption_ledger, data_pipeline
from chess_trainer.run_status import RunStatus, env_int
from chess_trainer.tinker_io import (
    make_training_client,
    get_tokenizer,
    build_sft_datum_from_ids,
    encode,
    wall_clock_call,
    TinkerSampleWedgeError,
)

# Exit code this trainer uses when a Tinker future wedges: "I died, but the
# durable checkpoint is intact -- start me again." Campaign orchestrators
# distinguish it from a real failure and resume instead of aborting the run.
WEDGE_EXIT = 75  # EX_TEMPFAIL


class CompactTokens:
    """A read-only sequence of ``(prompt_ids, completion_ids)`` pairs backed by
    flat int32 numpy arrays plus offset tables.

    Why: 2M examples held as Python lists-of-ints balloon to ~8GB+ in RAM
    (~28 bytes per token object) -- the pickle load of such a cache is what
    OOM-killed multi-shard campaign trainers on a contended box. The same
    tokens as flat int32 arrays are ~4 bytes each (<1GB for a 2M-row shard).

    Supports exactly what the training loop needs: ``len``, integer indexing
    (returns a ``(list, list)`` pair), slice indexing (returns a list of
    pairs -- what ``_batches`` yields), and a seeded ``shuffle(rng)`` that
    permutes an internal index table. ``random.shuffle`` consumes rng state
    based only on sequence *length*, so shuffling the index table yields the
    exact same permutation as shuffling a materialized list -- durable-resume
    replay stays byte-identical."""

    def __init__(self, p_flat, p_off, c_flat, c_off):
        self._p, self._po = p_flat, p_off
        self._c, self._co = c_flat, c_off
        self._order = list(range(len(p_off) - 1))

    def __len__(self):
        return len(self._order)

    def _pair(self, j: int):
        return (
            self._p[self._po[j]:self._po[j + 1]].tolist(),
            self._c[self._co[j]:self._co[j + 1]].tolist(),
        )

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self._pair(j) for j in self._order[i]]
        return self._pair(self._order[i])

    def shuffle(self, rng) -> None:
        rng.shuffle(self._order)

    def __eq__(self, other):
        try:
            if len(self) != len(other):
                return False
            for i in range(len(self)):
                a, b = self[i], other[i]
                if list(a[0]) != list(b[0]) or list(a[1]) != list(b[1]):
                    return False
            return True
        except (TypeError, IndexError):
            return NotImplemented

    @classmethod
    def from_pairs(cls, pairs) -> "CompactTokens":
        """Build from an iterable of (prompt_ids, completion_ids) without ever
        holding the tokens as Python int objects longer than one example."""
        import array
        import numpy as np

        p = array.array("i")
        c = array.array("i")
        po = array.array("q", [0])
        co = array.array("q", [0])
        for pp, cc in pairs:
            p.extend(pp)
            c.extend(cc)
            po.append(len(p))
            co.append(len(c))
        return cls(
            np.frombuffer(p, dtype=np.int32).copy() if len(p) else np.empty(0, np.int32),
            np.frombuffer(po, dtype=np.int64).copy(),
            np.frombuffer(c, dtype=np.int32).copy() if len(c) else np.empty(0, np.int32),
            np.frombuffer(co, dtype=np.int64).copy(),
        )


def _token_cache_path(dataset_path: str, model_name: str) -> str:
    """Where the encoded token ids for a dataset are cached (next to the file).

    The filename is keyed to the MODEL as well as the dataset, because token
    ids only mean something to the tokenizer that produced them. One shared
    filename per dataset was a live-lock generator the moment two arms of a
    capacity A/B trained on the same corpus concurrently: each opened the one
    cache, saw a foreign model in its key, deleted it and re-encoded 2M rows --
    forever, and two simultaneous encodes OOM-killed the box on top of that.
    """
    h = hashlib.sha1(model_name.encode("utf-8")).hexdigest()[:8]
    return f"{dataset_path}.tokcache-{h}.pkl"


# `<dataset>.tokcache-<8 hex>.pkl`, plus the legacy shared `<dataset>.tokcache.pkl`.
_TOKCACHE_RE = re.compile(r"^(?P<ds>.+)\.tokcache(?:-[0-9a-f]{8})?\.pkl$")


@contextlib.contextmanager
def _tokenize_lock(dataset_path: str):
    """Serialise the encoding pass across concurrent trainers on one box.

    The peak here is the raw rows PLUS the growing token buffers; two 2M-row
    encodes at once exhaust memory, and the OOM kill restarts every arm
    mid-run. Waiting costs minutes; the OOM costs hours.
    """
    import fcntl

    f = open(f"{dataset_path}.tokenize.lock", "w")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print("  [token cache] another trainer is encoding this corpus; "
                  "waiting for it to finish ...", flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(f, fcntl.LOCK_UN)
        except OSError:
            pass
        f.close()


def _token_cache_key(dataset_path: str, model_name: str) -> dict:
    """Identity of an encoding pass: the dataset file (path + mtime + size --
    changes when the file is rebuilt) and the model whose tokenizer produced
    the ids (ids only mean something to that model's tokenizer)."""
    st = os.stat(dataset_path)
    return {
        "dataset_path": os.path.abspath(dataset_path),
        "mtime_ns": st.st_mtime_ns,
        "size": st.st_size,
        "model_name": model_name,
        # v2: compact numpy-array payload (flat int32 tokens + offsets). v1
        # caches (list-of-lists pickles) balloon to ~8GB+ in RAM on load for a
        # 2M-row shard; they are treated as stale and rebuilt compactly.
        "version": 2,
    }


def _remove_stale_cache(path: str) -> None:
    """Delete an invalid cache file. On the 2M-row corpus a single cache is
    gigabytes; leaving a dead one on disk after a dataset rebuild quietly eats
    space across campaign runs. Best-effort: removal failure must never turn a
    cache miss into a crash."""
    try:
        os.remove(path)
        print(f"  [token cache] removed stale cache -> {path}")
    except OSError:
        pass


def load_token_cache(dataset_path: str, model_name: str) -> list | None:
    """Return the cached (prompt_ids, completion_ids) list, or None on any
    miss/mismatch/corruption. Never raises: a bad cache must degrade to a
    re-encode, not kill a resume. An invalid cache (stale key or corrupt
    pickle) is deleted on detection so dead multi-GB files don't pile up."""
    import pickle

    path = _token_cache_path(dataset_path, model_name)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "rb") as f:
            blob = pickle.load(f)
        if blob.get("key") != _token_cache_key(dataset_path, model_name):
            _remove_stale_cache(path)
            return None
        return CompactTokens(
            blob["p_flat"], blob["p_off"], blob["c_flat"], blob["c_off"]
        )
    except Exception:
        _remove_stale_cache(path)
        return None


def save_token_cache(dataset_path: str, model_name: str, encoded: list) -> None:
    """Atomically persist the encoded token ids alongside the dataset."""
    import pickle

    if not isinstance(encoded, CompactTokens):
        encoded = CompactTokens.from_pairs(encoded)
    path = _token_cache_path(dataset_path, model_name)
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(
            {
                "key": _token_cache_key(dataset_path, model_name),
                "p_flat": encoded._p,
                "p_off": encoded._po,
                "c_flat": encoded._c,
                "c_off": encoded._co,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    os.replace(tmp, path)


def prune_stale_token_caches(directory: str) -> list[str]:
    """Remove every token cache in ``directory`` that can never hit again --
    its dataset was deleted or rebuilt, or the pickle is corrupt -- plus any
    orphaned ``.tmp`` leftovers. Returns the paths removed.

    Staleness is judged against each cache's OWN recorded model, never against
    some "current" model. A cache belonging to a different base model is not
    stale, it just belongs to somebody else: a sibling arm training the same
    corpus on another base, whose multi-GB encode we must not delete. (Judging
    against a caller-supplied model is what made two concurrent arms wipe each
    other's cache on every restart.) Never raises on individual files.
    """
    import pickle

    removed: list[str] = []
    try:
        names = os.listdir(directory)
    except OSError:
        return removed
    for name in sorted(names):
        path = os.path.join(directory, name)
        if name.endswith(".pkl.tmp") and _TOKCACHE_RE.match(name[: -len(".tmp")]):
            # A crash mid-save leaves a .tmp behind; it is never read again.
            _remove_stale_cache(path)
            removed.append(path)
            continue
        m = _TOKCACHE_RE.match(name)
        if not m:
            continue
        dataset_path = os.path.join(directory, m.group("ds"))
        stale = False
        if not os.path.exists(dataset_path):
            stale = True  # dataset gone -> cache can never hit again
        else:
            try:
                with open(path, "rb") as f:
                    blob = pickle.load(f)
                key = blob.get("key") or {}
                # Compare on dataset identity + payload version only, by
                # rebuilding the expected key with the cache's own model.
                stale = key != _token_cache_key(
                    dataset_path, key.get("model_name", "")
                )
            except Exception:
                stale = True
        if stale:
            _remove_stale_cache(path)
            removed.append(path)
    return removed

def shuffle_enabled() -> bool:
    """Should the trainer reshuffle the corpus before batching? (``SFT_SHUFFLE``)

    Default ON, which is what every ordinary run wants: a corpus is a bag of
    rows and the seeded reshuffle guarantees uniform batches whatever order
    the builder happened to write. It is also the one thing a *placement*
    experiment cannot tolerate -- front-loading a slice and then reshuffling
    trains the interleaved arm three times over. ``SFT_SHUFFLE=0`` hands the
    ordering decision to the corpus file.
    """
    return os.environ.get("SFT_SHUFFLE", "1").strip() not in ("0", "false", "no")
def corpus_modes(rows) -> list[str]:
    """Derive the registry ``modes`` list from the corpus itself.

    CoT rows are unambiguous: their completion commits the move inside a
    ``<move>...</move>`` tag (chess_core.COT_COMPLETION_TEMPLATE), while terse
    completions are the bare " e2e4\\n" move. So a corpus scan tells us exactly
    which interfaces the trained checkpoint will support -- every ~8% blend
    lane (cot_blend) registers ``["terse", "cot"]`` automatically, with no
    orchestrator bookkeeping to forget. An explicit ``SFT_MODES`` env wins
    (e.g. for exotic formats a row scan can't classify).
    """
    env = os.environ.get("SFT_MODES", "").strip()
    if env:
        return checkpoints.modes_from_env("SFT_MODES")
    has_cot = has_terse = False
    for r in rows:
        if "<move>" in r["completion"]:
            has_cot = True
        else:
            has_terse = True
        if has_cot and has_terse:
            break
    modes = (["terse"] if has_terse else []) + (["cot"] if has_cot else [])
    return modes or ["terse"]


def _batches(rows: list, size: int):
    """Yield fixed-size chunks of ``rows`` (the last chunk may be smaller)."""
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


# ---------------------------------------------------------------------------
# Durable resume: a tiny JSON "status" file next to the run's artifacts records
# the latest saved training-state path and the step it belongs to. A long
# single-epoch run over a large corpus can take hours; if the workflow process
# is reaped mid-run, a restart reads this file and continues from the last saved
# step instead of throwing away all the compute. The file also records a
# *signature* of the run (dataset + hyperparameters) so we never resume into a
# run that isn't the one that wrote it. On clean completion we mark it done and
# stash the sampler/checkpoint ids so an orchestrator can skip straight to
# benchmarking after a crash in a later phase.
# ---------------------------------------------------------------------------
def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _verified_dataset_sha256(dataset_path: str) -> str:
    """Optional byte identity for campaigns whose resume must bind content.

    Hashing multi-million-row corpora on every ordinary SFT startup would be a
    needless cold-start tax, so the guard is opt-in through
    ``SFT_DATASET_SHA256``. Campaigns that provide it get a fail-closed check
    before any provider client is created, and the digest joins the durable
    resume signature.
    """
    expected = os.environ.get("SFT_DATASET_SHA256", "").strip().lower()
    if not expected:
        return ""
    actual = _sha256_file(dataset_path)
    if actual != expected:
        raise SystemExit(
            f"SFT dataset byte identity changed: {dataset_path} hashes to "
            f"{actual}, expected SFT_DATASET_SHA256={expected}. Refusing to "
            "resume/adopt a different same-path corpus."
        )
    return actual


def _run_signature(
    dataset_path: str,
    n_rows: int,
    config: Config,
    dataset_sha256: str = "",
) -> str:
    return "|".join(
        str(x)
        for x in (
            dataset_path,
            dataset_sha256,
            n_rows,
            config.lora_rank,
            config.sft_batch_size,
            config.sft_epochs,
            config.sft_learning_rate,
        )
    )


def _load_status(path: str) -> dict | None:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

def _prior_train_seconds(status: dict | None, signature: str) -> float:
    """Cumulative training seconds recorded by *earlier processes of this same
    run*, or 0.0 for a fresh run.

    Honest-timing fix: a multi-hour run that crashes and resumes used to report
    only the *last* process's wall time (the metric reset on every resume; one
    ~16.8h run recorded 5.31h). The running total is persisted in the status
    file alongside the resume state, keyed to the run signature so a status
    file from a *different* run can never inflate this one's clock."""
    if status and status.get("signature") == signature:
        try:
            return float(status.get("train_seconds_total") or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0
def _write_status(path: str, **fields) -> None:
    if not path:
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(fields, f, indent=2)
    os.replace(tmp, path)  # atomic: a reaped write never leaves a half-file


def _default_run_id() -> str:
    """RUN_ID env wins; else derive a stable id from SFT_STATUS_PATH
    (e.g. .../scale2m_sft_status.json -> "scale2m_sft"); else plain "sft"."""
    rid = os.environ.get("RUN_ID")
    if rid:
        return rid
    sp = os.environ.get("SFT_STATUS_PATH", "")
    if sp:
        stem = os.path.splitext(os.path.basename(sp))[0]
        return stem[: -len("_status")] if stem.endswith("_status") else stem
    return "sft"


def main(config: Config = CONFIG, dataset_path: str | None = None) -> str:
    """Entry point: SFT with standard run reporting (see run_status).

    Progress, ETA, checkpoints and crash state land in the standard run doc;
    bench_watcher appends strength points to the run's bench history on the
    cadence set by SFT_BENCH_EVERY (default 1000 steps). One command shows
    all of it: ``PYTHONPATH=chess-trainer python -m chess_trainer.status``.
    """
    run_id = _default_run_id()
    try:
        bench_every = env_int("SFT_BENCH_EVERY", 1000)
        # Campaign contract (same as rl_train): a chunked orchestrator shares
        # its doc via RUN_ID and passes campaign-absolute framing through
        # RUN_STEP_OFFSET / RUN_TOTAL_STEPS / RUN_FINISH=0. Standalone runs
        # leave these unset and behave exactly as before.
        step_offset = env_int("RUN_STEP_OFFSET", 0)
        campaign_total = env_int("RUN_TOTAL_STEPS", 0)
    except ValueError as e:
        # A malformed env must fail *visibly*: record it, then re-raise.
        RunStatus(run_id, kind="sft").fail(error=str(e))
        raise
    owns_run = os.environ.get("RUN_FINISH", "1") != "0"
    rs = RunStatus(
        run=run_id,
        kind="sft",
        bench_every=bench_every,
        phase="init",
    )
    try:
        return _train(config, dataset_path, rs,
                      step_offset=step_offset,
                      campaign_total=campaign_total,
                      owns_run=owns_run)
    except BaseException as e:  # record the crash for the status CLI, re-raise untouched
        rs.fail(error=f"{type(e).__name__}: {e}")
        raise


def _train(config: Config, dataset_path: str | None, rs: RunStatus,
           step_offset: int = 0, campaign_total: int = 0,
           owns_run: bool = True) -> str:
    print(config.summary())

    # Dataset location. Defaults to the terse SFT dataset, but SFT_DATASET_PATH
    # lets the *same* trainer run on a different (prompt -> completion) file --
    # e.g. the chain-of-thought reasoning-trace dataset built by
    # cot_data_pipeline. The rows are format-identical, so no CoT-specific
    # training code is needed; only the file and (via env) batch size differ.
    import os as _os
    if dataset_path is None:
        dataset_path = _os.environ.get("SFT_DATASET_PATH", data_pipeline.DEFAULT_DATASET_PATH)
    print(f"SFT dataset: {dataset_path}")

    # 1) Data. If it isn't there yet, tell the user how to make it rather than
    #    silently doing something surprising.
    try:
        rows = data_pipeline.load_dataset(dataset_path)
    except FileNotFoundError:
        raise SystemExit(
            f"No dataset at {dataset_path}. Build one first:\n"
            f"  python -m chess_trainer.data_pipeline"
        )
    print(f"Loaded {len(rows)} training examples.")
    dataset_sha256 = _verified_dataset_sha256(dataset_path)
    if dataset_sha256:
        print(f"Verified SFT dataset sha256: {dataset_sha256}")
    # Which prompt/answer formats this corpus teaches (drives the registry
    # entry's explicit ``modes`` declaration at the end of the run).
    modes = corpus_modes(rows)
    print(f"Corpus modes: {modes}")

    # Total steps for the standard status doc (last batch may be partial).
    steps_per_epoch = (len(rows) + config.sft_batch_size - 1) // config.sft_batch_size
    rs.update(
        total_steps=campaign_total or (config.sft_epochs * steps_per_epoch),
        force=True,
    )

    # 2) Training client -- fresh LoRA adapter, or a resume.
    #
    #    Two resume paths:
    #      (a) Durable mid-run resume (SFT_STATUS_PATH + SFT_CHECKPOINT_EVERY):
    #          if a status file from *this same run* exists and is not marked
    #          done, pick up from its last saved training state at the recorded
    #          step. This is what makes a multi-hour run survive being reaped.
    #      (b) Legacy chunked resume (SFT_RESUME=1): continue from the last
    #          committed SFT pointer so a dataset can be split across chunks.
    status_path = os.environ.get("SFT_STATUS_PATH", "")
    signature = _run_signature(
        dataset_path, len(rows), config, dataset_sha256=dataset_sha256
    )
    status = _load_status(status_path)

    # Honest timing: recorded training time must accumulate across
    # crash-resumes instead of resetting with each process. Prior processes'
    # total is persisted in the status file (keyed to the run signature);
    # this process adds its own elapsed time on top.
    session_start = time.time()
    prior_train_secs = _prior_train_seconds(status, signature)

    def _train_seconds_total() -> float:
        """Prior processes' recorded time + this process's elapsed time."""
        return prior_train_secs + (time.time() - session_start)

    resume_step = 0
    resumed_slot = ""
    from chess_trainer.tinker_io import make_service_client

    if (
        status
        and not status.get("done")
        and status.get("signature") == signature
        and status.get("state_path")
    ):
        resume_step = int(status.get("step", 0))
        # Which -a/-b slot we came back from: the next save must use the OTHER
        # one, or a crash between save_state and the status write would leave
        # the recorded path holding a newer state than the recorded step.
        _m = re.search(r"chess-sft-resume-([ab])$", status["state_path"] or "")
        resumed_slot = _m.group(1) if _m else ""
        print(
            f"Durable resume: continuing from step {resume_step} "
            f"({status['state_path']})"
        )
        training_client = make_service_client().create_training_client_from_state(
            checkpoints.require_state_checkpoint(
                status["state_path"], "sft durable-resume state_path"
            )
        )
    else:
        sft_path = checkpoints.load_pointer(checkpoints.SFT)
        init_from = os.environ.get("SFT_INIT_FROM")
        if os.environ.get("SFT_RESUME") == "1" and sft_path:
            checkpoints.require_state_checkpoint(sft_path, checkpoints.SFT)
            print(f"Resuming SFT from previous checkpoint: {sft_path}")
            training_client = make_service_client().create_training_client_from_state(
                checkpoints.require_state_checkpoint(sft_path, checkpoints.SFT))
        elif init_from:
            # SFT_INIT_FROM lets an *isolated* campaign (e.g. CKPT_PREFIX=pick_)
            # warm-start SFT from an existing state checkpoint -- either a raw
            # tinker:// path or a pointer key like "scale10m_sft". The RL twin
            # is rl_train's RL_INIT_FROM. Must be a *state* checkpoint
            # (save_state), not a sampler checkpoint -- enforced fail-closed
            # by checkpoints.require_state_checkpoint below.
            path = (
                init_from
                if init_from.startswith("tinker://")
                else checkpoints.load_pointer(init_from)
            )
            if not path:
                raise SystemExit(
                    f"SFT_INIT_FROM={init_from!r} did not resolve to a checkpoint path "
                    "(expected a tinker:// state path or a known pointer key)."
                )
            checkpoints.require_state_checkpoint(path, f"SFT_INIT_FROM={init_from}")
            print(f"Starting SFT from SFT_INIT_FROM ({init_from}): {path}")
            training_client = make_service_client().create_training_client_from_state(
                checkpoints.require_state_checkpoint(path, f"SFT_INIT_FROM={init_from}"))
        else:
            if status and status.get("signature") != signature:
                print("Existing status file is for a different run; starting fresh.")
            training_client = make_training_client(config)
    tokenizer = get_tokenizer(training_client)
    rs.update(step=step_offset + resume_step, phase="train", force=True)

    # Adam is the optimizer; these betas/eps are the standard, safe defaults used
    # throughout the Tinker cookbook.
    adam = types.AdamParams(learning_rate=config.sft_learning_rate, beta1=0.9, beta2=0.95, eps=1e-8)

    # 3) Pre-tokenize ONCE. Encoding is pure CPU work whose result never changes,
    #    so re-running the tokenizer on every example inside the hot loop (and
    #    again every epoch) was pure waste. We keep token ids -- not Datums --
    #    so memory stays small even for multi-million-row corpora; the cheap
    #    Datum assembly (shift + mask) still happens per batch.
    #    The encoding pass itself is cached on disk (keyed by dataset file +
    #    model name), so a durable *resume* skips the minutes of single-threaded
    #    CPU work instead of redoing it before training its first batch.
    #    Memory discipline for multi-million-row shards: the raw rows and the
    #    unpickled cache must never coexist -- that peak (2M dicts + full
    #    pickle) is what OOM-kills the trainer on a contended box. Free the
    #    rows first; reload them only on a cache miss.
    n_rows = len(rows)
    del rows
    cache_path = _token_cache_path(dataset_path, config.model_name)
    encoded = load_token_cache(dataset_path, config.model_name)
    if encoded is not None and len(encoded) == n_rows:
        print(f"Token cache hit: {len(encoded)} pre-encoded examples ({cache_path})")
    else:
        encoded = None  # free a mismatched cache before reloading rows
        # One encode at a time per corpus, box-wide: the raw rows plus the
        # growing buffers is the memory high-water mark of the whole trainer,
        # and two concurrent arms hitting it together OOM the box.
        with _tokenize_lock(dataset_path):
            encoded = load_token_cache(dataset_path, config.model_name)
            if encoded is not None and len(encoded) == n_rows:
                print(f"Token cache hit after wait: {len(encoded)} examples "
                      f"({cache_path})")
            else:
                encoded = None
                rows = data_pipeline.load_dataset(dataset_path)
                print(f"Pre-tokenizing {len(rows)} examples...")
                # Build straight into the compact form: tokens go into flat
                # int32 buffers one example at a time, never a list-of-lists.
                encoded = CompactTokens.from_pairs(
                    (encode(tokenizer, r["prompt"]),
                     encode(tokenizer, r["completion"]))
                    for r in rows
                )
                del rows
                save_token_cache(dataset_path, config.model_name, encoded)
                print(f"  [token cache] saved -> {cache_path}")
    # Opportunistic housekeeping: drop dead caches sitting next to this dataset
    # (rebuilt/removed siblings from earlier campaign runs). Cheap and safe --
    # valid caches are never touched, including a sibling arm's.
    prune_stale_token_caches(os.path.dirname(os.path.abspath(dataset_path)))

    # The shuffle is seeded (Random(0)), so the batch order is identical on every
    # run. That is what makes durable resume correct: after restoring the training
    # state we replay the same shuffle and cheaply skip the batches we already
    # trained on, landing on the exact step where we were interrupted. (Shuffling
    # `encoded` gives the exact same permutation as shuffling `rows` did:
    # random.shuffle depends only on the list *length*.)
    #
    # SFT_SHUFFLE=0 turns the shuffle OFF, making the corpus FILE ORDER the
    # training order. Only an experiment about *where* rows sit in the run
    # (curriculum / placement A/Bs -- see cotorder_run) should use it: the
    # trainer's reshuffle is exactly what erases such an ordering. Resume stays
    # correct because "no shuffle" is as deterministic as a seeded one.
    shuffle_rows = shuffle_enabled()
    if not shuffle_rows:
        print("SFT_SHUFFLE=0: training in corpus file order (no reshuffle).")
    ckpt_every = config.sft_checkpoint_every
    ckpt_max_secs = config.sft_checkpoint_max_seconds
    # Alternate -a/-b starting from the slot we did NOT resume from (see the
    # checkpoint block). Derived from the resumed path rather than step parity
    # because a time-triggered checkpoint lands on an arbitrary step.
    ckpt_slot = "b" if resumed_slot == "a" else "a"
    last_ckpt_at = time.time()
    # How many batches may be queued against Tinker at once (see config). The
    # service executes queued calls strictly in order, so pipelining changes
    # nothing about the math -- it only hides the per-step round-trip latency.
    pipeline_depth = max(1, config.sft_pipeline_depth)
    rng = random.Random(0)
    step = 0                  # batches SUBMITTED (or skipped by resume)
    trained_step = resume_step  # batches whose futures have RESOLVED
    session_t0 = time.time()
    session_examples = 0
    session_tokens = 0
    # In-flight batches, oldest first: (epoch, step, n_examples, n_tokens,
    # fb_future, optim_future).
    pending: deque = deque()

    def _resolve_one() -> None:
        """Wait for the oldest in-flight batch; only THEN does its step count as
        trained (this is what keeps durable resume honest: the step recorded at
        a checkpoint never includes an unresolved batch)."""
        nonlocal trained_step, session_examples, session_tokens
        epoch_i, step_i, n_examples, n_tokens, fb_future, optim_future = pending.popleft()
        fb_result = _await_training_future(fb_future, f"forward_backward (step {step_i})")
        _await_training_future(optim_future, f"optim_step (step {step_i})")
        # `metrics` carries the loss (Tinker reports it as a weighted sum /
        # mean depending on version); we just surface whatever is there.
        loss = fb_result.metrics.get("loss:sum") or fb_result.metrics.get("loss")
        print(f"epoch {epoch_i} step {step_i} | batch={n_examples} | metrics={fb_result.metrics}")
        trained_step = step_i + 1
        session_examples += n_examples
        session_tokens += n_tokens
        hours = max(1e-9, (time.time() - session_t0) / 3600.0)
        # Standard progress heartbeat (throttled inside; effectively free).
        # Throughput is reported in examples/hour and tokens/hour -- units that
        # stay comparable when the batch size changes (steps/hour does not).
        rs.update(step=step_offset + trained_step, metrics={
            "epoch": epoch_i,
            "loss": loss if isinstance(loss, (int, float)) else None,
            "examples_per_hour": round(session_examples / hours),
            "tokens_per_hour": round(session_tokens / hours),
        })

    def _drain() -> None:
        while pending:
            _resolve_one()

    # Optional exposure cap: train at most this many steps of THIS corpus and
    # then finish normally (drain, save, register). It is not a "stop early"
    # abort -- the run ends as a first-class finished checkpoint. Campaigns use
    # it to hold every arm to the same, smaller example budget without
    # rebuilding corpora (the shuffle is uniform, so a prefix of the batches
    # has the same composition as the whole file), which is what makes a
    # fixed-budget sweep affordable when provider throughput collapses.
    max_steps = int(os.environ.get("SFT_MAX_STEPS", "0") or 0)
    if max_steps:
        print(f"Exposure cap: SFT_MAX_STEPS={max_steps:,} "
              f"({max_steps * config.sft_batch_size:,} examples of "
              f"{n_rows:,}).")
        if not shuffle_rows:
            # The cap's whole premise is that a prefix of a *shuffled* corpus
            # has the composition of the whole file. Unshuffled it does not:
            # the cap would train the front of the curriculum only.
            print("  WARNING: an exposure cap on an unshuffled corpus trains a "
                  "PREFIX of the file, which is not composition-representative.")
    if not shuffle_rows and config.sft_epochs > 1:
        print("  NOTE: SFT_SHUFFLE=0 -- every epoch replays the same fixed order.")
    capped = False

    for epoch in range(config.sft_epochs):
        if capped:
            break
        # CompactTokens shuffles an index table with the same rng consumption
        # (shuffle depends only on length), so the permutation -- and thus
        # durable-resume replay -- is identical to shuffling a plain list.
        if not shuffle_rows:
            pass                      # file order IS the training order
        elif isinstance(encoded, CompactTokens):
            encoded.shuffle(rng)
        else:
            rng.shuffle(encoded)
        for batch in _batches(encoded, config.sft_batch_size):
            if max_steps and step >= max_steps:
                capped = True
                break
            # On a durable resume, fast-forward through already-trained batches
            # (no Tinker calls, no datum building -- just advance the counter).
            if step < resume_step:
                step += 1
                continue

            # 4) Build one Datum per example (the shift + completion-only mask,
            #    see tinker_io) and submit the two calls that *are* training:
            #    forward_backward accumulates gradients, optim_step applies them.
            #    We do NOT block here -- up to `pipeline_depth` batches stay in
            #    flight so the next batch is queued while this one computes,
            #    hiding the service round-trip that made the loop crawl.
            datums = [build_sft_datum_from_ids(p, c) for p, c in batch]
            fb_future = training_client.forward_backward(datums, loss_fn="cross_entropy")
            optim_future = training_client.optim_step(adam)
            n_tokens = sum(len(p) + len(c) for p, c in batch)
            pending.append((epoch, step, len(batch), n_tokens, fb_future, optim_future))
            step += 1

            # Checkpoint on EITHER trigger: every `ckpt_every` steps, or after
            # `ckpt_max_secs` of wall clock. The time trigger is what keeps a
            # slow run alive on a box that restarts periodically -- with steps
            # alone, an interval longer than the restart period means the run
            # resumes from the same checkpoint forever and never advances.
            due = bool(ckpt_every) and step % ckpt_every == 0
            if not due and ckpt_max_secs:
                due = (time.time() - last_ckpt_at) >= ckpt_max_secs
            if not (status_path and due):
                # Keep at most `pipeline_depth` batches in flight.
                while len(pending) >= pipeline_depth:
                    _resolve_one()
                continue

            # 4b) Durable checkpoint. Drain the pipeline FIRST: save_state must
            #     sit after exactly `step` optim steps (nothing beyond the
            #     checkpoint boundary has been submitted, and nothing before it
            #     is still unresolved), so the (state_path, step) pair below is
            #     exactly consistent and resume lands on a clean step.
            _drain()
            assert trained_step == step  # nothing in flight past the boundary
            # Save the full training state (adapter + optimizer) and record the
            # step we should resume *at* (step, since it was just completed).
            # Cheap relative to the compute it protects. The save alternates
            # between TWO state names (-a/-b) so the (state_path, step) pair in
            # the status file is always internally consistent: with a single
            # overwritten name, a crash after save_state but before the status
            # write leaves the path holding a NEWER state than the recorded
            # step, and resume then silently re-trains the gap. With alternating
            # slots the status always points at the intact previous save. The
            # slot is an explicit toggle rather than step parity, because the
            # time trigger above means checkpoints no longer land on multiples
            # of `ckpt_every` and parity would stop alternating.
            ck = _await_training_future(
                training_client.save_state(
                    f"chess-sft-resume-{ckpt_slot}", overwrite=True
                ),
                f"save_state (checkpoint at step {step})",
            )
            ckpt_slot = "b" if ckpt_slot == "a" else "a"
            last_ckpt_at = time.time()
            _write_status(
                status_path,
                signature=signature,
                state_path=ck.path,
                step=step,
                done=False,
                train_seconds_total=round(_train_seconds_total(), 1),
            )
            print(f"  [checkpoint] saved training state at step {step} -> {ck.path}")
            rs.update(step=step_offset + step, state_path=ck.path, force=True)

    # Drain the tail of the pipeline: every submitted batch must be resolved
    # before the final save (and before we report the run finished).
    _drain()

    # 5) Persist the trained adapter and remember where it lives so the RL trainer
    #    and evaluator can pick up exactly these weights.
    save_result = _await_training_future(
        training_client.save_state("chess-sft-final", overwrite=True),
        "save_state (final)",
    )
    checkpoints.save_pointer(checkpoints.SFT, save_result.path)
    # Also export a *sampler* checkpoint so evaluate/play can generate from these
    # weights (a training checkpoint alone cannot be sampled from). The name is
    # made unique because save_weights_for_sampler has no overwrite option.
    suffix = uuid.uuid4().hex[:8]
    sampler_result = _await_training_future(
        training_client.save_weights_for_sampler(f"chess-sft-sampler-{suffix}"),
        "save_weights_for_sampler (final)",
    )
    checkpoints.save_pointer(checkpoints.SFT_SAMPLER, sampler_result.path)
    # Register this sampler as a new, named registry entry. We do NOT touch the
    # default -- promoting a checkpoint the live app plays is a separate, explicit
    # step -- so a training run never silently changes what the deployed engine does.
    # Modes: derived from the corpus rows themselves (see corpus_modes) -- a
    # blend corpus registers as dual-format automatically; SFT_MODES overrides.
    ckpt_id = checkpoints.register_checkpoint(
        checkpoints.SFT, sampler_result.path, label=f"SFT ({suffix})",
        modes=modes,
        require_existing_default=(
            os.environ.get("SFT_REQUIRE_EXISTING_DEFAULT", "0") == "1"
        ),
        expected_default=(
            os.environ.get("SFT_EXPECTED_DEFAULT") or None
        ),
    )
    # Mark the run finished in the status file and stash the ids an orchestrator
    # needs. This does two things: (a) a re-run won't wrongly "resume" a finished
    # run, and (b) if a *later* phase (e.g. benchmarking) crashes, the orchestrator
    # can read these and skip straight past training instead of retraining.
    _write_status(
        status_path,
        signature=signature,
        state_path=save_result.path,
        step=step,
        done=True,
        sampler_path=sampler_result.path,
        checkpoint_id=ckpt_id,
        train_seconds_total=round(_train_seconds_total(), 1),
    )
    if owns_run:
        rs.finish(
            state_path=save_result.path,
            sampler_path=sampler_result.path,
            checkpoint_id=ckpt_id,
        )
    else:
        # Campaign chunk: the orchestrator finishes the shared doc. Record the
        # chunk's outputs and final campaign-absolute step, but stay "running".
        rs.update(
            step=step_offset + step,
            state_path=save_result.path,
            sampler_path=sampler_result.path,
            checkpoint_id=ckpt_id,
            force=True,
        )
    # Every standard SFT campaign funnels through here, so this is where "what
    # did training consume?" gets recorded -- automatically, with no campaign
    # author having to remember to call anything. What the corpus builder
    # declared in the sidecar manifest becomes an immutable ledger record; a
    # corpus with no declaration still gets an honest lower-bound record.
    consumption_ledger.record_training_run(
        rs.run, kind=consumption_ledger.KIND_SFT,
        dataset_path=dataset_path, rows=n_rows, checkpoint_id=ckpt_id,
    )
    print("SFT complete.")
    return save_result.path


def _await_training_future(future, what: str):
    """Resolve a Tinker *training* future under a hard wall-clock bound.

    A wedged transport makes ``future.result()`` block forever with zero CPU
    and zero output -- observed mid-run on a multi-hour campaign, where it
    silently costs every hour until someone notices. Sampling already has this
    watchdog (``tinker_io``); training futures need it just as much, because
    they are what a long SFT run spends its whole life inside.

    There is no in-process recovery: the training client owns the dead session
    and the in-flight gradient state is unknowable. So we exit -- loudly, with
    :data:`WEDGE_EXIT` -- and let the caller restart us. That is safe precisely
    because durable resume never trusts anything past the last saved
    checkpoint. ``SFT_STEP_TIMEOUT=0`` disables the watchdog."""
    wall = float(os.environ.get("SFT_STEP_TIMEOUT", "900"))
    if wall <= 0:
        return future.result()
    try:
        return wall_clock_call(future.result, wall)
    except TinkerSampleWedgeError:
        sys.stdout.flush()
        print(
            f"\n[sft] Tinker {what} did not return within {wall:.0f}s -- the "
            "session is wedged (this blocks forever otherwise). Exiting with "
            f"{WEDGE_EXIT} so the run resumes from its last durable checkpoint.",
            file=sys.stderr, flush=True,
        )
        # _exit, not sys.exit: the wedged call still owns a daemon thread and a
        # half-dead gRPC channel, and a clean interpreter shutdown can block on
        # exactly the transport that just hung.
        os._exit(WEDGE_EXIT)


if __name__ == "__main__":
    import os as _os
    # DATASET_PATH (legacy) wins if set; otherwise leave it None so main()
    # falls through to the standard SFT_DATASET_PATH env read (passing the
    # default here used to silently override SFT_DATASET_PATH).
    main(dataset_path=_os.environ.get("DATASET_PATH") or None)
