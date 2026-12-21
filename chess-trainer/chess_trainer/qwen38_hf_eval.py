"""Exact Qwen 3.8-27B evaluation on a temporary Lambda Labs GPU.

This is measurement-only infrastructure for ``Qwen/Qwen3.8-27B`` at the pinned
Hugging Face revision below.  It never trains, registers, promotes, or serves a
checkpoint.  The four raw-policy arms are:

* terse, unassisted greedy;
* terse, sampled;
* custom CoT, unassisted greedy;
* custom CoT, sampled.

All arms use the same deterministic subset of the cached ``r1z2_evalpack_v1``
position pack.  A separate teacher-forced legal-set scoring smoke establishes
whether the local runtime *could* implement always-score; it is never included
in the unassisted-greedy metrics.
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import platform
import re
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import chess.engine

from chess_trainer import chess_core, frozen_eval
from chess_trainer.pointer_file import dumps_safe, write_json_atomic


MODEL_ID = "Qwen/Qwen3.8-27B"
MODEL_REVISION = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
TRANSFORMERS_REVISION = "2e97985096c1952ef4ab6218148e425f212eaab6"
PROVENANCE_MANIFEST_SHA256 = (
    "ce57239aeaad343f86f9e2acc630833b0c57f87031cb228117e284ce6381b631"
)
PACK_VERSION = "r1z2_evalpack_v1"
PACK_SHA256 = "0a8ba2b63d3ee5add119dfd199d48a99259073360a866b8c9ee65cd31d5832e6"

TERSE_MAX_TOKENS = 8
COT_MAX_TOKENS = 1024
SAMPLED_TEMPERATURE = 0.8
SAMPLED_TOP_P = 0.95
SAMPLED_TOP_K = 20
DEFAULT_SEED = 380027
DEFAULT_POSITIONS = 50
DEFAULT_GAMES_PER_ARM = 2
DEFAULT_MAX_PLIES = 80

_STRICT_TERSE_RE = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$", re.IGNORECASE)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_local_snapshot(
    model_dir: str | Path,
    provenance_manifest: str | Path,
) -> dict:
    """Fail closed unless the local snapshot is the pinned exact checkpoint."""
    model_dir = Path(model_dir)
    manifest_path = Path(provenance_manifest)
    if not model_dir.is_dir():
        raise FileNotFoundError(model_dir)
    if file_sha256(manifest_path) != PROVENANCE_MANIFEST_SHA256:
        raise RuntimeError(
            "untrusted provenance manifest: expected tracked manifest SHA256 "
            f"{PROVENANCE_MANIFEST_SHA256}"
        )
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("model_id") != MODEL_ID:
        raise RuntimeError(
            f"provenance model mismatch: expected {MODEL_ID!r}, "
            f"got {manifest.get('model_id')!r}"
        )
    for key in ("requested_revision", "huggingface_api_revision"):
        if manifest.get(key) != MODEL_REVISION:
            raise RuntimeError(
                f"provenance {key} mismatch: expected {MODEL_REVISION!r}, "
                f"got {manifest.get(key)!r}"
            )
    if not manifest.get("all_files_match"):
        raise RuntimeError("provenance manifest does not confirm all file hashes")
    if not manifest.get("all_weight_shards_present"):
        raise RuntimeError("provenance manifest reports missing weight shards")

    entries = manifest.get("files_verified")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("provenance manifest has no verified files")
    expected_shards = set()
    seen = set()
    for entry in entries:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"unsafe provenance path: {relative}")
        if os.fspath(relative) in seen:
            raise RuntimeError(f"duplicate provenance path: {relative}")
        seen.add(os.fspath(relative))
        path = model_dir / relative
        if not path.is_file():
            raise RuntimeError(f"pinned model file is missing: {relative}")
        expected_sha = entry.get("expected_sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise RuntimeError(f"invalid expected hash for {relative}")
        actual_sha = file_sha256(path)
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"pinned model hash mismatch for {relative}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
        if path.stat().st_size != entry.get("size_bytes"):
            raise RuntimeError(f"pinned model size mismatch for {relative}")
        if relative.name.startswith("model-") and relative.suffix == ".safetensors":
            expected_shards.add(relative.name)

    actual_shards = {path.name for path in model_dir.glob("model-*.safetensors")}
    if actual_shards != expected_shards:
        raise RuntimeError(
            "local weight-shard set differs from the pinned provenance manifest"
        )
    if len(expected_shards) != manifest.get("weight_shards_expected"):
        raise RuntimeError("provenance weight-shard count is internally inconsistent")
    return {
        "manifest_path": os.fspath(manifest_path),
        "manifest_sha256": PROVENANCE_MANIFEST_SHA256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "files_verified": len(entries),
        "weight_shards_verified": len(expected_shards),
    }


def validate_transformers_install(transformers_module: Any) -> None:
    """Require the exact Transformers source commit used by the capability smoke."""
    site_packages = Path(transformers_module.__file__).resolve().parent.parent
    direct_urls = sorted(site_packages.glob("transformers-*.dist-info/direct_url.json"))
    if len(direct_urls) != 1:
        raise RuntimeError(
            "cannot prove the pinned Transformers install from direct_url.json"
        )
    direct = json.loads(direct_urls[0].read_text())
    commit = direct.get("vcs_info", {}).get("commit_id")
    if commit != TRANSFORMERS_REVISION:
        raise RuntimeError(
            "Transformers revision mismatch: "
            f"expected {TRANSFORMERS_REVISION}, got {commit!r}"
        )


def select_frozen_rows(rows: list[dict], n: int) -> tuple[list[dict], list[int]]:
    """Select an evenly spaced deterministic subset, including both endpoints."""
    if n <= 0 or n > len(rows):
        raise ValueError(f"positions must be in [1, {len(rows)}], got {n}")
    if n == 1:
        return [rows[0]], [0]
    indices = [round(i * (len(rows) - 1) / (n - 1)) for i in range(n)]
    if len(set(indices)) != n:
        raise AssertionError("deterministic pack selection produced duplicate indices")
    return [rows[i] for i in indices], indices


def strict_format_ok(text: str, *, cot: bool, parser_format_ok: bool) -> bool:
    if cot:
        return parser_format_ok
    return bool(_STRICT_TERSE_RE.fullmatch(text.strip()))


def failure_category(parsed: chess_core.ParsedMove, *, strict_ok: bool, cot: bool) -> str:
    if parsed.legal and strict_ok:
        return "legal_strict_format"
    if parsed.legal:
        return "legal_parser_fallback" if cot else "legal_extra_text"
    if parsed.well_formed:
        return "well_formed_illegal"
    if not parsed.raw:
        return "empty"
    return "malformed_or_no_move"


def _nullable_mean(values: list[float | int]) -> float | None:
    return statistics.fmean(values) if values else None


def _nullable_median(values: list[float | int]) -> float | None:
    return statistics.median(values) if values else None


def summarize_position_records(records: list[dict], *, cot: bool) -> dict:
    n = len(records)
    legal = [row for row in records if row["legal"]]
    regrets = [row["regret_cp"] for row in legal if row["regret_cp"] is not None]
    counts: dict[str, int] = {}
    for row in records:
        counts[row["failure_category"]] = counts.get(row["failure_category"], 0) + 1
    grounded_total = sum(row.get("grounded_total", 0) for row in records)
    grounded_ok = sum(row.get("grounded_ok", 0) for row in records)
    return {
        "positions": n,
        "legal_rate": len(legal) / n if n else None,
        "strict_format_ok_rate": (
            sum(bool(row["strict_format_ok"]) for row in records) / n if n else None
        ),
        "parser_format_ok_rate": (
            sum(bool(row["parser_format_ok"]) for row in records) / n if n else None
        ),
        "parser_fallback_rate": (
            sum(bool(row["legal"] and not row["strict_format_ok"]) for row in records) / n
            if n
            else None
        ),
        "mean_regret_cp_legal_only": _nullable_mean(regrets),
        "median_regret_cp_legal_only": _nullable_median(regrets),
        "best_move_rate_legal_only": (
            sum(bool(row.get("best_move")) for row in legal) / len(legal)
            if legal
            else None
        ),
        "top3_rate_legal_only": (
            sum(bool(row.get("top3")) for row in legal) / len(legal)
            if legal
            else None
        ),
        "blunder_rate_legal_only": (
            sum(bool(row.get("blunder")) for row in legal) / len(legal)
            if legal
            else None
        ),
        "severe_blunder_rate_legal_only": (
            sum(bool(row.get("severe_blunder")) for row in legal) / len(legal)
            if legal
            else None
        ),
        "avg_completion_tokens": _nullable_mean(
            [row["completion_tokens"] for row in records]
        ),
        "median_completion_tokens": _nullable_median(
            [row["completion_tokens"] for row in records]
        ),
        "avg_seconds_per_position": _nullable_mean(
            [row["latency_seconds"] for row in records]
        ),
        "median_seconds_per_position": _nullable_median(
            [row["latency_seconds"] for row in records]
        ),
        "avg_reason_chars": (
            _nullable_mean([row.get("reason_chars", 0) for row in records])
            if cot
            else None
        ),
        "grounded_claim_rate": (
            grounded_ok / grounded_total if cot and grounded_total else None
        ),
        "grounded_claims": grounded_total if cot else None,
        "failure_categories": counts,
    }


class TranscriptWriter:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(self.path, "a", buffering=1)

    def write(self, record: dict) -> None:
        self._handle.write(dumps_safe(record) + "\n")
        self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            self._handle.close()


@dataclass
class Generation:
    text: str
    token_ids: list[int]
    latency_seconds: float


class LocalHFSampler:
    """One-model, batch-one raw-completion adapter with exact stop semantics."""

    def __init__(self, model_dir: str, transcript: TranscriptWriter):
        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        validate_transformers_install(transformers)
        self.torch = torch
        self.transformers = transformers
        self.transcript = transcript
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(self.model_dir)

        load_started = time.monotonic()
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir,
            local_files_only=True,
            trust_remote_code=False,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_dir,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()
        self.load_seconds = time.monotonic() - load_started
        self.device = next(self.model.parameters()).device
        self.parameter_count = sum(p.numel() for p in self.model.parameters())

        config_path = self.model_dir / "config.json"
        index_path = self.model_dir / "model.safetensors.index.json"
        shard_paths = sorted(self.model_dir.glob("model-*.safetensors"))
        self.provenance = {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "checkpoint_origin": (
                "upstream post-trained checkpoint, per Hugging Face model card; "
                "untouched by this project"
            ),
            "transformers_git_revision": TRANSFORMERS_REVISION,
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "python_version": platform.python_version(),
            "dtype": "bfloat16",
            "quantization": None,
            "adapter": None,
            "trust_remote_code": False,
            "parameter_count": self.parameter_count,
            "model_class": type(self.model).__name__,
            "tokenizer_class": type(self.tokenizer).__name__,
            "tokenizer_vocab_size": self.tokenizer.vocab_size,
            "model_type": self.model.config.model_type,
            "architectures": self.model.config.architectures,
            "config_sha256": file_sha256(config_path),
            "weight_index_sha256": file_sha256(index_path),
            "weight_shards": len(shard_paths),
            "weight_bytes": sum(path.stat().st_size for path in shard_paths),
            "model_load_seconds": self.load_seconds,
            "device": str(self.device),
            "gpu": torch.cuda.get_device_name(0),
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        }

    def _stopping_criteria(self, stop_text: str, prompt_len: int):
        from transformers import StopStringCriteria, StoppingCriteriaList

        stop_ids = self.tokenizer.encode(stop_text, add_special_tokens=False)
        if not stop_ids:
            raise RuntimeError(f"stop text {stop_text!r} tokenized to nothing")
        # StopStringCriteria matches decoded text across token boundaries.  A
        # token can encode ``\\n\\n`` as one ID, so suffix-equality against the
        # tokenizer's single-newline IDs does *not* preserve the project's
        # first-newline terse stop contract.
        return (
            StoppingCriteriaList([
                StopStringCriteria(self.tokenizer, stop_text)
            ]),
            stop_ids,
        )

    def generate(
        self,
        prompt: str,
        *,
        cot: bool,
        sampled: bool,
        seed: int,
        metadata: dict,
    ) -> Generation:
        torch = self.torch
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        prompt_len = encoded["input_ids"].shape[1]
        stop_text = "</move>" if cot else "\n"
        stopping, stop_ids = self._stopping_criteria(stop_text, prompt_len)
        max_new_tokens = COT_MAX_TOKENS if cot else TERSE_MAX_TOKENS
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": sampled,
            "stopping_criteria": stopping,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }
        if sampled:
            kwargs.update(
                temperature=SAMPLED_TEMPERATURE,
                top_p=SAMPLED_TOP_P,
                top_k=SAMPLED_TOP_K,
            )
        started = time.monotonic()
        with torch.inference_mode():
            output = self.model.generate(**encoded, **kwargs)
        latency = time.monotonic() - started
        new_ids = output[0, prompt_len:].tolist()
        text = self.tokenizer.decode(new_ids, skip_special_tokens=False)
        self.transcript.write({
            **metadata,
            "prompt": prompt,
            "completion": text,
            "completion_token_ids": new_ids,
            "completion_tokens": len(new_ids),
            "latency_seconds": latency,
            "decode": {
                "policy": "sampled" if sampled else "unassisted_greedy",
                "temperature": SAMPLED_TEMPERATURE if sampled else 0.0,
                "top_p": SAMPLED_TOP_P if sampled else None,
                "top_k": SAMPLED_TOP_K if sampled else None,
                "seed": seed,
                "max_new_tokens": max_new_tokens,
                "stop_text": stop_text,
                "stop_token_ids": stop_ids,
                "add_special_tokens": False,
            },
        })
        return Generation(text=text, token_ids=new_ids, latency_seconds=latency)

    def score_legal_set(self, prompt: str, board: chess.Board) -> dict:
        """Teacher-force every legal terse completion in one batch."""
        torch = self.torch
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        candidates = sorted(board.uci(move) for move in board.legal_moves)
        full_ids: list[list[int]] = []
        for uci in candidates:
            ids = self.tokenizer.encode(
                prompt + f" {uci}\n",
                add_special_tokens=False,
            )
            if ids[:len(prompt_ids)] != prompt_ids:
                raise RuntimeError(
                    f"tokenizer prefix instability for legal completion {uci}"
                )
            full_ids.append(ids)
        max_len = max(map(len, full_ids))
        pad = self.tokenizer.eos_token_id
        input_ids = torch.full(
            (len(full_ids), max_len),
            pad,
            dtype=torch.long,
            device=self.device,
        )
        attention_mask = torch.zeros_like(input_ids)
        for idx, ids in enumerate(full_ids):
            input_ids[idx, :len(ids)] = torch.tensor(ids, device=self.device)
            attention_mask[idx, :len(ids)] = 1
        started = time.monotonic()
        with torch.inference_mode():
            logits = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits
        scores: list[float] = []
        for idx, ids in enumerate(full_ids):
            start = len(prompt_ids) - 1
            end = len(ids) - 1
            targets = input_ids[idx, len(prompt_ids):len(ids)]
            selected = logits[idx, start:end].float().log_softmax(-1)
            score = selected.gather(1, targets[:, None]).sum().item()
            scores.append(score)
        latency = time.monotonic() - started
        ranked = sorted(zip(candidates, scores), key=lambda item: -item[1])
        del logits, input_ids, attention_mask
        torch.cuda.empty_cache()
        return {
            "policy": "teacher_forced_legal_set_argmax",
            "unassisted_greedy": False,
            "available": True,
            "all_candidates_legal": True,
            "legal_moves_scored": len(candidates),
            "argmax_move": ranked[0][0],
            "top3": [{"move": move, "sequence_logprob": score}
                     for move, score in ranked[:3]],
            "latency_seconds": latency,
        }


def evaluate_position_arm(
    sampler: LocalHFSampler,
    rows: list[dict],
    *,
    cot: bool,
    sampled: bool,
    seed: int,
) -> tuple[dict, list[dict]]:
    records: list[dict] = []
    interface = "cot" if cot else "terse"
    policy = "sampled" if sampled else "greedy"
    for index, row in enumerate(rows):
        board = chess.Board(row["fen"])
        prompt = chess_core.render_prompt(board, cot=cot, perception=False)
        generated = sampler.generate(
            prompt,
            cot=cot,
            sampled=sampled,
            seed=seed + index,
            metadata={
                "phase": "position_pack",
                "interface": interface,
                "policy": policy,
                "position_index": index,
                "fen": row["fen"],
            },
        )
        parsed = chess_core.parse_move(generated.text, board, cot=cot)
        strict_ok = strict_format_ok(
            generated.text,
            cot=cot,
            parser_format_ok=parsed.format_ok,
        )
        uci = board.uci(parsed.move) if parsed.legal and parsed.move else None
        ranked = sorted(row["moves"], key=lambda move: -row["moves"][move])
        best_cp = row["moves"][ranked[0]]
        scored_cp = row["moves"].get(uci) if uci else None
        regret = best_cp - scored_cp if scored_cp is not None else None
        reasoning = generated.text.rsplit("<move>", 1)[0] if cot else ""
        grounded_ok, grounded_total = (
            frozen_eval.groundedness(reasoning, board) if cot else (0, 0)
        )
        records.append({
            "position_index": index,
            "fen": row["fen"],
            "stratum": row.get("stratum"),
            "move": uci,
            "raw_parsed": parsed.raw,
            "well_formed": parsed.well_formed,
            "legal": parsed.legal,
            "parser_format_ok": parsed.format_ok,
            "strict_format_ok": strict_ok,
            "failure_category": failure_category(parsed, strict_ok=strict_ok, cot=cot),
            "regret_cp": regret,
            "best_move": uci == ranked[0] if uci else False,
            "top3": uci in ranked[:3] if uci else False,
            "blunder": regret is not None and regret >= frozen_eval.BLUNDER_CP,
            "severe_blunder": (
                regret is not None and regret >= frozen_eval.SEVERE_BLUNDER_CP
            ),
            "reason_chars": len(reasoning.strip()) if cot else None,
            "grounded_ok": grounded_ok,
            "grounded_total": grounded_total,
            "completion_tokens": len(generated.token_ids),
            "latency_seconds": generated.latency_seconds,
        })
    return summarize_position_records(records, cot=cot), records


def play_game(
    sampler: LocalHFSampler,
    engine: chess.engine.SimpleEngine,
    *,
    cot: bool,
    sampled: bool,
    model_color: chess.Color,
    game_index: int,
    max_plies: int,
    seed: int,
) -> dict:
    board = chess.Board()
    model_moves = 0
    model_tokens = 0
    forfeit = False
    forfeit_text = None
    forfeit_reason = None
    while not board.is_game_over() and board.ply() < max_plies:
        if board.turn == model_color:
            prompt = chess_core.render_prompt(board, cot=cot, perception=False)
            generated = sampler.generate(
                prompt,
                cot=cot,
                sampled=sampled,
                seed=seed + board.ply(),
                metadata={
                    "phase": "completion_game",
                    "interface": "cot" if cot else "terse",
                    "policy": "sampled" if sampled else "greedy",
                    "game_index": game_index,
                    "ply": board.ply(),
                    "model_color": "white" if model_color else "black",
                    "fen": board.fen(),
                },
            )
            parsed = chess_core.parse_move(generated.text, board, cot=cot)
            format_ok = strict_format_ok(
                generated.text,
                cot=cot,
                parser_format_ok=parsed.format_ok,
            )
            model_moves += 1
            model_tokens += len(generated.token_ids)
            if not parsed.legal or parsed.move is None:
                forfeit = True
                forfeit_text = generated.text
                forfeit_reason = "illegal_or_unparseable"
                break
            if not format_ok:
                forfeit = True
                forfeit_text = generated.text
                forfeit_reason = "non_strict_format"
                break
            board.push(parsed.move)
        else:
            result = engine.play(board, chess.engine.Limit(depth=4))
            board.push(result.move)

    if forfeit:
        model_score = 0.0
        termination = f"model_{forfeit_reason}_forfeit"
        completed = False
    elif board.is_game_over():
        outcome = board.outcome()
        winner = outcome.winner if outcome else None
        model_score = 0.5 if winner is None else float(winner == model_color)
        termination = str(outcome.termination.name).lower() if outcome else "game_over"
        completed = True
    else:
        model_score = 0.5
        termination = "max_plies_draw"
        completed = True
    return {
        "game_index": game_index,
        "model_color": "white" if model_color else "black",
        "completed": completed,
        "termination": termination,
        "plies": board.ply(),
        "forfeit_ply": board.ply() + 1 if forfeit else None,
        "forfeit_reason": forfeit_reason,
        "model_score": model_score,
        "model_moves": model_moves,
        "model_completion_tokens": model_tokens,
        "avg_tokens_per_model_move": (
            model_tokens / model_moves if model_moves else None
        ),
        "fallback_moves_played": 0,
        "forfeit_completion": forfeit_text,
        "moves_uci": [move.uci() for move in board.move_stack],
    }


def summarize_games(games: list[dict], *, max_plies: int) -> dict:
    return {
        "games": len(games),
        "max_plies": max_plies,
        "completion_rate": (
            sum(bool(game["completed"]) for game in games) / len(games)
            if games
            else None
        ),
        "match_score": _nullable_mean([game["model_score"] for game in games]),
        "avg_survival_plies": _nullable_mean([game["plies"] for game in games]),
        "median_forfeit_ply": _nullable_median(
            [game["forfeit_ply"] for game in games if game["forfeit_ply"] is not None]
        ),
        "fallback_moves_played": 0,
        "strict_no_fallback_policy": True,
        "outcomes": games,
    }


def run_completion_game_arms(
    sampler: LocalHFSampler,
    args: argparse.Namespace,
) -> dict[str, dict]:
    game_arms: dict[str, dict] = {}
    with chess.engine.SimpleEngine.popen_uci(args.stockfish) as engine:
        engine.configure({"Skill Level": 0})
        for cot in (False, True):
            for sampled in (False, True):
                name = f"{'cot' if cot else 'terse'}_{'sampled' if sampled else 'greedy'}"
                games = []
                for game_index in range(args.games_per_arm):
                    games.append(play_game(
                        sampler,
                        engine,
                        cot=cot,
                        sampled=sampled,
                        model_color=chess.WHITE if game_index % 2 == 0 else chess.BLACK,
                        game_index=game_index,
                        max_plies=args.max_plies,
                        seed=args.seed + 100_000 + len(game_arms) * 10_000 + game_index * 100,
                    ))
                game_arms[name] = summarize_games(games, max_plies=args.max_plies)
    return game_arms


def run(args: argparse.Namespace) -> dict:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    snapshot_verification = validate_local_snapshot(
        args.model_dir,
        args.provenance_manifest,
    )
    pack_path = Path(args.pack)
    actual_pack_sha = file_sha256(pack_path)
    if actual_pack_sha != PACK_SHA256:
        raise RuntimeError(
            f"frozen pack hash mismatch: expected {PACK_SHA256}, got {actual_pack_sha}"
        )
    all_rows = frozen_eval.load_pack(str(pack_path))
    rows, indices = select_frozen_rows(all_rows, args.positions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = output_dir / (
        "qwen38_hf_games_transcripts.jsonl"
        if args.games_only
        else "qwen38_hf_transcripts.jsonl"
    )
    transcript_path.unlink(missing_ok=True)
    transcript = TranscriptWriter(transcript_path)
    atexit.register(transcript.close)
    sampler = LocalHFSampler(args.model_dir, transcript)
    sampler.provenance["snapshot_verification"] = snapshot_verification

    if args.games_only:
        game_arms = run_completion_game_arms(sampler, args)
        transcript.close()
        results = {
            "schema_version": 1,
            "run_kind": "strict_completion_games_only",
            "started_at_utc": started_utc,
            "completed_at_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
            ),
            "provider": "huggingface_self_hosted_on_lambda_labs",
            "model": sampler.provenance,
            "prompt_protocol": {
                "raw_completion_not_chat_template": True,
                "strict_format_required_to_play": True,
                "parser_recovery_is_a_forfeit": True,
                "random_legal_fallback": False,
                "terse_max_new_tokens": TERSE_MAX_TOKENS,
                "cot_max_new_tokens": COT_MAX_TOKENS,
                "sampled_temperature": SAMPLED_TEMPERATURE,
                "sampled_top_p": SAMPLED_TOP_P,
                "sampled_top_k": SAMPLED_TOP_K,
                "seed": args.seed,
            },
            "completion_games": {
                "opponent": "Stockfish skill 0, depth 4",
                "alternating_model_color": True,
                "arms": game_arms,
            },
            "transcripts": {
                "path": transcript_path.name,
                "sha256": file_sha256(transcript_path),
            },
        }
        write_json_atomic(
            str(output_dir / "qwen38_hf_games_results.json"),
            results,
        )
        return results

    smoke_board = chess.Board(rows[0]["fen"])
    smoke_prompt = chess_core.render_prompt(
        smoke_board, cot=False, perception=False
    )
    smoke_generation = sampler.generate(
        smoke_prompt,
        cot=False,
        sampled=False,
        seed=args.seed,
        metadata={
            "phase": "capability_smoke",
            "interface": "terse",
            "policy": "unassisted_greedy",
            "position_index": 0,
            "fen": rows[0]["fen"],
        },
    )
    smoke_parsed = chess_core.parse_move(
        smoke_generation.text, smoke_board, cot=False
    )
    scoring_smoke = []
    for index, row in enumerate(rows[:2]):
        board = chess.Board(row["fen"])
        smoke = sampler.score_legal_set(
            chess_core.render_prompt(board, cot=False, perception=False),
            board,
        )
        if not smoke["available"] or not smoke["all_candidates_legal"]:
            raise RuntimeError("teacher-forced legal-set scoring smoke failed")
        scoring_smoke.append({"position_index": index, "fen": row["fen"], **smoke})
    capability_smoke = {
        "passed": True,
        "exact_model_id": MODEL_ID,
        "exact_model_revision": MODEL_REVISION,
        "tokenizer_access": True,
        "tokenizer_class": type(sampler.tokenizer).__name__,
        "generation_path": {
            "passed": True,
            "completion": smoke_generation.text,
            "completion_tokens": len(smoke_generation.token_ids),
            "parsed_legal": smoke_parsed.legal,
            "note": (
                "Generation-path success requires a completion without runtime "
                "failure; chess legality is measured, not required by the smoke."
            ),
        },
        "teacher_forced_legal_set_scoring": {
            "passed": True,
            "positions": len(scoring_smoke),
            "legal_moves_scored": sum(
                row["legal_moves_scored"] for row in scoring_smoke
            ),
        },
    }

    arms: dict[str, dict] = {}
    arm_records: dict[str, list[dict]] = {}
    for cot in (False, True):
        for sampled in (False, True):
            name = f"{'cot' if cot else 'terse'}_{'sampled' if sampled else 'greedy'}"
            metrics, records = evaluate_position_arm(
                sampler,
                rows,
                cot=cot,
                sampled=sampled,
                seed=args.seed + len(arms) * 10_000,
            )
            arms[name] = metrics
            arm_records[name] = records

    game_arms = run_completion_game_arms(sampler, args)

    transcript.close()
    completed_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results = {
        "schema_version": 1,
        "run_kind": "base_only_no_project_training",
        "started_at_utc": started_utc,
        "completed_at_utc": completed_utc,
        "provider": "huggingface_self_hosted_on_lambda_labs",
        "model": sampler.provenance,
        "prompt_protocol": {
            "raw_completion_not_chat_template": True,
            "project_prompt_renderer": "chess_core.render_prompt",
            "perception_features": False,
            "interfaces": ["terse", "custom_cot"],
            "terse_max_new_tokens": TERSE_MAX_TOKENS,
            "cot_max_new_tokens": COT_MAX_TOKENS,
            "sampled_temperature": SAMPLED_TEMPERATURE,
            "sampled_top_p": SAMPLED_TOP_P,
            "sampled_top_k": SAMPLED_TOP_K,
            "seed": args.seed,
        },
        "position_pack": {
            "version": PACK_VERSION,
            "sha256": actual_pack_sha,
            "total_rows": len(all_rows),
            "evaluated_rows": len(rows),
            "selection": "evenly spaced deterministic subset including endpoints",
            "selected_indices": indices,
            "stockfish_label_depth": frozen_eval.PACK_DEPTH,
        },
        "capability_smoke": capability_smoke,
        "position_metrics": arms,
        "position_records": arm_records,
        "teacher_forced_legal_set_smoke": {
            "separate_from_unassisted_greedy": True,
            "comparable_policy_shape_to_shipped_always_score": True,
            "positions": scoring_smoke,
        },
        "completion_games": {
            "opponent": "Stockfish skill 0, depth 4",
            "alternating_model_color": True,
            "arms": game_arms,
        },
        "transcripts": {
            "path": transcript_path.name,
            "sha256": file_sha256(transcript_path),
        },
        "safety": {
            "training_performed": False,
            "checkpoint_registered": False,
            "checkpoint_promoted": False,
            "serving_default_changed": False,
            "random_legal_fallback": False,
        },
    }
    write_json_atomic(str(output_dir / "qwen38_hf_results.json"), results)
    return results


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument(
        "--provenance-manifest",
        required=True,
        help="tracked exact-revision manifest; its own SHA256 is pinned in code",
    )
    parser.add_argument("--pack", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--stockfish", default="/usr/games/stockfish")
    parser.add_argument("--positions", type=int, default=DEFAULT_POSITIONS)
    parser.add_argument("--games-per-arm", type=int, default=DEFAULT_GAMES_PER_ARM)
    parser.add_argument("--max-plies", type=int, default=DEFAULT_MAX_PLIES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--games-only",
        action="store_true",
        help="rerun only strict completion games and write separate artifacts",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    results = run(parse_args(argv))
    print(dumps_safe({
        "model": results["model"]["model_id"],
        "revision": results["model"]["model_revision"],
        "provider": results["provider"],
        "position_metrics": results.get("position_metrics"),
        "results": (
            "qwen38_hf_games_results.json"
            if results["run_kind"] == "strict_completion_games_only"
            else "qwen38_hf_results.json"
        ),
    }, indent=2))


if __name__ == "__main__":
    main()