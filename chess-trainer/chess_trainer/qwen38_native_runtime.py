"""Local-only Qwen3.8 native/raw inference backend.

This module deliberately owns neither run transcripts nor resource allocation.
The caller supplies a hard budget callback, which is invoked immediately before
every model generation or forward pass.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import chess

from chess_trainer import chess_core
from chess_trainer.qwen38_hf_eval import (
    MODEL_ID,
    MODEL_REVISION,
    file_sha256,
    validate_local_snapshot,
    validate_transformers_install,
)
from chess_trainer.qwen38_native_prepare import INTERFACE_HASHES


INTERFACE_FILES = {
    "README.md",
    "chat_template.jinja",
    "generation_config.json",
}
NATIVE_EOS_TOKEN_IDS = [248046, 248044]
_NATIVE_MOVE_RE = re.compile(
    r"^\s*(<move>([a-h][1-8][a-h][1-8][qrbn]?)</move>)"
    r"\s*(?:<\|im_end\|>|<\|endoftext\|>)?$"
)
MAX_PROMPT_TOKENS = 4096
MAX_LEGAL_CANDIDATES = 218
MAX_CANDIDATE_SUFFIX_TOKENS = 32

# The GPU venv inherits the provider's torch/CUDA stack. Do not trust inherited
# template/vision packages merely because pip resolved the Transformers pin.
NATIVE_DEPENDENCY_MINIMUMS = {"Jinja2": "3.1.0", "Pillow": "10.0.0"}


def validate_native_template(template_path: str | Path) -> dict[str, Any]:
    """Exercise Transformers' real Jinja renderer, without a tokenizer download."""
    path = Path(template_path)
    if file_sha256(path) != INTERFACE_HASHES["chat_template.jinja"]:
        raise RuntimeError("native preflight: pinned chat template hash mismatch")
    from transformers.utils.chat_template_utils import render_jinja_template

    messages = native_messages(chess.Board())
    for thinking in (False, True):
        rendered, _ = render_jinja_template(
            conversations=[messages],
            chat_template=path.read_text(),
            add_generation_prompt=True,
            enable_thinking=thinking,
            reasoning_effort="low",
            preserve_thinking=True,
        )
        suffix = "<|im_start|>assistant\n<think>\n"
        if not thinking:
            suffix += "\n</think>\n\n"
        if (
            len(rendered) != 1
            or not rendered[0].endswith(suffix)
            or messages[0]["content"] not in rendered[0]
            or ("Reasoning effort is set to low." in rendered[0]) != thinking
        ):
            raise RuntimeError(
                f"native preflight: chat template incompatible (thinking={thinking})"
            )
    return {"sha256": file_sha256(path), "modes_checked": ["direct", "thinking"]}


def native_environment_preflight(template_path: str | Path) -> dict[str, Any]:
    """Fail before weight download/load on guest-image drift; never runs a model."""
    from packaging.version import Version

    versions = {}
    for distribution, module_name in (("Jinja2", "jinja2"), ("Pillow", "PIL")):
        minimum = NATIVE_DEPENDENCY_MINIMUMS[distribution]
        try:
            module = importlib.import_module(module_name)
            installed = module.__version__
            if Version(installed) < Version(minimum):
                raise ValueError(f"found {installed}")
        except Exception as exc:
            raise RuntimeError(
                f"native preflight: {distribution}>={minimum} required: {exc}"
            ) from exc
        versions[distribution] = installed

    try:
        transformers = importlib.import_module("transformers")
        validate_transformers_install(transformers)
        # AutoModel alone is lazy and does NOT expose broken vision imports.
        model_module = importlib.import_module(
            "transformers.models.qwen3_5.modeling_qwen3_5"
        )
        getattr(model_module, "Qwen3_5ForConditionalGeneration")
        importlib.import_module("transformers.image_utils")
        importlib.import_module("accelerate")
    except Exception as exc:
        raise RuntimeError(f"native preflight: model/vision import failed: {exc}") from exc
    try:
        template = validate_native_template(template_path)
    except Exception as exc:
        raise RuntimeError(f"native preflight: chat template failed: {exc}") from exc
    return {"dependencies": versions, "model_import": "Qwen3_5ForConditionalGeneration",
            "template": template}


def validate_interface_snapshot(
    model_dir: str | Path, interface_manifest: str | Path
) -> dict[str, Any]:
    """Verify the separately pinned files which define the native interface."""
    root = Path(model_dir)
    manifest_path = Path(interface_manifest)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("model_id") != MODEL_ID:
        raise RuntimeError("interface manifest model_id mismatch")
    if manifest.get("model_revision") != MODEL_REVISION:
        raise RuntimeError("interface manifest model_revision mismatch")
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise RuntimeError("interface manifest files must be a list")

    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise RuntimeError("invalid interface manifest file entry")
        relative = Path(entry.get("path", ""))
        name = os.fspath(relative)
        if (
            not name
            or relative.is_absolute()
            or ".." in relative.parts
            or name in seen
        ):
            raise RuntimeError(f"unsafe or duplicate interface path: {name!r}")
        seen.add(name)
        path = root / relative
        if not path.is_file():
            raise RuntimeError(f"pinned interface file is missing: {name}")
        expected_hash = entry.get("sha256")
        if not isinstance(expected_hash, str) or len(expected_hash) != 64:
            raise RuntimeError(f"invalid interface hash for {name}")
        if expected_hash != INTERFACE_HASHES.get(name):
            raise RuntimeError(f"interface manifest does not contain pinned hash for {name}")
        if file_sha256(path) != expected_hash:
            raise RuntimeError(f"pinned interface hash mismatch for {name}")
        if path.stat().st_size != entry.get("size_bytes"):
            raise RuntimeError(f"pinned interface size mismatch for {name}")
    if seen != INTERFACE_FILES:
        raise RuntimeError(
            f"interface manifest paths must be exactly {sorted(INTERFACE_FILES)!r}"
        )
    return {
        "manifest_path": os.fspath(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "files_verified": len(seen),
    }


def native_messages(board: chess.Board) -> list[dict[str, str]]:
    """Build the native user turn without legal-move or teacher information."""
    lines = [f"FEN: {board.fen()}"]
    if board.move_stack:
        lines.append("Moves so far: " + " ".join(move.uci() for move in board.move_stack))
    lines.append(
        "Give the best move. Your final answer must be exactly "
        "<move>uci</move>, with the move in UCI notation."
    )
    return [{"role": "user", "content": "\n".join(lines)}]


def parse_native_completion(text: str, *, thinking: bool) -> dict[str, Any]:
    """Expose native tag validity without repairing or trimming malformed output."""
    after_think: str | None
    reasoning: str | None
    if thinking:
        close = text.find("</think>")
        if close < 0:
            after_think = None
            reasoning = None
        else:
            reasoning = text[:close]
            after_think = text[close + len("</think>") :]
    else:
        reasoning = None
        after_think = text
    match = _NATIVE_MOVE_RE.fullmatch(after_think) if after_think is not None else None
    return {
        "thinking": reasoning,
        "text_after_think": after_think,
        "final_answer": match.group(1) if match else None,
        "move_uci": match.group(2) if match else None,
        "format_ok": match is not None,
    }


class GeneratedPresencePenalty:
    """Additive presence penalty considering generated tokens only."""

    def __init__(self, prompt_length: int, penalty: float):
        self.prompt_length = prompt_length
        self.penalty = float(penalty)

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        if not self.penalty:
            return scores
        # Generation scores are disposable, but clone avoids surprising another
        # processor which retained the input tensor.
        adjusted = scores.clone()
        for row in range(input_ids.shape[0]):
            generated = input_ids[row, self.prompt_length :]
            if generated.numel():
                token_ids = generated.unique()
                adjusted[row, token_ids] -= self.penalty
        return adjusted


class NativeRuntime:
    """Exact pinned local Qwen3.8 runtime for raw and native interfaces."""

    def __init__(
        self,
        model_dir: str | Path,
        provenance_manifest: str | Path,
        interface_manifest: str | Path,
        before_call: Any,
    ):
        if not callable(before_call):
            raise TypeError("before_call must be callable")
        self.model_dir = Path(model_dir)
        self.before_call = before_call
        self.environment_verification = native_environment_preflight(
            self.model_dir / "chat_template.jinja"
        )
        self.snapshot_verification = validate_local_snapshot(
            self.model_dir, provenance_manifest
        )
        self.interface_verification = validate_interface_snapshot(
            self.model_dir, interface_manifest
        )

        import torch
        import transformers
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        validate_transformers_install(transformers)
        self.torch = torch
        self.transformers = transformers
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_dir, local_files_only=True, trust_remote_code=False
        )
        if type(self.tokenizer).__name__ != "Qwen2Tokenizer":
            raise RuntimeError(
                f"unexpected tokenizer class: {type(self.tokenizer).__name__}"
            )
        if self.tokenizer.vocab_size != 248044:
            raise RuntimeError(
                f"unexpected tokenizer vocabulary: {self.tokenizer.vocab_size}"
            )
        pinned_template = (self.model_dir / "chat_template.jinja").read_text()
        if self.tokenizer.chat_template != pinned_template:
            raise RuntimeError("loaded tokenizer chat template differs from pinned jinja")

        started = time.monotonic()
        self.before_call()
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_dir,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()
        self.load_seconds = time.monotonic() - started
        if type(self.model).__name__ != "Qwen3_5ForConditionalGeneration":
            raise RuntimeError(f"unexpected model class: {type(self.model).__name__}")
        self.device = next(self.model.parameters()).device

    def _native_prompt(
        self, board: chess.Board, *, thinking: bool
    ) -> tuple[list[dict[str, str]], str]:
        messages = native_messages(board)
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking,
            reasoning_effort="low",
            preserve_thinking=True,
        )
        return messages, prompt

    def _raw_stopping(self, text: str):
        from transformers import StopStringCriteria, StoppingCriteriaList

        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise RuntimeError(f"stop text {text!r} tokenized to nothing")
        return StoppingCriteriaList([StopStringCriteria(self.tokenizer, text)]), ids

    def generate(
        self, board: chess.Board, condition: dict[str, Any], seed: int
    ) -> dict[str, Any]:
        interface = condition.get("interface")
        if interface not in {
            "raw_terse",
            "raw_cot",
            "native_direct",
            "native_thinking",
        }:
            raise ValueError(f"unknown interface: {interface!r}")
        sampled = condition.get("sampled")
        if not isinstance(sampled, bool):
            raise ValueError("condition.sampled must be boolean")
        max_new_tokens = condition.get("max_new_tokens")
        if not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
            raise ValueError("condition.max_new_tokens must be a positive integer")

        native = interface.startswith("native_")
        thinking = interface == "native_thinking"
        if native:
            required_max = 4096 if thinking else 128
            if max_new_tokens != required_max:
                raise ValueError(
                    f"{interface} requires max_new_tokens={required_max}"
                )
            if condition.get("reasoning_effort") != "low":
                raise ValueError("native interfaces require reasoning_effort='low'")
            required_penalty = 1.5 if interface == "native_direct" and sampled else 0.0
            actual_penalty = float(condition.get("presence_penalty", 0.0))
            if actual_penalty != required_penalty:
                raise ValueError(
                    f"{interface} sampled={sampled} requires "
                    f"presence_penalty={required_penalty}"
                )
            messages, prompt = self._native_prompt(board, thinking=thinking)
            stop_text = None
            stop_ids = None
            eos_ids: int | list[int] = NATIVE_EOS_TOKEN_IDS
        else:
            cot = interface == "raw_cot"
            required_max = 1024 if cot else 8
            if max_new_tokens != required_max:
                raise ValueError(
                    f"{interface} requires max_new_tokens={required_max}"
                )
            messages = None
            prompt = chess_core.render_prompt(board, cot=cot, perception=False)
            stop_text = "</move>" if cot else "\n"
            stopping, stop_ids = self._raw_stopping(stop_text)
            eos_ids = self.tokenizer.eos_token_id

        encoded = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False
        )
        prompt_ids = encoded["input_ids"][0].tolist()
        if not prompt_ids:
            raise RuntimeError("generation prompt tokenized to an empty sequence")
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise RuntimeError(
                f"generation prompt exceeds {MAX_PROMPT_TOKENS} tokens"
            )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        self.torch.manual_seed(seed)
        self.torch.cuda.manual_seed_all(seed)
        kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": sampled,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": eos_ids,
            "use_cache": True,
            "min_p": 0.0,
            "repetition_penalty": 1.0,
        }
        if not native:
            kwargs["stopping_criteria"] = stopping
        if sampled:
            for key in ("temperature", "top_p", "top_k"):
                kwargs[key] = condition[key]
            penalty = float(condition.get("presence_penalty", 0.0))
            numeric = (float(kwargs["temperature"]), float(kwargs["top_p"]), penalty)
            if not all(math.isfinite(value) for value in numeric):
                raise ValueError("non-finite sampling parameter")
            if penalty:
                from transformers import LogitsProcessorList

                kwargs["logits_processor"] = LogitsProcessorList(
                    [GeneratedPresencePenalty(len(prompt_ids), penalty)]
                )

        self.before_call()
        started = time.monotonic()
        with self.torch.inference_mode():
            output = self.model.generate(**encoded, **kwargs)
        latency = time.monotonic() - started
        completion_ids = output[0, len(prompt_ids) :].tolist()
        completion = self.tokenizer.decode(
            completion_ids, skip_special_tokens=False
        )
        if completion_ids and completion_ids[-1] in (
            eos_ids if isinstance(eos_ids, list) else [eos_ids]
        ):
            stop_reason = "eos"
        elif stop_text is not None and stop_text in completion:
            stop_reason = "stop_text"
        else:
            stop_reason = "length"

        decode = {
            "policy": "sampled" if sampled else "greedy",
            "seed": seed,
            "max_new_tokens": max_new_tokens,
            "temperature": condition.get("temperature") if sampled else 0.0,
            "top_p": condition.get("top_p") if sampled else None,
            "top_k": condition.get("top_k") if sampled else None,
            "presence_penalty": (
                float(condition.get("presence_penalty", 0.0)) if sampled else 0.0
            ),
            "min_p": 0.0,
            "repetition_penalty": 1.0,
            "stop_text": stop_text,
            "stop_token_ids": stop_ids,
            "eos_token_ids": (
                eos_ids if isinstance(eos_ids, list) else [eos_ids]
            ),
            "add_special_tokens": False,
        }
        result = {
            "condition_id": condition.get("id"),
            "interface": interface,
            "messages": messages,
            "prompt": prompt,
            "completion": completion,
            "prompt_token_ids": prompt_ids,
            "completion_token_ids": completion_ids,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(completion_ids),
            "total_tokens": len(prompt_ids) + len(completion_ids),
            "latency_seconds": latency,
            "stop_reason": stop_reason,
            "decode": decode,
        }
        if native:
            result["native_parse"] = parse_native_completion(
                completion, thinking=thinking
            )
        return result

    def score_legal_set(
        self, board: chess.Board, *, microbatch_size: int = 2
    ) -> dict[str, Any]:
        """Teacher-force every legal move through the native-direct interface."""
        if microbatch_size not in (1, 2):
            raise ValueError("microbatch_size must be 1 or 2")
        messages, prompt = self._native_prompt(board, thinking=False)
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not prompt_ids:
            raise RuntimeError("scoring prompt tokenized to an empty sequence")
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise RuntimeError(f"scoring prompt exceeds {MAX_PROMPT_TOKENS} tokens")
        moves = sorted(board.uci(move) for move in board.legal_moves)
        if not moves:
            raise RuntimeError("cannot score an empty legal move set")
        if len(moves) > MAX_LEGAL_CANDIDATES:
            raise RuntimeError(
                f"legal move set exceeds {MAX_LEGAL_CANDIDATES} candidates"
            )
        candidates: list[dict[str, Any]] = []
        full_sequences: list[list[int]] = []
        for move in moves:
            suffix = f"<move>{move}</move><|im_end|>"
            full = self.tokenizer.encode(
                prompt + suffix, add_special_tokens=False
            )
            if full[: len(prompt_ids)] != prompt_ids:
                raise RuntimeError(f"tokenizer prefix instability for {move}")
            suffix_ids = full[len(prompt_ids) :]
            if not suffix_ids:
                raise RuntimeError(f"candidate suffix tokenized to nothing for {move}")
            if len(suffix_ids) > MAX_CANDIDATE_SUFFIX_TOKENS:
                raise RuntimeError(
                    f"candidate suffix exceeds {MAX_CANDIDATE_SUFFIX_TOKENS} "
                    f"tokens for {move}"
                )
            candidates.append(
                {
                    "move": move,
                    "candidate_text": suffix,
                    "candidate_token_ids": suffix_ids,
                }
            )
            full_sequences.append(full)

        torch = self.torch
        started = time.monotonic()
        for offset in range(0, len(candidates), microbatch_size):
            chunk = full_sequences[offset : offset + microbatch_size]
            width = max(map(len, chunk))
            input_ids = torch.full(
                (len(chunk), width),
                self.tokenizer.eos_token_id,
                dtype=torch.long,
                device=self.device,
            )
            attention_mask = torch.zeros_like(input_ids)
            for row, ids in enumerate(chunk):
                input_ids[row, : len(ids)] = torch.tensor(ids, device=self.device)
                attention_mask[row, : len(ids)] = 1
            self.before_call()
            with torch.inference_mode():
                logits = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits
            for row, ids in enumerate(chunk):
                suffix_ids = ids[len(prompt_ids) :]
                selected = logits[
                    row, len(prompt_ids) - 1 : len(ids) - 1
                ].float().log_softmax(-1)
                targets = input_ids[row, len(prompt_ids) : len(ids)]
                token_scores = selected.gather(1, targets[:, None])[:, 0].tolist()
                if (
                    len(token_scores) != len(suffix_ids)
                    or not all(math.isfinite(value) for value in token_scores)
                ):
                    raise RuntimeError("non-finite or incomplete candidate token scores")
                sequence_score = float(sum(token_scores))
                if not math.isfinite(sequence_score):
                    raise RuntimeError("non-finite candidate sequence score")
                candidate = candidates[offset + row]
                candidate["token_logprobs"] = token_scores
                candidate["sequence_logprob"] = sequence_score
            del logits, input_ids, attention_mask
        latency = time.monotonic() - started
        ranked = sorted(candidates, key=lambda row: -row["sequence_logprob"])
        return {
            "policy": "native_direct_teacher_forced_legal_set_argmax",
            "available": True,
            "unassisted_greedy": False,
            "messages": messages,
            "prompt": prompt,
            "prompt_token_ids": prompt_ids,
            "legal_moves_scored": len(candidates),
            "all_candidates_legal": True,
            "microbatch_size": microbatch_size,
            "argmax_move": ranked[0]["move"],
            "candidates": candidates,
            "ranked_moves": [row["move"] for row in ranked],
            "accounting": {
                "prompt_tokens_per_candidate": len(prompt_ids),
                "repeated_prompt_tokens": len(prompt_ids) * len(candidates),
                "candidate_tokens": sum(
                    len(row["candidate_token_ids"]) for row in candidates
                ),
                "total_tokens": sum(len(ids) for ids in full_sequences),
            },
            "latency_seconds": latency,
        }