"""Build the offline, leakage-safe cross-model correction diagnostic pack.

This module deliberately only replays already archived games.  It does not
score positions, call a model/provider, or alter the conversion holdout.  The
representative sample is selected by hashes of provenance and board state;
game results and the archived Stockfish annotations are never read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import chess

from chess_trainer import conversion_gate


SCHEMA = "cross-model-correction-pack/1"
SEED = "cross-model-correction-v1"
MIN_SAMPLE_PLY = 12
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "docs/research/cross_model_correction_pack.json"
DEFAULT_CHALLENGE = ROOT / "docs/research/live_conversion_pack.json"
PINNED_CHALLENGE_SHA256 = (
    "2140429ef4cce98c00b12be52cfe13a704b5b0f0400c669c1f68b85e1a90fbb1"
)

# Exact policy identities are part of the diagnostic definition.  In
# particular, do not silently use another fullweight2m reactivation.
POLICIES = {
    "commscale5_sft-3e25da17": {
        "archive": (
            "artifacts/runs/widebench_argmax_ovar_"
            "commscale5_sft-3e25da17.greedy.json.games.archive.jsonl"
        ),
        "checkpoint": (
            "tinker://sample-6e8185402d17:train:0/"
            "sampler_weights/chess-sft-sampler-e73ece06"
        ),
        "archive_sha256": (
            "e49c8285271f39099fd3be8b6f20061deea7892deeb7064fab582d77d289bbad"
        ),
        "status": (
            "artifacts/runs/wide_bench_argmax_ovar_"
            "commscale5_sft-3e25da17.json"
        ),
    },
    "fullweight2m_sft-fa3a02b5": {
        "archive": (
            "artifacts/runs/widebench_argmax_ovar_"
            "fullweight2m_sft-fa3a02b5.greedy.json.games.archive.jsonl"
        ),
        "checkpoint": (
            "fireworks://accounts/example-account/models/"
            "sample-3e5739e8739f"
            "#accounts/example-account/deployments/sample-e265ba893861"
        ),
        "archive_sha256": (
            "984cffc76a48b8feffcabc87431f0137f95c1b36874b80b57792c98cfcba7a0b"
        ),
        "status": (
            "artifacts/runs/wide_bench_argmax_ovar_"
            "fullweight2m_sft-fa3a02b5.json"
        ),
    },
}


class PackBuildError(RuntimeError):
    """The requested frozen diagnostic cannot be built from local evidence."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash(*parts: object) -> str:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256((SEED + "\0" + payload).encode()).hexdigest()


def _repo_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _load_archive(path: Path, policy_id: str, expected_checkpoint: str) -> list[dict]:
    if not path.is_file():
        raise PackBuildError(
            f"missing local archive for exact policy {policy_id}: {path}"
        )
    records: list[dict] = []
    checkpoint = None
    with path.open() as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise PackBuildError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if checkpoint is None and set(row) == {"ckpt"}:
                checkpoint = row["ckpt"]
                continue
            moves = row.get("moves")
            if not isinstance(moves, list) or not all(isinstance(x, str) for x in moves):
                raise PackBuildError(f"{path}:{line_no}: game has no UCI move list")
            if "game_index" not in row or "model_is_white" not in row:
                raise PackBuildError(
                    f"{path}:{line_no}: archived production game must explicitly "
                    "record game_index and model_is_white"
                )
            if not isinstance(row["game_index"], int) or not isinstance(
                row["model_is_white"], bool
            ):
                raise PackBuildError(
                    f"{path}:{line_no}: invalid game_index/model_is_white types"
                )
            records.append(
                {
                    "policy_id": policy_id,
                    "source_path": _repo_path(path),
                    "source_line": line_no,
                    "game_index": row["game_index"],
                    "model_is_white": row["model_is_white"],
                    "root_fen": row.get("root_fen", chess.STARTING_FEN),
                    "moves": moves,
                }
            )
    if checkpoint != expected_checkpoint:
        raise PackBuildError(
            f"{path}: checkpoint header is {checkpoint!r}, expected exact "
            f"{policy_id} identity {expected_checkpoint!r}"
        )
    if not records:
        raise PackBuildError(f"{path}: no replayable games")
    return records


def _raw_opponent_reply_identity(history: list[str], model_is_white: bool) -> str | None:
    """Opponent reply prefix identity with no inferred opponent name/index."""
    if len(history) < MIN_SAMPLE_PLY:
        return None
    replies = [
        move
        for ply, move in enumerate(history)
        if ((ply % 2 == 0) != model_is_white)
    ]
    return _hash(
        "raw-opponent-reply-prefix",
        "black" if model_is_white else "white",
        replies,
    )


def _replay_game(game: dict) -> tuple[list[dict], set[str]]:
    """Return model-to-move states and all non-root transposition identities."""
    board = chess.Board(game["root_fen"])
    color = "white" if game["model_is_white"] else "black"
    game_fp = conversion_gate.game_fingerprint(game["moves"], color)
    states: list[dict] = []
    transpositions: set[str] = set()
    for ply, uci in enumerate(game["moves"]):
        fen = board.fen()
        position_fp = conversion_gate.position_fingerprint(fen)
        # Early book positions recur across most chess games and would collapse
        # the complete corpus into one connected component.  They are excluded
        # from sampling below, so only eligible (post-opening) transpositions
        # need to join game clusters.
        if ply >= MIN_SAMPLE_PLY:
            transpositions.add(position_fp)
        if board.turn == game["model_is_white"] and not board.is_game_over():
            history = list(game["moves"][:ply])
            states.append(
                {
                    "ply": ply,
                    "fen": fen,
                    "history_uci": history,
                    "position_fingerprint": position_fp,
                    "source_game_fingerprint": game_fp,
                    # Bench game_index is the only stable local identity for the
                    # scheduled opponent.  It intentionally joins matching
                    # schedules across the two policy archives.
                    "opponent_line_fingerprint": conversion_gate.opponent_line_fingerprint(
                        history, color, f"widebench-ovar-opponent-{game['game_index']}"
                    ),
                    "opponent_reply_prefix_fingerprint":
                        _raw_opponent_reply_identity(
                            history, game["model_is_white"]
                        ),
                }
            )
        try:
            board.push_uci(uci)
        except ValueError as exc:
            raise PackBuildError(
                f"{game['source_path']}:{game['source_line']} illegal replay "
                f"at ply {ply}: {uci}"
            ) from exc
    return states, transpositions


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def _cluster_games(games: list[dict]) -> list[list[int]]:
    """Join paired opponents, duplicate lines/openings, and transpositions."""
    uf = _UnionFind(len(games))
    identities: dict[tuple[str, object], int] = {}
    for i, game in enumerate(games):
        # A matching game_index across the two exact archives is the same
        # scheduled opponent/game lane, even when the policies diverged.
        keys: list[tuple[str, object]] = [
            ("scheduled-opponent", game["game_index"]),
            ("exact-game", tuple(game["moves"])),
            # Eight plies groups duplicate opening lines without treating the
            # universal initial position as one enormous cluster.
            ("opening-line", tuple(game["moves"][:8])),
        ]
        keys.extend(("position", fp) for fp in game["_transpositions"])
        keys.extend(
            ("raw-opponent-reply-prefix", state["opponent_reply_prefix_fingerprint"])
            for state in game["_states"]
            if state["opponent_reply_prefix_fingerprint"] is not None
        )
        for key in keys:
            if key in identities:
                uf.union(i, identities[key])
            else:
                identities[key] = i
    clusters: dict[int, list[int]] = defaultdict(list)
    for i in range(len(games)):
        clusters[uf.find(i)].append(i)
    return list(clusters.values())


def _challenge_exclusions(
    path: Path, *, validate_frozen: bool
) -> tuple[dict, dict[str, set]]:
    if not path.is_file():
        raise PackBuildError(
            f"frozen 98-position failure challenge is unavailable: {path}"
        )
    actual_sha256 = _sha256_file(path)
    if validate_frozen:
        if path.resolve() != DEFAULT_CHALLENGE.resolve():
            raise PackBuildError(
                "production build requires the pinned default conversion challenge"
            )
        if actual_sha256 != PINNED_CHALLENGE_SHA256:
            raise PackBuildError(
                f"{path}: frozen conversion challenge SHA-256 changed "
                f"({actual_sha256}, expected {PINNED_CHALLENGE_SHA256})"
            )
        try:
            data = conversion_gate.load_pack(path)
        except conversion_gate.PackError as exc:
            raise PackBuildError(f"{path}: conversion gate validation failed: {exc}") from exc
    else:
        data = json.loads(path.read_text())
    positions = data.get("positions")
    if not isinstance(positions, list) or len(positions) != 98:
        raise PackBuildError(
            f"{path}: expected preserved 98-position challenge, got "
            f"{len(positions) if isinstance(positions, list) else 'invalid'}"
        )
    holdout = data.get("holdout") or {}
    sets = {
        "position": set(holdout.get("position_fingerprints") or []),
        "exact_game": set(holdout.get("source_game_fingerprints") or []),
        "opponent_line": set(holdout.get("opponent_line_fingerprints") or []),
        # Raw identities make the exclusion conservative even if an older
        # challenge used a different fingerprint schema.
        "history": {tuple(p.get("uci_history") or p.get("history_uci") or []) for p in positions},
        "raw_opponent_reply_prefix": set(),
    }
    for p in positions:
        if p.get("position_fingerprint"):
            sets["position"].add(p["position_fingerprint"])
        if p.get("source_game_fingerprint"):
            sets["exact_game"].add(p["source_game_fingerprint"])
        if p.get("opponent_line_fingerprint"):
            sets["opponent_line"].add(p["opponent_line_fingerprint"])
        history = p.get("history_uci") or p.get("uci_history") or []
        color = p.get("our_color") or p.get("model_color")
        if color in ("white", "black"):
            raw = _raw_opponent_reply_identity(history, color == "white")
            if raw is not None:
                sets["raw_opponent_reply_prefix"].add(raw)
    return (
        {
            "path": _repo_path(path),
            "sha256": actual_sha256,
            "schema": data.get("schema"),
            "position_count": len(positions),
            "treatment": (
                "reported separately; never sampled or repurposed as representative"
            ),
        },
        sets,
    )


def _game_exclusion_reasons(game: dict, challenge: dict[str, set]) -> set[str]:
    reasons: set[str] = set()
    states = game["_states"]
    if any(s["position_fingerprint"] in challenge["position"] for s in states):
        reasons.add("position")
    if states and states[0]["source_game_fingerprint"] in challenge["exact_game"]:
        reasons.add("exact_game")
    if any(s["opponent_line_fingerprint"] in challenge["opponent_line"] for s in states):
        reasons.add("opponent_line")
    if any(
        s["opponent_reply_prefix_fingerprint"]
        in challenge["raw_opponent_reply_prefix"]
        for s in states
        if s["opponent_reply_prefix_fingerprint"] is not None
    ):
        reasons.add("raw_opponent_reply_prefix")
    histories = {tuple(s["history_uci"]) for s in states if s["history_uci"]}
    if histories & challenge["history"]:
        reasons.add("exact_replay")
    return reasons


def _assign_splits(games: list[dict], clusters: list[list[int]]) -> dict[int, str]:
    """Deterministically balance whole clusters between two diagnostic halves."""
    totals = {"discovery": Counter(), "confirmation": Counter()}
    assignment: dict[int, str] = {}
    ordered = sorted(
        clusters,
        key=lambda c: _hash("cluster", sorted(games[i]["_game_key"] for i in c)),
    )
    for cluster in ordered:
        counts = Counter(games[i]["policy_id"] for i in cluster)
        # Minimise policy imbalance first, then total games.  Hash breaks ties.
        choices = []
        for split in ("discovery", "confirmation"):
            other = "confirmation" if split == "discovery" else "discovery"
            imbalance = sum(
                abs((totals[split][p] + counts[p]) - totals[other][p])
                for p in POLICIES
            )
            choices.append(
                (
                    imbalance,
                    sum(totals[split].values()),
                    _hash("split-tie", split, [games[i]["_game_key"] for i in cluster]),
                    split,
                )
            )
        split = min(choices)[-1]
        totals[split].update(counts)
        for i in cluster:
            assignment[i] = split
    return assignment


def _status_stamp(policy_id: str, spec: dict) -> dict:
    path = ROOT / spec["status"]
    if not path.is_file():
        raise PackBuildError(f"missing archived run status for {policy_id}: {path}")
    data = json.loads(path.read_text())
    last = data.get("last_bench") or {}
    if (
        data.get("state") != "done"
        or last.get("sampler_path") != spec["checkpoint"]
        or (last.get("policy") or {}).get("opening_plies") != MIN_SAMPLE_PLY
        or (last.get("greedy") or {}).get("games") != 150
    ):
        raise PackBuildError(f"{path}: archived status does not match frozen source")
    return {
        "path": _repo_path(path),
        "sha256": _sha256_file(path),
        "run": data.get("run"),
        "finished_at": data.get("finished_at"),
        "games": last["greedy"]["games"],
        "policy": last["policy"],
    }


def _validate_output(output: Path, input_paths: Iterable[Path]) -> None:
    protected = {path.resolve() for path in input_paths}
    protected.add(Path(conversion_gate.__file__).resolve())
    if output.resolve() in protected:
        raise PackBuildError(
            f"refusing --output over protected gate or input: {output}"
        )


def _build_pack(
    output: str | os.PathLike[str] = DEFAULT_OUTPUT,
    *,
    archives: dict[str, str | os.PathLike[str]] | None = None,
    challenge_path: str | os.PathLike[str] = DEFAULT_CHALLENGE,
    per_policy: int = 350,
    validate_frozen_inputs: bool,
) -> dict:
    """Build and write a deterministic representative pack.

    ``per_policy`` must be even because discovery and confirmation are frozen
    at 50/50 for each policy.  Insufficient evidence is an error, never an
    invitation to substitute a similarly named checkpoint.
    """
    if per_policy <= 0 or per_policy % 2:
        raise PackBuildError("per_policy must be a positive even number")
    challenge = Path(challenge_path)
    archive_paths = {
        policy_id: Path(
            (archives or {}).get(policy_id, ROOT / spec["archive"])
        )
        for policy_id, spec in POLICIES.items()
    }
    output_path = Path(output)
    protected_inputs = [challenge, *archive_paths.values()]
    if validate_frozen_inputs:
        protected_inputs.extend(ROOT / spec["status"] for spec in POLICIES.values())
    _validate_output(output_path, protected_inputs)
    challenge_meta, challenge_sets = _challenge_exclusions(
        challenge, validate_frozen=validate_frozen_inputs
    )
    games: list[dict] = []
    sources = []
    for policy_id, spec in POLICIES.items():
        path = archive_paths[policy_id]
        actual_archive_sha256 = _sha256_file(path) if path.is_file() else None
        if (
            validate_frozen_inputs
            and actual_archive_sha256 != spec["archive_sha256"]
        ):
            raise PackBuildError(
                f"{path}: archive SHA-256 changed ({actual_archive_sha256}, "
                f"expected {spec['archive_sha256']})"
            )
        loaded = _load_archive(path, policy_id, spec["checkpoint"])
        for game in loaded:
            game["_game_key"] = (
                f"{policy_id}:{game['source_line']}:{game['game_index']}"
            )
            game["_states"], game["_transpositions"] = _replay_game(game)
        games.extend(loaded)
        sources.append(
            {
                "policy_id": policy_id,
                "checkpoint": spec["checkpoint"],
                "archive": _repo_path(path),
                "archive_sha256": actual_archive_sha256 or _sha256_file(path),
                "archived_games": len(loaded),
                "evidence": "retrospective archived shipped-policy games",
                "archived_status": (
                    _status_stamp(policy_id, spec)
                    if validate_frozen_inputs
                    else None
                ),
                "schedule_cluster_caveat": (
                    "equal game_index is conservatively paired for splitting; "
                    "it is not proof of common RNG or identical openings"
                ),
            }
        )

    excluded = Counter()
    eligible: list[dict] = []
    for game in games:
        reasons = _game_exclusion_reasons(game, challenge_sets)
        if reasons:
            excluded["games"] += 1
            for reason in reasons:
                excluded[reason] += 1
        else:
            eligible.append(game)
    clusters = _cluster_games(eligible)
    assignment = _assign_splits(eligible, clusters)

    cluster_id: dict[int, str] = {}
    for cluster in clusters:
        cid = _hash("cluster-id", sorted(eligible[i]["_game_key"] for i in cluster))
        for i in cluster:
            cluster_id[i] = cid

    rows: list[dict] = []
    used_positions: set[str] = set()
    target = per_policy // 2
    available: dict[str, dict[str, int]] = defaultdict(dict)
    for policy_id in POLICIES:
        for split in ("discovery", "confirmation"):
            candidates = []
            for i, game in enumerate(eligible):
                if game["policy_id"] != policy_id or assignment[i] != split:
                    continue
                for state in game["_states"]:
                    # The root is shared by every game and carries no useful
                    # archived-policy provenance.
                    if state["ply"] < MIN_SAMPLE_PLY:
                        continue
                    candidates.append((i, game, state))
            available[policy_id][split] = len(candidates)
            unique_available = len(
                {
                    state["position_fingerprint"]
                    for _, _, state in candidates
                    if state["position_fingerprint"] not in used_positions
                }
            )
            if unique_available < target:
                raise PackBuildError(
                    f"insufficient local evidence for {policy_id}/{split}: "
                    f"{unique_available} unique states available, {target} required"
                )
            candidates.sort(
                key=lambda item: _hash(
                    "sample",
                    item[1]["_game_key"],
                    item[2]["position_fingerprint"],
                    item[2]["ply"],
                )
            )
            selected = 0
            for i, game, state in candidates:
                if state["position_fingerprint"] in used_positions:
                    continue
                used_positions.add(state["position_fingerprint"])
                row = {
                    "sample_id": _hash(
                        "sample-id", policy_id, game["_game_key"], state["ply"]
                    ),
                    "split": split,
                    "policy_id": policy_id,
                    "source_archive": game["source_path"],
                    "source_line": game["source_line"],
                    "game_index": game["game_index"],
                    "game_cluster_id": cluster_id[i],
                    "model_color": "white" if game["model_is_white"] else "black",
                    "root_fen": game["root_fen"],
                    "ply": state["ply"],
                    "history_uci": state["history_uci"],
                    "fen": state["fen"],
                    "position_fingerprint": state["position_fingerprint"],
                    "source_game_fingerprint": state["source_game_fingerprint"],
                    "opponent_line_fingerprint": state["opponent_line_fingerprint"],
                    "opponent_reply_prefix_fingerprint":
                        state["opponent_reply_prefix_fingerprint"],
                }
                rows.append(row)
                selected += 1
                if selected == target:
                    break
    rows.sort(key=lambda r: (r["split"], r["policy_id"], r["sample_id"]))
    positions_sha256 = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

    counts = Counter((r["split"], r["policy_id"]) for r in rows)
    pack = {
        "schema": SCHEMA,
        "version": SEED,
        "purpose": "offline cross-model correction diagnostic",
        "claim_scope": (
            "retrospective archived-game evidence; not a prospective evaluation"
        ),
        "selection": {
            "method": "deterministic SHA-256 ranking without outcome or CP-loss labels",
            "seed": SEED,
            "min_sample_ply": MIN_SAMPLE_PLY,
            "opportunity_distribution": (
                "post-opening archived-policy model-to-move states; plies before "
                "12 are reserved for the future full-game comparison"
            ),
            "requested_per_policy": per_policy,
            "representative_states": len(rows),
            "positions_sha256": positions_sha256,
            "split": "game/line/transposition-clustered discovery/confirmation 50/50",
            "counts": {
                split: {
                    policy: counts[(split, policy)] for policy in POLICIES
                }
                for split in ("discovery", "confirmation")
            },
            "available_states_after_exclusion": available,
        },
        "sources": sources,
        "challenge_failures": {
            **challenge_meta,
            "excluded_representative_games": excluded["games"],
            "exclusion_reason_game_counts": {
                key: excluded[key]
                for key in (
                    "position",
                    "exact_game",
                    "exact_replay",
                    "opponent_line",
                    "raw_opponent_reply_prefix",
                )
            },
        },
        "leakage_controls": {
            "whole_game_exclusion_on_any_challenge_match": True,
            "cross_policy_opponent_schedule_grouping": True,
            "raw_opponent_reply_prefix_grouping_without_name_or_index": True,
            "duplicate_game_and_opening_line_grouping": True,
            "cross_split_transpositions_protected": True,
            "result_or_cp_loss_used_for_selection": False,
        },
        "positions": rows,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(pack, indent=2, sort_keys=False) + "\n"
    if output_path.exists():
        if output_path.read_text() == content:
            return pack
        raise PackBuildError(
            f"refusing to change immutable existing experiment pack: {output_path}"
        )
    tmp = output_path.with_suffix(output_path.suffix + ".tmp")
    tmp.write_text(content)
    os.replace(tmp, output_path)
    return pack


def build_pack(
    output: str | os.PathLike[str] = DEFAULT_OUTPUT,
    *,
    archives: dict[str, str | os.PathLike[str]] | None = None,
    challenge_path: str | os.PathLike[str] = DEFAULT_CHALLENGE,
    per_policy: int = 350,
) -> dict:
    """Build from pinned production inputs; changed source bytes are fatal."""
    return _build_pack(
        output,
        archives=archives,
        challenge_path=challenge_path,
        per_policy=per_policy,
        validate_frozen_inputs=True,
    )


def build_pack_from_test_inputs(
    output: str | os.PathLike[str],
    *,
    archives: dict[str, str | os.PathLike[str]],
    challenge_path: str | os.PathLike[str],
    per_policy: int,
) -> dict:
    """Explicit hermetic seam for synthetic fixtures, never used by the CLI."""
    return _build_pack(
        output,
        archives=archives,
        challenge_path=challenge_path,
        per_policy=per_policy,
        validate_frozen_inputs=False,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--challenge", default=str(DEFAULT_CHALLENGE))
    parser.add_argument("--per-policy", type=int, default=350)
    for policy_id in POLICIES:
        parser.add_argument(
            f"--archive-{policy_id}",
            metavar="JSONL",
            help=f"override local archive for exact {policy_id}",
        )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    archives = {
        policy_id: value
        for policy_id in POLICIES
        if (value := getattr(args, f"archive_{policy_id.replace('-', '_')}"))
    }
    try:
        pack = build_pack(
            args.output,
            archives=archives,
            challenge_path=args.challenge,
            per_policy=args.per_policy,
        )
    except PackBuildError as exc:
        print(f"cross-model pack not built: {exc}")
        return 2
    print(
        f"wrote {args.output}: "
        f"{pack['selection']['representative_states']} representative states + "
        f"{pack['challenge_failures']['position_count']} separate challenge failures"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())