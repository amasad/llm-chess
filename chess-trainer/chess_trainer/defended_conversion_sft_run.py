"""Restart-safe defended-conversion SFT control/treatment campaign.

Fresh runs are deliberately arm-file gated and require the explicit training
split produced separately from the frozen conversion evaluation pack.  The
campaign never substitutes the evaluation pack or the generic conversion
corpus when that input is absent.

Launch through the generic Lane Runner workflow::

    cat > chess-trainer/artifacts/.arm-lane-defended-conversion <<'EOF'
    PYTHONPATH=chess-trainer python -u -m chess_trainer.defended_conversion_sft_run
    DEFCONV_TRAIN_SPLIT=chess-trainer/artifacts/live_conversion_train_split.json
    DEFCONV_ORDINARY_CORPUS=chess-trainer/artifacts/<ordinary-corpus>.jsonl
    DEFCONV_PARENT_STATE=tinker://.../weights/...
    EOF

Do not put credentials in the arm file.  All numerical choices below are
pre-registered into the campaign signature before the first provider call.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path

from chess_trainer import (
    ab_stats,
    bench_lanes,
    campaign_resume,
    checkpoints,
    conversion_gate,
    defended_conversion_sft as data,
    elo_ladder,
    elo_lanes,
    engine_policy,
    train_lanes,
)
from chess_trainer.pointer_file import sanitize_json, write_json_atomic
from chess_trainer.run_status import RunStatus
from chess_trainer.tinker_io import make_service_client


ART = Path("chess-trainer/artifacts")
RESEARCH = Path("chess-trainer/docs/research")
STATE_PATH = ART / "defended_conversion_sft_campaign.json"
RESULTS_PATH = RESEARCH / "defended_conversion_sft_results.json"
VERDICT_PATH = RESEARCH / "DEFENDED_CONVERSION_SFT_VERDICT.md"
PINNED_PACK_DIR = ART / "cache" / "defended_conversion_packs"

RUN_ID = "defended_conversion_sft"
CAMPAIGN = "defended_conversion_sft"
STAGE_SCHEMA = "defended-conversion-sft-stage/1"


class CampaignError(RuntimeError):
    pass


@dataclass(frozen=True)
class CampaignConfig:
    total_rows: int = 12_800
    treatment_rows: int = 256
    batch_size: int = 128
    learning_rate: float = 5e-5
    lora_rank: int = 128
    train_checkpoint_every: int = 25
    stockfish_depth: int = 14
    defender_multipv: int = 4
    defender_margin_cp: int = 100
    response_rounds: int = 2
    seed: int = 570
    token_gap_fraction: float = 0.005
    wide_bench_games: int = 50
    elo_levels: str = "1320,1450"
    elo_games: int = 40

    @property
    def train_steps(self) -> int:
        return math.ceil(self.total_rows / self.batch_size)

    def build_config(self) -> data.BuildConfig:
        return data.BuildConfig(
            stockfish_depth=self.stockfish_depth,
            defender_multipv=self.defender_multipv,
            defender_margin_cp=self.defender_margin_cp,
            response_rounds=self.response_rounds,
        )

    def validate(self) -> None:
        if self.total_rows % self.batch_size:
            raise CampaignError(
                "total_rows must be an exact multiple of batch_size so both "
                "arms stop on the same complete fixed budget"
            )
        if self.treatment_rows >= self.total_rows:
            raise CampaignError("treatment dose must be a small replacement share")
        if self.treatment_rows / self.total_rows > 0.05:
            raise CampaignError("treatment dose must not exceed 5%")
        if self.response_rounds < 2:
            raise CampaignError(
                "defended-conversion treatment requires two response rounds"
            )


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def config_from_env() -> CampaignConfig:
    base = CampaignConfig()
    cfg = CampaignConfig(
        total_rows=_env_int("DEFCONV_TOTAL_ROWS", base.total_rows),
        treatment_rows=_env_int("DEFCONV_TREATMENT_ROWS", base.treatment_rows),
        batch_size=_env_int("SFT_BATCH_SIZE", base.batch_size),
        learning_rate=_env_float("SFT_LR", base.learning_rate),
        lora_rank=_env_int("LORA_RANK", base.lora_rank),
        train_checkpoint_every=_env_int(
            "DEFCONV_TRAIN_CKPT_EVERY", base.train_checkpoint_every
        ),
        stockfish_depth=_env_int("DEFCONV_STOCKFISH_DEPTH", base.stockfish_depth),
        defender_multipv=_env_int(
            "DEFCONV_DEFENDER_MULTIPV", base.defender_multipv
        ),
        defender_margin_cp=_env_int(
            "DEFCONV_DEFENDER_MARGIN_CP", base.defender_margin_cp
        ),
        response_rounds=_env_int(
            "DEFCONV_RESPONSE_ROUNDS", base.response_rounds
        ),
        seed=_env_int("DEFCONV_SEED", base.seed),
        token_gap_fraction=_env_float(
            "DEFCONV_TOKEN_GAP_FRACTION", base.token_gap_fraction
        ),
        wide_bench_games=_env_int(
            "DEFCONV_WIDE_BENCH_GAMES", base.wide_bench_games
        ),
        elo_levels=os.environ.get("DEFCONV_ELO_LEVELS", base.elo_levels),
        elo_games=_env_int("DEFCONV_ELO_GAMES", base.elo_games),
    )
    cfg.validate()
    return cfg


def _signature_payload(
    cfg: CampaignConfig,
    *,
    split_path: str,
    ordinary_path: str,
    parent_state: str,
    eval_pack_path: str,
) -> dict:
    pack = conversion_gate.load_pack(eval_pack_path)
    return {
        "schema": "defended-conversion-sft-campaign/1",
        "config": asdict(cfg),
        "split_path": str(Path(split_path)),
        "split_file_sha256": _file_sha256(split_path),
        "ordinary_corpus_path": str(Path(ordinary_path)),
        "ordinary_corpus_sha256": _file_sha256(ordinary_path),
        # State URIs are not secrets, but a hash is sufficient to bind resume
        # and keeps reports focused on lineage identity rather than provider IDs.
        "parent_state_sha256": hashlib.sha256(
            parent_state.encode("utf-8")
        ).hexdigest(),
        "evaluation_pack_sha256": pack["positions_sha256"],
        "evaluation_pack_file_sha256": _file_sha256(eval_pack_path),
    }


def _signature(payload: dict) -> str:
    return data.content_hash(payload)


def _file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _stage_digest(record: dict) -> str:
    """Hash a persisted evaluation result without hashing its own digest."""
    body = {key: value for key, value in record.items() if key != "result_sha256"}
    return data.content_hash(sanitize_json(body))


def _begin_stage(
    state: dict,
    key: str,
    identity: dict,
) -> dict:
    """Create or validate a durable stage intent before any scoring work."""
    existing = state.get(key)
    if existing is None:
        existing = {
            "schema": STAGE_SCHEMA,
            "status": "running",
            "identity": identity,
        }
        state[key] = existing
        state["phase"] = key
        campaign_resume.save_state(str(STATE_PATH), state)
        return existing
    if existing.get("schema") != STAGE_SCHEMA:
        raise CampaignError(
            f"{key} has legacy/unsealed state; refusing to overwrite evidence"
        )
    if existing.get("identity") != identity:
        raise CampaignError(
            f"{key} identity differs from its preregistered durable intent"
        )
    status = existing.get("status")
    if status not in {"running", "complete"}:
        raise CampaignError(f"{key} has invalid durable status {status!r}")
    if status == "complete":
        expected = existing.get("result_sha256")
        actual = _stage_digest(existing)
        if not expected or actual != expected:
            raise CampaignError(
                f"{key} sealed result hash is missing or corrupt"
            )
    return existing


def _seal_stage(
    state: dict,
    key: str,
    identity: dict,
    payload: dict,
) -> dict:
    """Atomically replace a running intent with immutable, hashed evidence."""
    record = sanitize_json({
        "schema": STAGE_SCHEMA,
        "status": "complete",
        "identity": identity,
        **payload,
    })
    record["result_sha256"] = _stage_digest(record)
    state[key] = record
    state["phase"] = key
    campaign_resume.save_state(str(STATE_PATH), state)
    return record


def _campaign_paths(signature: str) -> dict[str, Path]:
    tag = signature[:16]
    return {
        "slice": ART / f"defended_conversion_{tag}_slice.jsonl",
        "slice_meta": ART / f"defended_conversion_{tag}_slice.meta.json",
        "control": ART / f"defended_conversion_{tag}_control.jsonl",
        "treatment": ART / f"defended_conversion_{tag}_treatment.jsonl",
        "corpus_meta": ART / f"defended_conversion_{tag}_corpora.meta.json",
    }


def _pin_eval_pack(path: str | os.PathLike[str]) -> tuple[str, str]:
    pack = conversion_gate.load_pack(path)
    pack_sha = pack["positions_sha256"]
    file_sha = _file_sha256(path)
    target = PINNED_PACK_DIR / f"live_conversion_{pack_sha}_{file_sha}.json"
    PINNED_PACK_DIR.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        tmp = target.with_suffix(".json.tmp")
        tmp.write_bytes(Path(path).read_bytes())
        os.replace(tmp, target)
    pinned = conversion_gate.load_pack(target)
    if pinned["positions_sha256"] != pack_sha:
        raise CampaignError("pinned evaluation pack hash changed during copy")
    return str(target), pack_sha


def _verify_file(path: str | os.PathLike[str], expected: str, label: str) -> None:
    if not Path(path).is_file():
        raise CampaignError(f"{label} is missing: {path}")
    actual = _file_sha256(path)
    if actual != expected:
        raise CampaignError(
            f"{label} content changed: {actual} != registered {expected}"
        )


def _assert_serving_default(state: dict) -> None:
    expected = state.get("default_before")
    if not expected:
        raise CampaignError(
            "campaign requires an existing pinned serving default; an empty "
            "registry would let the first trained checkpoint auto-promote"
        )
    actual = checkpoints.get_default_id()
    if actual != expected:
        raise CampaignError(
            f"serving default changed during campaign ({expected!r} -> "
            f"{actual!r}); refusing further training/evaluation"
        )
    if checkpoints.get_checkpoint(expected) is None:
        raise CampaignError("pinned serving default no longer resolves")


def conversion_deltas(control: dict, treatment: dict) -> dict:
    c = control["target"]["headline"]
    t = treatment["target"]["headline"]
    return {
        key: round(float(t[key]) - float(c[key]), 6)
        for key in (
            "advantage_held_rate",
            "mean_advantage_retention",
            "severe_blunder_avoidance_rate",
            "stockfish_best_top1_rate",
        )
    }


def conversion_separates(control: dict, treatment: dict) -> tuple[bool, dict]:
    """Pre-registered primary gate before any general-play benchmark.

    At least two conversion rates must improve by 10 percentage points (or
    retention by 0.05), and no conversion axis may regress by more than 5
    points.  Static move score is not an Elo claim; this only authorizes the
    next, game-level gate.
    """
    deltas = conversion_deltas(control, treatment)
    wins = [
        key for key, threshold in (
            ("advantage_held_rate", 0.10),
            ("mean_advantage_retention", 0.05),
            ("severe_blunder_avoidance_rate", 0.10),
            ("stockfish_best_top1_rate", 0.10),
        )
        if deltas[key] >= threshold
    ]
    regressions = [key for key, value in deltas.items() if value < -0.05]
    result = {
        "pass": len(wins) >= 2 and not regressions,
        "deltas": deltas,
        "winning_axes": wins,
        "regressing_axes": regressions,
        "rule": (
            "at least two axes beyond preregistered improvement thresholds "
            "(rates +0.10, retention +0.05), with no axis below -0.05"
        ),
        "interpretation": (
            "authorizes shipped-policy game evaluation only; does not establish Elo"
        ),
    }
    return result["pass"], result


def wide_bench_deltas(control: dict, treatment: dict) -> dict:
    c = control["greedy"]
    t = treatment["greedy"]
    return {
        key: round(float(t[key]) - float(c[key]), 6)
        for key in (
            "completion_rate",
            "match_score",
            "blunder_rate",
            "severe_blunder_rate",
        )
    }


def wide_bench_separates(
    control: dict, treatment: dict, *, games: int
) -> tuple[bool, dict]:
    """Pre-registered shipped-policy gate before any Elo spending."""
    deltas = wide_bench_deltas(control, treatment)
    noise = ab_stats.cross_arm_threshold(games)
    policy_ok = (
        (control.get("policy") or {}).get("shipped") is True
        and (treatment.get("policy") or {}).get("shipped") is True
    )
    result = {
        "pass": (
            policy_ok
            and deltas["match_score"] >= noise
            and deltas["completion_rate"] >= -noise
            and deltas["blunder_rate"] <= noise
            and deltas["severe_blunder_rate"] <= noise
        ),
        "deltas": deltas,
        "cross_arm_two_se_band": noise,
        "policy_parity": policy_ok,
        "rule": (
            "shipped-policy stamps required; match-score delta must exceed the "
            "two-independent-arm 2-SE band, with no beyond-band completion or "
            "blunder regression"
        ),
    }
    return result["pass"], result


def _write_verdict(results: dict) -> None:
    recommendation = results["recommendation"]
    gate = results.get("conversion_gate") or {}
    bench = results.get("wide_bench") or {}
    elo = results.get("elo") or {}
    corpus = results.get("corpus") or {}
    supply = (results.get("slice") or {}).get("data_diversity") or {}
    dose = corpus.get("treatment_diversity") or {}
    lines = [
        "# Defended conversion SFT verdict",
        "",
        f"**Verdict: {results['verdict']}**",
        "",
        recommendation,
        "",
        "This was a supervised continuation experiment, not RL and not runtime "
        "search. The serving default was never changed.",
        "",
        "## Preregistered treatment",
        "",
        f"- Rows per arm: {corpus.get('total_rows_per_arm', 'n/a')}",
        f"- Defended rows: {corpus.get('changed_slots', 'n/a')} "
        f"({corpus.get('treatment_fraction', 0):.1%})",
        f"- Token gap: {corpus.get('token_gap', 'n/a')} "
        f"({corpus.get('relative_token_gap', 0):.3%})",
        f"- Slice supply seeds / supervised positions: "
        f"{supply.get('source_seeds', 'n/a')} / "
        f"{supply.get('supervised_positions', 'n/a')}",
        f"- Actual-dose seeds / distinct positions: "
        f"{dose.get('source_seeds', 'n/a')} / "
        f"{corpus.get('distinct_treatment_rows', 'n/a')}",
        f"- Actual-dose phases: {json.dumps(dose.get('phase', {}), sort_keys=True)}",
        f"- Opponent clusters: "
        f"{json.dumps(dose.get('opponent_cluster', {}), sort_keys=True)}",
        f"- Advantage buckets: "
        f"{json.dumps(dose.get('advantage_bucket', {}), sort_keys=True)}",
        f"- Branches: {json.dumps(dose.get('branch', {}), sort_keys=True)}",
        "",
        "## Ordered gates",
        "",
        f"1. Frozen conversion gate: {gate.get('decision', 'not run')}",
        f"2. Shipped-policy wide bench: {bench.get('decision', 'not run')}",
        f"3. Elo ladder: {elo.get('decision', 'not run')}",
        f"- Conversion deltas (treatment minus control): "
        f"{json.dumps(gate.get('deltas', {}), sort_keys=True)}",
        f"- Axes clearing their bar: "
        f"{json.dumps(gate.get('winning_axes', []), sort_keys=True)}",
        f"- Regressing axes: "
        f"{json.dumps(gate.get('regressing_axes', []), sort_keys=True)}",
        "",
        "A better static conversion score was used only to authorize the next "
        "gate. It was never reported as an Elo gain.",
        "",
        f"Serving default unchanged: **{results.get('default_unchanged')}**.",
    ]
    VERDICT_PATH.parent.mkdir(parents=True, exist_ok=True)
    VERDICT_PATH.write_text("\n".join(lines) + "\n")


def _finish(
    state: dict,
    *,
    verdict: str,
    recommendation: str,
    conversion: dict,
    wide: dict | None,
    elo: dict | None,
    default_before: str | None,
    rs: RunStatus,
) -> None:
    default_after = checkpoints.get_default_id()
    results = {
        "schema": "defended-conversion-sft-results/1",
        "verdict": verdict,
        "recommendation": recommendation,
        "config": state["payload"]["config"],
        "slice": state["slice"],
        "corpus": state["corpus"],
        "arms": state["arms"],
        "conversion_gate": conversion,
        "wide_bench": wide or {"decision": "SKIPPED by conversion gate"},
        "elo": elo or {"decision": "SKIPPED by earlier gates"},
        "serving_default_before": default_before,
        "serving_default_after": default_after,
        "default_unchanged": default_before == default_after,
    }
    if not results["default_unchanged"]:
        raise CampaignError(
            "serving default changed during the campaign; refusing to publish "
            "a verdict until the unrelated mutation is investigated"
        )
    write_json_atomic(str(RESULTS_PATH), results)
    _write_verdict(results)
    state.update(status="done", results=str(RESULTS_PATH), verdict=verdict)
    campaign_resume.save_state(str(STATE_PATH), state)
    rs.finish(note=f"{verdict}: {recommendation}")


def _arm_jobs(
    cfg: CampaignConfig,
    parent_state: str,
    signature: str,
    paths: dict[str, Path],
    corpus: dict,
    serving_default: str,
) -> list[train_lanes.TrainJob]:
    tag = signature[:10]
    common_env = (
        ("SFT_INIT_FROM", parent_state),
        ("SFT_BATCH_SIZE", str(cfg.batch_size)),
        ("SFT_LR", str(cfg.learning_rate)),
        ("LORA_RANK", str(cfg.lora_rank)),
        ("SFT_EPOCHS", "1"),
        ("SFT_CHECKPOINT_EVERY", str(cfg.train_checkpoint_every)),
        ("SFT_CHECKPOINT_MAX_SECONDS", "900"),
        ("SFT_BENCH_EVERY", str(cfg.train_checkpoint_every)),
        ("SFT_REQUIRE_EXISTING_DEFAULT", "1"),
        ("SFT_EXPECTED_DEFAULT", serving_default),
    )
    return [
        train_lanes.TrainJob(
            arm="control",
            prefix=f"defconv_{tag}_ctl_",
            steps=cfg.train_steps,
            dataset_path=str(paths["control"]),
            status_path=str(
                ART / f"defended_conversion_{tag}_control_sft_status.json"
            ),
            run_id=f"defended_conversion_{tag}_control_train",
            campaign=CAMPAIGN,
            env=common_env + (
                ("SFT_DATASET_SHA256", corpus["control_sha256"]),
            ),
            label="defended-conversion control",
        ),
        train_lanes.TrainJob(
            arm="treatment",
            prefix=f"defconv_{tag}_trt_",
            steps=cfg.train_steps,
            dataset_path=str(paths["treatment"]),
            status_path=str(
                ART / f"defended_conversion_{tag}_treatment_sft_status.json"
            ),
            run_id=f"defended_conversion_{tag}_treatment_train",
            campaign=CAMPAIGN,
            env=common_env + (
                ("SFT_DATASET_SHA256", corpus["treatment_sha256"]),
            ),
            label="defended-conversion treatment",
        ),
    ]


def _prepare(
    cfg: CampaignConfig,
    *,
    split_path: str,
    ordinary_path: str,
    parent_state: str,
    eval_pack_path: str,
    paths: dict[str, Path],
) -> tuple[dict, dict]:
    slice_meta = data.build_slice(
        split_path,
        eval_pack_path=eval_pack_path,
        out_path=paths["slice"],
        meta_path=paths["slice_meta"],
        config=cfg.build_config(),
    )
    defended_rows = data.read_jsonl(paths["slice"])
    ordinary_rows = data.read_jsonl(ordinary_path)
    pack = conversion_gate.load_pack(eval_pack_path)
    ordinary_exclusion = data.validate_ordinary_corpus(ordinary_rows, pack)
    client = make_service_client().create_training_client_from_state(
        checkpoints.require_state_checkpoint(
            parent_state, "DEFCONV_PARENT_STATE"
        )
    )
    tokenizer = client.get_tokenizer()
    control, treatment, corpus_meta = data.build_token_matched_corpora(
        ordinary_rows,
        defended_rows,
        tokenizer,
        total_rows=cfg.total_rows,
        treatment_rows_count=cfg.treatment_rows,
        seed=cfg.seed,
        max_relative_gap=cfg.token_gap_fraction,
    )
    data.write_jsonl(paths["control"], control)
    data.write_jsonl(paths["treatment"], treatment)
    corpus_meta.update({
        "control_path": str(paths["control"]),
        "treatment_path": str(paths["treatment"]),
        "control_sha256": _file_sha256(paths["control"]),
        "treatment_sha256": _file_sha256(paths["treatment"]),
        "slice_rows_sha256": slice_meta["rows_sha256"],
        "fixed_steps": cfg.train_steps,
        "batch_size": cfg.batch_size,
        "ordinary_exclusion": ordinary_exclusion,
    })
    write_json_atomic(str(paths["corpus_meta"]), corpus_meta)
    return slice_meta, corpus_meta


def _conversion_identity(
    arms: dict,
    eval_pack_path: str,
    signature: str,
) -> dict:
    _policy_config, policy_stamp = conversion_gate.shipped_policy_stamp()
    pack = conversion_gate.load_pack(eval_pack_path)
    tag = signature[:16]
    return {
        "campaign_signature": signature,
        "checkpoint_ids": {
            arm: arms[arm]["checkpoint_id"]
            for arm in ("control", "treatment")
        },
        "sampler_paths": {
            arm: arms[arm]["sampler_path"]
            for arm in ("control", "treatment")
        },
        "evaluation_pack_path": eval_pack_path,
        "evaluation_pack_file_sha256": _file_sha256(eval_pack_path),
        "evaluation_positions_sha256": pack["positions_sha256"],
        "policy": policy_stamp,
        "report_ids": {
            arm: f"defended_conversion_{tag}_{arm}_gate"
            for arm in ("control", "treatment")
        },
    }


def _conversion_report_path(identity: dict, arm: str) -> Path:
    return ART / f"{identity['report_ids'][arm]}.json"


def _validate_conversion_report(
    report: dict,
    *,
    arm: str,
    identity: dict,
) -> None:
    if report.get("schema") != conversion_gate.REPORT_SCHEMA:
        raise CampaignError(f"{arm} conversion report has the wrong schema")
    if (report.get("pack") or {}).get("positions_sha256") != (
        identity["evaluation_positions_sha256"]
    ):
        raise CampaignError(f"{arm} conversion report used a different pack")
    if (report.get("pack") or {}).get("file_sha256") != (
        identity["evaluation_pack_file_sha256"]
    ):
        raise CampaignError(
            f"{arm} conversion report used a different pack file"
        )
    if report.get("policy") != identity["policy"]:
        raise CampaignError(f"{arm} conversion report used a different policy")
    checkpoint = (report.get("target") or {}).get("checkpoint") or {}
    if checkpoint.get("checkpoint_id") != identity["checkpoint_ids"][arm]:
        raise CampaignError(
            f"{arm} conversion report names a different checkpoint"
        )
    if checkpoint.get("sampler_path") != identity["sampler_paths"][arm]:
        raise CampaignError(
            f"{arm} conversion report names a different sampler"
        )


def _score_conversion(
    state: dict,
    arms: dict,
    eval_pack_path: str,
    signature: str,
) -> dict:
    """Score/reuse each conversion arm and seal the gate exactly once."""
    identity = _conversion_identity(arms, eval_pack_path, signature)
    stage = _begin_stage(state, "conversion_gate", identity)
    if stage["status"] == "complete":
        return stage

    reports = stage.setdefault("reports", {})
    report_hashes = stage.setdefault("report_sha256", {})
    for arm, report in list(reports.items()):
        if arm not in {"control", "treatment"}:
            raise CampaignError(f"unknown arm in conversion evidence: {arm}")
        _validate_conversion_report(report, arm=arm, identity=identity)
        if report_hashes.get(arm) != data.content_hash(sanitize_json(report)):
            raise CampaignError(f"{arm} conversion report hash is corrupt")

    for arm in ("control", "treatment"):
        if arm in reports:
            continue
        path = _conversion_report_path(identity, arm)
        if path.is_file():
            try:
                report = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as exc:
                raise CampaignError(
                    f"cannot adopt {arm} conversion report {path}: {exc}"
                ) from exc
        else:
            report = conversion_gate.score_checkpoint(
                arms[arm]["checkpoint_id"],
                pack_path=eval_pack_path,
                out_path=path,
            )
        _validate_conversion_report(report, arm=arm, identity=identity)
        reports[arm] = sanitize_json(report)
        report_hashes[arm] = data.content_hash(reports[arm])
        stage["reports"] = reports
        stage["report_sha256"] = report_hashes
        campaign_resume.save_state(str(STATE_PATH), state)

    passed, decision = conversion_separates(
        reports["control"], reports["treatment"]
    )
    return _seal_stage(
        state,
        "conversion_gate",
        identity,
        {
            "decision": "PASS" if passed else "FAIL",
            **decision,
            "reports": reports,
            "report_sha256": report_hashes,
        },
    )


def _wide_plan(
    cfg: CampaignConfig,
    arms: dict,
    signature: str,
) -> tuple[list[bench_lanes.BenchJob], dict]:
    shipped = engine_policy.shipped_config()
    if not shipped.always_score or shipped.search or shipped.ensemble:
        raise CampaignError(
            "defended conversion campaign requires the one-model shipped "
            "always-score policy without runtime search/ensemble"
        )
    key = "wide_bench_argmax_ovar" if shipped.opening_variance else "wide_bench_argmax"
    env = (
        ("WIDE_BENCH_ARGMAX", "1"),
        ("WIDE_BENCH_OPENING_VARIANCE", "1" if shipped.opening_variance else "0"),
        ("WIDE_BENCH_SKIP_SAMPLED", "1"),
    )
    if shipped.opening_variance:
        policy_label = "argmax-legal on every move (always-score) + opening variance"
    else:
        policy_label = "argmax-legal on every move (always-score)"
    policy_stamp = engine_policy.bench_policy_stamp(
        shipped,
        policy_label,
        shipped=shipped,
        notes=[],
    )
    tag = signature[:16]
    report_paths = {
        arm: str(ART / f"defended_conversion_{tag}_{arm}_wide.json")
        for arm in ("control", "treatment")
    }
    jobs = [
        bench_lanes.BenchJob(
            checkpoint_id=arms[arm]["checkpoint_id"],
            sampler_path=arms[arm]["sampler_path"],
            key=key,
            games=cfg.wide_bench_games,
            env=env + (
                ("WIDE_BENCH_RESULT_PATH", report_paths[arm]),
            ),
            label=f"defended-conversion {arm}",
            campaign=CAMPAIGN,
        )
        for arm in ("control", "treatment")
    ]
    identity = {
        "campaign_signature": signature,
        "checkpoint_ids": {
            arm: arms[arm]["checkpoint_id"]
            for arm in ("control", "treatment")
        },
        "sampler_paths": {
            arm: arms[arm]["sampler_path"]
            for arm in ("control", "treatment")
        },
        "policy": policy_stamp,
        "games": cfg.wide_bench_games,
        "registry_key": key,
        "bench_run_ids": {
            arm: jobs[index].run_id
            for index, arm in enumerate(("control", "treatment"))
        },
        "report_paths": report_paths,
        "env": dict(env),
    }
    return jobs, identity


def _validate_wide_report(
    report: dict,
    *,
    arm: str,
    identity: dict,
) -> None:
    if report.get("checkpoint_id") != identity["checkpoint_ids"][arm]:
        raise CampaignError(f"{arm} wide bench names a different checkpoint")
    if report.get("sampler_path") != identity["sampler_paths"][arm]:
        raise CampaignError(f"{arm} wide bench names a different sampler")
    if report.get("games") != identity["games"]:
        raise CampaignError(f"{arm} wide bench used a different game budget")
    if report.get("source") != identity["registry_key"]:
        raise CampaignError(f"{arm} wide bench used a different instrument")
    if report.get("policy") != identity["policy"]:
        raise CampaignError(f"{arm} wide bench used a different policy")


def _run_wide(
    cfg: CampaignConfig,
    state: dict,
    arms: dict,
    rs: RunStatus,
    signature: str,
) -> dict:
    jobs, identity = _wide_plan(cfg, arms, signature)
    stage = _begin_stage(state, "wide_bench", identity)
    if stage["status"] == "complete":
        return stage

    reports = stage.setdefault("reports", {})
    report_hashes = stage.setdefault("report_sha256", {})
    for arm, report in list(reports.items()):
        if arm not in {"control", "treatment"}:
            raise CampaignError(f"unknown arm in wide-bench evidence: {arm}")
        _validate_wide_report(report, arm=arm, identity=identity)
        if report_hashes.get(arm) != data.content_hash(sanitize_json(report)):
            raise CampaignError(f"{arm} wide-bench report hash is corrupt")

    arm_by_checkpoint = {
        identity["checkpoint_ids"][arm]: arm
        for arm in ("control", "treatment")
    }

    def adopt_result(job: bench_lanes.BenchJob) -> dict | None:
        arm = arm_by_checkpoint[job.checkpoint_id]
        path = Path(identity["report_paths"][arm])
        if not path.is_file():
            return None
        try:
            report = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise CampaignError(
                f"cannot adopt {arm} wide-bench report {path}: {exc}"
            ) from exc
        _validate_wide_report(report, arm=arm, identity=identity)
        return report

    pending = [
        job
        for job in jobs
        if arm_by_checkpoint[job.checkpoint_id] not in reports
    ]
    if pending:
        landed = bench_lanes.run_benches(
            pending,
            rs=rs,
            adopt_fn=adopt_result,
        )
        for job in pending:
            arm = arm_by_checkpoint[job.checkpoint_id]
            report = landed[(job.checkpoint_id, job.key)]
            _validate_wide_report(report, arm=arm, identity=identity)
            reports[arm] = sanitize_json(report)
            report_hashes[arm] = data.content_hash(reports[arm])
            stage["reports"] = reports
            stage["report_sha256"] = report_hashes
            campaign_resume.save_state(str(STATE_PATH), state)

    passed, decision = wide_bench_separates(
        reports["control"], reports["treatment"], games=cfg.wide_bench_games
    )
    return _seal_stage(
        state,
        "wide_bench",
        identity,
        {
            "decision": "PASS" if passed else "FAIL",
            **decision,
            "reports": reports,
            "report_sha256": report_hashes,
        },
    )


def _elo_plan(
    cfg: CampaignConfig,
    arms: dict,
    signature: str,
) -> tuple[list[elo_lanes.EloJob], dict]:
    policy = elo_ladder.shipped_policy_label_for_stage("sft")
    tag = signature[:10]
    run_ids = {
        arm: f"defended_conversion_{tag}_{arm}_elo"
        for arm in ("control", "treatment")
    }
    tag = signature[:16]
    report_paths = {
        arm: str(ART / f"defended_conversion_{tag}_{arm}_elo.json")
        for arm in ("control", "treatment")
    }
    jobs = [
        elo_lanes.EloJob(
            sampler_path=arms[arm]["sampler_path"],
            run_id=run_ids[arm],
            levels=cfg.elo_levels,
            games=cfg.elo_games,
            checkpoint_id=arms[arm]["checkpoint_id"],
            policy=policy,
            env=(("ELO_RESULT_PATH", report_paths[arm]),),
            label=f"defended-conversion {arm}",
            campaign=CAMPAIGN,
        )
        for arm in ("control", "treatment")
    ]
    identity = {
        "campaign_signature": signature,
        "checkpoint_ids": {
            arm: arms[arm]["checkpoint_id"]
            for arm in ("control", "treatment")
        },
        "sampler_paths": {
            arm: arms[arm]["sampler_path"]
            for arm in ("control", "treatment")
        },
        "policy": policy,
        "levels": cfg.elo_levels,
        "games_per_rung": cfg.elo_games,
        "elo_run_ids": run_ids,
        "report_paths": report_paths,
    }
    return jobs, identity


def _validate_elo_report(
    report: dict,
    *,
    arm: str,
    identity: dict,
) -> None:
    if report.get("checkpoint_id") != identity["checkpoint_ids"][arm]:
        raise CampaignError(f"{arm} Elo report names a different checkpoint")
    if report.get("sampler_path") != identity["sampler_paths"][arm]:
        raise CampaignError(f"{arm} Elo report names a different sampler")
    if report.get("policy") != identity["policy"]:
        raise CampaignError(f"{arm} Elo report used a different policy")
    levels = report.get("levels") or []
    skipped = report.get("skipped_levels") or []
    covered = (
        [row.get("opponent") or str(row["opponent_elo"]) for row in levels]
        + [row.get("rung_key") or str(row["opponent_elo"]) for row in skipped]
    )
    requested = [
        token.strip()
        for token in identity["levels"].split(",")
        if token.strip()
    ]
    if sorted(covered) != sorted(requested):
        raise CampaignError(f"{arm} Elo report used different ladder rungs")
    if any(row.get("games") != identity["games_per_rung"] for row in levels):
        raise CampaignError(f"{arm} Elo report used a different game budget")


def _run_elo(
    cfg: CampaignConfig,
    state: dict,
    arms: dict,
    rs: RunStatus,
    signature: str,
) -> dict:
    jobs, identity = _elo_plan(cfg, arms, signature)
    stage = _begin_stage(state, "elo", identity)
    if stage["status"] == "complete":
        return stage

    reports = stage.setdefault("reports", {})
    report_hashes = stage.setdefault("report_sha256", {})
    for arm, report in list(reports.items()):
        if arm not in {"control", "treatment"}:
            raise CampaignError(f"unknown arm in Elo evidence: {arm}")
        _validate_elo_report(report, arm=arm, identity=identity)
        if report_hashes.get(arm) != data.content_hash(sanitize_json(report)):
            raise CampaignError(f"{arm} Elo report hash is corrupt")

    arm_by_run = {
        identity["elo_run_ids"][arm]: arm
        for arm in ("control", "treatment")
    }

    def adopt_result(job: elo_lanes.EloJob) -> dict | None:
        arm = arm_by_run[job.run_id]
        path = Path(identity["report_paths"][arm])
        if not path.is_file():
            return None
        try:
            report = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise CampaignError(
                f"cannot adopt {arm} Elo report {path}: {exc}"
            ) from exc
        _validate_elo_report(report, arm=arm, identity=identity)
        return report

    pending = [
        job
        for job in jobs
        if arm_by_run[job.run_id] not in reports
    ]
    if pending:
        landed = elo_lanes.run_ladders(
            pending,
            rs=rs,
            adopt_fn=adopt_result,
        )
        for job in pending:
            arm = arm_by_run[job.run_id]
            report = landed[job.run_id]
            _validate_elo_report(report, arm=arm, identity=identity)
            reports[arm] = sanitize_json(report)
            report_hashes[arm] = data.content_hash(reports[arm])
            stage["reports"] = reports
            stage["report_sha256"] = report_hashes
            campaign_resume.save_state(str(STATE_PATH), state)

    comparison = elo_lanes.compare_arms(reports, control="control")
    verdict = (comparison.get("comparison") or {}).get("treatment") or {}
    return _seal_stage(
        state,
        "elo",
        identity,
        {
            "decision": verdict.get("verdict", "unknown"),
            "reports": reports,
            "report_sha256": report_hashes,
            "comparison": comparison,
        },
    )


def main() -> int:
    cfg = config_from_env()
    split_path = os.environ.get("DEFCONV_TRAIN_SPLIT", "").strip()
    ordinary_path = os.environ.get("DEFCONV_ORDINARY_CORPUS", "").strip()
    parent_state = os.environ.get("DEFCONV_PARENT_STATE", "").strip()
    missing = [
        name for name, value in (
            ("DEFCONV_TRAIN_SPLIT", split_path),
            ("DEFCONV_ORDINARY_CORPUS", ordinary_path),
            ("DEFCONV_PARENT_STATE", parent_state),
        )
        if not value
    ]
    if missing:
        raise CampaignError(
            "missing required explicit campaign input(s): "
            + ", ".join(missing)
            + ". No fallback to the frozen evaluation pack or generic "
            "conversion corpus is permitted."
        )
    for label, path in (
        ("training split", split_path),
        ("ordinary corpus", ordinary_path),
    ):
        if not Path(path).is_file():
            raise CampaignError(f"{label} does not exist: {path}")

    state = campaign_resume.load_state(str(STATE_PATH))
    if state:
        eval_pack_path = state.get("pinned_eval_pack", "")
        if not eval_pack_path:
            raise CampaignError("campaign state lacks its immutable evaluation pack")
        payload = _signature_payload(
            cfg,
            split_path=split_path,
            ordinary_path=ordinary_path,
            parent_state=parent_state,
            eval_pack_path=eval_pack_path,
        )
        signature = _signature(payload)
        if state.get("signature") != signature:
            raise CampaignError(
                "existing campaign signature differs from current inputs/config; "
                "refusing a post-registration mutation"
            )
        if state.get("status") == "done":
            if checkpoints.get_default_id() != state.get("default_before"):
                raise CampaignError(
                    "finished campaign is intact, but the serving default has "
                    "changed since its verdict; not rewriting historical results"
                )
            print(f"Defended-conversion campaign already finished: {state.get('verdict')}")
            return 0
    else:
        arm = os.environ.get("LANE_ARM_FILE", "").strip()
        if not arm or not Path(arm).is_file():
            raise CampaignError(
                "fresh campaign is disarmed; launch it through an existing "
                ".arm-lane-* file and the Lane Runner workflow"
            )
        # Validate the expensive experiment's non-provider source boundary
        # before creating durable in-progress state. A malformed/contaminated
        # split can then be corrected and re-armed without deleting a campaign.
        if checkpoints.get_default_id() is None:
            raise CampaignError(
                "fresh campaign requires an existing pinned serving default; "
                "refusing implicit first-checkpoint promotion"
            )
        eval_pack_path, _pack_sha = _pin_eval_pack(
            conversion_gate.DEFAULT_PACK_PATH
        )
        data.load_training_split(
            split_path,
            eval_pack_path=eval_pack_path,
            config=cfg.build_config(),
        )
        payload = _signature_payload(
            cfg,
            split_path=split_path,
            ordinary_path=ordinary_path,
            parent_state=parent_state,
            eval_pack_path=eval_pack_path,
        )
        signature = _signature(payload)
        state = {
            "schema": "defended-conversion-sft-campaign/1",
            "status": "in_progress",
            "signature": signature,
            "payload": payload,
            "default_before": checkpoints.get_default_id(),
            "pinned_eval_pack": eval_pack_path,
        }
        campaign_resume.save_state(str(STATE_PATH), state)

    paths = _campaign_paths(signature)
    _verify_file(
        state["pinned_eval_pack"],
        state["payload"]["evaluation_pack_file_sha256"],
        "pinned evaluation pack",
    )
    pinned = conversion_gate.load_pack(state["pinned_eval_pack"])
    if pinned["positions_sha256"] != state["payload"]["evaluation_pack_sha256"]:
        raise CampaignError("immutable evaluation pack no longer matches campaign")
    _assert_serving_default(state)
    rs = RunStatus(
        RUN_ID,
        "sft-ab",
        total_steps=cfg.train_steps * 2,
        phase="preflight",
        campaign=CAMPAIGN,
    )
    try:
        if "slice" not in state or "corpus" not in state:
            slice_meta, corpus_meta = _prepare(
                cfg,
                split_path=split_path,
                ordinary_path=ordinary_path,
                parent_state=parent_state,
                eval_pack_path=state["pinned_eval_pack"],
                paths=paths,
            )
            state["slice"] = slice_meta
            state["corpus"] = corpus_meta
            campaign_resume.save_state(str(STATE_PATH), state)

        if "arms" not in state:
            _assert_serving_default(state)
            _verify_file(
                state["corpus"]["control_path"],
                state["corpus"]["control_sha256"],
                "control corpus",
            )
            _verify_file(
                state["corpus"]["treatment_path"],
                state["corpus"]["treatment_sha256"],
                "treatment corpus",
            )
            rs.update(phase="train_control_then_treatment", force=True)
            # The provider has demonstrated only one reliable training lane at
            # a time for this base.  Serial is intentional, not a missed speedup.
            trained = train_lanes.run_trainings(
                _arm_jobs(
                    cfg,
                    parent_state,
                    signature,
                    paths,
                    state["corpus"],
                    state["default_before"],
                ),
                lanes=1,
                rs=rs,
            )
            state["arms"] = {
                arm: {
                    "checkpoint_id": trained[arm]["checkpoint_id"],
                    "sampler_path": trained[arm]["sampler_path"],
                }
                for arm in ("control", "treatment")
            }
            for arm in ("control", "treatment"):
                checkpoints.merge_metrics(
                    state["arms"][arm]["checkpoint_id"],
                    {
                        "defended_conversion_sft": {
                            "arm": arm,
                            "campaign_signature": signature,
                            "fixed_steps": cfg.train_steps,
                            "dose": state["corpus"]["treatment_fraction"]
                            if arm == "treatment" else 0.0,
                        }
                    },
                )
            campaign_resume.save_state(str(STATE_PATH), state)

        rs.update(phase="conversion_gate", force=True)
        _assert_serving_default(state)
        conversion = _score_conversion(
            state,
            state["arms"],
            state["pinned_eval_pack"],
            signature,
        )
        if not conversion["pass"]:
            _finish(
                state,
                verdict="CLOSE",
                recommendation=(
                    "The defended-continuation treatment did not separate from "
                    "the token-matched control on the frozen conversion gate. "
                    "Do not scale and do not spend a wide bench or Elo ladder."
                ),
                conversion=conversion,
                wide=None,
                elo=None,
                default_before=state["default_before"],
                rs=rs,
            )
            return 0

        rs.update(phase="shipped_policy_wide_bench", force=True)
        _assert_serving_default(state)
        wide = _run_wide(cfg, state, state["arms"], rs, signature)
        if not wide["pass"]:
            _finish(
                state,
                verdict="CLOSE",
                recommendation=(
                    "The treatment passed the static conversion gate but did "
                    "not beat the control beyond the shipped-policy wide-bench "
                    "noise band. Do not scale and do not infer Elo."
                ),
                conversion=conversion,
                wide=wide,
                elo=None,
                default_before=state["default_before"],
                rs=rs,
            )
            return 0

        rs.update(phase="elo_ladder", force=True)
        _assert_serving_default(state)
        elo = _run_elo(cfg, state, state["arms"], rs, signature)
        treatment = (
            (elo.get("comparison") or {}).get("comparison") or {}
        ).get("treatment") or {}
        if treatment.get("verdict") == "WIN":
            verdict = "SCALE"
            recommendation = (
                "The treatment separated on conversion, shipped-policy games, "
                "and the Elo ladder with non-overlapping intervals. Scale the "
                "data mechanism in a separately preregistered run; do not "
                "change the serving default automatically."
            )
        else:
            verdict = "CLOSE"
            recommendation = (
                "The earlier gates separated, but the Elo comparison did not "
                "corroborate a strength gain. Close this dose and leave serving "
                "unchanged."
            )
        _finish(
            state,
            verdict=verdict,
            recommendation=recommendation,
            conversion=conversion,
            wide=wide,
            elo=elo,
            default_before=state["default_before"],
            rs=rs,
        )
        return 0
    except BaseException as exc:
        rs.fail(str(exc))
        raise


if __name__ == "__main__":
    raise SystemExit(main())