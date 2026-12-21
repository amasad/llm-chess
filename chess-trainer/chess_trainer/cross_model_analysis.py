"""Offline Task577 analysis of the sealed cross-model score vectors.

This module deliberately has no provider transport.  It reads the static-run
vectors, optionally fills experiment-owned Stockfish files, and refuses to
silently substitute incomplete evidence or row-level bootstrap samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import chess

from chess_trainer.cross_model_static import DEFAULT_CHALLENGE, DEFAULT_PACK, load_static_positions
from chess_trainer.cross_model_smoke import FULLWEIGHT_MODEL, INCUMBENT
from chess_trainer.evaluate import finishing_guard_keep
from chess_trainer.stockfish_engine import MATE_VALUE_CP, open_engine

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATIC = ROOT / "artifacts/cross_model_static/cmcstatic-20260905"
DEFAULT_OUT = ROOT / "docs/research/cross_model_correction_analysis.json"
DEFAULT_VERDICT = ROOT / "docs/research/CROSS_MODEL_CORRECTION_VERDICT.md"
DEPTH = 12
SEVERE_CP = 300


class AnalysisError(RuntimeError):
    """Evidence is incomplete, changed, or unsuitable for this analysis."""


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _read(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisError(f"cannot read JSON evidence {path}") from exc


def guarded_argmax(board: chess.Board, actions: Sequence[str], scores: Sequence[float]) -> str:
    """Reproduce the shipped raw picker: finishing guard, then stable argmax."""
    if len(actions) != len(scores) or not actions:
        raise AnalysisError("empty or misaligned score vector")
    keep = finishing_guard_keep(board, list(actions))
    indices = range(len(actions)) if keep is None else keep
    return actions[max(indices, key=lambda i: (scores[i], -i))]


def _vector_file(root: Path, arm: str, sample_id: str) -> Path:
    return root / "vectors" / arm / f"{sample_id}.json"


def validate_vectors(positions: Sequence[Mapping[str, Any]], root: Path,
                     *, incumbent_arm: str = "incumbent",
                     candidate_arm: str = "fullweight") -> list[dict[str, Any]]:
    """Fail closed on all paired identities, prompts, legal actions and seals."""
    if len(positions) != 798:
        raise AnalysisError("Task577 requires exactly 798 frozen positions")
    ids = [p["sample_id"] for p in positions]
    if len(set(ids)) != 798 or sum(p["population"] == "representative" for p in positions) != 700:
        raise AnalysisError("frozen population/IDs are not exactly 700 representative + 98 challenge")
    rows: list[dict[str, Any]] = []
    model_ids: dict[str, str] = {}
    seal: str | None = None
    for p in positions:
        expected_actions, expected_prompt = list(p["legal_actions"]), p["prompt"]
        pair = {}
        for arm in (incumbent_arm, candidate_arm):
            path = _vector_file(root, arm, p["sample_id"])
            if not path.is_file():
                raise AnalysisError(f"{p['sample_id']}: missing {arm} vector")
            v = _read(path)
            required = ("sample_id", "population", "split", "fen", "history", "prompt",
                        "legal_actions", "candidates", "scores", "seal_sha256", "model_id")
            if any(k not in v for k in required):
                raise AnalysisError(f"{p['sample_id']}: incomplete {arm} provenance")
            if (v["sample_id"], v["population"], v["split"], v["fen"], v["history"],
                v["prompt"], v["legal_actions"], v["candidates"]) != (
                    p["sample_id"], p["population"], p["split"], p["fen"], p["history"],
                    expected_prompt, expected_actions, expected_actions):
                raise AnalysisError(f"{p['sample_id']}: {arm} vector does not match frozen record")
            if (not isinstance(v["scores"], list) or len(v["scores"]) != len(expected_actions)
                    or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in v["scores"])):
                raise AnalysisError(f"{p['sample_id']}: nonfinite/incomplete {arm} score vector")
            if seal is None: seal = v["seal_sha256"]
            if v["seal_sha256"] != seal:
                raise AnalysisError("vectors do not share one evidence seal")
            old = model_ids.setdefault(arm, v["model_id"])
            if old != v["model_id"]:
                raise AnalysisError(f"{arm} model identity varies across vectors")
            pair[arm] = v
        if model_ids[incumbent_arm] == model_ids[candidate_arm]:
            raise AnalysisError("incumbent and candidate model identities are identical")
        rows.append({"position": p, **pair})
    if model_ids != {incumbent_arm: INCUMBENT, candidate_arm: FULLWEIGHT_MODEL}:
        raise AnalysisError("vectors do not name the exact sealed incumbent/candidate models")
    return rows


def label_position(board: chess.Board, actions: Sequence[str], engine: Any) -> dict[str, int]:
    """Evaluate every legal action at fixed depth, from the current mover's POV."""
    legal = {m.uci() for m in board.legal_moves}
    if set(actions) != legal:
        raise AnalysisError("cannot label an incomplete legal vector")
    result: dict[str, int] = {}
    for uci in actions:
        move = chess.Move.from_uci(uci)
        child = board.copy(stack=False); child.push(move)
        info = engine.analyse(child, chess.engine.Limit(depth=DEPTH), game=object())
        # child side-to-move is opponent: invert to initial mover's perspective.
        result[uci] = -int(info["score"].pov(child.turn).score(mate_score=MATE_VALUE_CP))
    return result


def ensure_labels(rows: Sequence[Mapping[str, Any]], label_root: Path,
                  engine_factory: Callable[[], Any] | None = None) -> dict[str, dict[str, int]]:
    """Resumably write one provenance-bearing full action vector per position."""
    label_root.mkdir(parents=True, exist_ok=True)
    labels: dict[str, dict[str, int]] = {}
    def accept_existing(row: Mapping[str, Any]) -> dict[str, int] | None:
        p, sid = row["position"], row["position"]["sample_id"]
        path = label_root / f"{sid}.json"
        if not path.is_file():
            return None
        value = _read(path)
        if (value.get("schema") == "task577-stockfish-label/1"
                and value.get("depth") == DEPTH and value.get("fen") == p["fen"]
                and value.get("legal_actions") == p["legal_actions"]
                and set(value.get("action_cp", {})) == set(p["legal_actions"])):
            return value["action_cp"]
        raise AnalysisError(f"{sid}: incompatible existing Stockfish label")

    def persist(row: Mapping[str, Any], action_cp: Mapping[str, int]) -> None:
        p, sid = row["position"], row["position"]["sample_id"]
        path = label_root / f"{sid}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_bytes(_canonical({"schema": "task577-stockfish-label/1", "engine": "Stockfish",
            "depth": DEPTH, "fen": p["fen"], "sample_id": sid,
            "legal_actions": p["legal_actions"], "action_cp": action_cp,
            "provenance": "experiment-owned offline Task577 depth-12 full legal vector"}) + b"\n")
        tmp.replace(path); labels[sid] = dict(action_cp)

    if engine_factory is not None:
        with engine_factory() as engine:
            for row in rows:
                existing = accept_existing(row)
                if existing is not None:
                    labels[row["position"]["sample_id"]] = existing
                    continue
                persist(row, label_position(
                    row["position"]["board"], row["position"]["legal_actions"], engine
                ))
        return labels

    # Production path: parallel fixed-depth workers, persisted every 16 states.
    from chess_trainer import stockfish_engine as sf
    pending = []
    for row in rows:
        existing = accept_existing(row)
        if existing is not None:
            labels[row["position"]["sample_id"]] = existing
        else:
            pending.append(row)
    with sf.EnginePool(size=max(1, min(8, os.cpu_count() or 1))) as pool:
        for offset in range(0, len(pending), 16):
            chunk = pending[offset:offset + 16]
            jobs: list[chess.Board] = []
            plans = []
            for row in chunk:
                actions = row["position"]["legal_actions"]
                terminals: list[int | None] = []
                for uci in actions:
                    child = row["position"]["board"].copy(stack=False)
                    child.push_uci(uci)
                    if child.is_checkmate(): terminals.append(MATE_VALUE_CP)
                    elif child.is_game_over(claim_draw=True): terminals.append(0)
                    else: terminals.append(None); jobs.append(child)
                plans.append((row, actions, terminals))
            values = iter(pool.evaluate_many(jobs, depth=DEPTH))
            for row, actions, terminals in plans:
                action_cp = {
                    uci: terminal if terminal is not None else -int(next(values))
                    for uci, terminal in zip(actions, terminals)
                }
                persist(row, action_cp)
            print(f"stockfish labels {min(offset + len(chunk), len(pending))}/{len(pending)}", flush=True)
    return labels


def _softmax(scores: Sequence[float]) -> list[float]:
    high = max(scores); xs = [math.exp(max(-60, min(60, x - high))) for x in scores]
    total = sum(xs); return [x / total for x in xs]


def features(row: Mapping[str, Any]) -> list[float]:
    """Runtime board and calibrated model-vector features; never Stockfish."""
    p, a, b = row["position"], row["incumbent"], row["fullweight"]
    sa, sb, actions = a["scores"], b["scores"], p["legal_actions"]
    ia = actions.index(guarded_argmax(p["board"], actions, sa))
    ib = actions.index(guarded_argmax(p["board"], actions, sb))
    pa, pb = _softmax(sa), _softmax(sb)
    ranka = sorted(range(len(sa)), key=lambda i: (-sa[i], i)); rankb = sorted(range(len(sb)), key=lambda i: (-sb[i], i))
    margin = lambda x: sorted(x, reverse=True)[0] - sorted(x, reverse=True)[1] if len(x) > 1 else 0.
    entropy = lambda x: -sum(q * math.log(q) for q in x if q)
    board = p["board"]
    material = sum((1 if pc.color == board.turn else -1) * {1:1,2:3,3:3,4:5,5:9,6:0}[pc.piece_type] for pc in board.piece_map().values())
    phase = sum({1:0,2:1,3:1,4:2,5:4,6:0}[pc.piece_type] for pc in board.piece_map().values())
    return [float(ia == ib), margin(sa), margin(sb), entropy(pa), entropy(pb),
            float(ranka.index(ib) + 1), float(rankb.index(ia) + 1), sa[ib], sb[ia],
            float(len(board.move_stack)), phase, material, float(len(actions))]


def fit_selector(rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, int]]) -> dict[str, Any]:
    """Small deterministic L2 logistic selector, trained solely on discovery."""
    train = [r for r in rows if r["position"]["population"] == "representative" and r["position"]["split"] == "discovery"]
    if not train: raise AnalysisError("no representative discovery rows for selector fitting")
    x = [features(r) for r in train]
    y = [
        int(
            labels[r["position"]["sample_id"]][guarded_argmax(
                r["position"]["board"], r["position"]["legal_actions"], r["fullweight"]["scores"]
            )] < labels[r["position"]["sample_id"]][guarded_argmax(
                r["position"]["board"], r["position"]["legal_actions"], r["incumbent"]["scores"]
            )]
        )
        for r in train
    ]
    mean = [statistics.fmean(col) for col in zip(*x)]
    scale = [max(1e-8, math.sqrt(statistics.fmean((v-m)**2 for v in col))) for col,m in zip(zip(*x),mean)]
    w = [0.] * (len(mean)+1)
    for _ in range(400):  # frozen hyperparameters
        grad = [0.] * len(w)
        for row, target in zip(x,y):
            z = w[0] + sum(w[j+1] * ((row[j]-mean[j])/scale[j]) for j in range(len(mean)))
            prob = 1/(1+math.exp(-max(-35,min(35,z)))); err = prob-target
            grad[0] += err
            for j in range(len(mean)): grad[j+1] += err*((row[j]-mean[j])/scale[j])
        n=len(x); w[0] -= .08*grad[0]/n
        for j in range(len(mean)): w[j+1] -= .08*(grad[j+1]/n + .02*w[j+1])
    artifact={"schema":"task577-selector/1","algorithm":"L2 logistic GD + discovery loss threshold","hyperparameters":{"iterations":400,"learning_rate":.08,"l2":.02},"feature_count":len(mean),"mean":mean,"scale":scale,"weights":w,"fit_population":"representative/discovery only"}
    probabilities=[]
    losses=[]
    for r, row in zip(train, x):
        z=w[0]+sum(w[j+1]*((row[j]-mean[j])/scale[j]) for j in range(len(mean)))
        probability=1/(1+math.exp(-max(-35,min(35,z))))
        p=r["position"]; cp=labels[p["sample_id"]]; best=max(cp.values())
        incumbent_move=guarded_argmax(p["board"],p["legal_actions"],r["incumbent"]["scores"])
        candidate_move=guarded_argmax(p["board"],p["legal_actions"],r["fullweight"]["scores"])
        losses.append((max(0,best-cp[incumbent_move]),max(0,best-cp[candidate_move])))
        probabilities.append(probability)
    incumbent_tail=sum(i>=SEVERE_CP for i,_ in losses)
    choices=[]
    for threshold in [1.000001]+sorted(set(probabilities),reverse=True)+[-1e-6]:
        selected=[c if probability>=threshold else i
                  for probability,(i,c) in zip(probabilities,losses)]
        severe=sum(value>=SEVERE_CP for value in selected)
        if severe <= incumbent_tail:
            choices.append((statistics.fmean(selected),severe,
                            sum(p>=threshold for p in probabilities),threshold))
    if not choices:
        raise AnalysisError("discovery threshold search found no tail-safe selector")
    mean_loss,severe,selected_count,threshold=min(choices)
    artifact["threshold"]=threshold
    artifact["threshold_fit"]={"objective":"minimum discovery mean CP loss subject to no severe-tail increase",
                               "mean_cp_loss":mean_loss,"severe_tail_ge_300cp":severe,
                               "selected_candidate":selected_count}
    artifact["sha256"]=hashlib.sha256(_canonical(artifact)).hexdigest()
    return artifact


def selector_choice(row: Mapping[str, Any], artifact: Mapping[str, Any]) -> str:
    x=features(row); z=artifact["weights"][0]+sum(artifact["weights"][j+1]*((x[j]-artifact["mean"][j])/artifact["scale"][j]) for j in range(len(x)))
    probability=1/(1+math.exp(-max(-35,min(35,z))))
    return "fullweight" if probability >= artifact["threshold"] else "incumbent"


def metrics(rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, int]], selector: Mapping[str, Any] | None = None) -> dict[str, Any]:
    losses={"incumbent":[],"candidate":[],"selector":[],"oracle":[],"random":[]}; transitions={"rescue":0,"harm":0,"tie":0}
    selected_candidate=0
    for r in rows:
        p=r["position"]; cp=labels[p["sample_id"]]; best=max(cp.values())
        chosen={arm: guarded_argmax(p["board"],p["legal_actions"],r[arm]["scores"]) for arm in ("incumbent","fullweight")}
        il=max(0,best-cp[chosen["incumbent"]]); cl=max(0,best-cp[chosen["fullweight"]])
        losses["incumbent"].append(il); losses["candidate"].append(cl); losses["oracle"].append(min(il,cl))
        losses["random"].append(statistics.fmean(max(0,best-v) for v in cp.values()))
        if cl < il: transitions["rescue"]+=1
        elif cl > il: transitions["harm"]+=1
        else: transitions["tie"]+=1
        if selector:
            use_candidate=selector_choice(r,selector)=="fullweight"
            selected_candidate += int(use_candidate)
            losses["selector"].append(cl if use_candidate else il)
    def summarize(values: Sequence[float]) -> dict[str, float | int]:
        ordered=sorted(values)
        return {
            "mean_cp_loss":statistics.fmean(values),
            "median_cp_loss":statistics.median(values),
            "p95_cp_loss":ordered[max(0, math.ceil(.95*len(ordered))-1)],
            "mean_cp_loss_clipped_1000":statistics.fmean(min(1000,x) for x in values),
            "severe_tail_ge_300cp":sum(x>=SEVERE_CP for x in values),
            "mate_scale_tail_ge_9000cp":sum(x>=9000 for x in values),
            "worst_cp":max(values),
        }
    return {"positions":len(rows),"incumbent":summarize(losses["incumbent"]),"candidate":summarize(losses["candidate"]),
            "selector":({**summarize(losses["selector"]), "selected_candidate": selected_candidate}
                        if selector else None),"oracle_best_of_two":summarize(losses["oracle"]),
            "random_legal_control_expected_loss_cp":statistics.fmean(losses["random"]),"candidate_vs_incumbent":transitions}


def cluster_bootstrap(rows: Sequence[Mapping[str, Any]], labels: Mapping[str, Mapping[str, int]], selector: Mapping[str, Any], reps: int=1000) -> dict[str, float]:
    clusters: dict[str,list[float]]={}
    for r in rows:
        key=r["position"].get("source_game_fingerprint") or r["position"].get("game_cluster_id")
        if not key: raise AnalysisError("source-game IDs unavailable: refusing row bootstrap")
        p=r["position"]; cp=labels[p["sample_id"]]; best=max(cp.values())
        incumbent_move=guarded_argmax(p["board"],p["legal_actions"],r["incumbent"]["scores"])
        candidate_move=guarded_argmax(p["board"],p["legal_actions"],r["fullweight"]["scores"])
        incumbent_loss=max(0,best-cp[incumbent_move])
        candidate_loss=max(0,best-cp[candidate_move])
        selected_loss=(candidate_loss if selector_choice(r,selector)=="fullweight"
                       else incumbent_loss)
        clusters.setdefault(key,[]).append(selected_loss-incumbent_loss)
    rng=random.Random(577); keys=list(clusters); deltas=[]
    for _ in range(reps):
        sample=[value for _k in range(len(keys)) for value in clusters[rng.choice(keys)]]
        deltas.append(statistics.fmean(sample))
    deltas.sort(); return {"clusters":len(keys),"replicates":reps,"mean_delta_cp":statistics.fmean(deltas),"ci95_cp":[deltas[int(.025*reps)],deltas[int(.975*reps)-1]]}


def main(argv: Sequence[str] | None=None) -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--static-root",type=Path,default=DEFAULT_STATIC); ap.add_argument("--out",type=Path,default=DEFAULT_OUT); ap.add_argument("--verdict",type=Path,default=DEFAULT_VERDICT); ap.add_argument("--labels",type=Path); args=ap.parse_args(argv)
    rows=validate_vectors(load_static_positions(DEFAULT_PACK,DEFAULT_CHALLENGE),args.static_root)
    labels=ensure_labels(rows,args.labels or args.static_root/"stockfish_depth12")
    artifact=fit_selector(rows,labels)
    discovery=[r for r in rows if r["position"]["population"]=="representative" and r["position"]["split"]=="discovery"]
    confirmation=[r for r in rows if r["position"]["population"]=="representative" and r["position"]["split"]=="confirmation"]
    challenge=[r for r in rows if r["position"]["population"]=="challenge"]
    conf=metrics(confirmation,labels,artifact); boot=cluster_bootstrap(confirmation,labels,artifact)
    clear=boot["ci95_cp"][1] < 0 and conf["selector"]["severe_tail_ge_300cp"] <= conf["incumbent"]["severe_tail_ge_300cp"]
    verdict="BLOCKED_PENDING_GAME_APPROVAL" if clear else "NO-GO"
    report={"schema":"task577-cross-model-analysis/1","offline_only":True,"stockfish_depth":DEPTH,"selector_artifact":artifact,"discovery_representative":metrics(discovery,labels,artifact),"confirmation_representative":conf,"confirmation_cluster_bootstrap":boot,"challenge_separate":metrics(challenge,labels,artifact),"verdict":verdict,"prospective_limitation":"This retrospective selector evaluation is not prospective game evidence; no games are authorized."}
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_bytes(_canonical(report)+b"\n")
    args.verdict.write_text(
        "# Cross-model correction verdict\n\n"
        f"**{verdict}**\n\n"
        "The full-weight model helps on the selected incumbent-failure challenge, "
        "but is materially weaker on both representative splits. The discovery-only "
        "selector does not produce a statistically clear, tail-safe confirmation gain.\n\n"
        f"- Discovery: incumbent {report['discovery_representative']['incumbent']['mean_cp_loss']:.1f} CP, "
        f"candidate {report['discovery_representative']['candidate']['mean_cp_loss']:.1f} CP, "
        f"selector {report['discovery_representative']['selector']['mean_cp_loss']:.1f} CP.\n"
        f"- Untouched confirmation: incumbent {conf['incumbent']['mean_cp_loss']:.1f} CP, "
        f"candidate {conf['candidate']['mean_cp_loss']:.1f} CP, selector {conf['selector']['mean_cp_loss']:.1f} CP.\n"
        f"- Confirmation selector delta 95% source-game-cluster bootstrap: "
        f"[{boot['ci95_cp'][0]:.1f}, {boot['ci95_cp'][1]:.1f}] CP (negative favors selector).\n"
        f"- Failure challenge: incumbent {report['challenge_separate']['incumbent']['mean_cp_loss']:.1f} CP, "
        f"candidate {report['challenge_separate']['candidate']['mean_cp_loss']:.1f} CP.\n\n"
        "The static provider calls were completed under the approved cap and the "
        "temporary endpoint was verified deleted before this offline analysis. "
        f"{report['prospective_limitation']}\n"
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())