"""Construct independent paired offers and render Qwen's actual token stream."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import re
import shutil

import chess
import chess.engine
from tokenizers import Tokenizer
import zstandard

from . import qwen_edit_screen as s
from . import chess_core
from .pointer_file import dumps_safe, write_json_atomic
from .qwen_edit_audit import ENGINE

WORK = s.ROOT.parents[1] / "artifacts" / "qwen_edit"
SOURCE = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-05.pgn.zst"
MAY = "22b0033ed5ec579ccbe957b2c7cfb2fe27a1f3fcd96c01818b11284f521c2354"
REV = "b968826d9c46dd6066d109eabc6255188de91218"
TOK = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
PAIRS = WORK / "pairs.json"
INPUT = WORK / "offers.json"
PACK = s.ROOT / "qwen_edit_offers.json"


def saved_boards():
    if s.sha(s.RECEIPT.read_bytes()) != "de92bb340df497ce72f53369bcb6390b25192eceb678a8c48d4eb8ec3867f4c4":
        raise ValueError("changed selection evidence")
    all_flags = json.loads(s.RECEIPT.read_text())["decisions"]
    earlier = [r for r in all_flags if 100 <= r["before"]["cp"] <= 900]
    ordinary = list(map(json.loads, (s.ROOT / "inkling_holdout.jsonl").read_text().splitlines()))
    return all_flags, earlier, ordinary


def pairs(exclude):
    """One matched comparison per source game, chosen without Qwen scores."""
    raw = (WORK / "sample.zst").read_bytes()
    if s.sha(raw) != MAY:
        raise ValueError("May prefix mismatch")
    rng = random.Random(521601)
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)) as stream:
        for line in io.TextIOWrapper(stream, errors="replace"):
            if not line.startswith("1. "):
                continue
            san = re.sub(r"\{[^}]*\}|\d+\.+", "", line).split()[:-1]
            if len(san) < 20:
                continue
            n = rng.randint(12, min(55, len(san)-2))
            b = chess.Board()
            try:
                for u in san[:n]:
                    b.push_san(u.rstrip("!?"))
                human = b.parse_san(san[n].rstrip("!?"))
            except ValueError:
                continue
            key = s.gate.position_fingerprint(b.fen())
            if key in exclude or b.is_game_over():
                continue
            options = [m for m in b.legal_moves if not m.promotion and not b.is_en_passant(m)]
            flagged = [m for m in options if s.capture(b, m)]
            safe = [m for m in options if m not in flagged]
            if not flagged or not safe:
                continue
            bad = human if human in flagged else rng.choice(flagged)
            def match(m):
                return (b.piece_type_at(m.from_square) == b.piece_type_at(bad.from_square),
                        b.is_capture(m) == b.is_capture(bad), b.gives_check(m) == b.gives_check(bad),
                        rng.random())
            other = max(safe, key=match)
            exclude.add(key)
            yield dict(history=" ".join(m.uci() for m in b.move_stack),
                       moves=[bad.uci(), other.uci()])


def label(rows):
    with chess.engine.SimpleEngine.popen_uci(shutil.which("stockfish")) as engine:
        engine.configure({"Threads": 1, "Hash": 16})
        for row in rows:
            b = s.gate.board_from_history(row["history"].split())
            row["cp"] = []
            for u in row["moves"]:
                color = b.turn
                b.push_uci(u)
                if b.is_game_over():
                    cp = 10000 if b.is_checkmate() else 0
                else:
                    info = engine.analyse(b, chess.engine.Limit(nodes=12000), game=object())
                    cp = info["score"].pov(color).score(mate_score=10000)
                row["cp"].append(cp)
                b.pop()


def build():
    from itertools import islice
    s.verify_parent()
    all_flags, earlier, ordinary = saved_boards()
    excluded = set(s.gate.load_pack()["holdout"]["position_fingerprints"])
    for row in all_flags + ordinary:
        b = s.gate.board_from_history(row["history"].split())
        excluded.add(s.gate.position_fingerprint(b.fen()))
    if not PAIRS.exists():
        if s.sha(Path(shutil.which("stockfish")).read_bytes()) != ENGINE:
            raise ValueError("unknown teacher")
        fit = list(islice(pairs(excluded.copy()), 2560))
        if len(fit) != 2560:
            raise ValueError("insufficient independent pairs")
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(label, (fit[i::5] for i in range(5))))
        write_json_atomic(str(PAIRS), dict(source=MAY, engine=ENGINE, rows=fit))
    fit = json.loads(PAIRS.read_text())["rows"]
    tok_path = Path(".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots") / REV / "tokenizer.json"
    if s.sha(tok_path.read_bytes()) != TOK:
        raise ValueError("tokenizer changed")
    tok = Tokenizer.from_file(str(tok_path))
    if tok.encode(" unsafe").ids != [19860]:
        raise ValueError("wrong competing token")
    jobs = []
    for i, row in enumerate(ordinary + earlier + fit):
        b = s.gate.board_from_history(row["history"].split())
        legal = sorted(m.uci() for m in b.legal_moves)
        moves = legal
        if i >= len(ordinary) + len(earlier):
            key = s.gate.position_fingerprint(b.fen())
            moves = row["moves"]
            if key in excluded or [bool(s.capture(b, b.parse_uci(u))) for u in moves] != [True, False]:
                raise ValueError("overlapping or incorrect pair")
            excluded.add(key)
        prompt = tok.encode(chess_core.render_prompt(b, perception=False)).ids
        tails = [tok.encode(chess_core.render_completion(b.parse_uci(u))).ids for u in moves]
        if any(c[-1] != 198 or len(c) not in (5, 6) or 19860 in c for c in tails):
            raise ValueError("token boundary")
        jobs.append([prompt, tails])
    if len(jobs) != 2829:
        raise ValueError("unexpected sample size")
    INPUT.write_text(dumps_safe(jobs, separators=(",", ":")))
    manifest = dict(tokenizer=TOK, source=MAY, engine=ENGINE, pairs=s.sha(PAIRS.read_bytes()),
                    screen=s.sha(s.RECEIPT.read_bytes()), offers=s.sha(INPUT.read_bytes()),
                    plan=s.sha((s.ROOT / "QWEN_EDIT_READOUT.md").read_bytes()),
                    script=s.sha(Path(__file__).read_bytes()))
    if PACK.exists() and json.loads(PACK.read_text()) != manifest:
        raise ValueError("changed inputs")
    write_json_atomic(str(PACK), manifest)
    print(manifest)


if __name__ == "__main__":
    build()
