"""Immutable inputs to the defended Qwen studies. Run from the workspace root."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import shutil
import sys

import chess
import chess.engine
import chess.syzygy
import numpy as np
from tokenizers import Tokenizer

from . import qwen_edit_readout as q
from . import qwen_edit_screen as s
from .inkling_data import games
from .inkling_end_teacher import TABLES
from .pointer_file import dumps_safe, write_json_atomic
from .qwen_edit_audit import observe, ENGINE
from .run_status import RunStatus

WORK = q.data.WORK / "beyond"
ROOT = s.ROOT
PLAN = ROOT / "QWEN_BEYOND_PLAN.md"
BOARDS = ROOT / "beyond_boards.json"
END = ROOT / "beyond_pawns.json"
SOURCES = {"06": "c43f0d0f8bee25836b68857e101c4a8e5a6711df7b02ffd36b98252466e51574",
           "09": "046857e9e9847fadb7b3b15b7f6ba52545c57d657dfb82c63ce18ed932733a53"}
TABLE_SHA = {
    "KPvK.rtbw": "02fd2bdcd92821c869458f019f63524def1c9e7a2862ca8d2b16dc7712b16183",
    "KPvK.rtbz": "ad01af2076183c90ccee662ca6c5d74da3222ff1fee47c01b5d4e56ed01938de",
    "KPvKP.rtbw": "6d21860e47a91d00841ccf63a657dc09b78f602e0ec005f925470e2449e1ae05",
    "KPvKP.rtbz": "2967707c971ec847c5ef3fe6f1934166aeb10c8cc151a1ae9d7c922c5aed1fc3",
    "KQvK.rtbw": "517667dff787162dbb1ed9d5d6484d30ee854e686ee0675c08d99ecf045d2d50",
    "KQvK.rtbz": "71ea9444fa5bd42897d781a0c356975ea6f23e0f65a4254e470897031c161c8c",
}


def tables():
    # Include all four-man files for double pawn pushes, promotion probes
    # and lines where White loses the pawn.
    for name, digest in TABLE_SHA.items():
        if q.digest(TABLES/name) != digest:
            raise ValueError("wrong Syzygy file "+name)
    return chess.syzygy.open_tablebase(str(TABLES))


def tokenizer():
    path = Path(".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots") / q.data.REV / "tokenizer.json"
    if q.digest(path) != q.data.TOK:
        raise ValueError("tokenizer mismatch")
    return Tokenizer.from_file(str(path))


def position(k, w, p, locked, turn=chess.BLACK):
    b = chess.Board.empty()
    b.turn = turn
    for i, symbol in ((k, "k"), (w, "K"), (p, "P")):
        b.set_piece_at(i, chess.Piece.from_symbol(symbol))
    if locked:
        b.set_piece_at(p+8, chess.Piece.from_symbol("p"))
    return b


def pieces(locked):
    """Compress only by file reflection. Pawns have a direction."""
    for rank in range(1, 6 if locked else 7):
        for file in range(4):
            p = 8*rank+file
            banned = {p, p+8} if locked else {p}
            for k in range(64):
                if k in banned:
                    continue
                for w in range(64):
                    if (w not in banned and chess.square_distance(k, w) > 1
                            and (not locked or w not in chess.SquareSet(chess.BB_PAWN_ATTACKS[0][p+8]))):
                        yield k, w, p


def pawns(rs):
    tok = tokenizer()
    candidates = {1: [], 3: []}
    stats = {}
    for locked, name in ((False, "single"), (True, "locked")):
        labels, tokens, triples = [], [], []
        with tables() as tb:
            for i, (k, w, p) in enumerate(pieces(locked)):
                b = position(k, w, p, locked)
                if not b.is_valid():
                    raise ValueError(b.fen())
                labels.append(-tb.probe_dtz(b))
                triples.append((k, w, p))
                squares = [k, w, p]+([p+8] if locked else [])
                tokens.append(tok.encode("P "+" ".join(map(chess.square_name, squares))).ids)
                if locked and (p % 8) in candidates:
                    b.turn = chess.WHITE
                    if b.is_valid():
                        d = tb.probe_dtz(b)
                        if 7 <= d <= 99:
                            candidates[p % 8].append((k, w, p, d))
                if i % 5000 == 0:
                    rs.update(step=i, phase=name)
        if len(set(map(tuple, tokens))) != len(triples):
            raise ValueError("alias in tokens")
        np.savez(WORK/(name+".npz"), ids=np.array(tokens, dtype="i4"),
                 xyz=np.array(triples, dtype="i2"), d=np.array(labels, dtype="i2"))
        stats[name] = dict(n=len(labels), positive=sum(v > 0 for v in labels),
                           sha=q.digest(WORK/(name+".npz")))
        print(name, stats[name], flush=True)
    rng = random.Random(671142)
    records = []
    for bucket in candidates.values():
        for k, w, p, d in rng.sample(bucket, 128):
            flip = rng.choice([0, 7])
            b = position(k^flip, w^flip, p^flip, True, chess.WHITE)
            records.append(dict(fen=b.fen(), dtz=d))
    q.seal(END, dict(spec=q.digest(PLAN), source=q.digest(Path(__file__)), tables=TABLE_SHA,
                     stats=stats, available=[len(v) for v in candidates.values()], starts=records))
    print("locked starts", len(records))


def engine():
    exe = Path(shutil.which("stockfish"))
    if q.digest(exe) != ENGINE:
        raise ValueError("referee changed")
    sf = chess.engine.SimpleEngine.popen_uci(str(exe))
    sf.configure({"Hash": 16, "Threads": 1})
    return sf


def history(b):
    return " ".join(m.uci() for m in b.move_stack)


def board(row):
    return s.gate.board_from_history(row["history"].split())


def jobs(tok, b):
    prompt = tok.encode(q.data.chess_core.render_prompt(b, perception=False)).ids
    cs = [tok.encode(q.data.chess_core.render_completion(b.parse_uci(u))).ids
          for u in sorted(m.uci() for m in b.legal_moves)]
    if not cs or any(c[-1] != 198 or len(c) not in (5, 6) for c in cs):
        raise ValueError("incomplete chess candidate")
    return [prompt, cs]


def examine(part):
    with engine() as sf:
        for r in part:
            b = board(r)
            r["root"] = observe(sf, b, b.turn)


def field(rs):
    """No observations of any Qwen choices when reserving September."""
    flags, _, nov = q.data.saved_boards()
    exclude = set(s.gate.load_pack()["holdout"]["position_fingerprints"])
    for path in (q.data.PAIRS, ROOT/"qwen_edit_october.json"):
        flags += json.loads(path.read_text())["rows"]
    for row in flags + nov:
        exclude.add(s.gate.position_fingerprint(board(row).fen()))
    tok = tokenizer()
    report = {}
    for month, size in (("09", 256), ("06", 1536)):
        out = []
        probe = []
        for i, b in games(WORK/(month+".zst"), SOURCES[month]):
            fp = s.gate.position_fingerprint(b.fen())
            if b.occupied.bit_count() < 8 or fp in exclude or len(b.move_stack) < 12:
                continue
            exclude.add(fp)
            row = dict(history=history(b))
            if month == "09":
                probe.append(row)
                if len(probe) < 144:
                    continue
                with ThreadPoolExecutor(6) as pool:
                    list(pool.map(examine, (probe[k::6] for k in range(6))))
                out.extend(r for r in probe if 200 <= r["root"]["cp"] <= 900 and r["root"]["mate"] is None)
                probe.clear()
                rs.update(step=min(size, len(out)), phase="independent advantages")
            else:
                out.append(row)
            if len(out) >= size:
                break
        if len(out) < size:
            raise ValueError(f"not enough boards: {month} {len(out)}")
        rows = out[:size]
        path = WORK/(month+".json")
        path.write_text(dumps_safe([jobs(tok, board(r)) for r in rows], separators=(",", ":")))
        report[month] = dict(rows=rows, scanned=i+1, sha=q.digest(path))
        print("selected", month, len(rows), "from", i+1, flush=True)
    q.seal(BOARDS, dict(sources=SOURCES, spec=q.digest(PLAN), tokenizer=q.data.TOK,
                        source=q.digest(Path(__file__)), engine=ENGINE, packs=report))


if __name__ == "__main__":
    q.validate_inputs()
    mode = sys.argv[1]
    writer = RunStatus("beyond-"+mode, kind="bench", phase="prepare")
    try:
        {"pawns": pawns, "field": field}[mode](writer)
        writer.finish(note="inputs sealed")
    except Exception as e:
        writer.fail(str(e))
        raise
