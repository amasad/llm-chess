"""Freeze all paired and ordinary chess inputs before any model scores."""
import json
from pathlib import Path
from collections import Counter
import random

import chess

from . import repair_pairs as gen
from .repair_pairs import WORK, ROOT, SHA, q, s, d, dumps_safe

PACK = ROOT/"repair_inputs.json"
PLAN = ROOT/"QWEN_REPAIR_PLAN.md"
SIZES = {"01": 768, "02": 256, "03": 512, "04": 256}


def key(b):
    return s.gate.position_fingerprint(b.fen())


def transpose(root, row):
    """Swap the last two opponent moves with our intervening move unchanged."""
    first, middle = root.move_stack[-2:]
    if first.to_square == chess.parse_square(row["replies"][0][:2]):
        return False
    a = root.copy()
    a.pop()
    a.pop()
    for u in row["replies"]:
        alt = a.copy()
        for m in (chess.Move.from_uci(u), middle, first):
            if m not in alt.legal_moves:
                return False
            alt.push(m)
        b = root.copy()
        b.push_uci(u)
        if alt.fen() != b.fen() or alt.is_game_over():
            return False
    return True


def boards(row, alternate=False):
    root = d.board(row)
    for u in row["replies"]:
        b = root.copy()
        b.push_uci(u)
        if alternate:
            last = [b.pop() for _ in range(3)]
            for m in last:
                b.push_uci(m.uci())
        yield b


def validate(row):
    root = d.board(row)
    a, b = row["replies"]
    x, y = row["moves"]
    if a[:2] != b[:2] or x[:3] != y[:3] or x == y or a == b:
        raise ValueError("not a crossed pair")
    for i, board in enumerate(boards(row)):
        if board.is_check() or board.is_game_over():
            raise ValueError("invalid target")
        for j, u in enumerate(row["moves"]):
            m = board.parse_uci(u)
            if (board.gives_check(m) or board.is_capture(m) or
                    gen.status(board, m, board.peek().to_square) != int(i == j)):
                raise ValueError("incorrect safety label")
    if row["transposed"] and not transpose(root, row):
        raise ValueError("cannot reproduce transposition")


def paired(tok, record, alternate=False):
    tails = [tok.encode(" "+m+"\n").ids for m in record["moves"]]
    if any(len(z) != 5 or z[-1] != 198 or z[:3] != tails[0][:3] for z in tails):
        raise ValueError("different prefixes")
    return [[tok.encode(q.data.chess_core.render_prompt(b, perception=False)).ids, tails]
            for b in boards(record, alternate)]


def build():
    q.validate_inputs()
    seen = set(s.gate.load_pack()["holdout"]["position_fingerprints"])
    flags, _, ordinary = q.data.saved_boards()
    beyond = json.loads(d.BOARDS.read_text())["packs"]
    for group in (flags, ordinary, beyond["06"]["rows"], beyond["09"]["rows"],
                  json.loads(q.data.PAIRS.read_text())["rows"],
                  json.loads((ROOT/"qwen_edit_october.json").read_text())["rows"]):
        seen.update(key(d.board(row)) for row in group)
    seen_history = set()
    packs, inputs, fingerprints = {}, {}, {}
    tok = d.tokenizer()
    for month, count in SIZES.items():
        pool = json.loads((WORK/(month+"_pool.json")).read_text())
        rng = random.Random(71200+int(month))
        rng.shuffle(pool)
        selected = []
        for row in pool:
            root = d.board(row)
            alt = transpose(root, row)
            if month == "04" and not alt:
                continue
            keys = {key(root), *(key(b) for b in boards(row))}
            if len(keys) < 3 or keys & seen or row["history"] in seen_history:
                continue
            row["transposed"] = alt
            if rng.random() < .5:
                row["moves"].reverse()
                row["replies"].reverse()
            validate(row)
            seen.update(keys)
            seen_history.add(row["history"])
            selected.append(row)
            if len(selected) == count:
                break
        if len(selected) != count:
            raise ValueError(f"short cohort {month}: {len(selected)}")
        print(month, len(selected), "transpositions", sum(r["transposed"] for r in selected),
              Counter(r["actor"] for r in selected), flush=True)
        packs[month] = selected
        inputs[month] = [job for r in selected for job in paired(tok, r)]
        if month in ("03", "04"):
            inputs[month+"t"] = [job for r in selected if r["transposed"] for job in paired(tok, r, True)]
    natural = []
    for i, b in d.games(WORK/"08.zst", SHA["08"]):
        if key(b) in seen or b.ply() < 12 or d.history(b) in seen_history:
            continue
        seen.add(key(b))
        natural.append(dict(history=d.history(b), i=i))
        if len(natural) == 512:
            break
    if len(natural) != 512 or len(flags) != 466:
        raise ValueError("missing history sample")
    packs["08"] = natural
    inputs["check"] = json.loads(q.data.INPUT.read_text())[:120]
    inputs["08"] = [d.jobs(tok, d.board(r)) for r in natural]
    inputs["flags"] = [d.jobs(tok, d.board(r)) for r in flags]
    for name, data in inputs.items():
        path = WORK/(name+".json")
        path.write_text(dumps_safe(data, separators=(",", ":")))
        fingerprints[name] = q.digest(path)
    rows = WORK/"cases.json"
    q.seal(rows, packs)
    q.seal(PACK, dict(inputs=fingerprints, cases=q.digest(rows), flags=q.digest(s.RECEIPT),
                      spec=q.digest(PLAN), tokenizer=q.data.TOK,
                      sources=SHA, code=[q.digest(Path(p)) for p in (__file__, gen.__file__)],
                      sample={k:len(v) for k,v in packs.items()}))


if __name__ == "__main__":
    build()
