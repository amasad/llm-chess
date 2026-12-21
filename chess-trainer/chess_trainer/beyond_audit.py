"""Offline integrity check for the defended-ending and ordinary experiments."""
from pathlib import Path
import json
import sys

import chess
import numpy as np

from . import beyond_relative as rel, beyond_games as games, beyond_evidence as ev
from . import beyond_fit as fit, beyond_field as field, beyond_match as match
from .beyond_data import q, s, board, ROOT, END, BOARDS, tables


def load(path):
    return json.loads(path.read_text())


def check_game(start, line, reply, tb, bound):
    b = chess.Board(start["fen"])
    if not b.is_valid() or not b.turn or tb.probe_dtz(b) != start["dtz"]:
        raise ValueError("invalid start")
    cap = promotion = None
    for u in line["moves"].split():
        if games.end(b):
            raise ValueError("move past terminal")
        if not b.turn and reply(b.board_fen()) != u:
            raise ValueError("not the declared defense")
        m = b.parse_uci(u)
        capture = b.turn and b.is_capture(m)
        b.push(m)
        if capture:
            cap = -tb.probe_wdl(b)
        if m.promotion:
            if m.promotion != chess.QUEEN:
                raise ValueError("wrong promotion")
            promotion = -tb.probe_wdl(b)
    if (not games.end(b) or games.end(b) != line["end"] or
            cap != line["capture"] or promotion != line["promotion"]):
        raise ValueError("outcome disagrees")
    if bound and (not b.is_checkmate() or b.ply() > 2*bound-1):
        raise ValueError("invalid bound")


def pawns(transfer):
    source = rel.RESULT if transfer else games.RESULT
    starts = load(rel.SAMPLE if transfer else END)["starts"]
    summary = load(source)
    if transfer:
        all_games = load(ev.verify("transfer", rel.GAMES.name))
        prior = {games.graph.key(chess.Board(r["fen"])) for r in load(END)["starts"]}
        current = {games.graph.key(chess.Board(r["fen"])) for r in starts}
        if current & prior or len(current) != 256:
            raise ValueError("not a fresh sample")
    else:
        bound = load(rel.chain.REPORT)["results"]
    n = 0
    with tables() as tb:
        for mode in ("primary", "alternate"):
            reply = games.defense(tb, mode == "primary")
            lines = all_games[mode] if transfer else load(ev.verify(mode, "games_"+mode+".json"))
            if lines.keys() != summary[mode]["summary"].keys():
                raise ValueError("missing policy")
            for k, rows in lines.items():
                if games.stats(rows)[1] != summary[mode]["summary"][k]:
                    raise ValueError("bad aggregate")
                for i, (start, row) in enumerate(zip(starts, rows, strict=True)):
                    check_game(start, row, reply, tb, 0 if transfer else bound[k]["turns"][i])
                    n += 1
    print(source.name, n, "verified games", flush=True)


def field_test():
    boards = load(BOARDS)["packs"]
    unique = {s.gate.position_fingerprint(board(r).fen())
              for group in boards.values() for r in group["rows"]}
    if len(unique) != 1536+256:
        raise ValueError("duplicate board")
    test = load(ev.verify("test", field.TEST.name))
    rows, choices = boards["09"]["rows"], test["decisions"]
    report = load(field.REPORT)
    h, _, _, logp = ev.check("09")
    with np.load(ev.verify("fit", field.PATCH.name)) as f:
        weights = f["weights"]
    for r, group, d in zip(rows, field.shortlist(rows, logp), choices, strict=True):
        b = board(r)
        if r["root"]["mate"] is not None or not 200 <= r["root"]["cp"] <= 900:
            raise ValueError("not an advantageous root")
        if field.choices(b, group, h, weights) != d["choices"]:
            raise ValueError("decision disagrees")
        for offer, scored in zip(group, d["options"], strict=True):
            if offer != {k:v for k,v in scored.items() if k != "after"}:
                raise ValueError("changed shortlist")
            branch = b.copy()
            branch.push_uci(offer["uci"])
            for u in scored["after"]["pv"].split():
                branch.push_uci(u)
    for k, v in field.metrics(rows, choices).items():
        if report[k] != v:
            raise ValueError("bad ordinary metrics")
    print("verified all 256 shortlists, choices and aggregates", flush=True)


def certificates():
    from . import beyond_certificate as cert
    report = load(cert.REPORT)
    evidence = cert.legal_positions()
    with np.load(ev.verify("proof", cert.EVIDENCE.name)) as f:
        for arm, expected in report["results"].items():
            if cert.check(evidence, f[arm+"_score"], f[arm+"_rank"]) != expected:
                raise ValueError("invalid certificate")
    print("both rook proofs verified against fresh legal moves", flush=True)


if __name__ == "__main__":
    checks = {"field": field_test, "rook": certificates,
              "pawn": lambda: pawns(False), "transfer": lambda: pawns(True)}
    for name in sys.argv[1:] or checks:
        checks[name]()
