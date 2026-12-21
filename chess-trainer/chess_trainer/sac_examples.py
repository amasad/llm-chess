"""Replay the distinction as annotated, importable PGNs.

Each pair contains two branches of one history, not two games that were
played online. Referee continuations are marked separately from decisions
the model actually made. The PGNs may start late in a game.
"""
import io
from zipfile import ZipFile, ZIP_DEFLATED

import chess
import chess.pgn

from .sac_results import PLAY, PAIR, ROOT, WORK, ARMS, a, panels, read_json


def variation(row, live, picks, title):
    root = chess.Board(row["fen"])
    game = chess.pgn.Game()
    game.setup(root)
    label = "Forced mate" if live else "Broken tactic"
    game.headers.update(Event=f"{title}: {label}", White="White", Black="Black",
                        Site="https://lichess.org/training/"+row["id"])
    game.comment = (
        "Counterfactual study from a Lichess puzzle (CC0). "
        "The first move sets up the position. The variations are analysis, "
        "not moves from a model game."
    )
    node = game.add_variation(root.parse_uci(row["actual"] if live else row["other"]))
    b = node.board()
    moves = "; ".join(k+": "+b.san(b.parse_uci(picks[k])) for k in ARMS)
    node.comment = "Full legal choices: "+moves+"."
    if live:
        node.comment += " Can you force checkmate in two?"
    else:
        node.comment += " Does the same sacrifice still work?"
    offer = node.add_variation(b.parse_uci(row["offer"]))
    take = offer.add_variation(offer.board().parse_uci(row["take"]))
    if live:
        for reply, mate in row["proof"].items():
            branch = take if reply == row["take"] else offer.add_variation(
                offer.board().parse_uci(reply))
            end = branch.add_variation(branch.board().parse_uci(mate))
            if not end.board().is_checkmate():
                raise ValueError("unproven mating line")
        game.headers["Result"] = game.end().board().result()
        offer.comment = "Every legal reply allows immediate mate."
    else:
        e = row["evidence"]
        take.comment = ("Stockfish after the capture, for the side offering the piece: "
                        f"{e['taken']['cp']:+d} cp. No immediate mate.")
        branch = take
        for move in e["taken"]["pv"].split():
            branch = branch.add_variation(branch.board().parse_uci(move))
        safe = node.add_variation(b.parse_uci(row["alternative"]))
        safe.comment = f"Fixed comparison move. Stockfish: {e['safe']['cp']:+d} cp."
        game.headers["Result"] = game.end().board().result()
    return game


def export():
    result = read_json(PLAY)
    rows = panels()["test"]
    picks = read_json(a.CHOICES)["legal"]
    # Show the two worked examples, then wins and losses vs the original.
    selected = {2:"01. The king's square", 23:"02. The edit misses a forced mate"}
    proofs = [r["proofs"] for r in read_json(a.EVAL)["rows"] if "proofs" in r]
    for better, label in ((True, "Combined finds mate"), (False, "Combined misses mate")):
        changed = [i for i, proof in enumerate(proofs)
                   if bool(proof[picks[2*i]["combined"]])==better
                   and bool(proof[picks[2*i]["original"]])!=better]
        if len(changed) != result["mate_effects"]["original"]["gains" if better else "losses"]:
            raise ValueError("example and summary counts disagree")
        for i in changed[:2]:
            if i not in selected:
                selected[i] = f"{len(selected)+1:02}. {label}"
    examples = [variation(rows[i], live, picks[2*i+int(not live)], title)
                for i, title in selected.items() for live in (True, False)]
    pgn = "\n\n".join(str(g) for g in examples)+"\n\n"
    stream = io.StringIO(pgn)
    for g in examples:
        replay = chess.pgn.read_game(stream)
        if replay is None or replay.errors or str(replay) != str(g):
            raise ValueError("PGN replay failed")
    if chess.pgn.read_game(stream) is not None:
        raise ValueError("unexpected additional game")
    with ZipFile(WORK/"Qwen-sacrifices.zip","w",compression=ZIP_DEFLATED) as z:
        z.writestr("examples.pgn",pgn)
        for path in (ROOT/"QWEN_SAC_VERDICT.md", a.data.PLAN, ROOT/"QWEN_REPAIR_VERDICT.md",
                     PLAY, PAIR, ROOT/"sac_fallback.json", ROOT/"sac_deep.json", a.data.PACK, a.ARCHIVE):
            z.write(path, path.name)
    print(len(examples), "verified PGN branches")


if __name__=="__main__":
    export()
