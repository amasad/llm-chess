"""Export the research note and replayable PGNs without shipping private inputs."""
import json
from io import StringIO
from zipfile import ZipFile, ZIP_DEFLATED

import chess
import chess.pgn

from . import beyond_evidence as ev
from .beyond_data import ROOT, WORK, END, BOARDS, board
from .beyond_relative_data import SAMPLE
from .beyond_match import OUTPUT
from .beyond_rook import PATH, prior


def pgn(b, row, arm, event, i):
    game = chess.pgn.Game()
    game.setup(b)
    names = [arm, "Defender"] if b.turn else ["Defender", arm]
    game.headers.update(Event=event, Date="2026.12.16", Round=str(i+1),
                        White=names[0], Black=names[1])
    node = game
    for uci in row["moves"].split():
        m = b.parse_uci(uci)
        node = node.add_variation(m)
        b.push(m)
    if "fen" in row and b.fen() != row["fen"]:
        raise ValueError("wrong ordinary endpoint")
    outcome = b.outcome()
    if outcome:
        game.headers["Result"] = b.result()
    elif row["end"] in ("repeated", "repetition"):
        game.headers["Result"] = "1/2-1/2"
    node.comment = "Episode stop: "+row["end"]
    return str(game)+"\n\n"


def collection(starts, games, event, ordinary=False):
    for i, r in enumerate(starts):
        for arm, rows in games.items():
            b = board(r) if ordinary else chess.Board(r["fen"])
            yield pgn(b, rows[i], arm, event, i)


def run():
    starts = json.loads(END.read_text())["starts"]
    held = json.loads(SAMPLE.read_text())["starts"]
    rook = json.loads(prior.PACK.read_text())["rows"]
    ordinary = json.loads(BOARDS.read_text())["packs"]["09"]["rows"][:64]
    initial = json.loads(ev.verify("primary", "games_primary.json").read_text())
    translated = json.loads(ev.verify("transfer", "transfer_games.json").read_text())["primary"]
    cross = json.loads(ev.verify("rook", PATH.name).read_text())["primary"]
    field = json.loads(OUTPUT.read_text())["results"]
    example = "".join(pgn(chess.Board(starts[42]["fen"]), initial[arm][42], arm, "Blockade", 42)
                      for arm in ("progress", "geometry", "native"))
    result = WORK/"Qwen-chess-experiments.zip"
    with ZipFile(result, "w", compression=ZIP_DEFLATED) as archive:
        for name in ("QWEN_BEYOND_VERDICT.md", "QWEN_BEYOND_PLAN.md", "QWEN_BEYOND_RULES.md",
                     "QWEN_RELATIVE.md", "qwen_edit_budget.json"):
            archive.write(ROOT/name, name)
        for path in sorted(ROOT.glob("beyond_*.json")):
            if "_archive" not in path.name:
                archive.write(path, path.name)
        archive.writestr("games/Start-here.pgn", example)
        for name, sample, games in (("Blockade", starts, initial),
                                    ("Relative", held, translated),
                                    ("Rook", rook, cross),
                                    ("Ordinary", ordinary, field)):
            lines = list(collection(sample, games, name, name == "Ordinary"))
            archive.writestr("games/"+name+".pgn", "".join(lines))
            print(name, len(lines))
    with ZipFile(result) as archive:
        if archive.testzip():
            raise ValueError("broken archive")
        for name in archive.namelist():
            if name.endswith(".pgn"):
                f = StringIO(archive.read(name).decode())
                while game := chess.pgn.read_game(f):
                    if game.errors:
                        raise ValueError("PGN errors")
    print("verified", result, result.stat().st_size)


if __name__ == "__main__":
    run()
