import chess
from chess_trainer.inkling_probe import grade, positions, prompt


def test_first_move_only():
    row = next(positions())
    move = max(row['moves'], key=row['moves'].get)
    san = chess.Board(row['fen']).san(chess.Move.from_uci(move))
    assert grade(row, 'pgn', san + ' Kf8') == 0
    assert grade(row, 'uci', ' ' + move + '<|endoftext|>') == 0
    assert grade(row, 'listed', 'a1a1 ' + move) is None
    assert grade(row, 'uci', '<|endoftext|>') is None


def test_list_is_complete_and_label_blind():
    rows = list(positions())
    assert len({r['fen'] for r in rows}) == 120
    for row in rows:
        text = prompt(row, 'listed')
        assert text == prompt(dict(row, moves={}), 'listed')
        assert sorted(text.splitlines()[-2].split()[2:]) == sorted(row['moves'])
