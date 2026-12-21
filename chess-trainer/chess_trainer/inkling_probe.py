"""Small raw-completion probe. Default is offline; --sample explicitly buys inference."""
import hashlib
import json
import random
import sys
from pathlib import Path

import chess

MODEL = 'thinkingmachines/Inkling-2-Mini-Base'
REV = 'b733a3f3232b24bf3f8015d80ca16705d972d40a'
TOKEN_SHA = '7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6'
PACK_SHA = 'c2674baeff9eb30c29fce105559cc12082b8d038b5a311891618b308f16d051e'
ROOT = Path(__file__).resolve().parents[1] / 'docs/research'
OUT = ROOT / 'inkling_base.jsonl'
ARMS = ('uci', 'listed', 'pgn')


def positions():
    data = (ROOT / 'qwen38_native/pack.json').read_bytes()
    if hashlib.sha256(data).hexdigest() != PACK_SHA:
        raise ValueError('pack changed')
    for row in json.loads(data)['positions']:
        if set(row['moves']) != {m.uci() for m in chess.Board(row['fen']).legal_moves}:
            raise ValueError(row['id'])
        yield row


def prompt(row, arm):
    b = chess.Board(row['fen'])
    if arm == 'pgn':
        dots = '.' if b.turn else '...'
        return f'[Event "Grandmaster Game"]\n[SetUp "1"]\n[FEN "{b.fen()}"]\n\n{b.fullmove_number}{dots}'

    def example(board):
        text = f'FEN: {board.fen()}\n'
        if arm == 'listed':
            # Ordering is independent of engine labels.
            moves = sorted(m.uci() for m in board.legal_moves)
            random.Random(board.fen()).shuffle(moves)
            text += 'Legal moves: ' + ' '.join(moves) + '\n'
        return text + 'Best move (UCI):'

    demos = []
    for line in ['e4 e5 Nf3 Nc6 Bb5', 'd4 Nf6 c4 g6', 'e4 c5 Nf3 d6 d4 cxd4']:
        board = chess.Board()
        *history, last = line.split()
        for san in history:
            board.push_san(san)
        if board.board_fen() == b.board_fen():
            continue
        demos.append(example(board) + ' ' + board.parse_san(last).uci())
    return '\n\n'.join(demos + [example(b)])


def grade(row, arm, text):
    # Only accept the first whitespace-delimited token. No fishing for legal moves.
    word = (text.partition("<|endoftext|>")[0].split() or [''])[0]
    if arm == 'pgn':
        board = chess.Board(row['fen'])
        word = {board.san(m): m.uci() for m in board.legal_moves}.get(word)
    scores = row['moves']
    return max(scores.values()) - scores[word] if word in scores else None


def sample(path):
    import tinker
    from tokenizers import Tokenizer
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != TOKEN_SHA:
        raise ValueError('tokenizer changed')
    tok = Tokenizer.from_str(data.decode())
    jobs = []
    for row in positions():
        for arm in ARMS:
            text = prompt(row, arm)
            ids = tok.encode(text, add_special_tokens=False).ids
            if tok.decode(ids) != text:
                raise ValueError('round trip failed')
            for temp in [0, .7]:
                jobs.append((row, arm, temp, ids))
    n = sum(len(j[-1]) for j in jobs)
    print('input tokens', n, 'max output', len(jobs)*12)
    if n > 500000 or len(jobs) != 720:
        raise ValueError('outside inference budget')
    service = tinker.ServiceClient()
    client = service.create_sampling_client(base_model=MODEL).result(timeout=40)
    with OUT.open('x') as f:
        for start in [0, *range(1,len(jobs),36)]:
            batch = jobs[start:start+(36 if start else 1)]
            pending = [client.sample(tinker.types.ModelInput.from_ints(ids), 1,
                       tinker.types.SamplingParams(max_tokens=12, temperature=temp, seed=1234+i+start))
                       for i, (_, _, temp, ids) in enumerate(batch)]
            for (row, arm, temp, ids), future in zip(batch, pending):
                tokens = future.result(timeout=60).sequences[0].tokens
                text = tok.decode(tokens, skip_special_tokens=False)
                record = dict(model=MODEL, sdk=tinker.__version__, id=row['id'], arm=arm, temp=temp,
                              input_sha=hashlib.sha256(bytes(str(ids),'ascii')).hexdigest(),
                              prefill=len(ids), tokens=tokens, text=text)
                print(json.dumps(record), file=f, flush=True)
                if not start:
                    print('canary',record)


def report():
    rows = {r['id']:r for r in positions()}
    results = {}
    inputs = outputs = 0
    for line in OUT.read_text().splitlines():
        d = json.loads(line)
        key = d['id'], d['arm'], d['temp']
        if key in results or d['model'] != MODEL:
            raise ValueError(key)
        results[key] = grade(rows[d['id']], d['arm'], d['text'])
        inputs += d['prefill']
        outputs += len(d['tokens'])
    print(inputs, outputs, 'est USD', (inputs*.15+outputs*.50)/1e6)
    for arm in ARMS:
        for temp in [0,.7]:
            for phase in [None, 'opening','middlegame','endgame']:
                losses = [results[k,arm,temp] for k,r in rows.items() if not phase or r['phase']==phase]
                legal = [v for v in losses if v is not None]
                print(arm,temp,phase,len(losses),'legal',len(legal),'best',legal.count(0),'within50',sum(v<=50 for v in legal),'blunders',sum(v>=100 for v in legal))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--sample']:
        sample(sys.argv[2])
    report()
