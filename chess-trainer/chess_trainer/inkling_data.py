"""New Lichess CC0 November 2026 games, first 40 MiB compressed.
Use one position per game. Never copy the human answer. Every 25-row block
contains two synthetic explanations grounded in Stockfish's actual PV.
"""
import hashlib, io, json, random, re, multiprocessing, shutil
from pathlib import Path
import chess, chess.engine, zstandard
from . import chess_core as core, stockfish_engine as sf
from .cot_data_pipeline import synthesize_reasoning
from .inkling_probe import positions

DIR = Path('chess-trainer/artifacts/inkling')
SOURCE = 'https://database.lichess.org/standard/lichess_db_standard_rated_2026-11.pgn.zst'
SHA = '9fddb2abc738cf42b3a1c43183ef2a787426ff16aa7e053fd338bddcdf7558b2'


def games(path, expected_sha=SHA):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError('source changed')
    seen = {' '.join(r['fen'].split()[:4]) for r in positions()}
    rng = random.Random(12014)
    i = 0
    with path.open('rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as stream:
        for line in io.TextIOWrapper(stream, encoding='utf8', errors='replace'):
            if not line.startswith('1. '):
                continue
            san = re.sub(r'\{[^}]*\}|\d+\.+', '', line).split()[:-1]
            if len(san) < 20:
                continue
            start, end = [(12,24),(25,54),(55,95),(18,48)][i%4]
            if len(san) <= start+1:
                continue
            ply = rng.randint(start,min(len(san)-2,end))
            b = chess.Board()
            try:
                for word in san[:ply]:
                    b.push_san(word.rstrip('!?'))
            except ValueError:
                continue
            key = ' '.join(b.fen().split()[:4])
            if key in seen or b.is_game_over() or b.legal_moves.count()<2:
                continue
            seen.add(key)
            yield i, b
            i += 1


def init():
    global engine
    engine = chess.engine.SimpleEngine.popen_uci(shutil.which('stockfish'))
    engine.configure({'Threads':1, 'Hash':8})


def label(job):
    i, b = job
    test = i < 120
    cot = not test and (i-120)%25 in (4,19)
    infos = engine.analyse(b,chess.engine.Limit(nodes=60000 if test else 6000),
                           multipv=b.legal_moves.count() if test else (2 if cot else 1),game=object())
    scored = []
    for info in infos:
        score = info['score'].pov(b.turn)
        scored.append(sf.ScoredMove(info['pv'][0],score.score(mate_score=10000),info['pv'][:6],score.mate()))
    r = dict(fen=b.fen(),history=' '.join(m.uci() for m in b.move_stack))
    if test:
        r['moves'] = {s.move.uci():s.cp for s in scored}
        if len(r['moves']) != b.legal_moves.count():
            raise ValueError('incomplete teacher')
    else:
        r['prompt'] = core.render_prompt(b,cot=cot,perception=False)
        r['completion'] = (core.render_cot_completion(*synthesize_reasoning(b,scored,random.Random(i)))
                           if cot else core.render_completion(scored[0].move))
        r['cot'] = cot
    return r


if __name__ == '__main__':
    from itertools import islice
    DIR.mkdir(exist_ok=True)
    import sys
    extend = '--extend' in sys.argv
    with multiprocessing.Pool(6,initializer=init) as pool:
        jobs = games(Path('/tmp/inkgames.zst'))
        if extend:
            jobs = islice(jobs,50120,None)
        for name,n in ([('extra',50000)] if extend else [('holdout',120),('pilot',50000)]):
            path = DIR / (name+'.jsonl')
            with path.with_suffix('.tmp').open('w') as out:
                count = 0
                for r in pool.imap(label,islice(jobs,n),chunksize=12):
                    print(json.dumps(r),file=out)
                    count += 1
                if count != n:
                    raise ValueError('not enough games')
            path.with_suffix('.tmp').replace(path)
            print(name,hashlib.sha256(path.read_bytes()).hexdigest())
