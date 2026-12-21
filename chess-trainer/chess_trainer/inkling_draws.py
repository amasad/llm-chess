"""Offline diagnostic, not adjudication. Evaluate the position before a
repetition cycle, not the final board where a draw is already available.
"""
import chess.engine, json, shutil
from .inkling_games import replay,ROOT,write


def analyze(size=50000):
    records=[]
    with chess.engine.SimpleEngine.popen_uci(shutil.which('stockfish')) as sf:
        for opponent in ['base','qwen']:
            games=json.loads((ROOT/f'inkling_{size}_vs_{opponent}.json').read_text())['games']
            for i,g in enumerate(games):
                b=replay(g)
                if b.outcome(claim_draw=True).termination!=chess.Termination.THREEFOLD_REPETITION:
                    continue
                # First appearance of the repeated board, accounting for prospective claims.
                if not b.is_repetition(3):
                    for m in list(b.legal_moves):
                        b.push(m)
                        if b.is_repetition(3):
                            break
                        b.pop()
                assert b.is_repetition(3)
                key=b.fen().split()[:4]
                while b.move_stack:
                    b.pop()
                    if b.fen().split()[:4]==key and not b.is_repetition(2):
                        break
                assert b.fen().split()[:4]==key
                score=sf.analyse(b,chess.engine.Limit(nodes=100000),game=object())['score'].pov(g['white'])
                records.append(dict(opponent=opponent,index=i,ply=b.ply(),fen=b.fen(),cp=score.score(mate_score=10000)))
    write(ROOT/f'inkling_repetitions_{size}.json',records)
    for opp in ['base','qwen']:
        values=[r['cp'] for r in records if r['opponent']==opp]
        print(opp,values,sum(x>=300 for x in values),sum(x<=-300 for x in values))


if __name__=='__main__':
    analyze(100000)
