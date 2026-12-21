"""Check all game records on a fresh checkout, without models or Syzygy.

For full verification, pull the score archive and rerun play against the
same tablebase. For the strongest check, additionally fit both vectors and
compare the independent CPU projection with every saved GPU score.
"""
import argparse
import json
from pathlib import Path

import chess
import numpy as np
from . import inkling_end_fit as weights
from .inkling_end_board import PIECES, digest
from .inkling_end_data import checked, START_SHA, TEACHER_SHA, trace, archive
from .inkling_end_play import (SCORES, GAMES, ARMS, FROZEN, PATCH, evaluate,
                               projections, summary, terminal)
from .inkling_end_teacher import LABELS, STARTS


def transcript(row,line):
    b=chess.Board(row['fen'])
    if not b.is_valid() or not b.turn or row['dtz']<3 or row['dtz']%2==0:
        raise ValueError('invalid start')
    for u in line['moves'].split():
        if terminal(b) or chess.Move.from_uci(u) not in b.legal_moves:
            raise ValueError('move after result or illegal move')
        b.push_uci(u)
    outcome=terminal(b)
    if not outcome or outcome!=line['end']:
        raise ValueError('not the recorded outcome')
    if outcome=='checkmate' and (b.turn or len(b.move_stack)<row['dtz']):
        raise ValueError('mate earlier than possible against this defense')
    return b


def verify(games):
    starts=checked(STARTS,START_SHA)
    if (games['starts']!=START_SHA or set(games['domains'])!=set(PIECES)
            or games['frozen']!=digest(FROZEN)):
        raise ValueError('wrong games, intervention or starts')
    reports={}
    for kind in PIECES:
        pack=games['domains'][kind]
        records=pack['games']
        if set(records)!=set(ARMS)|{'geometry'} or len(starts[kind])!=256:
            raise ValueError('incomplete games')
        for lines in records.values():
            for row,line in zip(starts[kind],lines,strict=True):
                transcript(row,line)
        reports[kind]=summary(records,starts[kind])
        if pack['summary']!=reports[kind]:
            raise ValueError('derived counts disagree')
    return reports


def verify_followups():
    """Check both search experiments from tracked moves alone, offline."""
    from . import inkling_end_search as search
    from . import inkling_end_confirm as confirm
    from . import inkling_end_progress as progress
    for path,pack,frozen in [(search.GAMES,search.PACK,FROZEN),
                             (confirm.GAMES,progress.PACK,progress.FROZEN)]:
        games=json.loads(path.read_text())
        starts=checked(pack,games['starts'])
        if games['frozen']!=digest(frozen) or set(games['domains'])!=set(PIECES):
            raise ValueError('wrong search experiment')
        for k in PIECES:
            rows=starts[k]
            domain=games['domains'][k]
            played=domain['games']
            if len(rows)!=256 or any(row['dtz']<9 for row in rows):
                raise ValueError('bad start sample')
            if pack==search.PACK:
                if set(played)!=set(ARMS)|{'geometry','constant','direct'}:
                    raise ValueError('missing comparison')
                report=search.report(played,rows)
            else:
                report=confirm.report(played)
            if report!=domain['summary']:
                raise ValueError('derived results disagree')
            for lines in played.values():
                for row,line in zip(rows,lines,strict=True):
                    transcript(row,line)
            print(path.name,k,report['mates'],'passed:',report['passed'])


def refit(pull=False):
    meta=json.loads(FROZEN.read_text())
    if (meta['source']!=digest(Path(weights.__file__)) or meta['teacher']!=TEACHER_SHA
            or meta['patch']!=digest(PATCH)):
        raise ValueError('wrong fit')
    labels=checked(LABELS,TEACHER_SHA)
    measured=projections()
    errors={}
    with np.load(PATCH,allow_pickle=False) as patch:
        for i,kind in enumerate(PIECES):
            x,head,_=trace(kind,'pull' if pull else None)
            if digest(weights.DIR/f'pass_end_{kind}.npz')!=meta['traces'][kind]:
                raise ValueError('wrong features')
            # Fit on A, apply on B, never learn a single row from both.
            other=weights.ALT[kind]
            fit=weights.fit(x,head,labels[kind],2448+i)
            np.testing.assert_array_equal(fit,patch[other])
            # Independently project *all* arms on CPU, not the two-column
            # capture (different GPU reduction order from the wide head).
            cpu=weights.project(x,patch[kind],weights.bf16(x@head.T))
            diff=abs(cpu-measured[kind])
            errors[kind]=np.max(diff,axis=0).tolist()
            if np.max(diff)>.1 or np.max(np.mean(diff,axis=0))>.0001:
                raise ValueError('inconsistent logits')
    return errors


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--play',action='store_true',help='also verify every policy decision')
    parser.add_argument('--followups',action='store_true',help='replay subsequent transcripts as well')
    parser.add_argument('--refit',action='store_true')
    parser.add_argument('--pull',action='store_true',help='download missing model evidence')
    args=parser.parse_args()
    records=json.loads(GAMES.read_text())
    print(json.dumps(verify(records),indent=2))
    if args.followups:
        verify_followups()
    if args.play or args.refit:
        if args.pull:
            archive(SCORES,'pull')
        if evaluate()!=records:
            raise ValueError('policy replay mismatch')
    if args.refit:
        if args.pull:
            archive(PATCH,'pull')
        print('Maximum CPU/GPU odds differences',refit(args.pull))


if __name__=='__main__':
    main()
