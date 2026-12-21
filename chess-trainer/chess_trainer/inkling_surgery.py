"""Reversible intervention on the trained loop attention outputs, no gradients.
For B A = U S V', B <- (I - u u') B subtracts the dominant output
component from the *adapter branch* each pass. Never edits the base.
"""
import fcntl,json,os,shutil
import numpy as np
from safetensors import safe_open
from .inkling_edit import EXPORT,SHA,WEIGHTS,verify,sampler,upload,PARENT
from .inkling_eval import DIR,ROOT,HOLD,rank,tokenizer,digest,write,board,tinker
from .inkling_conversion_games import PACK,select
from .run_status import RunStatus
import chess, chess.engine

CASES=ROOT/'inkedit_cases.json'
MODES=('original','project','random')


def component(a,b,rng,sham):
    # SVD in two small orthonormal bases; no dense weight reconstruction.
    q,r=np.linalg.qr(b.astype(float))
    p,t=np.linalg.qr(a.T.astype(float))
    u,s,v=np.linalg.svd(r@t.T)
    left=q@u[:,0]
    if sham:
        left=rng.normal(size=len(left))
        left/=np.linalg.norm(left)
    # Same right vector and singular amplitude; scramble output direction.
    delta=np.outer(left,s[0]*v[0]@np.linalg.inv(t.T))
    return (b-delta).astype('float32'),float(s[0]),float(s[0]**2/(s@s))


def build(mode):
    folder=DIR/('edit_'+mode)
    folder.mkdir(exist_ok=True)
    out=folder/WEIGHTS
    shutil.copyfile(EXPORT/WEIGHTS,out)
    rng=np.random.default_rng(5091)
    report=[]
    with out.open('r+b') as f,safe_open(EXPORT/WEIGHTS,framework='np') as src:
        h=json.loads(f.read(int.from_bytes(f.read(8),'little')))
        base=f.tell()
        for i in range(6,18):
            stem=f'language_model.layers.{i}.attn.wo_ud.lora_'
            a,b=[src.get_tensor(stem+x+'.weight') for x in 'AB']
            edited,norm,share=component(a,b,rng,mode=='random')
            item=h[stem+'B.weight']
            start,end=item['data_offsets']
            if item['dtype']!='F32' or edited.nbytes!=end-start:raise ValueError('dtype')
            f.seek(base+start);f.write(edited.tobytes())
            report.append(dict(layer=i,norm=norm,share=share))
    return folder,report


def cases():
    rows=json.loads(PACK.read_text())
    games=json.loads((ROOT/'inkconv_parent_extended.json').read_text())['games']
    out=[]
    with chess.engine.SimpleEngine.popen_uci(shutil.which('stockfish')) as sf:
        for i,moves in zip(select(rows),games,strict=True):
            b=board(rows[i]); prior={};pair=None
            for j,u in enumerate(moves):
                pos=' '.join(b.fen().split()[:4]);before=b.copy()
                b.push_uci(u)
                if j%2==0 and b.is_repetition(2) and pos in prior:
                    pair=(prior[pos],before,u)
                prior.setdefault(pos,before)
            if not pair or not b.is_repetition(3):continue
            early,late,u=pair
            # Evaluate alternatives with full history; repetition may be a save.
            scores={}
            for info in sf.analyse(late,chess.engine.Limit(nodes=140000),multipv=late.legal_moves.count(),game=object()):
                scores[info['pv'][0].uci()]=info['score'].pov(late.turn).score(mate_score=10000)
            repeats=[]
            for m in late.legal_moves:
                late.push(m)
                if late.is_repetition(2):repeats.append(m.uci())
                late.pop()
            good=[m for m,v in scores.items() if m not in repeats and v>=300]
            if u not in repeats or len(scores)!=late.legal_moves.count():raise ValueError('bad case')
            for tag,x in [('early',early),('late',late)]:
                out.append(dict(tag=tag,id=i,history=' '.join(m.uci() for m in x.move_stack),fen=x.fen(),original=u,repeats=repeats,good=good,cp=scores))
    for i,r in enumerate(rows):
        if r['mate'] and i not in select(rows):out.append(dict(r,tag='mate',id=i))
    for i,r in enumerate(map(json.loads,HOLD.read_text().splitlines())):
        if 16<=i<56:out.append(dict(r,tag='ordinary',id=i))
    write(CASES,out)
    return out


def run(mode,service,rs):
    verify()
    parity=json.loads((ROOT/'inkedit_parity.json').read_text())
    if not parity['passed'] or parity['parent']!=PARENT['path'] or parity['sha']!=SHA:raise ValueError('parity')
    rows=json.loads(CASES.read_text())
    tok=tokenizer()
    dest=ROOT/f'inkedit_{mode}.json'
    if mode=='original':
        sha=SHA;changes=[]
    else:
        folder,changes=build(mode);sha=digest(folder/WEIGHTS)
    identity=dict(mode=mode,sha=sha,pack=digest(CASES),parent=PARENT['path'])
    data=json.loads(dest.read_text()) if dest.exists() else dict(identity=identity,changes=changes,results=[])
    if data['identity']!=identity:raise ValueError('identity changed')
    res=data['results']
    if len(res)<len(rows):
        if mode=='original':client=service.create_sampling_client(model_path=PARENT['path']).result(timeout=120)
        else:client=sampler(service,upload(tinker.RestClient(),folder,'loop_'+mode))
        while len(res)<len(rows):
            i=len(res)
            res.extend(rank(client,tok,[board(r) for r in rows[i:i+6]],'inkedit-'+mode))
            write(dest,data);rs.update(step=len(res),phase=mode)
    rs.finish(note='scores saved')


if __name__=='__main__':
    if not os.getenv('LANE_ARM_FILE'):raise SystemExit('explicit arm required')
    with (DIR/'edit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        service=tinker.ServiceClient()
        for mode in MODES:
            rs=RunStatus('inkedit_'+mode,kind='bench',total_steps=len(json.loads(CASES.read_text())),phase='prepare')
            try:run(mode,service,rs)
            except Exception as exc:
                rs.fail(type(exc).__name__);raise
