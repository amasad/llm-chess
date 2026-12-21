"""Inkling 100k controlled fork: one pass per branch, identical optimizer start."""
import fcntl,json,os
import tinker
from .inkling_conversion_data import PACK,META,ARMS,N,key
from .inkling_eval import ROOT,DIR,HOLD,BOOK,digest,tokenizer,write,evaluate,board
from .inkling_train import ledger,object_store,train,RunStatus,RECIPE

PARENT=ROOT/'inkling_extension.json'
DOC=ROOT/'inkconv_run.json'
LANE='inkling_oct26_controlled'


def prepare(tok):
    parent=json.loads(PARENT.read_text())
    design=json.loads(META.read_text())
    if digest(PACK)!=design['pack']:
        raise ValueError('pack mismatch')
    old=set()
    for p in [DIR/'pilot.jsonl',DIR/'extra.jsonl',HOLD]:
        old.update(key(json.loads(line)['fen']) for line in p.read_text().splitlines())
    if len(old)!=100120:raise ValueError('parent rows missing')
    hold=json.loads(PACK.read_text())
    for r in hold:
        if set(r['moves'])!={m.uci() for m in board(r).legal_moves} or max(r['moves'].values())<300:
            raise ValueError('invalid win')
        old.add(key(r['fen']))
    identity=dict(parent=parent['state'],sampler=parent['path'],design=digest(META),recipe=RECIPE)
    doc=json.loads(DOC.read_text()) if DOC.exists() else dict(identity=identity,arms={})
    if doc['identity']!=identity:raise ValueError('experiment changed')
    amounts=[]
    for arm in ARMS:
        p=DIR/f'{arm}.jsonl'
        info=design['arms'][arm]
        if digest(p)!=info['sha']:raise ValueError('corpus changed')
        rows=list(map(json.loads,p.read_text().splitlines()))
        if len(rows)!=N or sum(r['kind']=='cot' for r in rows)!=800:raise ValueError('blend')
        old.update(key(r['fen']) for r in rows)
        amounts.append(info['tokens'])
        if arm not in doc['arms']:
            ids=ledger.row_ids(rows,ledger.SCHEME_FEN)
            proof=ledger.assert_fresh(LANE,ids,pool_rows=20000)
            obj=f"chess-trainer/inkling/{info['sha']}.jsonl"
            if not object_store.upload_file(str(p),obj):raise RuntimeError('backup')
            ledger.declare(str(p),sets=[dict(key=LANE,scheme=ledger.SCHEME_FEN,rows=N,ids=ids)])
            doc['arms'][arm]=dict(proof=proof,key=obj)
    if len(old)!=120200 or max(amounts)>min(amounts)*1.03:raise ValueError('overlap or token imbalance')
    write(DOC,doc)
    return doc


def branch(service,tok,doc,arm,rs):
    p=DIR/f'{arm}.jsonl'
    entry=doc['arms'][arm]
    if 'path' not in entry:
        encoded=[(tok.encode(r['prompt']).ids,tok.encode(r['completion']).ids) for r in map(json.loads,p.read_text().splitlines())]
        if sum(x[2] for x in json.loads(BOOK.read_text()))>34_000_000:raise RuntimeError('reserve games')
        client=service.create_training_client_from_state_with_optimizer(doc['identity']['parent']).result(timeout=180)
        train(client,encoded,0,N,rs)
        entry['state']=client.save_state(arm,ttl_seconds=172800).result(timeout=240).path
        entry['path']=client.save_weights_for_sampler(arm,ttl_seconds=2592000).result(timeout=240).path
        write(DOC,doc)
    if not entry.get('recorded'):
        if not ledger.record_training_run('inkconv_'+arm,kind='sft',dataset_path=str(p),rows=N,checkpoint_id=entry['path']):raise RuntimeError('ledger')
        entry['recorded']=True
        write(DOC,doc)
    rs.update(step=N,phase='general holdout',force=True)
    entry['general']=evaluate(service,tok,'conv_'+arm,entry['path'],rs)
    write(DOC,doc)
    rs.finish(note=str(entry['general']))


if __name__=='__main__':
    if not os.getenv('LANE_ARM_FILE'):raise SystemExit('requires explicit arm')
    with (DIR/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tok=tokenizer()
        doc=prepare(tok)
        service=tinker.ServiceClient()
        for arm in ARMS:
            if 'general' in doc['arms'][arm]:continue
            rs=RunStatus('inkconv_'+arm,kind='sft',total_steps=N,phase='restore')
            try:branch(service,tok,doc,arm,rs)
            except Exception as e:
                rs.fail(str(e)[:250]);raise
