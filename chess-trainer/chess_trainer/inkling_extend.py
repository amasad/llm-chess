"""One extra disjoint 50k tranche; no changes to rank, task or policy."""
import fcntl, json, os
import tinker
from .inkling_train import DIR,ROOT,STATE,DATA,KEY,RECIPE,ledger,object_store,train,RunStatus
from .inkling_eval import digest,tokenizer,write,evaluate,HOLD,BOOK
from .inkling_games import match

EXTRA=DIR/'extra.jsonl'
SHA='27222ba75298e7828ae666d077a0c67f838587d38917c9892f36bc7d8a7ccac9'
DEST=ROOT/'inkling_extension.json'
RUN='inkling100k'


def extend(rs):
    parent=json.loads(STATE.read_text())
    orig=parent['stages'][-1]
    if parent['recipe']!=RECIPE or orig['rows']!=50000 or digest(DATA)!=parent['sha'] or digest(EXTRA)!=SHA:
        raise ValueError('prefix changed')
    tok=tokenizer()
    rows=list(map(json.loads,EXTRA.read_text().splitlines()))
    keys={' '.join(json.loads(line)['fen'].split()[:4]) for p in [DATA,EXTRA,HOLD] for line in p.read_text().splitlines()}
    if len(keys)!=100120 or len(rows)!=50000 or sum(r['cot'] for r in rows)!=4000:
        raise ValueError('freshness failed')
    encoded=[(tok.encode(r['prompt']).ids,tok.encode(r['completion']).ids) for r in rows]
    if DEST.exists():
        doc=json.loads(DEST.read_text())
        if doc['sha']!=SHA or doc['parent']!=orig['state']:
            raise ValueError('continuation mismatch')
    else:
        ids=ledger.row_ids(rows,ledger.SCHEME_FEN)
        proof=ledger.assert_fresh(KEY,ids,pool_rows=100000)
        key=f'chess-trainer/inkling/{SHA}.jsonl'
        if not object_store.upload_file(str(EXTRA),key):
            raise RuntimeError('backup failed')
        doc=dict(parent=orig['state'],key=key,sha=SHA,proof=proof,rows=100000,
                 tokens=sum(len(a)+len(b) for a,b in encoded),
                 explanation_loss_tokens=sum(len(b) for (_,b),r in zip(encoded,rows) if r['cot']))
        ledger.declare(str(EXTRA),sets=[dict(key=KEY,scheme=ledger.SCHEME_FEN,rows=50000,ids=ids)])
        write(DEST,doc)
    service=tinker.ServiceClient()
    if 'path' not in doc:
        if sum(x[2] for x in json.loads(BOOK.read_text()))/1e6 + doc['tokens']*.75e-6 > 35:
            raise RuntimeError('reserve games before training')
        client=service.create_training_client_from_state_with_optimizer(doc.get('mid',orig['state'])).result(timeout=180)
        # Split once to retain optimizer state on an interrupted continuation.
        start=0
        if 'mid' in doc:
            start=25000
        for end in [25000,50000]:
            if end<=start:
                continue
            train(client,encoded,start,end,rs)
            rs.update(step=end,phase='saving',force=True)
            doc['mid' if end==25000 else 'state']=client.save_state(f'ink-{50000+end}',ttl_seconds=172800).result(timeout=240).path
            write(DEST,doc)
            start=end
        doc['path']=client.save_weights_for_sampler('ink-100k',ttl_seconds=604800).result(timeout=240).path
        write(DEST,doc)
    if not doc.get('recorded'):
        if not ledger.record_training_run(RUN,kind='sft',dataset_path=str(EXTRA),rows=50000,checkpoint_id=doc['path']):
            raise RuntimeError('ledger failed')
        doc['recorded']=True
        write(DEST,doc)
    doc['metrics']=evaluate(service,tok,'100000',doc['path'],rs)
    write(DEST,doc)
    rs.finish(note=str(doc['metrics']))
    return service,tok,doc


if __name__=='__main__':
    if not os.getenv('LANE_ARM_FILE'):
        raise SystemExit('requires explicit lane arm')
    with (DIR/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rs=RunStatus(RUN,kind='sft',total_steps=50000,phase='preflight')
        try:
            service,tok,doc=extend(rs)
            for opp in ['base','qwen']:
                rs=RunStatus('ink100000_'+opp,kind='bench',total_steps=2280)
                counts=match(service,tok,doc,opp,rs)
                rs.finish(note=str(counts))
        except Exception as e:
            rs.fail(str(e)[:300]);raise
