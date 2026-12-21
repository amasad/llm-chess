"""One-pass LoRA, staged checkpoints. An interrupted stage replays from the
last optimizer state, with its original spend still charged against the cap.
"""
import fcntl, json, math, os
from collections import deque
import tinker
from . import consumption_ledger as ledger, object_store
from .inkling_eval import DIR, ROOT, HOLD, HOLD_SHA, MODEL, digest, evaluate, tokenizer, write, reserve
from .tinker_io import build_sft_datum_from_ids
from .run_status import RunStatus

RUN='inkling50k'
STATE=ROOT/'inkling_pilot.json'
DATA=DIR/'pilot.jsonl'
KEY='lichess_nov26_sf6k_inkling'
RECIPE=dict(model=MODEL,holdout=HOLD_SHA,rank=16,lr=0.0002,seed=42,batch=96,stages=[5000,20000,50000])


def prepare(tok):
    if STATE.exists():
        doc=json.loads(STATE.read_text())
        if doc['recipe']!=RECIPE:
            raise ValueError('recipe changed')
        if not DATA.exists() and not object_store.download_file(doc['key'],str(DATA)):
            raise ValueError('cannot recover corpus')
        if digest(DATA)!=doc['sha']:
            raise ValueError('corpus changed')
    rows=list(map(json.loads,DATA.read_text().splitlines()))
    test=list(map(json.loads,HOLD.read_text().splitlines()))
    keys={' '.join(r['fen'].split()[:4]) for r in rows+test}
    if len(rows)!=50000 or len(keys)!=50120:
        raise ValueError('overlap or missing rows')
    if any(sum(r['cot'] for r in rows[:n])*100!=8*n for n in RECIPE['stages']):
        raise ValueError('blend mismatch')
    encoded=[(tok.encode(r['prompt']).ids,tok.encode(r['completion']).ids) for r in rows]
    if max(len(a)+len(b) for a,b in encoded)>2048:
        raise ValueError('unexpected length')
    if not STATE.exists():
        ids=ledger.row_ids(rows,ledger.SCHEME_FEN)
        proof=ledger.assert_fresh(KEY,ids,pool_rows=len(rows))
        sha=digest(DATA)
        key=f'chess-trainer/inkling/{sha}.jsonl'
        if not object_store.upload_file(str(DATA),key):
            raise ValueError('corpus backup failed')
        doc=dict(recipe=RECIPE,sha=sha,key=key,proof=proof,stages=[],
                 tokens=sum(len(a)+len(b) for a,b in encoded),
                 explanation_loss_tokens=sum(len(b) for (_,b),r in zip(encoded,rows) if r['cot']))
        write(STATE,doc)
    ledger.declare(str(DATA),sets=[dict(key=KEY,scheme=ledger.SCHEME_FEN,rows=len(rows),ids=ledger.row_ids(rows,ledger.SCHEME_FEN))])
    return encoded,doc


def train(client,encoded,start,end,rs):
    queue=deque()
    def drain():
        step,fb,optim,amount=queue.popleft()
        result=fb.result(timeout=240)
        optim.result(timeout=240)
        loss=result.metrics.get('loss:sum',result.metrics.get('loss'))
        if loss is not None and not math.isfinite(loss):
            raise ValueError('nonfinite loss')
        rs.update(step=step,phase='training',metrics={'loss_sum':loss,'reserved_usd':amount})
    for i in range(start,end,RECIPE['batch']):
        batch=encoded[i:min(end,i+RECIPE['batch'])]
        data=[build_sft_datum_from_ids(a,b) for a,b in batch]
        amount=reserve('train',sum(len(a)+len(b) for a,b in batch),.75)
        fb=client.forward_backward(data,'cross_entropy')
        opt=client.optim_step(tinker.types.AdamParams(learning_rate=RECIPE['lr']))
        queue.append((i+len(batch),fb,opt,amount))
        if len(queue)>=8 or i==0:
            drain()
    while queue:
        drain()


def run(rs):
    tok=tokenizer()
    encoded,doc=prepare(tok)
    if doc.get('finished'):
        return
    service=tinker.ServiceClient()
    doc['base']=evaluate(service,tok,'base',status=rs)
    write(STATE,doc)
    client=None
    history=[doc['base']['close']]
    start=0
    for idx,end in enumerate(RECIPE['stages']):
        if len(doc['stages'])==idx:
            if client is None:
                future=(service.create_training_client_from_state_with_optimizer(doc['stages'][-1]['state']) if start else
                        service.create_lora_training_client(base_model=MODEL,rank=16,seed=42))
                client=future.result(timeout=180)
                if client.get_info().model_data.model_name!=MODEL:
                    raise ValueError('wrong model')
            train(client,encoded,start,end,rs)
            rs.update(step=end,phase='saving',force=True)
            name=f'inkling-{end}'
            state=client.save_state(name,ttl_seconds=172800).result(timeout=240).path
            path=client.save_weights_for_sampler(name,ttl_seconds=604800).result(timeout=240).path
            doc['stages'].append(dict(rows=end,state=state,path=path))
            write(STATE,doc)
        entry=doc['stages'][idx]
        if end==50000 and not doc.get('recorded'):
            rec=ledger.record_training_run(RUN,kind='sft',dataset_path=str(DATA),rows=end,checkpoint_id=entry['path'])
            if not rec:
                raise RuntimeError('missing consumption record')
            doc['recorded']=True
            write(STATE,doc)
        metrics=evaluate(service,tok,str(end),entry['path'],rs)
        entry['metrics']=metrics
        write(STATE,doc)
        rs.record_bench_once(end,record_key=str(end),greedy={'legal_rate':metrics['greedy']/120},sampled={'legal_rate':metrics['sampled']/120},static=metrics)
        history.append(metrics['close'])
        if len(history)>=3 and history[-1]<history[-2]<history[-3]:
            doc['stop']='two consecutive declines in near-best count'
            break
        start=end
    doc['finished']=True
    write(STATE,doc)


if __name__=='__main__':
    if not os.environ.get('LANE_ARM_FILE'):
        raise SystemExit('Requires explicit lane arm')
    with (DIR/'train.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rs=RunStatus(RUN,kind='sft',total_steps=50000,phase='preflight')
        try:
            run(rs)
            rs.finish(note='static evaluation complete')
        except Exception as e:
            rs.fail(str(e)[:300]); raise
