"""Bounded evaluation for the single authorized Inkling pilot. No serving pointers."""
import fcntl, hashlib, json, math, os
from pathlib import Path
import chess, tinker
from tokenizers import Tokenizer
from .inkling_data import DIR, core
from .inkling_probe import ROOT, MODEL, TOKEN_SHA

HOLD = ROOT/'inkling_holdout.jsonl'
HOLD_SHA = '8512156db911ce7ecd0fd0515d4f5589099babfeeb4116a4469d561b71c9f308'
BOOK = ROOT/'inkling_spend.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix('.new')
    with tmp.open('w') as f:
        json.dump(data,f,allow_nan=False,indent=1)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def reserve(label, tokens, rate):
    # Do not refund failed or interrupted submissions. Full uncached token prices,
    # doubled for transport uncertainty; reserve $15 separately for expiring saves.
    if os.getenv('LANE_ARM_FILE') and not Path(os.environ['LANE_ARM_FILE']).exists():
        raise SystemExit(4)
    with (DIR/'cost.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = json.loads(BOOK.read_text())
        cost = math.ceil(tokens*rate)
        total = sum(x[2] for x in data)+cost
        # Count the full quoted host exposure even after an early shutdown.
        # A separate ledger (e.g. an isolated test) has no host rental.
        host = BOOK.with_name('inkpass_host.json')
        blocker = BOOK.with_name('inkblock_host.json')
        endgame = BOOK.with_name('inkend_host.json')
        ceiling = 84_000_000
        if not host.exists() and (blocker.exists() or
                (BOOK.name == 'inkling_spend.json' and any(r[0]=='inkpass-confirm' for r in data))):
            raise RuntimeError('missing host allocation')
        if not blocker.exists() and (endgame.exists() or BOOK.with_name('inkblock_frozen.json').exists()):
            raise RuntimeError('missing blocker allocation')
        if not endgame.exists() and BOOK.with_name('inkend_frozen.json').exists():
            raise RuntimeError('missing endgame allocation')
        exposure = 0
        for receipt in (host, blocker, endgame):
            if not receipt.exists():
                continue
            quoted = math.ceil(1e6 * json.loads(receipt.read_text())['exposure_usd'])
            if quoted <= 0:
                raise RuntimeError('invalid host allocation')
            exposure += quoted
        ceiling = min(ceiling, 85_000_000 - exposure)
        if 2*total > ceiling or tokens<=0 or rate<=0:
            raise RuntimeError('spending guard')
        data.append([label,tokens,cost])
        write(BOOK,data)
        return total/1e6


def tokenizer():
    p=DIR/'tokenizer.json'
    if digest(p)!=TOKEN_SHA or digest(HOLD)!=HOLD_SHA:
        raise ValueError('instrument changed')
    return Tokenizer.from_file(str(p))


def model_input(ids):
    return tinker.types.ModelInput.from_ints(ids)


def board(r):
    b=chess.Board()
    for u in r['history'].split():
        b.push_uci(u)
    if b.fen()!=r['fen']:
        raise ValueError('history mismatch')
    return b


QWEN = 'Qwen/Qwen3-8B'


class QwenTokens:
    def __init__(self, client):
        if client.get_base_model()!=QWEN:
            raise ValueError('wrong Qwen model')
        self.inner=client.get_tokenizer()

    def encode(self,text):
        from types import SimpleNamespace
        return SimpleNamespace(ids=self.inner.encode(text,add_special_tokens=False))

    def decode(self,ids):
        return self.inner.decode(ids,skip_special_tokens=True)


def rank(client, tok, boards, label, raw=False):
    prompts=[tok.encode(core.render_prompt(b,perception=False)).ids for b in boards]
    candidates=[{m.uci():tok.encode(core.render_completion(m)).ids for m in b.legal_moves} for b in boards]
    count=sum(len(p)+len(c) for p,ms in zip(prompts,candidates) for c in ms.values())
    rate=.195 if isinstance(tok,QwenTokens) else .15
    reserve(label+'-score',count,rate)
    if raw:
        reserve(label+'-sample',sum(len(p)+40 for p in prompts)*2,rate)
    pending=[]
    for p, ms in zip(prompts,candidates):
        futures={u:client.compute_logprobs(model_input(p+c)) for u,c in ms.items()}
        samples=[client.sample(model_input(p),1,tinker.types.SamplingParams(max_tokens=10,temperature=t,seed=842)) for t in (0,.7)] if raw else []
        pending.append((p,ms,futures,samples))
    results=[]
    for p,ms,futures,samples in pending:
        scores={}
        for u,f in futures.items():
            lp=f.result(timeout=90)[len(p):]
            if len(lp)!=len(ms[u]) or not all(x is not None and math.isfinite(x) for x in lp):
                raise ValueError('invalid candidate scores')
            scores[u]=sum(lp)
        texts=[tok.decode(f.result(timeout=90).sequences[0].tokens) for f in samples]
        results.append(dict(pick=max(scores,key=scores.get),scores=scores,texts=texts))
    return results


def evaluate(service, tok, name, path=None, status=None):
    dest=ROOT/f'inkling_{name}_scores.json'
    rows=list(map(json.loads,HOLD.read_text().splitlines()))
    model=QWEN if name=='qwen' else MODEL
    data=json.loads(dest.read_text()) if dest.exists() else dict(model=model,path=path,pack=HOLD_SHA,results=[])
    if data['model']!=model or data['path']!=path or data['pack']!=HOLD_SHA:
        raise ValueError('identity changed')
    results=data['results']
    if len(results)<len(rows):
        client=service.create_sampling_client(**({'model_path':path} if path else {'base_model':MODEL})).result(timeout=90)
        if model==QWEN:
            tok=QwenTokens(client)
        while len(results)<len(rows):
            i=len(results)
            group=rows[i:i+(8 if i else 1)]
            results.extend(rank(client,tok,[board(r) for r in group],name,True))
            write(dest,data)
            if status:
                status.update(phase=f'{name} eval {len(results)}/120')
    losses=[]
    legal=[0,0]
    for r,d in zip(rows,results,strict=True):
        moves=r['moves']
        if moves.keys()!=d['scores'].keys():
            raise ValueError('incomplete coverage')
        losses.append(max(moves.values())-moves[d['pick']])
        for i,text in enumerate(d['texts']):
            legal[i]+=int((text.split() or [''])[0] in moves)
    summary=dict(greedy=legal[0],sampled=legal[1],close=sum(v<=50 for v in losses),blunders=sum(v>=100 for v in losses),best=losses.count(0))
    print(name,summary,flush=True)
    return summary


if __name__=='__main__':
    evaluate(tinker.ServiceClient(),tokenizer(),'base')
