"""Cue the mate distance without revealing the answer; same legal-set scorer."""
import json,tinker
from .inkling_eval import ROOT,tokenizer,board,rank,core,write,digest
from .inkling_conversion_games import PACK
from .inkling_edit import PARENT

class MateCue:
    def __init__(self,tok,n):self.tok,self.n=tok,n
    def encode(self,text):
        if text.endswith('Best move (UCI):'):
            text=text.removesuffix('Best move (UCI):')+f'Forced checkmate in {self.n}. Find the mating move.\nBest move (UCI):'
        return self.tok.encode(text)

if __name__=='__main__':
    rows=json.loads(PACK.read_text())
    ref=json.loads((ROOT/'inkconv_parent_first.json').read_text())
    assert ref['pack']==digest(PACK) and ref['model']==PARENT['path']
    client=tinker.ServiceClient().create_sampling_client(model_path=PARENT['path']).result(timeout=90)
    tok=tokenizer()
    dest=ROOT/'inkedit_mate_prompt.json'
    data=json.loads(dest.read_text()) if dest.exists() else {}
    for n in [1,2,3]:
        ids=[i for i,r in enumerate(rows) if r['mate']==n]
        bs=[board(rows[i]) for i in ids]
        cue=MateCue(tok,n)
        assert all(cue.encode(core.render_prompt(b,perception=False)).ids!=tok.encode(core.render_prompt(b,perception=False)).ids for b in bs)
        if str(n) not in data:
            data[str(n)]=[d for j in range(0,len(bs),6) for d in rank(client,cue,bs[j:j+6],'mate-cue')]
            write(dest,data)
        for label,scores in [('normal',[ref['scores'][i] for i in ids]),('cue',[d['scores'] for d in data[str(n)]])]:
            values=[rows[i]['moves'][max(s,key=s.get)] for i,s in zip(ids,scores,strict=True)]
            print(n,label,len(ids),sum(v==10000-n for v in values),sum(v>9900 for v in values))
