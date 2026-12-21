"""Freeze the replay, including every token ID. Run from the workspace root.

The GPU worker needs only Python and its preinstalled torch. No git checkout,
registry, credentials, untrusted pickles or executable remote model code.
"""
import hashlib
import json
from pathlib import Path

MODEL = 'thinkingmachines/Inkling-2-Mini-Base'
REV = 'b733a3f3232b24bf3f8015d80ca16705d972d40a'
WEIGHTS = 'model-00001-of-00001.safetensors'
SHA = {
    'pass_inputs.json':'4a0b7a2cd957e756c0cde93429d460673a985a0ec357f0d3df49446a9665a78b',
    'config.json':'cd497f62c2e3f94a5a4ae325f6bb2bce538e5649b868301a75d803693644a17a',
    WEIGHTS:'7a728d33fe4b5f3a385ba147330cbbf57590419eb2c11eab6af85d04656480b0',
    'adapter_model.safetensors':'3a7942aff9bdaf88dae6621177314d5c2a9723aa854c92b5277b0acaab037752',
    'adapter_config.json':'57d0cf5c97642f8604766f3940adb82fa90441abbb6f622ef770d37dbcf9420c',
}


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest() if hasattr(hashlib,'file_digest') else stream_sha(f)


def stream_sha(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(4<<20), b''):
        h.update(b)
    return h.hexdigest()


def verify(filename):
    if sha(filename) != SHA[filename]:
        raise ValueError('Wrong bytes: '+filename)


def freeze():
    from chess_trainer.inkling_check_swap import SWAP, SWAP_SHA, DEST, validate, prompt, tokenizer, DIR
    from chess_trainer.inkling_probe import TOKEN_SHA
    if sha(SWAP)!=SWAP_SHA or sha(DEST)!='028f447026c5cf9dcd51c6c6dd5f1c7098c188bb2387b55351e9e6ecaf2af4bc':
        raise ValueError('changed pack')
    tok=tokenizer()
    samples = []
    for row in json.loads(SWAP.read_text()):
        for board in validate(row):
            for u in row['moves']:
                ids=prompt(tok,board,u,'pgn')[:-1]
                if not all(tok.encode(tok.decode(ids)+c).ids == ids+[t] for c,t in (('+',10),('#',2))):
                    raise ValueError('token seam')
                samples.append(ids)
    out=DIR/'pass_inputs.json'
    out.write_text(json.dumps(dict(pack=SWAP_SHA,tokenizer=TOKEN_SHA,ids=samples),separators=(',',':')))
    print(len(samples), 'inputs',sum(map(len,samples)), 'tokens',sha(out))


if __name__=='__main__':
    freeze()
