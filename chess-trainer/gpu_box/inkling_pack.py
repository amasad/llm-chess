"""Pack the 640 raw probes on the rented host, then check the transfer hash."""
import json
import numpy as np
import sys
from pathlib import Path
from inkling_inputs import sha

for arg in sys.argv[1:]:
    folder=Path('trace'+str(int(arg)))
    identity=(folder/'identity.json').read_text()
    chunks=[np.load(folder/f'{i}.npz') for i in range(0,640,json.loads(identity)['chunk'])]
    data={k:np.concatenate([a[k] for a in chunks]) for k in ['states','logp']}
    if not np.array_equal(np.load(folder/'scores.npy'),data['logp']):
        raise ValueError('partial results')
    path=f'pass{arg}.npz'
    np.savez_compressed(path,identity=identity,**data)
    print(path,sha(path),flush=True)
