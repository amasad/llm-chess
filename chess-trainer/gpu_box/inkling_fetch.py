"""Only fetch public data on the disposable host. Validate before loading."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import time
import urllib.request as web
from inkling_inputs import MODEL, REV, SHA, WEIGHTS, verify

SIZE = 19526019168
CHUNK = 32 << 20


def fetch(name,size):
    if Path(name).exists():
        verify(name)
        return
    url = f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}'
    tmp = Path(name+'.part')
    with tmp.open('wb') as f:
        f.truncate(size)
        def block(start):
            end = min(start+CHUNK,size)-1
            for attempt in range(3):
                try:
                    request=web.Request(url,headers={'Range':f'bytes={start}-{end}'})
                    with web.urlopen(request,timeout=60) as r:
                        if r.status==206 and r.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':
                            raise ValueError('wrong range')
                        if r.status!=206 and size>CHUNK:
                            raise ValueError('no byte ranges')
                        data=r.read(CHUNK+1)
                        if len(data)!=end-start+1 or os.pwrite(f.fileno(),data,start)!=len(data):
                            raise ValueError('partial chunk')
                        return len(data)
                except Exception as exc:
                    if attempt==2:
                        raise RuntimeError(f'fetch failed at {start}: {type(exc).__name__}') from None
                    time.sleep(2**attempt)
        with ThreadPoolExecutor(8) as pool:
            for i,_ in enumerate(pool.map(block,range(0,size,CHUNK))):
                if i%64==0: print(name,i,'blocks',flush=True)
    tmp.replace(name)
    verify(name)
    print('verified',name,flush=True)


if __name__=='__main__':
    fetch('config.json',2128)
    fetch(WEIGHTS,SIZE)
