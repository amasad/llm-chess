"""Connect the frozen experiment to an already provisioned score process.

An explicit command after '--' must run transfer_run.py on the verified
device. No host or credential is stored in the evidence. No rental or
training is triggered by a replay. Terminate the machine after collection.
"""
import base64
import json
import subprocess
import sys
import zlib

import numpy as np

from .transfer_match import freeze, play, HOME, ROOT, q, read, previous
from .run_status import RunStatus


def validate(stamp):
    with np.load(HOME/"motifs.npz",allow_pickle=False) as f:
        if json.loads(str(f["lineage"]))["manifest"]!=stamp:
            raise ValueError("unbound puzzle evidence")
        if not all(np.isfinite(f[k]).all() for k in f.files if k!="lineage"):
            raise ValueError("invalid log probabilities")
        norm=previous.verify_fit()["parent_norm"]
        if abs(np.linalg.norm(f["step"].astype("f8"))/norm-.12)>1e-5:
            raise ValueError("incorrect increment")
        result=previous.prev.parity(f)
        print("parity",result,flush=True)
        return result


def drive(command):
    stamp=freeze()
    validate(stamp)
    if (HOME/"matches.json").exists():
        raise ValueError("games already collected")
    rs=RunStatus("transfer_games",kind="eval",total_steps=160)
    try:
        with subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,
                              bufsize=1) as process:
            if process.stdout.readline().strip()!="READY "+stamp:
                raise ValueError("score server failed to identify the study")
            print("scorer ready",flush=True)
            def pipe(request):
                raw=json.dumps(request,separators=(",",":")).encode()
                packet=base64.b64encode(zlib.compress(raw,1)).decode()
                print(packet,file=process.stdin,flush=True)
                return json.loads(process.stdout.readline())
            try:
                record=play(stamp,pipe,rs)
                print("quit",file=process.stdin,flush=True)
                if process.wait(timeout=40):
                    raise RuntimeError("scorer exited abnormally")
            finally:
                if process.poll() is None:
                    process.terminate()
        q.seal(HOME/"matches.json",record)
        rs.update(step=160,phase="sealed",force=True)
        rs.finish(note=f"recorded {len(record['games'])} games")
        print("games sealed",len(record["games"]),flush=True)
    except BaseException as exc:
        rs.fail(type(exc).__name__)
        raise


if __name__=="__main__":
    if sys.argv[1]=="--":
        drive(sys.argv[2:])
    else:
        validate(freeze())
