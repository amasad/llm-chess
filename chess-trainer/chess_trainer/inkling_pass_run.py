"""Relay an already provisioned one-off diagnostic, never rent a machine.

A lost SSH stream cannot trigger a second GPU rental. The host expires
independently; a retry reuses its completed, hash-bound chunks. Only a
specific host ID may be used; never borrow another experiment's machine.
"""
import ipaddress
import os
from pathlib import Path
import subprocess
import sys
from . import lambda_lab
from .run_status import RunStatus


def trace(passes):
    arm=Path(os.environ['LANE_ARM_FILE'])
    host=os.environ['INKPASS_HOST']
    x, = [x for x in lambda_lab.list_instances() if x['id']==host and x['status']=='active']
    remote='ubuntu@'+str(ipaddress.IPv4Address(x['ip']))
    opts=['-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=15',
          '-o','StrictHostKeyChecking=yes','-o',f'UserKnownHostsFile={lambda_lab.SSH_DIR}/pass_hosts',
          '-i',str(lambda_lab.SSH_KEY_PATH)]
    total={'block':2304,'end':56112}.get(passes[0],640*len(passes))
    rs=RunStatus('inkpass'+''.join(passes),kind='bench',total_steps=total,phase='verify model')
    worker='inkling_cross_worker.py' if passes==['cross'] else 'inkling_trace.py --passes '+' '.join(passes)
    if passes==['block']:
        worker='inkling_block_trace.py'
    if passes==['end']:
        worker='inkling_end_trace.py'
    timeout=1700 if passes==['end'] else 840
    cmd=f'systemctl is-active --quiet lambda-selfterm && flock -n pass.lock timeout {timeout} python3 -u '+worker
    try:
        with subprocess.Popen(['ssh',*opts,remote,cmd],stdout=subprocess.PIPE,text=True) as proc:
            for line in proc.stdout:
                print(line,end='',flush=True)
                if not arm.is_file():
                    proc.terminate()
                    rs.fail('arm removed')
                    raise SystemExit(4)
                if line.startswith('saved '):
                    words=line.split()
                    rs.update(step=640*passes.index(words[4])+int(words[1]),phase='through pass '+words[4],force=True)
            if proc.wait():
                raise RuntimeError('trace worker failed')
        rs.finish(step=total,note='GPU chunks sealed')
    except Exception as exc:
        rs.fail(str(exc))
        raise


if __name__=='__main__':
    if sys.argv[1:] not in (['3'],['1','2'],['cross'],['block'],['end']):
        raise SystemExit('choose full trace (3), bypass (1 2), balanced test (cross), blockers (block), or endgames (end)')
    trace(sys.argv[1:])
