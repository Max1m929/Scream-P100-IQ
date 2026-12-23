#!/usr/bin/env python3
"""Single-user Linux launcher for a known dual-P100 configuration."""
import argparse,hashlib,os,signal,subprocess as sp,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MODEL='72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839'
VISION='8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345'
def verify(p,expected):
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
        digest=h.hexdigest()
    if digest!=expected:raise SystemExit('SHA256 mismatch: '+p.name)
    print(p.name,'SHA256 OK',flush=True)
def cards(ids,starting):
    rows=sp.check_output(['nvidia-smi','-i',ids,'--query-gpu=uuid,name,temperature.gpu,power.limit,memory.free','--format=csv,noheader,nounits'],text=True,timeout=8)
    seen=set()
    for line in rows.splitlines():
        uid,name,t,w,free=map(str.strip,line.split(','))
        if 'P100-PCIE-16GB' not in name or not 0<float(t)<(50 if starting else 70) or not 0<float(w)<=125 or (starting and float(free)<15000):
            raise RuntimeError('GPU admission or safety check failed: '+line)
        seen.add(uid)
    if len(seen)!=2 or seen!=set(ids.split(',')):raise RuntimeError('expected two distinct P100 UUIDs')
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('profile',choices=['fast','precision','long'])
    ap.add_argument('model',type=Path)
    ap.add_argument('--mmproj',type=Path)
    ap.add_argument('--port',type=int,default=8099)
    ap.add_argument('--verify-only',action='store_true')
    a=ap.parse_args()
    verify(a.model,MODEL)
    if a.mmproj:verify(a.mmproj,VISION)
    if a.verify_only:return
    ids=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if len(ids.split(','))!=2 or not all(i.startswith('GPU-') for i in ids.split(',')):ap.error('set CUDA_VISIBLE_DEVICES to two full GPU UUIDs')
    if len(os.environ.get('IQ_API_KEY',''))<24:ap.error('export a random IQ_API_KEY with at least 24 characters')
    os.umask(0o077)
    env={k:v for k,v in os.environ.items() if not k.startswith(('M5N_','Q4E_','IQ_'))}
    lookup=a.profile!='fast'
    diag=os.environ.get('IQ_RC4_DIAG','1')
    env.update(IQ_API_KEY=os.environ['IQ_API_KEY'],IQ_LONG_K=str(int(lookup)),M5N_IQ_DOWN_COAL=str(int(lookup)),IQ_W32_STRIPE_MIB='0',IQ_SUFFIX='1',IQ_ARM='suffix',Q4E_LOOKUP_ADAPT='0',M5N_MTP='0',M5N_SNAPS='2',M5N_CHUNK='512',M5N_XCHG='host',M5N_TEMP='0',M5N_EFFORT='high',IQ_RC4_DIAG=diag,M5N_CACHE_META=('0' if diag=='0' else '1'),OPENBLAS_NUM_THREADS='1')
    args=[sys.executable,'-Bu',str(ROOT/'engine-m5n/serve/m5n_server.py'),'--host','127.0.0.1','--port',str(a.port),'--model',str(a.model.resolve()),'--alias','scream-iq','--engine',str(ROOT/'build'/('m5n-'+a.profile)),'--tok',str(ROOT/'build/m5n_tok'),'--no-webui','-c',str({'long':196608,'precision':131072,'fast':65536}[a.profile])]
    if a.mmproj:args+=['--mmproj',str(a.mmproj.resolve()),'--vis-threads','4','--vis-max-tokens','512']
    cards(ids,True)
    with tempfile.TemporaryDirectory() as tmp:
        env['IQ_VIS_DIR']=tmp
        proc=sp.Popen(args,env=env,start_new_session=True)
        def stop(*_):raise SystemExit(0)
        signal.signal(signal.SIGTERM,stop)
        try:
            while True:
                try:raise SystemExit(proc.wait(timeout=2))
                except sp.TimeoutExpired:cards(ids,False)
        finally:
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:proc.wait(timeout=10)
            except sp.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
if __name__=='__main__':main()
