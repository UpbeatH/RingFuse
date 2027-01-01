"""v183 lease, hard-cap and cold-admission helpers. No answer files in the query arguments."""
import sys,json,os,gzip,math,collections
from pathlib import Path as P
src=P(__file__).resolve().parent
sys.path.insert(0,str(src.parent/'phase5'))
from admit5 import Admission,nonempty_cold
from common import *
from cold import resident
from audit_build import canon
from hashlib import sha256
root=ROOT/'scratch/p8'
net=P(os.environ.get('RINGFUSE_NFS_DIR', str(ROOT/'out/nfs_mount')))
bins=ROOT/'build/p8';fees=ROOT/'out/p8/receipts'
here8=src
plan_sha='3d35c99512c5b155e5fb17e0e1ee6193a10bd27f552f909627c684b27c2963e5'
def read8(p):return json.loads(p.read_bytes())
def lines(p):return list(map(json.loads,p.read_bytes().splitlines()))
def h8(p):return digest(p)['sha256']
def plan8():
 p=bound(src/'PLAN.json',plan_sha)
 assert h8(src/'GATES.json')==p['gates']
 return p
def free8(reserve=0):
 s=os.statvfs(ROOT)
 avail=s.f_bavail*s.f_frsize
 assert avail>=(265<<30)+reserve,(avail,reserve)
 return avail
def syncdir(p):
 fd=os.open(p,os.O_DIRECTORY|os.O_NOFOLLOW|os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
def stamp(p):
 assert p==p.resolve(strict=True) and p.lstat().st_uid==os.getuid()
 before=key(p.lstat());x=digest(p)
 assert before==key(p.lstat())
 return dict(x,key=list(before))
def seal_tree(folder):
 files=[folder] if folder.is_file() else sorted(folder.rglob('*'))
 assert files and all(p.is_file() and not p.is_symlink() for p in files)
 return {str(p):stamp(p) for p in files}
def heads8(heads,files):
 assert len(heads)==2 and files
 for r,h in zip(('csa8','ded8'),heads):
  cmd=['git','-C','git/'+r]
  assert subprocess.check_output(cmd+['rev-parse','HEAD','FETCH_HEAD'],text=True).split()==[h,h]
  assert subprocess.check_output(cmd+['branch','--show-current'],text=True).strip()==read8(src/'GATES.json')['branch']
  for p in files:
   assert p.parent==src and subprocess.check_output(cmd+['show',h+':phase8/'+p.name])==p.read_bytes(),p
def manifest8():
 p=read8(src/'BINDINGS.json')
 pinned(p['dependencies']);pinned(p['binaries'])
 for k,v in p['code'].items(): assert h8(src/k)==v,k
 return p
def configure(unit,argv,out,cap,dev,accelerated=False,depth=20,threads=20,ratio=None):
 assert re.fullmatch('rf8-[0-9a-z-]+',unit)
 env=dict(IOEQ_CAP=str(cap),IOEQ_FIRST='26',IOEQ_CPUS='20',IOEQ_DEPTH=str(depth),OMP_NUM_THREADS=str(threads),
     OMP_PROC_BIND='true',OMP_PLACES='threads',OMP_WAIT_POLICY='passive',OMP_DYNAMIC='false',CUDA_CACHE_DISABLE='1')
 if ratio:env['IOEQ_EB']=ratio
 exe=str(argv[0]);p=read8(src/'BINDINGS.json')
 return dict(unit=unit,argv=list(map(str,argv)),output=str(out),exe=p['binaries'][exe],receipt=str(fees/(unit+'.exit')),threads=threads,
  cap=cap,query=True,trace=None,runtime=env,device=dev['name'].split(', ')[1] if accelerated else '')
def report(rec):
 return [json.loads(line) for line in rec['stdout'].splitlines() if line.startswith('{')]
def checklive(dev):
 verify(9);assert gpu()==dev
def native(u,cf,inputs,dev,log):
 assert u==cf['unit'] and cf['threads'] in (1,20)
 assert inputs and all(v[2]>0 for v in inputs.values())
 return runone(cf,{k:tuple(v) for k,v in inputs.items()},dev,log,None,(5<<30)+(128<<20))
def local_drain(files,inputs,cpus):
 verify(9);prior=os.sched_getaffinity(0);result=[]
 try:
  for path in files:
   f=P(path)
   assert f==f.resolve(strict=True) and (net in f.parents or root in f.parents or ROOT/'out/p8/unit' in f.parents) and path in inputs
   assert tuple(inputs[path])==key(f.lstat())
   fd=os.open(f,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
   try:
    a=os.fstat(fd)
    check(key(a)==tuple(inputs[path]) and a.st_nlink==1 and a.st_uid==os.getuid() and stat.S_ISREG(a.st_mode),'owned')
    size=a.st_size;seen=resident(fd,size)[1]
    for cpu in cpus:
     if not seen:break
     assert 26<=cpu<=45
     os.sched_setaffinity(0,{cpu})
     assert os.sched_getaffinity(0)=={cpu}
     os.fsync(fd);os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED)
     after=resident(fd,size)[1]
     result.append(dict(path=path,cpu=cpu,before=seen,after=after))
     seen=after
    check(key(os.fstat(fd))==tuple(inputs[path])==key(f.lstat()),'stability')
   finally:os.close(fd)
 finally:os.sched_setaffinity(0,prior)
 return result

def runone(cfg,inputs,dev,log,bill,reserve):
 verify(9);boundary();floor(reserve)
 dest=P(cfg['output']);base=cfg['unit'];bill=Admission()
 keylog=fees/(base+'.refusals.jsonl')
 check(not os.path.lexists(keylog),'existing history')
 rindex=0;advice=[];denied=[]
 while True:
  verify(9);floor(reserve)
  unit=base+('' if not rindex else '-'+chr(97+rindex) if rindex<26 else '-try%d'%rindex)
  meta=fees/(unit+'.json')
  check(not os.path.lexists(dest) and not os.path.lexists(cfg['receipt']),'exclusive')
  trial=dict(cfg,unit=unit)
  h=save(meta,trial)
  cmd=scope_args(unit,cfg['cap'],cfg['threads'])+['/usr/bin/python3','-IB',str(src/'scope8.py'),unit,str(meta),h]
  pending=[]
  with keylog.open('a' if rindex else 'x') as history:
   checklive(dev)
   def pre(before):
    verify(9);floor(reserve)
    if cfg.get('vram_needed',0):
     mib=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']))
     check(mib*(1<<20)>=cfg['vram_needed'],'insufficient free VRAM')
    cold=nonempty_cold(inputs)
    obs=gpu()
    good=cold['status']=='PASS_MINCORE_ZERO' and obs==dev
    row=dict(event='COLD' if good else 'PREFLIGHT_REFUSAL',attempt=1,retry_index=rindex,local_advice=advice,
             name=unit,before=before,cold=cold,device=obs)
    if cfg.get('vram_needed',0):row['free_vram_mib']=mib
    if not good:
     pending.append(row);append(history,row);return False
    row['refused']=denied
    row['wait_and_refusal_log']=digest(keylog)
    row['wait_history']=[json.loads(t) for t in keylog.read_bytes().splitlines()]
    append(log,row)
    append(log,dict(event='ISSUED',name=unit,command=cmd,cfg=trial,time_ns=time.time_ns()))
    return True
   env=cpuenv(cfg['threads'],cfg['device'])
   env.update(HOME=str(ROOT/'tmp'),TILEDB_DISABLE_STATS='true',BLOSC_NTHREADS=str(cfg['threads']))
   env.update(cfg['runtime'])
   go,b=bill.run_checked(unit,cmd,env,pre)
   post=gpu();r=P(cfg['receipt']);rec=json.loads(r.read_bytes()) if r.exists() else None
   if go:
    append(log,dict(event='EXIT',time_ns=time.time_ns(),name=unit,accounting=b,receipt=rec,gpu=post))
    check(all(key(P(k).lstat())==tuple(v) for k,v in inputs.items()),'input change')
    if post!=dev:append(log,dict(event='CONTAMINATED',post=post,name=unit))
    if cfg.get('query') and (post!=dev or b['exit'] or not rec or rec.get('status') or 'oom_kill 0' not in rec['after']['memory.events']):
     return {'failed':True,'status':b['exit'],'oom':bool(rec and 'oom_kill 0' not in rec['after']['memory.events']),'changed':post!=dev,'unit':unit}
    check(b['exit']==0 and rec and rec['status']==0 and rec['cfg_sha']==h and 'oom_kill 0' in rec['after']['memory.events'],'worker')
    y=b['after']
    check(y['accounting'] and y['state']=='inactive' and y['sub']=='dead' and 0<y['cpu_ns']<2**64-1,'billing')
    return rec
   row,=pending
   denied.append(dict(row,accounting=b,issued=False,at=time.time_ns(),post=post,cfg_sha=h))
   append(history,denied[-1])
   check(not rec and not os.path.lexists(dest) and not os.path.lexists(cfg['receipt']) and b['exit']!=0 and 'no admission' in b['stderr'],'refusal')
   c=row['cold']
   check(not c['errors'] and (c['total_resident_pages']>0 or row['device']['clients']),'not a recoverable refusal')
   check(0<b['after']['cpu_ns']<2**64-1,'refusal billing')
   advice=local_drain(sorted(k for k,v in inputs.items() if v[2]),inputs,range(26,46)) if c['total_resident_pages'] else []
   rindex+=1
   if rindex>=24:raise RuntimeError('repeated refusal, investigate before proceeding')

def journal8(log):
 units=[]
 for r in lines(log):
  if r['event']=='COLD':units.extend([x['name'] for x in r['refused']]+[r['name']])
 out=[]
 for i in range(0,len(units),70):out.extend(invocation_log(units[i:i+70]))
 return out
