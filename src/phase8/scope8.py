"""One fresh process in its own systemd scope. No quality results enter a command."""
import sys
from pathlib import Path as P
sys.path.insert(0,str(P(__file__).resolve().parent.parent/'phase4'))
from common import *
from billing2 import handshake
def run(unit,path,h):
 verify(9);cfg=bound(P(path),h)
 check(unit==cfg['unit'],'unit')
 cg=cgs();match(cg,unit,cfg['cap'],cfg['threads'])
 check(os.environ['CUDA_VISIBLE_DEVICES']==cfg['device'],'device')
 data=cfg['argv'];check(digest(P(data[0]))['sha256']==cfg['exe'],'executable')
 dest=P(cfg['receipt'])
 check(not dest.exists() and not os.path.lexists(cfg['output']),'fresh destination')
 if cfg.get('trace'):
  check(not os.path.lexists(cfg['trace']),'fresh trace')
  data=['/usr/bin/strace','-qq','-f','-s','4096','-e','trace=openat','-o',cfg['trace']]+data
 expected=cfg['runtime']
 assert all(os.environ[k]==v for k,v in expected.items())
 placement=dict(affinity=sorted(os.sched_getaffinity(0)),memory_policy=subprocess.check_output(['/usr/bin/numactl','--show'],text=True,stderr=subprocess.STDOUT),env=expected)
 assert 'policy: bind' in placement['memory_policy'] and re.search(r'membind:\s*1\s*(?:\n|$)',placement['memory_policy'])
 handshake()
 before=counters(cg)
 # Local controller in same capped scope, with no inherited descriptors other than the lease.
 epoch=time.time_ns();start=time.monotonic_ns()
 p=subprocess.Popen(data,cwd=str(ROOT/'tmp'),stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,pass_fds=(9,))
 pid=p.pid
 # Sample cgroup memory only for the life of this child. No systemctl polling.
 import threading
 ended=threading.Event();vals=[]
 def track():
  with (cg/'memory.current').open() as ff:
   while True:
    ff.seek(0);vals.append(int(ff.read()))
    if ended.wait(.020):break
 watcher=threading.Thread(target=track)
 watcher.start()
 try:raw,err=p.communicate()
 finally:ended.set();watcher.join()
 end=time.monotonic_ns();after=counters(cg);ru=resource.getrusage(resource.RUSAGE_CHILDREN)
 high=max([int(before['memory.current']),int(after['memory.current'])]+vals)
 r=dict(unit=unit,placement=placement,sampled_peak_bytes=high,memory_samples=len(vals),memory_sampling_period_s=.020,cfg_sha=h,latency_clock='CLOCK_MONOTONIC',epoch_ns=epoch,spawn_ns=start,exit_ns=end,status=p.returncode,pid=pid,stdout=raw.decode(errors='replace'),stderr=err.decode(errors='replace'),
        before=before,after=after,maxrss_kib_child=ru.ru_maxrss,worker_user_s=ru.ru_utime,worker_sys_s=ru.ru_stime)
 save(dest,r)
 check(p.returncode==0,'worker failed '+r['stderr'][:180])
if __name__=='__main__':run(*sys.argv[1:4])
