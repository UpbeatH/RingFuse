"""Physical repacking, placement and scoped retirement with parent durability."""
from recipes8 import *
def record_gz(p,x):
 with p.open('xb') as f:
  f.write(gzip.compress(canon(x),compresslevel=3,mtime=0))
  f.flush();os.fsync(f.fileno())
 syncdir(p.parent);return h8(p)
def ungroup(p):return json.loads(gzip.decompress(p.read_bytes()))
def checkbytes(assets):
 for k,x in assets.items():
  p=P(k)
  assert p.resolve(strict=True)==p and tuple(x['key'])==key(p.lstat()) and p.lstat().st_nlink==1 and p.lstat().st_uid==os.getuid()
def alloc(files):
 return sum(f['blocks512']*512 for f in files.values())
def logical(files):
 return sum(f['bytes'] for f in files.values())
def found(paths):
 out={}
 for p in paths:
  for k,v in seal_tree(p).items():
   assert k not in out
   out[k]=v
 return out
def sz(assets):
 return dict(count=len(assets),allocated=alloc(assets),bytes=logical(assets),manifest=sha256(canon(assets)).hexdigest())
def folder_data(folder):
 paths=sorted(folder.rglob('*'))
 assert all(p.resolve(strict=True)==p and (p.is_file() or p.is_dir()) and p.lstat().st_uid==os.getuid() for p in paths)
 return [p for p in paths if p.is_file()]
def retire(tag,manifest,anchor,dirs=(),rehash=True):
 verify(9)
 assert re.fullmatch('[A-Za-z0-9-]+',tag) and manifest
 checkbytes(manifest)
 assert len({tuple(x['key'][:2]) for x in manifest.values()})==len(manifest)
 for k,x in manifest.items():
  p=P(k)
  assert root in p.parents or net in p.parents or unitdir in p.parents
  if rehash:assert stamp(p)==x
 for folder in dirs:
  assert folder==folder.resolve(strict=True) and (root==folder or root in folder.parents or folder==net or folder==unitdir)
  assert set(map(str,folder_data(folder)))=={k for k in manifest if folder in P(k).parents}
 # fsync full file ledger before unlink: each hash was recomputed or bound by external proof and unchanged key.
 loc=fees/(tag+'.tombstone.json')
 snap=dict(tag=tag,anchor=anchor,manifest=manifest,summary=sz(manifest),disk=counters(cgs()),epoch=time.time_ns(),free=free8())
 sha=save(loc,snap);assert read8(loc)==snap
 parents=set()
 for k,x in manifest.items():
  p=P(k)
  assert p.resolve(strict=True)==p and key(p.lstat())==tuple(x['key']) and p.lstat().st_nlink==1
  p.unlink();parents.add(p.parent)
 for parent in parents:syncdir(parent)
 for folder in dirs:
  for p in sorted(folder.rglob('*'),key=lambda p:len(p.parts),reverse=True):p.rmdir()
  folder.rmdir();syncdir(folder.parent)
 assert all(not os.path.lexists(k) for k in manifest)
 result=dict(before=snap,tombstone_sha256=sha,after=counters(cgs()),epoch=time.time_ns(),free=free8(),residual=0)
 save(fees/(tag+'.removed.json'),result)
 return result
def copy_bytes(parts,dest,expected):
 verify(9);t0=time.monotonic_ns()
 start=counters(cgs());h=sha256();details=[]
 with dest.open('xb') as target:
  for it in parts:
   spec=it['source'];p=P(spec['path']);n=it['bytes'];off=spec['offset'];q=sha256()
   assert p.resolve(strict=True)==p and 0<=off<off+n<=spec['key'][2]
   fd=os.open(p,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW)
   try:
    assert stat.S_ISREG(os.fstat(fd).st_mode) and key(os.fstat(fd))==tuple(spec['key'])
    for pos in range(0,n,4<<20):
     size=min(4<<20,n-pos)
     v=os.pread(fd,size,off+pos);assert len(v)==size and target.write(v)==size
     h.update(v);q.update(v)
    assert key(os.fstat(fd))==key(p.lstat())==tuple(spec['key'])
   finally:os.close(fd)
   assert q.hexdigest()==it['sha256']
   details.append(dict(source=spec,bytes=n,sha256=q.hexdigest()))
  target.flush();os.fsync(target.fileno());end=time.monotonic_ns()
 syncdir(dest.parent)
 assert details==parts and expected['sha256']==h.hexdigest() and dest.stat().st_size==expected['bytes']
 return dict(verified_parts=details,method='parent checked pread/write, no clone, no sparse seek',begin_ns=t0,end_ns=end,before=start,after=counters(cgs()),elapsed_ns=end-t0)
def copy_local(raw,path):
 srcfile=raw['path'];st=raw['files'][srcfile]
 return copy_bytes([dict(source=dict(path=srcfile,offset=0,key=st['key']),bytes=st['bytes'],sha256=st['sha256'])],path,st)
def extents(p):
 assert p.is_file() and not p.is_symlink()
 arg=['/usr/sbin/filefrag','-v','-b4096',str(p)]
 res=subprocess.run(arg,capture_output=True,text=True,env=dict(os.environ,LC_ALL='C'))
 assert not res.returncode,(p,res.stderr)
 lines=res.stdout.splitlines()
 blocks=[];at=0
 for l in lines:
  a=re.match(r'\s*(\d+):\s*(\d+)\.\.\s*(\d+):\s*(\d+)\.\.\s*(\d+):\s*(\d+):',l)
  if not a:continue
  ix,lo,hi,start,end,n=map(int,a.groups())
  assert at==lo and ix==len(blocks) and hi-lo+1==n==end-start+1 and n>0 and not any(x in l for x in ('shared','delalloc','unknown_loc','unwritten'))
  blocks.append([start,n]);at=hi+1
 assert at==(p.stat().st_size+4095)//4096 and blocks,lines[-2:]
 return dict(raw=res.stdout,segments=blocks,extent_rows=len(blocks),physical_runs=1+sum(u[0]+u[1]!=v[0] for u,v in zip(blocks,blocks[1:])))
def verify_extents(records):
 seg=[]
 for a,r in records.items():
  for k,v in r['maps'].items():
   for start,n in v['segments']:seg.append((start,start+n,k))
 seg.sort()
 assert all(i[1]<=j[0] for i,j in zip(seg,seg[1:]))
def package(a,path,worker,copy=None,physical=True):
 verify(9)
 syncdir(path.parent)
 files=seal_tree(path)
 maps={k:extents(P(k)) for k in files} if physical else {}
 checkbytes(files)
 return dict(arm=a,path=str(path),files=files,archive_bytes=logical(files),allocated_bytes=alloc(files),maps=maps,
             copy=copy,unit=worker,free_after=free8(),fragments=sum(v['physical_runs'] for v in maps.values()) if physical else None)
def reserve(plan,label,a):
 if label=='Unit':return 256<<20
 if label=='Cross':return (5<<30)
 d=label.split('-')[0];n=plan['inputs'][d]['raw']['bytes']
 # Existing per-arm sizes plus offset trailer/metadata allowance. No outcome-dependent configuration.
 if a in ['S1','S2','S1d']:return n+(128<<20)
 v=read8(src.parent/'phase4'/(d+'_BUILD_1_SEAL.json'))['keys']
 old={'S3':'E3','S4':'E4','S5':'E5','S5r':'E5','S6':'E6','S7':'E7','GR':'GR','RAW':'RAW'}[a]
 total=sum(data[2] for k,data in v.items() if P(k).parent.name==old and not (a=='S5' and P(k).name=='full'))
 assert total>100000
 return total+(256<<20)
def checkmount():
 info=subprocess.check_output(['findmnt','--target',str(net.parent),'-n','-o','FSTYPE,SOURCE,OPTIONS'],text=True).strip()
 assert net.parent.resolve(strict=True)==net.parent and net.parent.stat().st_uid==os.getuid()
 assert info.split()[0] in ('nfs4','nfs') and 'vers=4.2' in info.split()[2].split(',') and net.parent.stat().st_dev!=ROOT.stat().st_dev
 f=os.statvfs(net.parent)
 assert f.f_frsize*f.f_bavail>(5<<30)
 return dict(type=info.split()[0],source=info.split()[1],vers='4.2',device=net.parent.stat().st_dev)
