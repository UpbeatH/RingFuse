#include "fair_io.hpp"
#include <memory>
#include <chrono>
#include "clock_io.cuh"
using namespace rf;
using Clock=std::chrono::steady_clock;
static double now(){return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();}
static void run(const std::string& root,const std::string& output,Query q,std::string arm){
 const bool rfarm=arm=="RF",pf=arm=="PFPL";
 need(rfarm||pf||arm=="FP","unknown archive");
 auto started=p4::ns();double start=now();
 ck(cudaFree(nullptr));
 auto initialized=p4::ns();double init=now()-start;
 cudaEvent_t begin,end;ck(cudaEventCreate(&begin));ck(cudaEventCreate(&end));
 uint64_t events=0;
 auto first=[&](){ck(cudaEventRecord(begin));};
 auto last=[&](){ck(cudaEventRecord(end));ck(cudaEventSynchronize(end));float ms=0;ck(cudaEventElapsedTime(&ms,begin,end));events+=llround(1e6*ms);};
 File ix(root+"/index"),data(root+"/base");
 parity::FairReader io;
 auto meta=[&](void* p,size_t b,uint64_t off){io.read({ix.fd,off,b,(char*)p});};
 Header h;meta(&h,sizeof h,0);
 const int n=checked(h.n),w=n/T,a=w*w,g=3*a,blocks=(a+batch-1)/batch;
 need(h.marker==magic&&h.blocks==w*blocks&&std::isfinite(h.eb)&&
       (arm=="FP"?h.eb==0:h.eb>0),"schema");
 const uint64_t header=sizeof(h)+sizeof(Frame)*h.blocks;
 need(ix.size==header+(h.eb?sizeof(Entry)*a*w:0),"index extent");
 std::vector<Frame> ff(h.blocks);
 meta(ff.data(),ff.size()*sizeof(Frame),sizeof(h));
 std::vector<Entry> entries(rfarm?a*w:0);
 std::unique_ptr<File> res;
 if(rfarm){
  res.reset(new File(root+"/xor"));
  meta(entries.data(),ix.size-header,header);
  uint64_t off=0;
  for(auto e:entries){
   for(float bound:e.eps)need(std::isfinite(bound)&&bound>=0,"radius");
   need(e.off==off&&e.len>=10&&e.len<=C*4+10,"residual length");off+=e.len;
  }
  need(off==res->size,"residual coverage");
 }
 uint64_t total=0;
 for(int b=0;b<int(h.blocks);b++){
  auto f=ff[b];
  need(f.tiles==std::min(batch,a-(b%blocks)*batch)&&f.off==total&&f.len>0&&f.len<=C*batch*4+4096,"sequence");
  total+=f.len;
 }
 need(total==data.size,"base coverage");
 File result(output,true);
 Unpack u;
 const int cells=T*n*n,words=cells/32;
 Dev<float> base(g*C),precise(rfarm?g*C:0),diff(rfarm?batch*C:0);
 Dev<unsigned> mask(words),pending(words),want(g),ready(g),ids(batch),offs(batch);
 Dev<Entry> eps(rfarm?g:0);
 Grid grid{n,base.p,rfarm?precise.p:base.p,eps.p,want.p,ready.p};
 std::vector<unsigned> wanted(g),hm(words),amb(words),idx,at;
 std::array<int,3> live{-1,-1,-1};
 Bytes b;
 uint64_t basebytes=0,resbytes=0,tiles=0,uncertain=0,hits=0,frames=0;
 auto inner=p4::ns();double hot=now();
 std::vector<uint64_t> pending_io;
 std::array<uint32_t,batch> lengths;
 auto loadslab=[&](int s){
  int t=s%3,slot=t*a;
  need(live[t]==(s>=3?s-3:-1),"ring overwrite");
  live[t]=s;
  if(rfarm){
   first();ck(cudaMemcpy(eps.p+slot,entries.data()+s*a,a*sizeof(Entry),cudaMemcpyHostToDevice));
   ck(cudaMemset(ready.p+slot,0,a*4));last();
  }
  const int win=std::min(blocks,12);
  std::vector<Bytes> batchv(win);std::vector<uint64_t> tickets(win);
  auto submit=[&](int i){
   auto f=ff[s*blocks+i];auto& v=batchv[i%win];v.resize(f.len);
   tickets[i%win]=io.submit(parity::Req{data.fd,f.off,f.len,(char*)v.data()});
  };
  for(int i=0;i<win;i++)submit(i);
  for(int i=0;i<blocks;i++){
   Frame f=ff[s*blocks+i];io.wait(tickets[i%win]);
   first();u.decode(batchv[i%win],f.tiles,h.eb,base.p+(slot+i*batch)*C);last();
   if(i+win<blocks)submit(i+win);
   basebytes+=f.len;frames++;
  }
 };
 b.reserve(batch*(C*4+32));
 auto flush=[&](){
  if(idx.empty())return;
  auto m=idx.size();need(m==pending_io.size(),"ticket count");
  for(size_t j=0;j<m;j++){io.wait(pending_io[j]);framecheck(b.data()+at[j],lengths[j],1,false,0);}
  pending_io.clear();first();u.buf.in(b.data(),b.size());ids.in(idx.data(),m);offs.in(at.data(),m);
  fpcompress_spratio_decode_batch_nx16k_stream(u.buf.p,offs.p,diff.p,m,3,nullptr);
  ck(cudaGetLastError());
  recover<<<m,256>>>(grid,diff.p,ids.p);ck(cudaGetLastError());
  last();b.clear();idx.clear();at.clear();
 };
 loadslab(0);
 for(int z=0;z<w;z++){
  if(z+1<w)loadslab(z+1);
  if(rfarm) {
   first();ck(cudaMemset(want.p,0,g*4));
   plane<CERT><<<cells/256,256>>>(grid,z,q,mask.p,pending.p);ck(cudaGetLastError());
   want.out(wanted.data(),g);
   pending.out(amb.data(),words);last();
   for(auto x:amb)uncertain+=__builtin_popcount(x);
   b.clear();
   for(int s=std::max(0,z-1);s<=std::min(w-1,z+1);s++){
    need(live[s%3]==s,"lost halo");
    for(int i=0;i<a;i++){
     int slot=s%3*a+i;
     if(!wanted[slot])continue;
     Entry e=entries[s*a+i];
     size_t off=(b.size()+7)&~size_t(7);
     need(off+e.len<=b.capacity(),"residual scratch");b.resize(off+e.len);
     lengths[idx.size()]=e.len;
     pending_io.push_back(io.submit({res->fd,e.off,e.len,(char*)b.data()+off}));resbytes+=e.len;tiles++;
     at.push_back(off);idx.push_back(slot);
     if(idx.size()==batch)flush();
    }
   }
   flush();
   first();plane<REPAIR><<<cells/256,256>>>(grid,z,q,mask.p,pending.p);
  } else if(pf){first();plane<LOSSY><<<cells/256,256>>>(grid,z,q,mask.p,pending.p);
  }else {first();plane<RAW><<<cells/256,256>>>(grid,z,q,mask.p,pending.p);}
  ck(cudaGetLastError());
  mask.out(hm.data(),words);last();
  for(auto x:hm)hits+=__builtin_popcount(x);
  result.put(hm.data(),words*4);
 }
 result.finish();double elapsed=now()-hot;ck(cudaEventDestroy(begin));ck(cudaEventDestroy(end));
 need(frames==h.blocks&&basebytes==data.size&&tiles<=a*w&&result.size==uint64_t(n)*n*n/8,"coverage");
 uint64_t indexbytes=rfarm?ix.size:header;
 io.report(basebytes+resbytes+indexbytes);
 printf("{\"fsync_ns\":%lu,\"cuda_init_ns\":%lu,\"hot_ns\":%lu,\"gpu_stream_event_ns\":%lu,\"arm\":\"%s\",\"cuda_init_s\":%.9f,\"hot_s\":%.9f,\"mask_bytes\":%lu,\"hits\":%lu,\"ambiguous\":%lu,\"residual_tiles\":%lu,\"frame_decodes\":%lu,\"base_read\":%lu,\"residual_read\":%lu,\"index_read\":%lu,\"requested_bytes\":%lu}\n",result.end,initialized-started,result.end-inner,events,arm.c_str(),init,elapsed,result.size,hits,uncertain,tiles,frames,basebytes,resbytes,indexbytes,basebytes+resbytes+indexbytes);
}
int main(int argc,char**argv)try{
 need(argc==9,"query dir output RF|FP|PFPL op tau nx ny nz");
 gate();
 int k=std::stoi(argv[4]);need(k>=0&&k<=HELICITY,"operator");
 Query q{Kind(k),std::stod(argv[5]),{std::stod(argv[6]),std::stod(argv[7]),std::stod(argv[8])}};
 need(std::isfinite(q.tau),"threshold");for(auto v:q.dir)need(std::isfinite(v)&&fabs(v)<=1,"direction");
 run(argv[1],argv[2],q,argv[3]);return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
