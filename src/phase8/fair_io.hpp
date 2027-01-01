#pragma once
#include <pthread.h>
#include <sched.h>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>
#include <map>
#include <deque>
#include <stdexcept>
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <cstdlib>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
namespace parity {
struct Req { int fd; uint64_t off; size_t len; char* dst; };
inline uint64_t tick(){timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return uint64_t(t.tv_sec)*1000000000+t.tv_nsec;}
inline void guard(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
inline int number(const char* name,int def){const char* s=getenv(name);return s?std::stoi(s):def;}
inline int depth(){int d=number("IOEQ_DEPTH",20);guard(d>0&&d<=32,"depth");return d;}
inline size_t piece(){return number("IOEQ_CAP",192)==64?262144:1048576;}
inline void bind_reader(int j){
 // libgomp may already have pinned the initial thread to one core.
 int cpus=number("IOEQ_CPUS",20),base=number("IOEQ_FIRST",26);
 guard((base==26&&cpus==20)||(base==4&&cpus==8),"cpu set");
 cpu_set_t mask;CPU_ZERO(&mask);CPU_SET(base+j%cpus,&mask);
 guard(!pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask),"reader affinity");
}
struct Stats {
 uint64_t bytes_read=0,pread_count=0,io_busy_ns=0,summed_ns=0,first_ns=0,last_ns=0;
 unsigned max_inflight=0;
 double mean_inflight()const{return io_busy_ns?double(summed_ns)/io_busy_ns:0;}
 double effective_read_mib_s()const{return io_busy_ns?bytes_read*1e9/(1048576.*io_busy_ns):0;}
};
class FairReader {
 struct Item {Req r;uint64_t ticket;};
 mutable std::mutex m;
 std::condition_variable wake,done,space;
 std::vector<std::thread> pool;
 std::deque<Item> todo;
 std::map<uint64_t,size_t> left;
 Stats bill;
 uint64_t serial=0,start=0;
 unsigned flying=0,outstanding=0,limit;
 size_t chunk;
 bool direct,stop=false;
 int error=0;
 void validate(const Req& r)const{
  guard(r.dst&&r.fd>=0&&r.len&&r.off<=INT64_MAX-r.len,"extent");
  if(direct)guard(!((uintptr_t(r.dst)|r.len|r.off)&4095)&&(fcntl(r.fd,F_GETFL)&O_DIRECT),"O_DIRECT alignment");
 }
 void execute(Req r){
  while(r.len){
   uint64_t a;
   {
    std::lock_guard<std::mutex> l(m);
    a=tick();if(!bill.first_ns)bill.first_ns=a;
    if(!flying)start=a;
    ++flying;bill.max_inflight=std::max(flying,bill.max_inflight);
   }
   ssize_t n=::pread(r.fd,r.dst,std::min(chunk,r.len),off_t(r.off));int e=errno;
   {
    std::lock_guard<std::mutex> l(m);
    auto z=tick();bill.last_ns=z;bill.summed_ns+=z-a;++bill.pread_count;
    if(!--flying)bill.io_busy_ns+=z-start;
    if(n>0)bill.bytes_read+=n;
    else if(n==0||e!=EINTR){error=n<0?e:EIO;return;}
   }
   if(n>0){r.len-=n;r.dst+=n;r.off+=n;}
  }
 }
 void worker(int j){
  bind_reader(j);
  for(;;){
   std::unique_lock<std::mutex> l(m);
   wake.wait(l,[&]{return stop||!todo.empty();});
   if(todo.empty())return;
   Item x=todo.front();todo.pop_front();l.unlock();execute(x.r);l.lock();
   --outstanding;
   if(!--left.at(x.ticket))done.notify_all();
   space.notify_one();
  }
 }
 public:
 FairReader(int d=depth(),size_t p=piece(),bool od=false,bool lazy=false):limit(d),chunk(p),direct(od){
  guard(d>=1&&d<=32&&p>0&&p<=(1u<<20),"configuration");
  if(!lazy)for(int j=0;j<d;j++)pool.emplace_back(&FairReader::worker,this,j);
 }
 ~FairReader(){
  {std::lock_guard<std::mutex> l(m);stop=true;}
  wake.notify_all();for(auto& t:pool)t.join();
 }
 uint64_t submit(Req r){
  validate(r);guard(!pool.empty(),"inline reader");
  std::unique_lock<std::mutex> l(m);
  uint64_t k=++serial;left[k]=1+(r.len-1)/chunk;
  while(r.len){
   space.wait(l,[&]{return outstanding<limit;});
   size_t n=std::min(chunk,r.len);todo.push_back({{r.fd,r.off,n,r.dst},k});
   ++outstanding;wake.notify_one();r.len-=n;r.off+=n;r.dst+=n;
  }
  return k;
 }
 void wait(uint64_t k){
  std::unique_lock<std::mutex> l(m);done.wait(l,[&]{return !left.at(k);});
  left.erase(k);guard(!error,"parallel pread");
 }
 // Block paths already parallelize across readers. Share the same accounting and limit.
 void read(Req r){
  validate(r);
  {std::unique_lock<std::mutex> l(m);space.wait(l,[&]{return outstanding<limit;});++outstanding;}
  execute(r);
  std::lock_guard<std::mutex> l(m);--outstanding;space.notify_one();
  guard(!error,"inline pread");
 }
 Stats stats()const{
  std::lock_guard<std::mutex> l(m);
  guard(!outstanding&&left.empty()&&!flying&&!error&&bill.max_inflight<=limit,"unfinished I/O");
  return bill;
 }
 void report(uint64_t expect)const{
  auto s=stats();guard(s.bytes_read==expect,"byte conservation");
  printf("{\"event\":\"FAIR_IO\",\"depth\":%u,\"piece\":%zu,\"direct\":%s,\"bytes_read\":%lu,\"pread_count\":%lu,\"mean_inflight\":%.9f,\"max_inflight\":%u,\"io_busy_ns\":%lu,\"effective_read_mib_s\":%.9f,\"first_ns\":%lu,\"last_ns\":%lu,\"summed_ns\":%lu}\n",
   limit,chunk,direct?"true":"false",s.bytes_read,s.pread_count,s.mean_inflight(),s.max_inflight,s.io_busy_ns,s.effective_read_mib_s(),s.first_ns,s.last_ns,s.summed_ns);
 }
};
struct Aligned {
 void* ptr=nullptr;
 explicit Aligned(size_t size){guard(size&&!posix_memalign(&ptr,4096,size),"aligned allocation");}
 ~Aligned(){free(ptr);}
 Aligned(const Aligned&)=delete;
 char* at(size_t off=0){return (char*)ptr+off;}
};
} // namespace parity
