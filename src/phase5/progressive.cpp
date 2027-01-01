// Tensor magnitude via progressive bitplanes. Only summary ranges and the
// upstream zero-vector encoding are kept in addition to upstream files.
#include "p4.hpp"
#include <sys/wait.h>
#include <filesystem>
#ifdef WEIGHTED
#include "prodm-vtot.inc"
#else
#include "qoi-vtot.inc"
#endif
namespace progressive {
using p4::File;using p4::require;
using T=double;
using D=std::vector<double>;
using Bytes=std::vector<unsigned char>;
using S=std::string;
constexpr int N=1<<19;
#ifdef WEIGHTED
constexpr bool weighted=true;
constexpr int steps=10;
using Encoder=WeightedNegaBinaryBPEncoder<T,uint32_t>;
#else
constexpr bool weighted=false;
constexpr int steps=30;
using Encoder=PerBitBPEncoder<T,uint32_t>;
#endif
using Dec=MGARDHierarchicalDecomposer<T>;
using I=DirectInterleaver<T>;
using Zip=AdaptiveLevelCompressor;
using E=MaxErrorEstimatorHB<T>;
using Interpreter=SignExcludeGreedyBasedSizeInterpreter<E>;
struct Paths{
 S dir;
 std::vector<S> levels;
 S meta;
 Paths(S p,int c):dir(p+"/"+std::to_string(c)+"/"),meta(dir+"metadata.bin"){
  for(int i=0;i<5;i++)levels.push_back(dir+"level_"+std::to_string(i)+".bin");
 }
};
struct Receipt{uint64_t read=0,hits=0,iterations=0,unmet=0,shards=0;};
static void create(const S& path){require(mkdir(path.c_str(),0700)==0,"new directory");}
static uint64_t syncall(const S& path){
 uint64_t total=0;
 for(auto &d:std::filesystem::directory_iterator(path)){
  if(d.is_directory()){total+=syncall(d.path());continue;}
  File f(d.path().c_str());require(f.size>0,"empty");total+=f.size;f.finish();
 }
 int fd=open(path.c_str(),O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
 require(fd>=0&&!fsync(fd)&&!close(fd),"dirsync");return total;
}
static double mag(double x,double y,double z){return std::sqrt((x*x+y*y)+z*z);}
void encode(File& in,const S& path,int n,uint64_t at){
 create(path);
 std::array<D,3> v;
 std::vector<float> tmp(N);
 std::array<double,4> ranges;
 for(int c=0;c<3;c++){
  in.get(tmp.data(),4*N,4*(uint64_t(c)*n*n*n+at));
  for(auto x:tmp)require(std::isfinite(x),"source");
  v[c].assign(tmp.begin(),tmp.end());
  ranges[c]=compute_value_range(v[c]);
 }
 D speed(N);Bytes mask(N);
 for(int i=0;i<N;i++){
  speed[i]=mag(v[0][i],v[1][i],v[2][i]);mask[i]=speed[i]!=0;
 }
 ranges[3]=compute_value_range(speed);
 for(auto r:ranges)require(r>0&&std::isfinite(r),"positive range");
 auto nz=std::count(mask.begin(),mask.end(),1);
 require(nz>=32,"vector count");
 File side((path+"/ranges.zero").c_str(),true);
 side.put(ranges.data(),sizeof ranges);side.put(mask.data(),N);side.finish();
 for(int c=0;c<3;c++){
  Paths p(path,c);create(p.dir);
  auto w=ConcatLevelFileWriter(p.meta,p.levels);
  auto err=SquaredErrorCollector<T>();
#ifdef WEIGHTED
  auto rf=generateRefactor<T>(Dec(),I(),DirectInterleaver<int>(),Encoder(),Zip(64),err,w,true);
  D active(nz);rf.QoI.resize(nz);int j=0;
  for(int i=0;i<N;i++)if(mask[i]){
   rf.QoI[j]=v[c][i]/speed[i];active[j++]=v[c][i];
  }
  rf.refactor(active.data(),{uint32_t(nz)},4,60,16);
#else
  auto rf=generateRefactor<T>(Dec(),I(),Encoder(),Zip(64),err,w);
  rf.refactor(v[c].data(),{N},4,60);
#endif
 }
}
static auto make_rec(const Paths& p){
 E estimator;auto get=ConcatLevelFileRetriever(p.meta,p.levels);
 return generateReconstructor<T>(Dec(),I(),
#ifdef WEIGHTED
 DirectInterleaver<int>(),
#endif
 Encoder(),Zip(64),estimator,Interpreter(estimator),get);
}
Receipt query(File& output,const S& path,int n,uint64_t at,double threshold){
 Receipt rep{};
 File side((path+"/ranges.zero").c_str());
 std::array<double,4> ranges;Bytes mask(N);
 require(side.size==N+sizeof ranges,"ranges");
 side.get(ranges.data(),sizeof ranges,0);side.get(mask.data(),N,sizeof ranges);
 rep.read=side.bytes;
 const double rel=.001,tau=ranges[3]*rel;
 D ebs;error_est_V_TOT.resize(N);
 std::vector<decltype(make_rec(Paths(path,0)))> R;R.reserve(3);
 std::array<D,3> v;
#ifdef WEIGHTED
 std::vector<std::vector<int>> weights;
#endif
 auto nz=std::count(mask.begin(),mask.end(),1);
 for(int c=0;c<3;c++){
  ebs.push_back(ranges[c]*rel);v[c].resize(N);
  Paths p(path,c);R.emplace_back(make_rec(p));R.back().load_metadata();
#ifdef WEIGHTED
  auto& r=R.back();r.load_weight();r.span_weight();
  weights.push_back(r.get_int_weights());
  require(weights.back().size()==size_t(nz),"weight count");
  rep.read+=File((p.dir+"weight.bin").c_str()).size;
#endif
 }
 bool stop=false;
 for(int it=0;it<steps&&!stop;it++){
  rep.iterations++;
  for(int c=0;c<3;c++){
   auto a=R[c].progressive_reconstruct(ebs[c]/(weighted?64.:1.),-1);
   require(a!=nullptr,"reconstruction");int j=0;
   for(int i=0;i<N;i++){
    v[c][i]=mask[i]?a[weighted?j++:i]:0.;
    require(std::isfinite(v[c][i]),"nonfinite");
   }
   require(!weighted||j==nz,"active");
  }
  stop=halfing_error_V_TOT_uniform(v[0].data(),v[1].data(),v[2].data(),N,mask,tau,ebs
#ifdef WEIGHTED
   ,weights
#endif
  );
  for(double x:error_est_V_TOT)require(std::isfinite(x)&&x>=0,"estimate");
 }
 rep.unmet=!stop;rep.shards=1;
 for(auto& r:R)rep.read+=r.get_retrieved_size();
 Bytes bits(N/8);
 for(int i=0;i<N;i++){
  uint64_t q=at+i;int x=q%n,y=(q/n)%n,z=q/n/n;
  if(x&&y&&z&&x<n-1&&y<n-1&&z<n-1&&mag(v[0][i],v[1][i],v[2][i])>threshold){
   bits[i/8]|=1u<<(i%8);rep.hits++;
  }
 }
 output.put(bits.data(),bits.size());return rep;
}
void driver(int ac,char** av){
 p4::leased();require(ac==5||ac==6,"raw|archive dir|output n build|query [tau]");
 bool build=ac==5;require(!strcmp(av[4],build?"build":"query"),"mode");
 int n=p4::dimension(std::stoi(av[3]));uint64_t vox=uint64_t(n)*n*n;
 double tau=build?0:std::stod(av[5]);
 require(n>=512&&vox%N==0&&std::isfinite(tau),"canonical");
 S path=av[build?2:1];uint64_t start=p4::ns();
 if(build)create(path);
 File f(av[build?1:2],!build);if(build)require(f.size==12*vox,"file");
 Receipt all{};
 // Upstream allocators retain scratch. Isolate each reconstruction in a
 // serial child of this scope. All start, exit and I/O costs are charged.
 for(uint64_t at=0;at<vox;at+=N){
  int p[2];require(!pipe2(p,O_CLOEXEC),"pipe");
  pid_t pid=fork();require(pid>=0,"fork");
  if(pid==0){
   close(p[0]);std::cout.setstate(std::ios_base::failbit);
   try{
    S dir=path+"/"+std::to_string(at/N);Receipt x{};
    if(build){encode(f,dir,n,at);x.read=12*N;x.shards=1;}
    else x=query(f,dir,n,at,tau);
    _exit(write(p[1],&x,sizeof x)==sizeof x?0:4);
   }catch(const std::exception& e){dprintf(2,"shard %lu %s\n",at/N,e.what());_exit(5);}
  }
  close(p[1]);Receipt x{};ssize_t r;
  do{r=read(p[0],&x,sizeof x);}while(r<0&&errno==EINTR);
  close(p[0]);int status;pid_t w;do{w=waitpid(pid,&status,0);}while(w<0&&errno==EINTR);
  require(w==pid&&WIFEXITED(status)&&WEXITSTATUS(status)==0&&r==sizeof x&&x.shards==1,"shard failure");
  all.read+=x.read;all.hits+=x.hits;all.unmet+=x.unmet;all.iterations+=x.iterations;all.shards++;
 }
 uint64_t end=0,volume=0;
 if(build){volume=syncall(path);end=p4::ns();}
 else{require(lseek(f.fd,0,SEEK_CUR)==off_t(vox/8),"output length");f.finish();end=f.end;volume=vox/8;}
 printf("{\"arm\":\"%s\",\"%s\":%lu,\"requested_bytes\":%lu,\"hits\":%lu,\"fsync_ns\":%lu,\"hot_ns\":%lu,\"shards\":%lu,\"iterations\":%lu,\"unmet\":%lu}\n",weighted?"ProDM":"QProR",build?"archive_bytes":"mask_bytes",volume,all.read,all.hits,end,end-start,all.shards,all.iterations,all.unmet);
}
}
int main(int ac,char** av)try{progressive::driver(ac,av);return 0;}
catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
