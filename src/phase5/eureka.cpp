// Official Eureka AVL two-level range interface. Column is generated and paid for at ingest.
// Layout order z,y,x for both big and small ids. One unambiguous binary64 scalar per voxel.
#include "p4.hpp"
#include <limits>
#include <filesystem>
#ifdef WRITER
#include "writer5.inc"
#else
#include "reader5.inc"
#endif
namespace er {
namespace fs=std::filesystem;
using namespace p4;
constexpr int B=128,S=16,L=B/S,C=S*S*S;
using Bound=ScidxInterval<double>;
struct H{uint64_t n;double eb;};
#ifdef WRITER
void run(const char* source,const std::string& directory,int n){
 require(directory[0]=='/'&&fs::create_directory(directory),"new archive");
 require(!chdir(directory.c_str()),"isolate csv");
 File field(source),hdr("format",true),data("values",true);
 require(field.size==8ull*n*n*n,"extent");double lo=INFINITY,hi=-INFINITY;
 const int d=n/B,r=n/S;
 std::vector<std::vector<std::vector<Bound>>> all(1,std::vector<std::vector<Bound>>(d*d*d,std::vector<Bound>(L*L*L)));
 std::vector<double> slab(n*n*S);
 std::array<double,C> block;
 for(int z=0;z<r;z++){
  field.get(slab.data(),8ull*n*n*S,8ull*n*n*z*S);
  for(int y=0;y<r;y++)for(int x=0;x<r;x++){
   for(int j=0;j<S;j++)for(int i=0;i<S;i++)
    std::copy_n(slab.data()+(j*n+i+y*S)*n+x*S,S,block.data()+(j*S+i)*S);
   auto mm=std::minmax_element(block.begin(),block.end());
   auto& b=all[0][(z/L*d+y/L)*d+x/L][(z%L*L+y%L)*L+x%L];
   b.low=*mm.first;b.high=*mm.second;lo=std::min(lo,b.low);hi=std::max(hi,b.high);
   data.put(block.data(),8ull*C);
  }
 }
 data.finish();const H h={uint64_t(n),.001*(hi-lo)};
 require(std::isfinite(h.eb)&&h.eb>0,"tolerance");
 hdr.put(&h,sizeof(h));hdr.finish();
 saveBigBlockMinMax("big_block_minmax",all);
 for(int j=0;j<d*d*d;j++)write_tree("0-"+std::to_string(j),all[0][j],h.eb);
 uint64_t total=0,count=0;
 for(auto& e:fs::directory_iterator(".")){
  require(!e.is_symlink()&&e.is_regular_file()&&e.hard_link_count()==1,"member");
  File f(e.path().c_str());total+=f.size;f.finish();++count;
 }
 int fd=open(".",O_DIRECTORY|O_RDONLY);require(fd>=0&&!fsync(fd)&&!close(fd),"sync dir");
 printf("{\"arm\":\"Eureka\",\"archive_bytes\":%lu,\"files\":%lu,\"source_bytes\":%lu,\"fsync_ns\":%lu}\n",total,count,field.bytes,ns());
}
#else
void run(const std::string& dir,const char* output,int n,double tau){
 auto start=ns();const std::string root=dir+"/";H h;
 File hdr((root+"format").c_str()),data((root+"values").c_str()),out(output,true);
 hdr.get(&h,sizeof(h),0);require(h.n==uint64_t(n)&&h.eb>0&&data.size==8ull*n*n*n,"format");
 auto big=loadBigBlockIndexFile(root+"big_block_minmax");
 int d=n/B,r=n/S;require(big.size()==size_t(d*d*d),"big index");
 std::vector<unsigned char> selected(r*r*r),mask(size_t(n)*n*n/8);
 std::vector<double> range={tau,std::numeric_limits<double>::max()};
 uint64_t ids=0,scanned=0,hits=0,trees=0;
 for(int j=0;j<d*d*d;j++){
  if(big[j].high<tau)continue;
  ++trees;
  auto v=process_query_task(j,0,big.size(),range,root,h.eb,n,B,S);
  for(size_t id:v){
   if(id==size_t(-1))continue;
   require(id<selected.size(),"block id");++ids;selected[id]=1;
  }
 }
 std::array<double,C> block;
 for(int t=0;t<r*r*r;t++){
  if(!selected[t])continue;
  ++scanned;data.get(block.data(),8ull*C,8ull*C*t);
  for(int k=0;k<C;k++){
   int x=t%r*S+k%S,y=t/r%r*S+k/S%S,z=t/r/r*S+k/S/S;
   if(x&&y&&z&&x+1<n&&y+1<n&&z+1<n&&block[k]>tau){
    int i=(z*n+y)*n+x;mask[i/8]|=1u<<(i%8);++hits;
   }
  }
 }
 out.put(mask.data(),mask.size());out.finish();
 printf("{\"arm\":\"Eureka\",\"hits\":%lu,\"mask_bytes\":%lu,\"hot_ns\":%lu,\"fsync_ns\":%lu,\"value_read_bytes\":%lu,\"requested_bytes\":null,\"small_blocks\":%lu,\"ids\":%lu,\"trees\":%lu}\n",
 hits,out.size,out.end-start,out.end,data.bytes,scanned,ids,trees);
}
#endif
}
int main(int ac,char** av)try{
 p4::leased();p4::require(ac>=4,"input output side [tau]");
 int n=p4::dimension(std::stoi(av[3]));p4::require(n>=512&&n%er::B==0,"shape");
#ifdef WRITER
 p4::require(ac==4,"writer");er::run(av[1],av[2],n);
#else
 p4::require(ac==5,"reader");er::run(av[1],av[2],n,std::stod(av[4]));
#endif
 return 0;
}catch(const std::exception& ex){fprintf(stderr,"%s\n",ex.what());return 1;}
