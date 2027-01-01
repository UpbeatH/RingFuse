// Official SC25-STZ v0.2.0 rd-box primitives on true 128^3 boxes.
// Drive both prediction levels with the reconstructed anchor. No oracle input.
#include "p4.hpp"
#include <memory>
#define main upstream_stz_fixed_miranda_entry
#include "rd-box.cpp"
#undef main
namespace box5 {
using namespace p4;
constexpr int W=128,A=W*W,V=W*A;
using Vect=std::vector<float>;
using Pointers=std::array<float*,8>;
using Record=std::array<uint64_t,16>;
struct Pieces{
 Vect values;Pointers p;
 Pieces(int w):values(w*w*w){for(int j=0;j<8;j++)p[j]=values.data()+j*(values.size()/8);}
};
static std::unique_ptr<float[]> unframe(char* data,size_t size,int n,bool anchor){
 float* v=anchor?SZ_decompress4De(data,size,n,n,n):SZ_decompress_separated(data,size,n,n,n);
 require(v!=nullptr,"decode");
 return std::unique_ptr<float[]>(v);
}
static void write_frame(File& out,Record& h,int slot,float* a,int n,bool low,double eb){
 size_t z=0;
 std::unique_ptr<char[]> enc(low?SZ_compress4De(a,n,n,n,eb,z):SZ_compress(a,n,n,n,eb,z));
 require(enc&&z>0&&z<=8ull*n*n*n+65536,"frame");
 h[slot]=out.size;
 out.put(enc.get(),z);
 if(slot<8){
  auto buf=unframe(enc.get(),z,n,low);
  std::copy_n(buf.get(),n*n*n,a);
 }
}
static void encode(File& out,Record& h,Vect& x,double eb){
 Pieces high(W),low(W/2);
 slice_full_data(x.data(),high.p.data(),W,W,W);
 slice_full_data(high.p[0],low.p.data(),W/2,W/2,W/2);
 write_frame(out,h,0,low.p[0],W/4,true,eb);
 for(int lev=0;lev<2;lev++){
  auto& blocks=lev?high:low;
  int n=lev?W/2:W/4;
  Vect diff(n*n*n);
  for(int j=1;j<8;j++){
   preprocess_block(j-1,blocks.p[j],blocks.p[0],diff.data(),n,n,n);
   write_frame(out,h,lev*7+j,diff.data(),n,false,eb*(lev?6.25:2.5));
   if(!lev)depreprocess_block(j-1,diff.data(),blocks.p[0],blocks.p[j],n,n,n);
  }
  if(!lev)merge_sub_blocks_to_full(low.p.data(),high.p[0],n,n,n);
 }
 h[15]=out.size;
}
static void decode(File& f,const Record& h,Vect& x){
 require(h[15]<=f.size&&h[15]-h[0]<=9ull*V,"bounds");
 std::vector<char> b(h[15]-h[0]);f.get(b.data(),b.size(),h[0]);
 auto frame=[&](int idx,int n){
  require(h[idx]>=h[0]&&h[idx]<h[idx+1]&&h[idx+1]<=h[15],"offset");
  return unframe(b.data()+(h[idx]-h[0]),h[idx+1]-h[idx],n,idx==0);
 };
 Pieces high(W),low(W/2);
 auto anchor=frame(0,W/4);
 std::copy_n(anchor.get(),V/64,low.p[0]);
 for(int lev=0;lev<2;lev++){
  int n=lev?W/2:W/4;
  auto& blocks=lev?high:low;
  for(int j=1;j<8;j++){
   auto diff=frame(lev*7+j,n);
   depreprocess_block(j-1,diff.get(),blocks.p[0],blocks.p[j],n,n,n);
  }
  merge_sub_blocks_to_full(blocks.p.data(),lev?x.data():high.p[0],n,n,n);
 }
}
void run(int argc,char** v){
 leased();require(argc>=6,"stz5 input output n build|query eb|tau [box...]");
 const int n=dimension(std::stoi(v[3])),d=n/W,k=d*d*d;
 bool build=!strcmp(v[4],"build");
 require(n>=512&&((build&&argc==6)||(!strcmp(v[4],"query")&&argc>6&&argc<=k+6)),"args");
 const double param=std::stod(v[5]);require(std::isfinite(param),"scalar");
 File src(v[1]),out(v[2],true);Vect x(V);std::vector<Record> index(k);
 auto start=ns();uint64_t hits=0;
 if(build){
  require(src.size==raw_size(n)&&param>0,"raw");
  for(int t=0;t<k;t++){
   int x0=t%d*W,y0=t/d%d*W,z0=t/d/d*W;
   for(int z=0;z<W;z++)for(int y=0;y<W;y++)
    src.get(x.data()+z*A+y*W,4*W,4ull*((z0+z)*n*n+(y0+y)*n+x0));
   encode(out,index[t],x,param);
  }
  out.put(index.data(),k*sizeof(Record));out.finish();
  printf("{\"arm\":\"STZ\",\"archive_bytes\":%lu,\"fsync_ns\":%lu,\"source_bytes\":%lu,\"boxes\":%d}\n",out.size,out.end,src.bytes,k);
 }else{
  src.get(index.data(),k*sizeof(Record),src.size-k*sizeof(Record));
  require(index[0][0]==0&&index.back()[15]+k*sizeof(Record)==src.size,"index");
  std::vector<unsigned char> mask(V/8),seen(k);
  for(int i=6;i<argc;i++){
   int t=std::stoi(v[i]);require(t>=0&&t<k&&!seen[t],"box");seen[t]=1;
   decode(src,index[t],x);
   for(int j=0;j<V;j+=8){
    unsigned b=0;
    for(int m=0;m<8;m++){
     require(std::isfinite(x[j+m]),"nonfinite reconstruction");
     if(double(x[j+m])>param)b|=1u<<m;
    }
    mask[j/8]=b;hits+=__builtin_popcount(b);
   }
   out.put(mask.data(),mask.size());
  }
  out.finish();stats("STZ",out,start,hits,src.bytes);
 }
}
}
int main(int argc,char** argv)try{box5::run(argc,argv);return 0;}
catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
