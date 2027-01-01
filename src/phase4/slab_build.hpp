// R01 CPU two-tier historical comparison adapted from r85. ZFP fixed accuracy,
// Zstd slab and OrdZigZag packets. No threshold, operator or answer at ingest.
#include "p4.hpp"
#include <zfp.h>
#include <zstd.h>
#include <immintrin.h>
#include <omp.h>
#include <memory>
namespace slab {
using namespace p4;
constexpr int S=8;
using Buf=std::vector<unsigned char>;
using Array=std::vector<float>;
struct Hdr{uint32_t magic,n;double eb;};
constexpr uint32_t magic=0x31423845;
struct Extent{uint64_t off;uint32_t len;float radius;};
struct Slab{Extent planes[3];uint64_t residual;uint32_t size,pad;};
static_assert(sizeof(Hdr)==16&&sizeof(Extent)==16&&sizeof(Slab)==64);
inline uint32_t word(const unsigned char* p){uint32_t u;memcpy(&u,p,4);return u;}
inline void put(unsigned char* p,uint32_t u){memcpy(p,&u,4);}
inline uint32_t ord(float f){uint32_t x;memcpy(&x,&f,4);return x^((0u-(x>>31))|0x80000000u);}
inline uint32_t zig(float a,float b){uint32_t d=ord(a)-ord(b);return (d<<1)^(0u-(d>>31));}
inline float recover(float f,uint32_t z){
 uint32_t r=ord(f)+((z>>1)^(0u-(z&1u))),q=r^(((r>>31)-1u)|0x80000000u);
 float v;memcpy(&v,&q,4);return v;
}
Buf pack(const Buf& a,int level){
 Buf b(ZSTD_compressBound(a.size()));
 size_t count=ZSTD_compress(b.data(),b.size(),a.data(),a.size(),level);
 require(!ZSTD_isError(count),"Zstd");b.resize(count);return b;
}
Buf unpack(const Buf& a,size_t limit){
 auto n=ZSTD_getFrameContentSize(a.data(),a.size());require(n>0&&n<=limit,"frame size");
 Buf b(n);require(ZSTD_decompress(b.data(),n,a.data(),a.size())==n,"Zstd decode");return b;
}
void zfpstrip(Array& row,int n,double eb,Buf& frame,bool write){
 auto field=zfp_field_3d(row.data(),zfp_type_float,n,32,S);
 auto z=zfp_stream_open(nullptr);require(field&&z&&zfp_stream_set_accuracy(z,eb)>0,"zfp setup");
 size_t cap=zfp_stream_maximum_size(z,field);
 if(write)frame.resize(cap);else require(!frame.empty()&&frame.size()<=cap,"zfp size");
 bitstream* b=stream_open(frame.data(),frame.size());
 require(b,"bits");zfp_stream_set_bit_stream(z,b);zfp_stream_rewind(z);
 size_t used=write?zfp_compress(z,field):zfp_decompress(z,field);
 require(used>0&&used<=frame.size(),"zfp codec");
 stream_close(b);zfp_stream_close(z);zfp_field_free(field);
 if(write)frame.resize(used);
}
void codec(Array& a,int n,double eb,Buf& comp,bool write){
 int nr=n/32,failed=0;
 std::vector<Buf> v(nr);
 if(!write){
  auto raw=unpack(comp,S*n*n*8+4096);size_t cur=4*(nr+1);
  require(raw.size()>cur&&word(raw.data())==unsigned(nr),"strip directory");
  for(int j=0;j<nr;++j){
   size_t len=word(&raw[4+4*j]);require(cur+len<=raw.size(),"offset");
   v[j].assign(raw.begin()+cur,raw.begin()+cur+len);cur+=len;
  }
  require(cur==raw.size(),"last offset");
 }
 #pragma omp parallel for schedule(dynamic,1) reduction(+:failed)
 for(int j=0;j<nr;j++)try{
  Array x(S*32*n);
  if(write)for(int i=0;i<S;i++)memcpy(x.data()+i*32*n,a.data()+(i*n+j*32)*n,32*n*4);
  zfpstrip(x,n,eb,v[j],write);
  if(!write)for(int i=0;i<S;i++)memcpy(a.data()+(i*n+j*32)*n,x.data()+i*32*n,32*n*4);
 }catch(...){failed++;}
 require(!failed,"strip codec");
 if(write){
  Buf frame(4*(nr+1));put(frame.data(),nr);
  for(int i=0;i<nr;i++){put(&frame[4+4*i],v[i].size());frame.insert(frame.end(),v[i].begin(),v[i].end());}
  comp=pack(frame,1);
 }
}
struct Layer{
 Array a[3];uint8_t patched=0;int id=-1;
 void init(int n){for(auto&v:a)v.resize(n*n*S);}
};
inline int index(int n,int q,int k){
 int r=n/2;
 return ((k/(r*r)*n+(q/2)*r+(k/r)%r)*n+(q%2)*r+k%r);
}
Buf packet(int n,int q,const Layer& raw,const Layer& base){
 int count=n*n*S/4,stride=count*4;
 Buf bp(stride*4);
 auto emit=[&](int i,uint32_t u){for(int j=0;j<4;j++)bp[j*stride+i]=u>>(24-j*8);};
 uint32_t prev=0;
 for(int k=0;k<count;k++){
  int i=index(n,q,k);emit(k,i-prev);prev=i;
  for(int c=0;c<3;c++)emit((c+1)*count+k,zig(raw.a[c][i],base.a[c][i]));
 }
 return pack(bp,3);
}
void apply(int n,int q,Layer& base,const Buf& comp){
 int count=n*n*S/4,stride=count*4;
 auto bp=unpack(comp,stride*4);require(bp.size()==size_t(stride*4),"packet");
 auto read=[&](int i){uint32_t v=0;for(int j=0;j<4;j++)v=(v<<8)|bp[j*stride+i];return v;};
 uint32_t off=0;
 for(int k=0;k<count;k++){
  off+=read(k);require(off==unsigned(index(n,q,k)),"patch domain");
  for(int c=0;c<3;c++)base.a[c][off]=recover(base.a[c][off],read((c+1)*count+k));
 }
}
std::string file(const char* path,const char *suffix){return std::string(path)+"/"+suffix;}
void build(const char* src,const char* path,int n){
 File raw(src);require(raw.size==raw_size(n)&&!mkdir(path,0700),"source/destination");
 double peak=0;
 const int area=n*n,count=S*area;
 {
  Array x(area);
  for(int i=0;i<n*3;i++){
   raw.get(x.data(),area*4,uint64_t(i)*area*4);
   for(int j=0;j<area;j+=8)peak=std::max(peak,std::abs(double(x[j])));
  }
 }
 double eb=std::max(1e-8,.0022*peak);
 File ix(file(path,"index").c_str(),true),base(file(path,"rfslab").c_str(),true),res(file(path,"rfres").c_str(),true);
 Hdr h{magic,unsigned(n),eb};ix.put(&h,sizeof(h));
 Layer full,a;full.init(n);a.init(n);
 for(int s=0;s<n/S;s++){
  Slab d{};
  for(int c=0;c<3;c++){
   raw.get(full.a[c].data(),count*4,uint64_t(c*n+s*S)*area*4);
   Buf compressed;codec(full.a[c],n,eb,compressed,true);
   d.planes[c]={base.size,uint32_t(compressed.size()),0.0f};
   base.put(compressed.data(),compressed.size());
   codec(a.a[c],n,eb,compressed,false);
   double m=0;for(int j=0;j<count;j++){
    require(std::isfinite(full.a[c][j])&&std::isfinite(a.a[c][j]),"finite base");
    m=std::max(m,std::abs(double(full.a[c][j])-a.a[c][j]));
   }
   d.planes[c].radius=std::nextafterf(float(std::nextafter(m+1e-12,INFINITY)),INFINITY);
   require(std::isfinite(d.planes[c].radius),"radius");
  }
  d.residual=res.size;Buf hdr(36);std::array<Buf,4> p;
  for(int q=0;q<4;q++){
   p[q]=packet(n,q,full,a);put(&hdr[4+q*4],count/4);put(&hdr[20+q*4],p[q].size());
   apply(n,q,a,p[q]);
  }
  for(int c=0;c<3;c++)require(!memcmp(a.a[c].data(),full.a[c].data(),count*4),"round trip");
  res.put(hdr.data(),36);for(auto& packet:p)res.put(packet.data(),packet.size());
  d.size=res.size-d.residual;ix.put(&d,sizeof(d));
 }
 res.finish();base.finish();ix.finish();int fd=open(path,O_RDONLY|O_DIRECTORY);
 require(fd>=0&&!fsync(fd),"sync");uint64_t end=ns();require(!close(fd),"close");
 printf("{\"build_end_ns\":%lu,\"archive_bytes\":%lu,\"source_bytes\":%lu,\"eb\":%.17g,\"base_bytes\":%lu,\"residual_bytes\":%lu,\"index_bytes\":%lu}\n",
 end,ix.size+base.size+res.size,raw.bytes,eb,base.size,res.size,ix.size);
}
}
