#include "base4.hpp"
#include <SZ3/api/sz.hpp>
#include <zstd.h>
namespace base4 {
Bytes pack_gpu(const V& src,double eb){
 const int count=src.size()/256;size_t directory=count*sizeof(Meta);
 Bytes packed(directory);packed.reserve(src.size()*2+directory+16);
 float step=float(eb*2);require(step>0&&std::isfinite(step),"step");
 for(int k=0;k<count;k++){
  auto a=src.data()+256*k;float mn=*std::min_element(a,a+256);
  unsigned v[256],mx=0;
  for(int i=0;i<256;i++){
   double u=std::round((double(a[i])-mn)/step);
   require(u>=0&&u<=65535,"quantizer overflow");v[i]=unsigned(u);mx=std::max(mx,v[i]);
  }
  unsigned b=mx?32-__builtin_clz(mx):0;
  Meta m{mn,step,uint32_t(packed.size()-directory),uint16_t(b),256};
  memcpy(packed.data()+k*sizeof m,&m,sizeof m);
  if(b){
   uint32_t word=0;int bits=0;
   for(auto q:v){
    word|=q<<bits;bits+=b;
    while(bits>=8){packed.push_back(U(word));word>>=8;bits-=8;}
   }
   require(!bits,"byte alignment");
  }
 }
 packed.resize(packed.size()+16,0);return packed;
}
Bytes predict(const V& src,double eb,uint64_t& escapes){
 const int N=src.size();const double step=2*eb,scale=1/step;
 Bytes shuf(8+2*N);memcpy(shuf.data(),&step,sizeof step);float prev=0;
 for(int i=0;i<N;i++){
  double fq=std::round((double(src[i])-prev)*scale);int q=32767;
  if(fq>=-32760&&fq<=32760){
   float v=float(double(prev)+fq*step);
   if(std::abs(double(v)-src[i])<=eb){q=int(fq);prev=v;}
  }
  if(q==32767){
   // Literal escape required by the predictor. No index or post-decode substitution.
   ++escapes;prev=src[i];size_t cur=shuf.size();shuf.resize(cur+4);memcpy(shuf.data()+cur,&prev,4);
  }
  shuf[8+i]=uint16_t(q)>>8;shuf[8+N+i]=U(q);
 }
 Bytes packed(ZSTD_compressBound(shuf.size()));
 auto bytes=ZSTD_compress(packed.data(),packed.size(),shuf.data(),shuf.size(),-1);
 require(!ZSTD_isError(bytes),"Zstd");packed.resize(bytes);return packed;
}
Bytes encode_sz(const V& src,int n,double eb){
 SZ3::Config config(S,n,n);config.errorBoundMode=SZ3::EB_ABS;config.absErrorBound=eb;
 size_t len=0;
 std::unique_ptr<char[]> data(SZ_compress<float>(config,src.data(),len));
 require(data&&len>0,"SZ3");
 return Bytes(data.get(),data.get()+len);
}
void build(const char* input,const char* output,int n,unsigned kind){
 require(n==512||n==640,"side");File src(input),out(output,true);
 require(src.size==raw_size(n)&&kind>=1&&kind<=4,"kind/extent");
 const int area=n*n;uint64_t escapes=0;V v(S*area);
 Head h{magic,unsigned(n),kind,S,{}};
 for(int c=0;c<3;c++){
  float lo=INFINITY,hi=-INFINITY;
  for(int z=0;z<n;z+=S){
   src.get(v.data(),4*v.size(),4ull*(c*n+z)*area);
   for(float a:v){require(std::isfinite(a),"finite");lo=std::min(lo,a);hi=std::max(hi,a);}
  }
  h.eps[c]=kind==duo?double(hi-lo)*1.e-4:std::max(1.e-12,double(hi)-lo)*1.e-3;
 }
 out.put(&h,sizeof h);
 for(int z=0;z<n;z+=S)for(int c=0;c<3;c++){
  src.get(v.data(),4*v.size(),4ull*(c*n+z)*area);
  auto data=kind==light?predict(v,h.eps[c],escapes):kind==sz?encode_sz(v,n,h.eps[c]):pack_gpu(v,h.eps[c]);
  uint64_t len=data.size();require(len>0&&len<8*v.size()+65536,"codec length");
  out.put(&len,sizeof len);out.put(data.data(),data.size());
 }
 out.finish();
 printf("{\"build_end_ns\":%lu,\"source_bytes\":%lu,\"requested_bytes\":%lu,\"archive_bytes\":%lu,\"eb\":[%.17g,%.17g,%.17g],\"inline_predictor_literals\":%lu,\"post_decode_corrections\":0}\n",out.end,src.size,src.bytes,out.size,h.eps[0],h.eps[1],h.eps[2],escapes);
}
}
int main(int ac,char** av)try{
 p4::leased();p4::require(ac==5,"source archive n kind");
 base4::build(av[1],av[2],std::stoi(av[3]),std::stoi(av[4]));return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
