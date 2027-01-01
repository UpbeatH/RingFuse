#include "base4.hpp"
#define WITH_HDF5
#include "../phase4/three.cpp"
#include <SZ3/api/sz.hpp>
#include <zstd.h>
namespace base4 {
std::unique_ptr<float[]> decode(Bytes& data,int n,unsigned kind,double eps){
 int count=S*n*n;
 if(kind==sz){
  SZ3::Config config;
  std::unique_ptr<float[]> values(SZ_decompress<float>(config,(const char*)data.data(),data.size()));
  require(values&&config.num==size_t(count)&&config.dims.size()==3&&config.dims[0]==S&&config.dims[1]==unsigned(n)&&config.dims[2]==unsigned(n),"SZ3 shape");
  return values;
 }
 auto len=ZSTD_getFrameContentSize(data.data(),data.size());
 require(len>=8ull+count*2&&len<=8ull+count*6,"frame size");
 Bytes shuf(len);
 require(ZSTD_decompress(shuf.data(),len,data.data(),data.size())==len,"frame");
 std::unique_ptr<float[]> values(new float[count]);
 double step;memcpy(&step,shuf.data(),8);require(step==2*eps,"EB");
 size_t pos=8+2*count;float prev=0;
 for(int i=0;i<count;i++){
  int16_t q=int16_t((unsigned(shuf[8+i])<<8)+shuf[8+count+i]);
  if(q==32767){require(pos+4<=len,"escape");memcpy(&prev,shuf.data()+pos,4);pos+=4;}
  else prev=float(double(prev)+double(q)*step);
  values[i]=prev;
 }
 require(pos==len,"trailing literal");return values;
}
void scan(const char* input,const char* output,const Task& t){
 auto start=ns();const int n=t.n,area=n*n;
 File in(input),out(output,true);
 auto h=read_header(in,n);require(h.kind==light||h.kind==sz,"not cpu");
 ThreePlane ring(t,out);
 for(int z=0;z<n;z+=S){
  std::unique_ptr<float[]> slab[3];
  for(int c=0;c<3;c++){
   uint64_t len;in.get(&len,8,in.bytes);require(len>0&&len<=8ull*S*area+65536,"frame");
   Bytes enc(len);in.get(enc.data(),len,in.bytes);
   slab[c]=decode(enc,n,h.kind,h.eps[c]);
   for(int i=0;i<S*area;i++)require(std::isfinite(slab[c][i]),"decoded value");
  }
  for(int j=0;j<S;j++){
   for(int c=0;c<3;c++)memcpy(ring.layer[(z+j)%3][c].data(),slab[c].get()+j*area,area*4);
   ring.ready(z+j);
  }
 }
 ring.close();require(in.bytes==in.size,"coverage");
 stats(h.kind==light?"LightSlab-base":"SZ3Slab-base",out,start,ring.hits,in.bytes);
}
}
int main(int ac,char** av)try{
 p4::leased();p4::require(ac==9,"input mask n op tau 0 0 0");
 base4::scan(av[1],av[2],p4::Task(av+3));return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
