#include <memory>
#include "clock_io.cuh"
using namespace rf;
static void build(std::string in,std::string out,int n,float eb){
 need(std::isfinite(eb)&&eb>=0,"eb");const bool pf=eb>0;
 const int w=n/T,area=w*w;
 File raw(in);
 need(raw.size==uint64_t(n)*n*n*12,"input must be three contiguous binary32 arrays");
 need(!mkdir(out.c_str(),0700),"fresh output");
 File index(out+"/index",true),base(out+"/base",true);
 std::unique_ptr<File> res(pf?new File(out+"/xor",true):nullptr);
 Header h{magic,unsigned(n),unsigned(w*((area+batch-1)/batch)),eb};
 index.put(&h,sizeof h);
 std::vector<Entry> tiles;
 LcGpuStageEncoder enc(batch*C);
 Unpack u;
 Dev<float> dec(batch*C);
 std::vector<float> pack(batch*C),hat(batch*C),bits(batch*C),check(batch*C);
 std::vector<float> lines(T*n);
 std::vector<Bytes> frames;
 Bytes b;
 for(int s=0;s<w;s++)for(int i=0;i<area;i+=batch){
  int m=std::min(batch,area-i),len=m*C;
  // Read each row fragment exactly once, preserving xyz across tile boundaries.
  for(int c=0;c<3;c++)for(int z=0;z<T;++z){
   for(int a=i;a<i+m;){
    int nr=std::min(w-a%w,i+m-a);
    uint64_t off=((uint64_t(c)*n+T*s+z)*n+T*(a/w))*n+T*(a%w);
    if(nr==w)raw.get(lines.data(),T*n*4,off*4);
    else for(int y=0;y<T;y++)raw.get(lines.data()+n*y,nr*T*4,(off+n*y)*4);
    for(int j=0;j<nr;j++)for(int y=0;y<T;y++)
     memcpy(&pack[(a-i+j)*C+c*V+z*256+y*T],&lines[n*y+T*j],T*4);
    a+=nr;
   }
  }
  if(pf){
   ck(cudaMemset(enc.d_enc,0,16));
   enc.encode_pfpl_f32_abs(pack.data(),len,eb,b);
  }else enc.encode_fpcompress_spratio(pack.data(),len,b);
  u.decode(b,m,eb,dec.p);
  dec.out(hat.data(),len);
  Frame fr{base.size,uint32_t(b.size()),uint32_t(m)};
  index.put(&fr,sizeof fr);base.put(b.data(),b.size());
  if(!pf){need(!memcmp(hat.data(),pack.data(),len*4),"FP roundtrip");continue;}
  // Opposite sign or widely separated binary32 inputs can round in binary64.
  // nextafter on the rounded maximum, followed by an upward binary32 conversion.
  for(int j=0;j<m;j++){
   Entry e{};
   for(int c=0;c<3;c++){
    double mx=0;
    for(int k=0;k<V;k++){
     int q=j*C+c*V+k;
     need(std::isfinite(hat[q])&&std::isfinite(pack[q]),"nonfinite");
     mx=std::max(mx,std::abs(double(hat[q])-double(pack[q])));
     uint32_t a,v;memcpy(&a,&pack[q],4);memcpy(&v,&hat[q],4);a^=v;memcpy(&bits[q],&a,4);
    }
    double upper=mx?std::nextafter(mx,INFINITY):0.;
    float eps=float(upper);
    if(double(eps)<upper)eps=std::nextafterf(eps,INFINITY);
    need(std::isfinite(eps)&&double(eps)>=upper,"bad bound");
    e.eps[c]=eps;
   }
   tiles.push_back(e);
  }
  enc.encode_fpcompress_spratio_batch_nx16k(bits.data(),m,3,frames);
  Bytes buf;std::vector<unsigned> offsets;
  for(int j=0;j<m;j++){
   auto& e=tiles[tiles.size()-m+j];auto& f=frames[j];
   framecheck(f.data(),f.size(),1,false,0);
   e.off=res->size;e.len=f.size();res->put(f.data(),f.size());
   buf.resize((buf.size()+7)&~size_t(7));offsets.push_back(buf.size());
   buf.insert(buf.end(),f.begin(),f.end());
  }
  Dev<unsigned> pos(m);pos.in(offsets.data(),m);u.buf.in(buf.data(),buf.size());
  fpcompress_spratio_decode_batch_nx16k_stream(u.buf.p,pos.p,dec.p,m,3,nullptr);
  ck(cudaGetLastError());dec.out(check.data(),len);
  need(!memcmp(check.data(),bits.data(),len*4),"XOR frame roundtrip");
 }
 if(pf){index.put(tiles.data(),tiles.size()*sizeof(Entry));res->finish();}
 base.finish();index.finish();
 int d=open(out.c_str(),O_DIRECTORY|O_RDONLY);need(d>=0&&!fsync(d),"dir fsync");auto end=p4::ns();need(!close(d),"close");
 printf("{\"build_end_ns\":%lu,\"archive_bytes\":%lu,\"source_bytes\":%lu,\"tiles\":%d,\"base\":%lu,\"index\":%lu,\"residual\":%lu,\"eb\":%.9g}\n",end,base.size+index.size+(pf?res->size:0),raw.size,w*w*w,base.size,index.size,pf?res->size:0UL,eb);
}
int main(int argc,char**argv)try{
 need(argc==5,"archive input out n eb(0=lossless FP)");gate();
 build(argv[1],argv[2],checked(std::stoi(argv[3])),std::stof(argv[4]));return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
