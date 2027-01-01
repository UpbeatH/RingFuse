// CPU block archive. No threshold passed to build.
// Raw and gradient variants have no operator argument at build.
#include "p4.hpp"
#include <omp.h>
#include <zstd.h>
#include <atomic>
#include <memory>
#include <limits>
namespace direct {
void build(const char*,const char*,int,int);
void scan(const char*,const char*,const p4::Task&,int);
}
namespace zone {
using namespace p4;
using U=unsigned char;
constexpr int B=16,H=B+2,V=B*B*B,W=H*H*H,C=3*W;
struct Row { uint64_t off;uint32_t v,c; };
static_assert(sizeof(Row)==16);
struct Head { uint32_t magic,n,mode;int32_t op; };
enum Mode {EX=5,MC=6,GR=9,RAW=10};
constexpr uint32_t magic=0x315a4252;
inline int width(int mode){
 require(mode==EX||mode==MC||mode==GR||mode==RAW,"mode");
 return mode==GR?18:mode==RAW?6:2;
}
void fill(const float *a,int i,double *g){
 for(int c=0;c<3;c++){
  const float *x=a+c*W+i;
  g[c*3]=(double(x[1])-x[-1])*.5;
  g[c*3+1]=(double(x[H])-x[-H])*.5;
  g[c*3+2]=(double(x[H*H])-x[-H*H])*.5;
 }
}
inline double value(const float *a,int i,const Task& t){
 double g[9];fill(a,i,g);return eval(g,t,a[i],a[W+i],a[2*W+i]);
}
inline int center(int k){return (((k/256)+1)*H+(k/16)%16+1)*H+k%16+1;}
inline bool interior(int k,int x,int y,int z,int n){
 x+=k%16;y+=k/16%16;z+=k/256;
 return x&&x<n-1&&y&&y<n-1&&z&&z<n-1;
}
void include(float *dst,double q){
 require(std::isfinite(q)&&std::abs(q)<=std::numeric_limits<float>::max(),"invalid value");
 auto v=float(q);
 if(q<dst[0])dst[0]=v>q?std::nextafterf(v,-INFINITY):v;
 if(q>dst[1])dst[1]=v<q?std::nextafterf(v,INFINITY):v;
}
struct Local {
 float a[C],col[V];
 U shuf[4*C],bytes[4*C+4096];
 size_t encode(float* data,int count,std::vector<U>& out){
  const auto *raw=reinterpret_cast<const U*>(data);
  for(int j=0;j<4;j++)for(int i=0;i<count;i++)shuf[j*count+i]=raw[4*i+j];
  size_t len=ZSTD_compress(bytes,sizeof(bytes),shuf,4*count,3);
  require(!ZSTD_isError(len)&&ZSTD_decompress(shuf,sizeof(shuf),bytes,len)==size_t(4*count),"encode");
  for(int j=0;j<4;j++)for(int i=0;i<count;i++)require(shuf[j*count+i]==raw[4*i+j],"shuffle round trip");
  out.insert(out.end(),bytes,bytes+len);return len;
 }
 void get(int fd,uint64_t off,uint32_t len,float* data,int count){
  require(len>0&&len<=sizeof(bytes),"frame size");
  int pos=0;
  while(unsigned(pos)<len){
   ssize_t r=pread(fd,bytes+pos,len-pos,off+pos);
   if(r<0&&errno==EINTR)continue;
   require(r>0,"frame read");pos+=r;
  }
  require(ZSTD_decompress(shuf,sizeof(shuf),bytes,len)==size_t(count*4),"decode");
  auto *p=reinterpret_cast<U*>(data);
  for(int i=0;i<count;i++)for(int j=0;j<4;j++)p[4*i+j]=shuf[j*count+i];
 }
};
std::string name(const char* p,const char *file){return std::string(p)+"/"+file;}
inline int clip(int i,int n){return std::max(0,std::min(n-1,i));}
void build(const char *input,const char* path,int mode,const Task& t){
 int n=t.n,s=n/B,area=n*n,nd=s*s*s,len=width(mode);
 require(mode==GR||mode==RAW?t.op==0:t.op<=1,"operator");
 require(!mkdir(path,0700),"fresh archive");
 File in(input),data(name(path,"blocks").c_str(),true),index(name(path,"index").c_str(),true);
 require(in.size==raw_size(n),"input size");
 Head head{magic,unsigned(n),unsigned(mode),mode>=GR?-1:t.op};
 index.put(&head,sizeof head);
 std::vector<Row> dir(nd);std::vector<float> bounds(nd*len);
 uint64_t vec=0,col=0;
 float global[6]={INFINITY,-INFINITY,INFINITY,-INFINITY,INFINITY,-INFINITY};
 if(mode==GR)for(int c=0;c<3;c++){
  std::vector<float> plane(area);
  for(int z=0;z<n;z++){
   in.get(plane.data(),area*4,uint64_t(c*n+z)*area*4);
   auto mm=std::minmax_element(plane.begin(),plane.end());
   include(global+c*2,*mm.first);include(global+c*2,*mm.second);
  }
 }
 if(mode==GR)index.put(global,sizeof(global));
 {
  std::vector<float> slab(size_t(3)*area*H);
  constexpr int batch=128;
  std::vector<std::vector<U>> packets(batch);
  for(int l=0;l<s;l++){
   int a=std::max(0,l*B-1),last=std::min(n,(l+1)*B+1);
   for(int c=0;c<3;c++)
    in.get(slab.data()+(c*H+(l==0))*area,size_t(last-a)*area*4,uint64_t(c*n+a)*area*4);
   for(int start=0;start<s*s;start+=batch){
    int count=std::min(batch,s*s-start),failed=0;
    #pragma omp parallel reduction(+:failed)
    {
     Local work;
     #pragma omp for schedule(static)
     for(int j=0;j<count;j++)try{
      int idx=l*s*s+start+j,x0=(start+j)%s*B,y0=(start+j)/s*B,z0=l*B;
      auto& packet=packets[j];packet.clear();
      float* b=bounds.data()+idx*len;
      for(int k=0;k<len;k+=2){b[k]=INFINITY;b[k+1]=-INFINITY;}
      for(int c=0;c<3;c++)for(int z=0;z<H;z++)for(int y=0;y<H;y++){
       int sz=clip(z0+z-1,n)+1-z0,sy=clip(y0+y-1,n);
       auto src=slab.data()+((c*H+sz)*n+sy)*n;
       float* dst=work.a+c*W+(z*H+y)*H;
       for(int x=0;x<H;x++){
        dst[x]=src[clip(x0+x-1,n)];
        if(mode==RAW)include(b+2*c,dst[x]);
       }
      }
      if(mode!=RAW)for(int k=0;k<V;k++){
       work.col[k]=0;
       if(!interior(k,x0,y0,z0,n))continue;
       int i=center(k);
       if(mode==GR){
        double g[9];fill(work.a,i,g);
        for(int u=0;u<9;u++)include(b+2*u,g[u]);
       }else{
        double v=value(work.a,i,t);include(b,v);work.col[k]=float(v);
       }
      }
      dir[idx].c=mode==MC?work.encode(work.col,V,packet):0;
      dir[idx].v=work.encode(work.a,C,packet);
     }catch(...){++failed;}
    }
    require(!failed,"packing");
    for(int j=0;j<count;j++){
     Row& row=dir[l*s*s+start+j];row.off=data.size;
     data.put(packets[j].data(),packets[j].size());vec+=row.v;col+=row.c;
    }
   }
  }
 }
 index.put(dir.data(),nd*sizeof(Row));index.put(bounds.data(),nd*len*4);index.finish();data.finish();
 uint64_t fallback=0;
 if(mode==EX){
  auto copy=name(path,"full");
  direct::build(input,copy.c_str(),n,1);
  File f(copy.c_str());fallback=f.size;
 }
 int fd=open(path,O_DIRECTORY|O_RDONLY);require(fd>=0&&!fsync(fd),"archive sync");auto end=ns();require(!close(fd),"directory");
 printf("{\"archive_bytes\":%lu,\"build_end_ns\":%lu,\"index_bytes\":%lu,\"vector_bytes\":%lu,\"column_bytes\":%lu,\"fallback_bytes\":%lu,\"source_bytes\":%lu}\n",
 index.size+vec+col+fallback,end,index.size,vec,col,fallback,in.bytes+(mode==EX?in.size:0));
}
