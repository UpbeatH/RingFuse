#include "zone8.hpp"

// Outward intervals for a fixed binary64 evaluation tree, with no FMA.
struct I{double a,b;};
I operator+(I x,I y){return {std::nextafter(x.a+y.a,-INFINITY),std::nextafter(x.b+y.b,INFINITY)};}
I operator-(I x,I y){return x+I{-y.b,-y.a};}
I operator*(I x,I y){
 double a=x.a*y.a,b=x.a*y.b,c=x.b*y.a,d=x.b*y.b;
 return {std::nextafter(std::min(std::min(a,b),std::min(c,d)),-INFINITY),std::nextafter(std::max(std::max(a,b),std::max(c,d)),INFINITY)};
}
I sq(I x){
 I out=x*x;if(x.a<=0&&x.b>=0)out.a=0;return out;
}
I interval(const float* b,const float* global,int mode,const Task& t){
 if(mode<GR)return {b[0],b[1]};
 I g[9],v[3],zero{0,0},half{.5,.5};
 for(int i=0;i<3;i++){
  auto u=mode==GR?global:b;v[i]={u[2*i],u[2*i+1]};
  for(int j=3*i;j<3*i+3;j++)g[j]=mode==GR?I{b[2*j],b[2*j+1]}:(v[i]-v[i])*half;
 }
 I r=zero;
 if(t.op==3){
  for(int i=0;i<9;i++)r=r+sq((g[i]+g[(i%3)*3+i/3])*half);
  return r;
 }
 require(t.op==2||t.op==4,"unknown operator");
 I w[3]={g[7]-g[5],g[2]-g[6],g[3]-g[1]};
 double dir[3]={t.x,t.y,t.z};
 for(int k=0;k<3;k++)r=r+w[k]*(t.op==2?I{dir[k],dir[k]}:v[k]);
 return t.op==2?sq(r):r;
}
void query(const char* path,const char* dst,int mode,const Task& t){
 int n=t.n,s=n/B,nd=s*s*s,len=width(mode);
 auto start=ns();
 File ix(name(path,"index").c_str()),data(name(path,"blocks").c_str());
 parity::FairReader io(parity::depth(),parity::piece(),false,true);reader=&io;
 auto meta=[&](void* p,size_t len,uint64_t off){require(off<=ix.size&&len<=ix.size-off,"index length");io.read({ix.fd,off,len,(char*)p});ix.bytes+=len;};
 Head h;meta(&h,sizeof(h),0);
 require(h.magic==magic&&h.n==unsigned(n)&&h.mode==unsigned(mode)&&h.op==(mode>=GR?-1:t.op),"index header");
 float global[6]={};
 if(mode==GR)meta(global,sizeof(global),ix.bytes);
 std::vector<Row> dir(nd);std::vector<float> b(nd*len);
 meta(dir.data(),sizeof(Row)*nd,ix.bytes);meta(b.data(),4*nd*len,ix.bytes);
 require(ix.bytes==ix.size,"index extent");
 std::vector<U> state(nd);
 uint64_t bytes=0,coverage=0,amb=0,all=0;
 for(int i=0;i<nd;i++){
  auto d=dir[i];require(d.off==coverage&&d.v>0&&d.v<=C*4+4096&&d.c<=V*4+4096&&(mode==MC)==bool(d.c),"offset");
  coverage+=d.v+d.c;
  const auto p=b.data()+i*len;
  for(int j=0;j<len;j+=2)require(std::isfinite(p[j])&&p[j]<=p[j+1]&&std::isfinite(p[j+1]),"bounds");
  auto a=interval(p,global,mode,t);
  if(a.b<=t.tau)state[i]=0;
  else if(a.a>t.tau){state[i]=1;all++;}
  else{state[i]=2;amb++;bytes+=d.v+d.c;}
 }
 require(coverage==data.size,"coverage");
 bool fallback=false;auto full=name(path,"full");
 if(mode==EX&&routed){
  struct stat st{};require(!lstat(full.c_str(),&st)&&S_ISREG(st.st_mode)&&st.st_size>0,"fallback");
  fallback=bytes>=uint64_t(st.st_size);
 }
 uint64_t plan=ns()-start;
 if(fallback){
  printf("{\"arm\":\"E5\",\"index_bytes\":%lu,\"plan_ns\":%lu,\"mixed\":%lu,\"predicted_bytes\":%lu,\"all_hit\":%lu,\"fallback\":true}\n",ix.bytes,plan,amb,bytes,all);
  io.report(ix.bytes);
  direct::scan(full.c_str(),dst,t,1);return;
 }
 File out(dst,true);
 std::vector<U> chunk(B*n*n/8);uint64_t hits=0,refines=0,read=0,touched=0;
 for(int z=0;z<s;z++){
  std::fill(chunk.begin(),chunk.end(),0);int errors=0;
  #pragma omp parallel reduction(+:hits,refines,read,errors,touched)
  {
   Local work;
   #pragma omp for schedule(dynamic,4)
   for(int j=0;j<s*s;j++)try{
    int idx=z*s*s+j;const auto how=state[idx];if(!how)continue;
    int x0=(j%s)*B,y0=(j/s)*B,z0=z*B;
    Row a=dir[idx];bool decoded=false;
    if(how==2){
     if(mode==MC){work.get(data.fd,a.off,a.c,work.col,V);read+=a.c;}
     else{work.get(data.fd,a.off,a.v,work.a,C);decoded=true;read+=a.v;touched++;}
    }
    for(int k=0;k<V;k++){
     if(!interior(k,x0,y0,z0,n))continue;
     bool hit=how==1;
     if(how==2){
      // RN f32 is monotone. Unequal rounded scalars have the
      // strict ordering of the two underlying binary64 operands.
      if(mode==MC&&work.col[k]!=float(t.tau))hit=work.col[k]>float(t.tau);
      else{
       if(mode==MC)refines++;
       if(!decoded){work.get(data.fd,a.off+a.c,a.v,work.a,C);decoded=true;read+=a.v;touched++;}
       hit=value(work.a,center(k),t)>t.tau;
      }
     }
     int at=((k/256*n+y0+k/16%16)*n+x0+k%16);
     if(hit){chunk[at/8]|=1u<<(at%8);hits++;}
    }
   }catch(...){++errors;}
  }
  require(!errors,"candidate read");
  out.put(chunk.data(),chunk.size());
 }
 out.finish();
 require(out.size==uint64_t(n)*n*n/8&&read<=bytes,"mask");
 io.report(read+ix.bytes);
 printf("{\"predicted_bytes\":%lu,\"arm\":\"%s\",\"index_bytes\":%lu,\"plan_ns\":%lu,\"mixed\":%lu,\"all_hit\":%lu,\"vector_frames\":%lu,\"ties\":%lu,\"fallback\":false,\"fsync_ns\":%lu,\"hot_ns\":%lu,\"mask_bytes\":%lu,\"requested_bytes\":%lu,\"hits\":%lu}\n",
 bytes,mode==EX?"E5":mode==MC?"E6":mode==GR?"GR":"RAW",ix.bytes,plan,amb,all,touched,refines,out.end,out.end-start,out.size,read+ix.bytes,hits);
}
}
int main(int argc,char** argv)try{
 p4::require(argc==8||argc==10,"src dst mode n op [build only | tau x y z]");
 int m=std::stoi(argv[3]);if(std::stoi(argv[4])==128 && parity::depth()==1){p4::leased();p4::require(m==15,"fixture");}
 else check8(std::stoi(argv[4]),argv[1],argv[2]);
 zone::routed=m==15;if(zone::routed)m=5;
 if(argc==8){
  p4::require(!strcmp(argv[6],"build")&&!strcmp(argv[7],"only"),"build");
  char zero[]="0";char* args[]={argv[4],argv[5],zero,zero,zero,zero};
  zone::build(argv[1],argv[2],m,p4::Task(args));
 }else zone::query(argv[1],argv[2],m,p4::Task(argv+4));
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
