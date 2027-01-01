#include "system.hpp"
#include "bounds.hpp"
#include <memory>
namespace dz{
struct Output {
 int w,m;
 std::unique_ptr<File> f[5];
 Output(int n,int w,const std::string& path):w(w),m(n/w){
  for(int i=0;i<5;i++)f[i].reset(new File((path+"/"+std::to_string(w)+"_"+std::to_string(i)).c_str(),true));
 }
 void pack(Field& src,int z0){
  int n=src.n,r=16/w*m*m;
  std::vector<Raw>a(r);std::vector<Range>b(r);std::vector<Z8>c(r);std::vector<Z16>d(r);std::vector<Half>e(r);
  #pragma omp parallel for schedule(static)
  for(int i=0;i<r;i++){
   int x=w*(i%m),y=w*((i/m)%m),z=z0+(i/(m*m))*w;
   Gather g;
   for(int iz=std::max(z,1);iz<std::min(z+w,n-1);iz++)
    for(int iy=std::max(y,1);iy<std::min(y+w,n-1);iy++)
     for(int ix=std::max(x,1);ix<std::min(x+w,n-1);ix++)
      g.add(src.ptr(ix,iy,iz),n,n*n,src.v);
   a[i]=g.raw;b[i]=g.ranges;std::copy_n(g.power.begin(),8,c[i].begin());d[i]=g.power;e[i]=g.compact();
  }
  f[0]->put(a.data(),r*24);f[1]->put(b.data(),r*72);f[2]->put(c.data(),r*32);f[3]->put(d.data(),r*64);f[4]->put(e.data(),r*34);
 }
 uint64_t sync(){
  uint64_t total=0;
  int width[5]={24,72,32,64,34};
  for(int k=0;k<5;k++){
   f[k]->finish();need(f[k]->size==uint64_t(width[k])*m*m*m,"sum");total+=f[k]->size;
  }
  return total;
 }
};
void build(const char* source,const char* dest,int n){
 valid(n);need(mkdir(dest,0700)==0,"directory");
 Field v(n,source);Output a(n,8,dest),b(n,16,dest);
 for(int z=0;z<n;z+=16){
  v.load(z);a.pack(v,z);b.pack(v,z);
 }
 uint64_t bytes=a.sync()+b.sync();
 int fd=open(dest,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);need(fd>=0&&!fsync(fd)&&!close(fd),"sync");
 printf("{\"fsync_ns\":%lu,\"requested_bytes\":%lu,\"archive_bytes\":%lu}\n",ns(),v.f.requested,bytes);
}
}
int main(int ac,char**av)try{
 dz::need(ac==4,"input dest n");dz::build(av[1],av[2],std::stoi(av[3]));return 0;
}catch(const std::exception&e){fprintf(stderr,"%s\n",e.what());return 1;}
