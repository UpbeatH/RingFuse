// Independent scalar reference. Keep only the support of one output plane.
#include <cstdio>
#include <cmath>
#include <cfenv>
#include <vector>
#include <stdexcept>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <cstdint>
#include <cerrno>
static void must(bool ok){if(!ok)throw std::runtime_error("large reference contract");}
static void load(int fd,float* out,size_t length,off_t pos){
 char* p=(char*)out;
 while(length){
  auto k=pread(fd,p,length,pos);
  if(k<0&&errno==EINTR)continue;
  must(k>0);length-=k;p+=k;pos+=k;
 }
}
int main(int argc,char** argv)try{
 must(argc==3&&fegetround()==FE_TONEAREST);
 struct stat a,b;must(!lstat((getenv("RINGFUSE_LOCK_FILE")?getenv("RINGFUSE_LOCK_FILE"):"./ringfuse.lock"),&a)&&!fstat(9,&b)&&S_ISREG(a.st_mode)&&a.st_ino==b.st_ino&&a.st_dev==b.st_dev);
 FILE* f=fopen("/proc/self/fdinfo/9","r");must(f);
 char line[512];bool lease=false;
 while(fgets(line,sizeof line,f))if(!strncmp(line,"lock:",5)&&strstr(line,"FLOCK")&&strstr(line,"WRITE")&&strstr(line,"0 EOF"))lease=true;
 fclose(f);must(lease);
 constexpr int N=640,m=N-2,A=N*N;
 int in=open(argv[1],O_RDONLY|O_NOFOLLOW);must(in>=0&&!fstat(in,&a)&&a.st_size==24LL*N*A);
 int out=open(argv[2],O_CREAT|O_WRONLY|O_EXCL|O_NOFOLLOW,0600);must(out>=0);
 std::vector<float> mag(9*A),electric(3*A);
 std::vector<double> plane(m*m);
 for(int layer=0;layer<N;layer++){
  for(int c=0;c<3;c++){
   load(in,mag.data()+(c*3+layer%3)*A,4*A,4LL*(c*N+layer)*A);
   if(layer>=2)load(in,electric.data()+c*A,4*A,4LL*((c+3)*N+layer-1)*A);
  }
  if(layer<2)continue;
  int z=layer-1;
  for(int y=1;y<=m;y++)for(int x=1;x<=m;x++){
   int at=y*N+x;
   double rot[3]={};
   auto B=[&](int c,int elev,int ofs)->double{return mag[(c*3+(z+elev)%3)*A+at+ofs];};
   for(int c=0;c<3;c++){
    double local[3]={(B(c,0,1)-B(c,0,-1))/2,(B(c,0,N)-B(c,0,-N))/2,(B(c,1,0)-B(c,-1,0))/2};
    rot[(c+1)%3]+=local[(c+2)%3];
    rot[(c+2)%3]-=local[(c+1)%3];
   }
   double val=0.;
   for(int c=0;c<3;c++)val+=electric[c*A+at]*rot[c];
   must(std::isfinite(val));plane[(y-1)*m+x-1]=val;
  }
  auto ptr=(char*)plane.data();size_t remain=8*plane.size();
  while(remain){
   auto k=write(out,ptr,remain);if(k<0&&errno==EINTR)continue;
   must(k>0);ptr+=k;remain-=k;
  }
 }
 must(!fstat(out,&b)&&b.st_size==8LL*m*m*m&&!fsync(out)&&!close(out)&&!close(in));
 printf("{\"interior\":%d,\"mode\":\"score\",\"hits\":null}\n",m*m*m);
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
