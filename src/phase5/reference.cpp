// Independent binary64 oracle for coupled fields. No code from the query TU.
// Binary input x/y/z contiguous f32. Scores contain every interior voxel,
// no padding. Mask is packed little-bit first, including zero outer faces.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <stdexcept>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>
#include <cfenv>
static void check(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}
static void lease(){
 const char *fd=getenv("R01_LEASE_FD");check(fd&&*fd&&strspn(fd,"0123456789")==strlen(fd),"fd");
 int n=std::stoi(fd);struct stat a,b;
 check(n>=3&&fstat(n,&a)==0&&lstat((getenv("RINGFUSE_LOCK_FILE")?getenv("RINGFUSE_LOCK_FILE"):"./ringfuse.lock"),&b)==0&&
       S_ISREG(a.st_mode)&&a.st_ino==b.st_ino&&a.st_dev==b.st_dev,"lease");
 std::string name="/proc/self/fdinfo/"+std::to_string(n);
 FILE* f=fopen(name.c_str(),"r");check(f,"fdinfo");
 char line[512];bool ok=false;
 while(fgets(line,sizeof(line),f))if(strncmp(line,"lock:",5)==0&&strstr(line,"FLOCK")&&strstr(line,"WRITE"))ok=true;
 fclose(f);check(ok,"flock");
}
template<typename T> static void emit(int fd,const std::vector<T>& out){
 size_t left=sizeof(T)*out.size();const char *p=(const char*)out.data();
 while(left){
  auto s=write(fd,p,left);if(s<0&&errno==EINTR)continue;
  check(s>0,"write");left-=s;p+=s;
 }
}
int main(int argc,char** argv)try{
 check(argc==5,"scalar raw output n op");lease();
 int n=std::stoi(argv[3]),op=std::stoi(argv[4]);
 check((n==128||n==512||n==640)&&(op>=0&&op<=5),"range");
 check(std::fegetround()==FE_TONEAREST && sizeof(float)==4 && sizeof(double)==8,"IEEE");
 int input=open(argv[1],O_CLOEXEC|O_NOFOLLOW|O_RDONLY);struct stat st;const int area=n*n;
 check(input>=0&&fstat(input,&st)==0&&S_ISREG(st.st_mode)&&st.st_size==12LL*n*area,"field");
 int fd=open(argv[2],O_CLOEXEC|O_NOFOLLOW|O_EXCL|O_CREAT|O_WRONLY,0600);check(fd>=0,"out");
 std::array<std::vector<float>,9> planes;
 for(auto &p:planes)p.resize(area);
 auto load=[&](int z){
  for(int c=0;c<3;c++){
   auto& p=planes[3*c+z%3];off_t off=4LL*area*(c*n+z);
   size_t remaining=4*area;char *ptr=(char*)p.data();
   while(remaining){
    auto k=pread(input,ptr,remaining,off);
    if(k<0&&errno==EINTR)continue;
    check(k>0,"short read");ptr+=k;remaining-=k;off+=k;
   }
   for(float value:p)check(std::isfinite(value),"input nonfinite");
  }
 };
 std::vector<double> scores((n-2)*(n-2));
 load(0);load(1);
 std::vector<double> totals(3,0.0);
 uint64_t count=0;
 for(int z=1;z+1<n;z++){
  load(z+1);
  for(int y=1;y+1<n;y++){
   double work[3][32]={};
   for(int x=1;x+1<n;x++){
    int i=y*n+x;
    double g[3][3],center[3],lap=0,lap0=0;
    for(int k=0;k<3;k++){
     auto r=&planes[3*k+z%3][i];
     center[k]=r[0];
     double xp=r[1],xn=r[-1],yp=r[n],yn=r[-n];
     double zp=planes[3*k+(z+1)%3][i],zn=planes[3*k+(z-1)%3][i];
     g[k][0]=(xp-xn)/2;g[k][1]=(yp-yn)/2;g[k][2]=(zp-zn)/2;
     double a=(((xp+xn)+(yp+yn))+(zp+zn))-6*center[k];
     if(k==0)lap0=a;
     lap+=a*a;
    }
    double curl[3],h=0,omega=0,q=0;
    for(int r=0;r<3;r++){
     int j=(r+1)%3,k=(r+2)%3;
     curl[r]=g[k][j]-g[j][k];h+=curl[r]*center[r];omega+=curl[r]*curl[r];
     if(!op)for(int s=0;s<3;s++)q+=g[r][s]*g[s][r];
    }
    double value=op?omega:-q/2;
    if(op==2)value=(g[0][0]*g[0][0]+g[0][1]*g[0][1])+g[0][2]*g[0][2];
    if(op==3)value=lap0;
    if(op==4)value=sqrt((center[0]*center[0]+center[1]*center[1])+center[2]*center[2]);
    if(op==5)value=center[0];
    check(std::isfinite(value),"score");
    scores[(y-1)*(n-2)+x-1]=value;
    work[0][x%32]+=omega;work[1][x%32]+=lap;work[2][x%32]+=h;
    ++count;
   }
   for(int c=0;c<3;c++){
    for(int half=16;half>0;half/=2)for(int i=0;i<half;i++)work[c][i]+=work[c][i+half];
    totals[c]+=work[c][0];
   }
  }
  emit(fd,scores);
 }
 for(double x:totals)check(std::isfinite(x),"integral");
 check(count==uint64_t(n-2)*(n-2)*(n-2),"coverage");
 check(fsync(fd)==0&&close(fd)==0&&close(input)==0,"close");
 printf("{\"interior\":%lu,\"omega\":\"%a\",\"laplacian\":\"%a\",\"helicity\":\"%a\"}\n",count,totals[0],totals[1],totals[2]);
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
