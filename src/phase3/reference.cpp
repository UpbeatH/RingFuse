// Independent binary64 oracle for all G1 operators. No code from the query TU.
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
 check(argc==10,"reference raw out n op nx ny nz score|mask tau");lease();
 int n=std::stoi(argv[3]),op=std::stoi(argv[4]);
 check((n==128||n==512||n==640)&&op>=0&&op<=4,"range");
 const double dx=std::stod(argv[5]),dy=std::stod(argv[6]),dz=std::stod(argv[7]),threshold=std::stod(argv[9]);
 check(std::abs(dx)<=1 && std::abs(dy)<=1 && std::abs(dz)<=1 && std::isfinite(threshold),"parameters");
 check(std::fegetround()==FE_TONEAREST && sizeof(float)==4 && sizeof(double)==8,"IEEE");
 bool mask=std::string(argv[8])=="mask";check(mask||std::string(argv[8])=="score","mode");
 int input=open(argv[1],O_NOFOLLOW|O_RDONLY);struct stat st;const int area=n*n;
 check(input>=0&&fstat(input,&st)==0&&S_ISREG(st.st_mode)&&st.st_size==12LL*n*area,"input");
 int fd=open(argv[2],O_NOFOLLOW|O_EXCL|O_CREAT|O_WRONLY,0600);check(fd>=0,"out");
 std::array<std::vector<float>,9> planes;
 for(auto &p:planes)p.resize(area);
 auto load=[&](int z){
  for(int c=0;c<3;c++){
   auto& p=planes[3*c+z%3];off_t off=4LL*area*(c*n+z);
   ssize_t nr=pread(input,p.data(),4*area,off);check(nr==4*area,"read");
   for(float value:p)check(std::isfinite(value),"input nonfinite");
  }
 };
 std::vector<unsigned char> bits(area/8,0);
 std::vector<double> scores((n-2)*(n-2));
 if(mask)emit(fd,bits);
 load(0);load(1);
 uint64_t hits=0,count=0;
 for(int z=1;z+1<n;z++){
  load(z+1);
  std::fill(bits.begin(),bits.end(),0);
  for(int y=1;y+1<n;y++)for(int x=1;x+1<n;x++){
   int at=y*n+x;
   double g[3][3];
   for(int row=0;row<3;row++){
    int k=3*row;
    const float* p=planes[k+z%3].data()+at;
    g[row][0]=(double(p[1])-double(p[-1]))/2;
    g[row][1]=(double(p[n])-double(p[-n]))/2;
    g[row][2]=(double(planes[k+(z+1)%3][at])-double(planes[k+(z-1)%3][at]))/2;
   }
   auto square=[](double a){return a*a;};
   double cx=g[2][1]-g[1][2],cy=g[0][2]-g[2][0],cz=g[1][0]-g[0][1],value=0;
   switch(op){
   case 0:
    for(int r=0;r<3;r++)for(int s=0;s<3;s++)value+=g[r][s]*g[s][r];
    value*=-0.5;break;
   case 1:value=(square(cx)+square(cy))+square(cz);break;
   case 2:value=square((cx*dx+cy*dy)+cz*dz);break;
   case 3:
    for(int r=0;r<3;r++)for(int s=0;s<3;s++)value+=square((g[r][s]+g[s][r])/2);
    break;
   case 4:value=(cx*planes[z%3][at]+cy*planes[3+z%3][at])+cz*planes[6+z%3][at];break;
   default:throw std::runtime_error("invalid op");
   }
   check(std::isfinite(value),"invalid score");
   if(mask&&value>threshold){bits[at>>3]|=1u<<(at&7);++hits;}
   scores[(y-1)*(n-2)+x-1]=value;++count;
  }
  if(mask)emit(fd,bits);else emit(fd,scores);
 }
 if(mask){std::fill(bits.begin(),bits.end(),0);emit(fd,bits);}
 check(fsync(fd)==0&&close(fd)==0&&close(input)==0,"close");
 check(count==uint64_t(n-2)*(n-2)*(n-2),"coverage");
 printf("{\"interior\":%lu,\"mode\":\"%s\",\"hits\":%s}\n",count,argv[8],mask?std::to_string(hits).c_str():"null");
 return 0;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
