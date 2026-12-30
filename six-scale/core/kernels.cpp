#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
using namespace std;
// D has eight-point equivalent units. The omitted 1/8 is restored here.
inline float energy(float* __restrict__ d,int k,int left,int right){
 for(int j=left;j<right;j++) d[j]=1e20f;
 float m=1e20f;
 #pragma omp simd reduction(min:m)
 for(int j=0;j<k;j++) m=min(m,d[j]);
 float den=0,num=0;
 #pragma omp simd reduction(+:den,num)
 for(int j=0;j<k;j++){
   float a=min(80.0f,(d[j]-m)*12.5f);
   int s=int(a*1.44269504089f+0.5f);
   float r=s*.69314718056f-a;
   union {uint32_t u;float f;} wt;
   wt.u=uint32_t(127-s)<<23;
   float w=wt.f*(1.f+r*(1.f+r*(0.5f+r*(.16666666667f+r*(.04166666667f+r*(.00833333333f+.0013888889f*r))))));den+=w;num+=w*a;
 }
 float e=(m+0.08f*num/den)*.125f;
 return sqrtf(e+1e-8f)-.0001f;
}
template<int width, int spacing=width/2>
static void basic(int p,int k,const float* x,const int* ids,float* output){
 int ku=(k+15)/16*16;
 vector<float> y(width*ku);
 for(int j=0;j<k;j++) for(int a=0;a<width;a++)y[a*ku+j]=x[width*ids[j]+a];
 vector<float> buf(ku);
 float * __restrict__ d=buf.data();
 int left=0,right=0;
 for(int i=0;i<p;i++){
  while(left<k && ids[left]<=i-spacing)left++;
  while(right<k && ids[right]<i+spacing)right++;
  const float* __restrict__ v=x+i*width;
  for(int j=0;j<ku;j+=16){
   float ds[16]={0};
   for(int a=0;a<width;a++){
    #pragma omp simd
    for(int l=0;l<16;l++){
     float r=y[a*ku+j+l]-v[a]; ds[l]+=r*r;
    }
   }
   #pragma omp simd
   for(int l=0;l<16;l++)d[j+l]=ds[l]*(8.f/width);
  }
  output[i]=energy(d,k,left,right);
 }
}
extern "C" void metric(int p,int w,int k,const float *x, const int *ids,float *out){
 if(w==8)basic<8>(p,k,x,ids,out);else if(w==-8)basic<8,16>(p,k,x,ids,out);else basic<32>(p,k,x,ids,out);
}
// Reuse dot products for squared distance and cosine.
extern "C" void embed_energy(int p,int w,int k,int start,const float* dots,const float* q2,const float* k2,const float* qi,const float* ki,const int *ids,float scale,float *eo,float *co){
 vector<float> b(2*k);
 float * __restrict__ d=b.data(), * __restrict__ c=d+k;
 int left=0,right=0;
 for(int t=0;t<p;t++){
  int i=t+start;
  while(left<k&&ids[left]<=i-w/2)left++;
  while(right<k&&ids[right]<i+w/2)right++;
  const float * __restrict__ dot=dots+t*k;
  #pragma omp simd
  for(int j=0;j<k;j++){
   d[j]=max(0.f,(q2[t]+k2[j]-2.f*dot[j])*scale);
   c[j]=max(0.f,(1.f-dot[j]*qi[t]*ki[j])*16.f);
  }
  eo[t]=energy(d,k,left,right);
  co[t]=energy(c,k,left,right);
 }
}
inline void add(float* __restrict__ z, const float* __restrict__ y, float* __restrict__ out,int n,double pre,int extra,float *out2){
 double sum=0, sq=0,xy=0;
 #pragma omp simd reduction(+:sum,sq,xy)
 for(int i=0;i<n;i++){double t=z[i];sum+=t;sq+=t*t;xy+=t*y[i];}
 double a=sum/n;
 double va=max(0.,sq/n-a*a)+1.e-8*pre;
 float mu=a, cf=max(0.,xy/n)/va;
 if(extra!=1){
  #pragma omp simd
  for(int i=0;i<n;i++)out[i]+=cf*(z[i]-mu);
 }
 if(extra){
  #pragma omp simd
  for(int i=0;i<n;i++)out2[i]+=cf*(z[i]-mu);
 }
}
extern "C" void restore_pair(int n,int d,const float *raw,const float *y,float *out,float *out2){
 int L=(n+d-1)/d;
 vector<float> v(L+1),zs(n+2*d);
 float *z=zs.data();
 double pre=0;
 for(int j=0;j<L;j++){v[j]=raw[j/2];pre+=double(v[j])*v[j];}
 pre=pre/L+1.e-8;
 if(d==1){add(v.data(),y,out,n,pre,2,out2);return;}
 float *f=v.data();
 int shift=d/2;
 fill_n(z,shift,f[0]);
 for(int j=0;j+1<L;j++){
  float a=f[j],b=(f[j+1]-f[j])/d;
  for(int i=0;i<d;i++)z[shift+j*d+i]=a+b*(i+.5f);
 }
 int end=shift+(L-1)*d;
 if(end<n)fill(z+end,z+n,f[L-1]);
 add(z,y,out,n,pre,0,nullptr);
 // A pooled bucket j covers t in [center_j-6d, center_j+6d).
 int li=0;
 for(int j=0;j<=L;j++){
  float m=0;
  for(int i=max(0,j-6);i<min(j+6,L);i++)m=max(m,f[i]);
  int right=min(n,(j+1)*d-shift);
  fill(z+li,z+right,m);
  li=right;
 }
 if(n%d){
  int start=max(0,n-(n%d+1)/2-6*d);
  for(int i=start;i<n;i++)z[i]=max(z[i],f[L-1]);
 }
 add(z,y,out2,n,pre,0,nullptr);
}
