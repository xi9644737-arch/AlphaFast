
// Fixed T=16, contiguous [N,T,384], prior state [N,128] with explicit batch stride.
extern "C" __global__ void prepare(const float *x,const float *prev,int stride,float *b,float *u,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 int j=(i>>7)*384+(i&127);
 float a=tanhf(x[j]), z=1.f-fabsf(a), w=__fmul_rn(a,x[j+128]);
 if(prev && (i&2047)<128) w=__fadd_rn(w,__fmul_rn(z,prev[(i>>11)*stride+(i&127)]));
 b[i]=z;u[i]=w;
}
extern "C" __global__ void finish(const float *x,const float *prev,int stride,const float *b,const float *db,const float *du,const float *dr,float *dx,float *dp,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 int j=(i>>7)*384+(i&127);
 float a=tanhf(x[j]), h=db[i], d=du[i];
 if(prev && (i&2047)<128){
  h=__fadd_rn(h,__fmul_rn(d,prev[(i>>11)*stride+(i&127)]));
  dp[(i>>11)*128+(i&127)]=d*b[i];
 }
 float da=__fsub_rn(__fmul_rn(d,x[j+128]),(a>0.f? h : a<0.f? -h:0.f));
 dx[j]=da*fmaf(-a,a,1.f);
 dx[j+128]=a*d;
 dx[j+256]=dr[i];
}
extern "C" __global__ void gate(const float*x,const float*z,const float*h,float*out,float*t,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int c=i&127,row=i>>7;float r=x[row*384+256+c];
 float result=__fmul_rn(z[i],r/(1.f+expf(-r)));
 if(h && c<64)result=__fadd_rn(result,__fmul_rn(tanhf(r),h[row*64+c]));
 out[i]=result;
 if((row&15)==15)t[(row>>4)*128+c]=z[i];
}
extern "C" __global__ void gateback(const float*x,const float*z,const float*h,const float*dy,const float*dt,float*dz,float*dr,float*dh,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 int c=i&127,row=i>>7;float r=x[row*384+256+c];
 float d=dy[i], den=1.f+expf(-r), s=1.f/den;
 float gz=__fmul_rn(d,r/den);
 if(dt && (row&15)==15)gz=__fadd_rn(gz,dt[(row>>4)*128+c]);
 dz[i]=gz;
 float gr=__fmul_rn(__fmul_rn(d,z[i]),s)*fmaf(r,1.f-s,1.f);
 if(h && c<64){
  float a=tanhf(r);int k=row*64+c;
  gr=__fadd_rn(gr,__fmul_rn(__fmul_rn(d,h[k]),fmaf(-a,a,1.f)));
  dh[k]=d*a;
 }
 dr[i]=gr;
}
