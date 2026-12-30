 //! Typed C16 CUDA lowering: user program supplies scalar relations; target
 //! supplies tensor ABI, causal scan schedule, routing, and storage.
 use super::{Error,Expr,Parser,Stmt,Tok,lex};
 use std::collections::{HashMap,HashSet};
 use std::fmt::Write;
 const RELATIONS:&[(&str,usize)]=&[
    ("prepare_a",1),("prepare_b",1),("prepare_u",2),("inject_prior",3),
    ("compose_b",2),("compose_u",3),("gate_den",1),("emit_base",3),
    ("emit_history",3),("gateback_z",3),("gateback_tail",2),
    ("gateback_r",4),("gateback_history_r",4),("gateback_history_h",2),
    ("backward_b",2),("backward_prior_b",3),("backward_prior_p",2),
    ("backward_a",4),("backward_q",2),("backward_k",2)];
 pub(super) const INTRINSICS:&[(&str,usize)]=&[("tanh",1),("abs",1),("exp",1),("add",2),("sub",2),("mul",2),("div",2),("fma",3),("sign_select",2)];
 fn emit(e:&Expr,vars:&HashMap<String,String>,fns:&HashMap<String,usize>,d:usize)->Result<String,Error>{
    if d>super::MAX_DEPTH{return Err(Error::new("CUDA expression nesting limit"));}
    Ok(match e{
      Expr::Num(x)=>{let f=*x as f32;if !f.is_finite(){return Err(Error::new("CUDA f32 literal overflow"));}format!("{f:.9e}f")},
      Expr::Var(v)=>vars.get(v).cloned().ok_or_else(||Error::new(format!("unknown scalar parameter {v}")))?,
      Expr::Neg(v)=>format!("(-{})",emit(v,vars,fns,d+1)?),
      Expr::Bin(op,a,b)=>{let a=emit(a,vars,fns,d+1)?;let b=emit(b,vars,fns,d+1)?;match op{
        Tok::Plus=>format!("__fadd_rn({a},{b})"),Tok::Minus=>format!("__fsub_rn({a},{b})"),Tok::Mul=>format!("__fmul_rn({a},{b})"),Tok::Div=>format!("({a}/{b})"),_=>return Err(Error::new("unsupported scalar CUDA operator"))}},
      Expr::Vector(_)=>return Err(Error::new("C16 scalar relation cannot contain a vector literal")),
      Expr::Call(n,args)=>{
        let b=INTRINSICS.iter().find(|(k,_)|*k==n.as_str()).map(|(_,arity)|*arity);
        let arity=b.or_else(||fns.get(n).copied()).ok_or_else(||Error::new(format!("unknown or forward CUDA relation {n}")))?;
        if args.len()!=arity{return Err(Error::new(format!("{n} expects {arity} scalar inputs")));}
        let a=args.iter().map(|x|emit(x,vars,fns,d+1)).collect::<Result<Vec<_>,_>>()?;
        let j=a.join(",");
        match n.as_str(){
         "tanh"=>format!("tanhf({j})"),"abs"=>format!("fabsf({j})"),"exp"=>format!("expf({j})"),
         "add"=>format!("__fadd_rn({j})"),"sub"=>format!("__fsub_rn({j})"),"mul"=>format!("__fmul_rn({j})"),"div"=>format!("({}/{})",a[0],a[1]),
         "fma"=>format!("fmaf({j})"),"sign_select"=>format!("al_sign_select({j})"),
         _=>format!("al_{n}({j})")
        }
      }
    })
 }
 /// Compile scalar relation definitions to CUDA C++ for the audited C16 target.
 pub fn compile_c16(src:&str)->Result<String,Error>{
    if src.len()>1024*1024{return Err(Error::new("CUDA relation program size limit"));}
    let mut p=Parser{t:lex(src)?,i:0};let ast=p.body(false,0)?;
    let mut fns=HashMap::new();let mut names=HashSet::new();
    let mut out=String::from("// AlphaLang generated C16 CUDA source; do not edit.\n\n__device__ __forceinline__ float al_sign_select(float a,float h){return a>0.f?h:a<0.f?-h:0.f;}\n");
    for st in ast {
        let (name,params,body)=match st{Stmt::Fn(n,p,b)=>(n,p,b),_=>return Err(Error::new("compile-c16 accepts pure relation definitions only"))};
        if !names.insert(name.clone()) || INTRINSICS.iter().any(|(n,_)|*n==name) || name=="sign_select"{return Err(Error::new(format!("reserved or duplicate CUDA relation {name}")));}
        let vars:HashMap<_,_>=params.iter().enumerate().map(|(i,n)|(n.clone(),format!("v{i}"))).collect();
        let params_cpp=(0..params.len()).map(|i|format!("float v{i}")).collect::<Vec<_>>().join(",");
        let body=emit(&body,&vars,&fns,0)?;
        writeln!(&mut out,"__device__ __forceinline__ float al_{name}({params_cpp}){{return {body};}}").unwrap();
        fns.insert(name,params.len());
    }
    for &(n,arity) in RELATIONS{
        if fns.get(n).copied()!=Some(arity){return Err(Error::new(format!("missing or wrong ABI scalar relation {n}/{arity}")));}
    }
    out.push_str(SCHEDULE);
    Ok(out)
 }
 /// C16 strict storage-policy candidate: keep immutable qkr and z, recompute
/// the original scalar coefficient on its only backward uses. This changes
/// storage, not the declared relations or the audited scan association.
/// Distinct ABI symbols prevent accidentally passing a null b to old code.
pub fn compile_c16_recompute_b(src:&str)->Result<String,Error>{
   let mut out=compile_c16(src)?;
   for (from,to) in [
      ("alphalang_c16_fwd(","alphalang_c16_recompute_b_fwd("),
      ("alphalang_c16_bwd(","alphalang_c16_recompute_b_bwd("),
      ("   b[i]=b0;b[i+1]=b1;", "   // b is not saved; immutable x supplies the backward coefficient."),
      ("ALPair p0={t<15?b[i+128]:0.f,gz0},p1={t<15?b[i+129]:0.f,gz1};", "ALPair p0={t<15?al_prepare_b(al_prepare_a(x[j+384])):0.f,gz0},p1={t<15?al_prepare_b(al_prepare_a(x[j+385])):0.f,gz1};"),
      ("dp[n*128+c]=al_backward_prior_p(du0,b[i]);dp[n*128+c+1]=al_backward_prior_p(du1,b[i+1]);", "dp[n*128+c]=al_backward_prior_p(du0,al_prepare_b(al_prepare_a(x[j])));dp[n*128+c+1]=al_backward_prior_p(du1,al_prepare_b(al_prepare_a(x[j+1])));"),
   ]{
      if out.matches(from).count()!=1{return Err(Error::new("C16 storage policy schedule mismatch"));}
      out=out.replacen(from,to,1);
   }
   Ok(out)
}

// Fixed target [B,16,384] q/k/r, [B,16,128] state, [B,16,64] history.
 // The floating value computations invoke functions generated from the source.
 const SCHEDULE:&str=r#"
 struct ALPair { float b,u; };
 __device__ __forceinline__ ALPair al_combine(ALPair cur,ALPair older){
    return {al_compose_b(cur.b,older.b),al_compose_u(cur.b,older.u,cur.u)};
 }
 __device__ __forceinline__ ALPair al_warp_scan(ALPair x,int time_in_warp){
    ALPair older={__shfl_up_sync(0xffffffffu,x.b,8),__shfl_up_sync(0xffffffffu,x.u,8)};
    if(time_in_warp>=1)x=al_combine(x,older);
    older={__shfl_up_sync(0xffffffffu,x.b,16),__shfl_up_sync(0xffffffffu,x.u,16)};
    if(time_in_warp>=2)x=al_combine(x,older);
    return x;
 }
 __device__ __forceinline__ void al_scan16(ALPair &p0, ALPair &p1, float *shared,int tid){
    int lane=tid&7, time=(tid>>3)&3, warp=tid>>5;
    p0=al_warp_scan(p0,time);p1=al_warp_scan(p1,time);
    if(time==3){
       int j=warp*8+lane;
       shared[j]=p0.b;shared[j+32]=p1.b;shared[j+64]=p0.u;shared[j+96]=p1.u;
    }
    __syncthreads();
    if(warp>0){
       ALPair a0={shared[lane],shared[lane+64]},a1={shared[lane+32],shared[lane+96]};
       if(warp>1){
           a0=al_combine({shared[lane+8],shared[lane+72]},a0);
           a1=al_combine({shared[lane+40],shared[lane+104]},a1);
       }
       if(warp>2){
           a0=al_combine({shared[lane+16],shared[lane+80]},a0);
           a1=al_combine({shared[lane+48],shared[lane+112]},a1);
       }
       p0=al_combine(p0,a0);p1=al_combine(p1,a1);
    }
 }
 extern "C" __global__ __launch_bounds__(128) void alphalang_c16_fwd(
  const float*x,const float*prev,int stride,const float*h,float*b,float*z,float*out,float*tail,int B){
   if(blockIdx.x>=B || blockIdx.y>=8)return;
   __shared__ float shared[128];
   const int tid=threadIdx.x,t=tid>>3,c=blockIdx.y*16+(tid&7)*2,n=blockIdx.x,row=n*16+t,i=row*128+c,j=row*384+c;
   float a0=al_prepare_a(x[j]),a1=al_prepare_a(x[j+1]);
   float b0=al_prepare_b(a0),b1=al_prepare_b(a1);
   float u0=al_prepare_u(a0,x[j+128]),u1=al_prepare_u(a1,x[j+129]);
   if(prev&&t==0){u0=al_inject_prior(u0,b0,prev[n*stride+c]);u1=al_inject_prior(u1,b1,prev[n*stride+c+1]);}
   b[i]=b0;b[i+1]=b1;
   ALPair p0={b0,u0},p1={b1,u1};al_scan16(p0,p1,shared,tid);
   float z0=p0.u,z1=p1.u;z[i]=z0;z[i+1]=z1;
   float r0=x[j+256],r1=x[j+257];
   float y0=al_emit_base(z0,r0,al_gate_den(r0)),y1=al_emit_base(z1,r1,al_gate_den(r1));
   if(h&&c<64){y0=al_emit_history(y0,r0,h[row*64+c]);y1=al_emit_history(y1,r1,h[row*64+c+1]);}
   out[i]=y0;out[i+1]=y1;if(t==15){tail[n*128+c]=z0;tail[n*128+c+1]=z1;}
 }
 extern "C" __global__ __launch_bounds__(128) void alphalang_c16_bwd(
  const float*x,const float*prev,int stride,const float*b,const float*z,const float*h,const float*dy,const float*dt,float*dx,float*dp,float*dh,int B){
   if(blockIdx.x>=B || blockIdx.y>=8)return;
   __shared__ float shared[128];
   const int tid=threadIdx.x,t=15-(tid>>3),c=blockIdx.y*16+(tid&7)*2,n=blockIdx.x,row=n*16+t,i=row*128+c,j=row*384+c;
   float r0=x[j+256],r1=x[j+257],d0=dy[i],d1=dy[i+1];
   float den0=al_gate_den(r0),den1=al_gate_den(r1),s0=1.f/den0,s1=1.f/den1;
   float gz0=al_gateback_z(d0,r0,den0),gz1=al_gateback_z(d1,r1,den1);
   if(dt&&t==15){gz0=al_gateback_tail(gz0,dt[n*128+c]);gz1=al_gateback_tail(gz1,dt[n*128+c+1]);}
   float gr0=al_gateback_r(d0,z[i],s0,r0),gr1=al_gateback_r(d1,z[i+1],s1,r1);
   if(h&&c<64){
       float a0=al_prepare_a(r0),a1=al_prepare_a(r1);
       gr0=al_gateback_history_r(gr0,d0,h[row*64+c],a0);
       gr1=al_gateback_history_r(gr1,d1,h[row*64+c+1],a1);
       dh[row*64+c]=al_gateback_history_h(d0,a0);dh[row*64+c+1]=al_gateback_history_h(d1,a1);
   }
   ALPair p0={t<15?b[i+128]:0.f,gz0},p1={t<15?b[i+129]:0.f,gz1};
   al_scan16(p0,p1,shared,tid);
   float du0=p0.u,du1=p1.u;
   float db0=al_backward_b(du0,t>0?z[i-128]:0.f),db1=al_backward_b(du1,t>0?z[i-127]:0.f);
   if(prev&&t==0){
       db0=al_backward_prior_b(db0,du0,prev[n*stride+c]);db1=al_backward_prior_b(db1,du1,prev[n*stride+c+1]);
       dp[n*128+c]=al_backward_prior_p(du0,b[i]);dp[n*128+c+1]=al_backward_prior_p(du1,b[i+1]);
   }
   float a0=al_prepare_a(x[j]),a1=al_prepare_a(x[j+1]);
   float da0=al_backward_a(du0,x[j+128],db0,a0),da1=al_backward_a(du1,x[j+129],db1,a1);
   dx[j]=al_backward_q(da0,a0);dx[j+1]=al_backward_q(da1,a1);
   dx[j+128]=al_backward_k(a0,du0);dx[j+129]=al_backward_k(a1,du1);
   dx[j+256]=gr0;dx[j+257]=gr1;
 }
 "#;

 
 /// Lower an arbitrary pure two-input/two-output scalar f32 relation plus an
 /// explicit two-input VJP to an indexed, strided-row CUDA pointwise target.
 /// Required role names map to ABI slots, not task identity or fixed formulas.
 pub fn compile_pair(src:&str)->Result<String,Error>{
    if src.len()>1024*1024{return Err(Error::new("CUDA relation program size limit"));}
    let mut p=Parser{t:lex(src)?,i:0};let ast=p.body(false,0)?;
    let mut fns=HashMap::new();let mut names=HashSet::new();
    let mut out=String::from("// AlphaLang generated pair CUDA source; do not edit.\n\n__device__ __forceinline__ float al_sign_select(float a,float h){return a>0.f?h:a<0.f?-h:0.f;}\n");
    for st in ast {
        let (name,params,body)=match st{Stmt::Fn(n,p,b)=>(n,p,b),_=>return Err(Error::new("compile-pair accepts pure scalar relation definitions only"))};
        if !names.insert(name.clone()) || INTRINSICS.iter().any(|(n,_)|*n==name) || name=="sign_select"{return Err(Error::new(format!("reserved or duplicate CUDA relation {name}")));}
        let vars:HashMap<_,_>=params.iter().enumerate().map(|(i,n)|(n.clone(),format!("v{i}"))).collect();
        let params_cpp=(0..params.len()).map(|i|format!("float v{i}")).collect::<Vec<_>>().join(",");
        let body=emit(&body,&vars,&fns,0)?;
        writeln!(&mut out,"__device__ __forceinline__ float al_{name}({params_cpp}){{return {body};}}").unwrap();
        fns.insert(name,params.len());
    }
    for n in ["pair_left","pair_right","pair_vjp_a","pair_vjp_b"] {
        if fns.get(n).copied()!=Some(2){return Err(Error::new(format!("missing or wrong ABI scalar relation {n}/2")));}
    }
    out.push_str(PAIR_SCHEDULE);Ok(out)
 }
 pub(super) const PAIR_SCHEDULE:&str=r#"
 // Flatten [N,64]; first input is a view with arbitrary positive row stride.
 // Both outputs and both VJP outputs are contiguous. Missing grad = zero.
 extern "C" __global__ __launch_bounds__(256) void alphalang_pair_fwd(
     const float*a,int strideA,const float*b,float*left,float*right,int n) {
   int i=blockIdx.x*blockDim.x+threadIdx.x;
   if(i>=n)return;
   float av=a[(i/64)*strideA+i%64], bv=b[i];
   left[i]=al_pair_left(av,bv);
   right[i]=al_pair_right(av,bv);
 }
 extern "C" __global__ __launch_bounds__(256) void alphalang_pair_bwd(
     const float*gl,const float*gr,float*ga,float*gb,int n) {
   int i=blockIdx.x*blockDim.x+threadIdx.x;
   if(i>=n)return;
   float gleft=gl?gl[i]:0.f, gright=gr?gr[i]:0.f;
   ga[i]=al_pair_vjp_a(gleft,gright);
   gb[i]=al_pair_vjp_b(gleft,gright);
 }
 "#;

/// Fixed seven-stage 128-lane XOR topology, typed two-input arithmetic.
/// Logical channel stays in its lane; only partner communication changes.
/// Backward emits original per-stage partial products for ATen reductions.
pub fn compile_butterfly(src:&str)->Result<String,Error>{
    if src.len()>1024*1024{return Err(Error::new("CUDA relation program size limit"));}
    let mut p=Parser{t:lex(src)?,i:0};let ast=p.body(false,0)?;
    let mut fns=HashMap::new();let mut names=HashSet::new();
    let mut out=String::from("// AlphaLang generated fixed butterfly CUDA source; do not edit.\n\n__device__ __forceinline__ float al_sign_select(float a,float h){return a>0.f?h:a<0.f?-h:0.f;}\n");
    for st in ast{
        let(name,params,body)=match st{Stmt::Fn(n,p,b)=>(n,p,b),_=>return Err(Error::new("compile-butterfly accepts pure scalar relation definitions only"))};
        if !names.insert(name.clone())||INTRINSICS.iter().any(|(n,_)|*n==name)||name=="sign_select"{return Err(Error::new(format!("reserved or duplicate CUDA relation {name}")));}
        let vars:HashMap<_,_>=params.iter().enumerate().map(|(i,n)|(n.clone(),format!("v{i}"))).collect();
        let params_cpp=(0..params.len()).map(|i|format!("float v{i}")).collect::<Vec<_>>().join(",");let body=emit(&body,&vars,&fns,0)?;
        writeln!(&mut out,"__device__ __forceinline__ float al_{name}({params_cpp}){{return {body};}}").unwrap();fns.insert(name,params.len());
    }
    for(n,arity)in [("butterfly_linear",4),("butterfly_partial",2),("butterfly_join",2)]{if fns.get(n).copied()!=Some(arity){return Err(Error::new(format!("missing or wrong butterfly relation {n}/{arity}")));}}
    out.push_str(BUTTERFLY_SCHEDULE);Ok(out)
}
const BUTTERFLY_SCHEDULE:&str=r#"
// Actual E01 fixed XOR stages 1,2,4,8,16,32,64; one CTA per row/group.
// Weight tensor [G,7,64,2,2], logical channel c remains at thread c.
__device__ __forceinline__ float exchange(float x,int s,int c,float *sh){
  if(s<5)return __shfl_xor_sync(0xffffffffu,x,1<<s);
  __syncthreads();sh[c]=x;__syncthreads();float y=sh[c^(1<<s)];__syncthreads();return y;
}
__device__ __forceinline__ int pair_index(int c,int s){int bit=1<<s;return (c>>(s+1))*bit+(c&(bit-1));}
__device__ __forceinline__ float one_stage(float x,const float*w,int s,int g,int c,float*sh){
  int bit=1<<s,side=(c&bit)!=0,pair=pair_index(c,s);float other=exchange(x,s,c,sh);
  const float *p=w+((g*7+s)*64+pair)*4+side*2;
  return al_butterfly_linear(side?other:x,side?x:other,p[0],p[1]);
}
extern "C" __global__ __launch_bounds__(128) void alphalang_butterfly_fwd(const float*x,const float*w,float*y,int N,int G){
  int row=blockIdx.x,g=blockIdx.y,c=threadIdx.x;if(row>=N||g>=G)return;__shared__ float sh[128];
  float v=x[row*128+c];
  #pragma unroll
  for(int s=0;s<7;s++)v=one_stage(v,w,s,g,c,sh);
  y[(row*G+g)*128+c]=v;
}
extern "C" __global__ __launch_bounds__(128) void alphalang_butterfly_bwd(const float*x,const float*w,const float*dy,float*dw_parts,float*dx_parts,int N,int G){
  int row=blockIdx.x,g=blockIdx.y,c=threadIdx.x;if(row>=N||g>=G)return;__shared__ float sh[128];
  float saved[7],v=x[row*128+c];
  #pragma unroll
  for(int s=0;s<7;s++){saved[s]=v;v=one_stage(v,w,s,g,c,sh);}
  float grad=dy[(row*G+g)*128+c];int step=N*G*64;
  #pragma unroll
  for(int s=6;s>=0;s--){
    int bit=1<<s,side=(c&bit)!=0,pair=pair_index(c,s),i=(row*G+g)*64+pair;
    float v0=saved[s],v1=exchange(v0,s,c,sh),other=exchange(grad,s,c,sh);
    float a=side?v1:v0,b=side?v0:v1,ga=side?other:grad,gb=side?grad:other;
    const float *p=w+((g*7+s)*64+pair)*4;
    int base=(s*4+side*2)*step+i;
    dw_parts[base]=al_butterfly_partial(grad,a);dw_parts[base+step]=al_butterfly_partial(grad,b);
    float a0=al_butterfly_partial(ga,p[side]),a1=al_butterfly_partial(gb,p[2+side]);
    if(s==0){dx_parts[(side*2)*step+i]=a0;dx_parts[(side*2+1)*step+i]=a1;}
    else grad=al_butterfly_join(a0,a1);
  }
}
"#;
/// Alternative hardware mapping for the same fixed XOR mathematical graph.
/// Each warp owns one row/group and four logical channels per lane. The two
/// high XOR stages exchange registers within a lane; no shared-memory barrier.
pub fn compile_butterfly_warp(src:&str)->Result<String,Error>{
 let base=compile_butterfly(src)?;
 let head=base.strip_suffix(BUTTERFLY_SCHEDULE).ok_or_else(||Error::new("butterfly schedule mismatch"))?;
 Ok(format!("{head}{BUTTERFLY_WARP_SCHEDULE}"))
}
const BUTTERFLY_WARP_SCHEDULE:&str=r#"
__device__ __forceinline__ int bw_pair(int c,int s){int bit=1<<s;return (c>>(s+1))*bit+(c&(bit-1));}
__device__ __forceinline__ float bw_exchange(const float *v,int r,int s){return s<5?__shfl_xor_sync(0xffffffffu,v[r],1<<s):v[r^(1<<(s-5))];}
__device__ __forceinline__ void bw_stage(float *v,const float*w,int s,int g,int lane){
 float next[4];
 #pragma unroll
 for(int r=0;r<4;r++){
   int c=lane+32*r,side=(c&(1<<s))!=0;float other=bw_exchange(v,r,s);const float*p=w+((g*7+s)*64+bw_pair(c,s))*4+side*2;
   next[r]=al_butterfly_linear(side?other:v[r],side?v[r]:other,p[0],p[1]);
 }
 #pragma unroll
 for(int r=0;r<4;r++)v[r]=next[r];
}
extern "C" __global__ __launch_bounds__(128) void alphalang_butterfly_warp_fwd(const float*x,const float*w,float*y,int N,int G){
 int task=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31;if(task>=N*G)return;int row=task/G,g=task%G;
 float v[4];
 #pragma unroll
 for(int r=0;r<4;r++)v[r]=x[row*128+lane+32*r];
 #pragma unroll
 for(int s=0;s<7;s++)bw_stage(v,w,s,g,lane);
 #pragma unroll
 for(int r=0;r<4;r++)y[task*128+lane+32*r]=v[r];
}
extern "C" __global__ __launch_bounds__(128) void alphalang_butterfly_warp_bwd(const float*x,const float*w,const float*dy,float*dw_parts,float*dx_parts,int N,int G){
 int task=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31;if(task>=N*G)return;int row=task/G,g=task%G,step=N*G*64;
 float v[4],saved[7][4],grad[4];
 #pragma unroll
 for(int r=0;r<4;r++){v[r]=x[row*128+lane+32*r];grad[r]=dy[task*128+lane+32*r];}
 #pragma unroll
 for(int s=0;s<7;s++){
  #pragma unroll
  for(int r=0;r<4;r++)saved[s][r]=v[r];
  bw_stage(v,w,s,g,lane);
 }
 #pragma unroll
 for(int s=6;s>=0;s--){
  float next[4];
  #pragma unroll
  for(int r=0;r<4;r++){
   int c=lane+32*r,side=(c&(1<<s))!=0,i=task*64+bw_pair(c,s);
   float v0=saved[s][r],v1=bw_exchange(saved[s],r,s),other=bw_exchange(grad,r,s);
   float a=side?v1:v0,b=side?v0:v1,ga=side?other:grad[r],gb=side?grad[r]:other;const float*p=w+((g*7+s)*64+bw_pair(c,s))*4;
   int base=(s*4+side*2)*step+i;dw_parts[base]=al_butterfly_partial(grad[r],a);dw_parts[base+step]=al_butterfly_partial(grad[r],b);
   float a0=al_butterfly_partial(ga,p[side]),a1=al_butterfly_partial(gb,p[2+side]);
   if(s==0){dx_parts[(side*2)*step+i]=a0;dx_parts[(side*2+1)*step+i]=a1;}else next[r]=al_butterfly_join(a0,a1);
  }
  if(s>0){
   #pragma unroll
   for(int r=0;r<4;r++)grad[r]=next[r];
  }
 }
}
"#;
