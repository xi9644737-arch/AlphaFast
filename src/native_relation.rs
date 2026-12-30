//! CPU f64 reference for the native coupled-relation research operator.
//! Distinct from the original signed-alpha CUDA ABI. No compiler/GPU equivalence claim yet.
use crate::{Error, Value};

fn mul(a:&[f64],b:&[f64],m:usize,k:usize,n:usize)->Vec<f64>{
    let mut c=vec![0.;m*n];
    for i in 0..m { for l in 0..k { let x=a[i*k+l]; for j in 0..n { c[i*n+j]+=x*b[l*n+j]; } } }
    c
}
fn transpose(a:&[f64],m:usize,n:usize)->Vec<f64>{
    let mut b=vec![0.;m*n];for i in 0..m {for j in 0..n {b[j*m+i]=a[i*n+j];}}b
}
fn gram(a:&[f64],m:usize,k:usize)->Vec<f64>{mul(&transpose(a,m,k),a,k,m,k)}
fn norm(a:&[f64])->f64{a.iter().map(|x|x*x).sum::<f64>().max(1e-30).sqrt()}
fn sym(a:&[f64],k:usize,skew:bool)->Vec<f64>{let t=transpose(a,k,k);a.iter().zip(t).map(|(&x,y)|if skew{(x-y)*0.5}else{(x+y)*0.5}).collect()}
fn open_ball(s:&[f64],k:usize)->bool{
    // Cholesky test of I-X^T X, in this numerical precision.
    let mut l=vec![0.;k*k];for i in 0..k{for j in 0..=i{let mut q=if i==j{1.}else{0.}-s[i*k+j];for t in 0..j{q-=l[i*k+t]*l[j*k+t];}if i==j{if !(q>0. && q.is_finite()){return false;}l[i*k+j]=q.sqrt();}else{l[i*k+j]=q/l[j*k+j];}}}true
}
fn polar(a:&[f64],k:usize)->Vec<f64>{
    let mut r:Vec<_>=a.iter().map(|x|x/2.5).collect();for _ in 0..8{let g=gram(&r,k,k);let d:Vec<_>=g.iter().enumerate().map(|(i,&x)|if i/k==i%k{3.-x}else{-x}).collect();r=mul(&r,&d,k,k,k).into_iter().map(|x|0.5*x).collect();}r
}
fn one(x:&[f64],y:&[f64],s:&[f64],sy:&[f64],m:usize,k:usize)->Vec<f64>{
    let q=mul(&transpose(y,m,k),x,k,m,k);let mm=gram(&q,k,k);let sm=mul(s,&mm,k,k,k);let ms=mul(&mm,s,k,k,k);let k0:Vec<_>=sm.iter().zip(ms).map(|(&a,b)|a-b).collect();let kk=sym(&k0,k,true);let w=sym(&mul(&mul(s,sy,k,k,k),s,k,k,k),k,false);let beta=(norm(s)*norm(&mm)).max(norm(&w)).max(1e-12);let a:Vec<_>=w.iter().zip(kk).enumerate().map(|(i,(&w,k0))|(w+k0)/beta+if i/k==i%k{1.}else{0.}).collect();mul(x,&polar(&a,k),m,k,k)
}
/// Simultaneously reorganize two homogeneous row-major relations; no mutation or hidden state.
/// Input and output each contain 2*m*k f64 values. The chosen local structural objective is not a learning guarantee.
pub fn coupled_relations(state:&[f64],m:usize,k:usize)->Result<Vec<f64>,Error>{
    if m==0||k==0||k>64||m>4096{return Err(Error::new("native relation dimensions outside CPU reference guard"));}
    let d=m.checked_mul(k).ok_or_else(||Error::new("relation size overflow"))?;if d.checked_mul(2)!=Some(state.len())||state.len()>65_536{return Err(Error::new("two relation shapes must match 2*rows*cols"));}
    if !state.iter().all(|v|v.is_finite()){return Err(Error::new("non-finite relationship"));}
    let (x,y)=state.split_at(d);let s=gram(x,m,k);let sy=gram(y,m,k);if !open_ball(&s,k)||!open_ball(&sy,k){return Err(Error::new("each relation must lie inside the open spectral ball"));}
    let mut out=one(x,y,&s,&sy,m,k);out.extend(one(y,x,&sy,&s,m,k));if !out.iter().all(|v|v.is_finite()){return Err(Error::new("non-finite coupled relationship result"));}Ok(out)
}
fn dim(v:&Value)->Result<usize,Error>{let x=v.scalar()?;if x<1.||x>4096.||x.fract()!=0.||!x.is_finite(){return Err(Error::new("relation dimensions must be positive bounded integers"));}Ok(x as usize)}
pub(crate) fn eval(args:&[Value],remaining:usize)->Result<(Value,usize),Error>{
    let x=match &args[0]{Value::Vector(v)=>v,_=>return Err(Error::new("coupled requires flat vector"))};let m=dim(&args[1])?;let k=dim(&args[2])?;if k>64{return Err(Error::new("reference column guard"));}
    let work=2usize.saturating_mul(6*m*k*k+24*k*k*k);if work>remaining{return Err(Error::new("native relation operation exceeds deterministic step budget"));}
    Ok((Value::Vector(coupled_relations(x,m,k)?),work))
}
