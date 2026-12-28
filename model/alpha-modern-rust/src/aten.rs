use std::{ffi::{c_void,CStr},ptr};
type P=*mut c_void;
#[link(name="alpha_torch_bridge")]
extern "C"{
fn ar_register_kernel(t:i32,back:bool,data:*const u8,n:i64,shared:i32)->i32;fn ar_scan(b:P,u:P)->P;fn ar_foreach_scalar(op:i32,a:*const P,n:i32,v:f64)->i32;fn ar_foreach_lerp(a:*const P,b:*const P,n:i32,v:f64)->i32;fn ar_foreach_mul_add(a:*const P,b:*const P,c:*const P,n:i32,v:f64,divide:bool)->i32;fn ar_foreach_sqrt(a:*const P,out:*mut P,n:i32)->i32;fn ar_foreach_norm(a:*const P,out:*mut P,n:i32)->i32;fn ar_foreach_mul_tensor(a:*const P,n:i32,b:P)->i32;fn ar_copy_i64(a:P,p:*mut i64,n:i64)->i32;fn ar_argmax(a:P,d:i32)->P;fn ar_sort(a:P,d:i32,out:*mut P)->i32;fn ar_cumsum(a:P,d:i32)->P;fn ar_ge(a:P,x:f64)->P;fn ar_mask(a:P,b:P,x:f64)->P;fn ar_sum_dim(a:P,d:i32,keep:bool)->P;fn ar_scatter(a:P,d:i32,i:P,s:P)->P;fn ar_generator(dev:i32,seed:u64)->P;fn ar_generator_drop(g:P);fn ar_multinomial(a:P,g:P,n:i64)->P;fn ar_randperm(g:P,n:i64)->P;fn ar_rand(g:P,s:*const i64,n:i32)->P;fn ar_randint(g:P,high:i64,s:*const i64,n:i32)->P;fn ar_argsort(a:P,dim:i32,desc:bool)->P;fn ar_sync(device:i32)->i32;fn ar_reset_peak(device:i32)->i32;fn ar_peak(device:i32)->i64;fn ar_error()->*const i8;fn ar_drop(x:P);fn ar_f32(x:*const f32,s:*const i64,n:i32,dev:i32,req:bool)->P;fn ar_i64(x:*const i64,s:*const i64,n:i32,dev:i32)->P;fn ar_zeros(s:*const i64,n:i32,dev:i32)->P;
fn ar_clone(a:P)->P;fn ar_detach(a:P)->P;fn ar_size(a:P,i:i32)->i64;fn ar_rank(a:P)->i32;fn ar_numel(a:P)->i64;fn ar_copy_f32(a:P,x:*mut f32,n:i64)->i32;
fn ar_unary(op:i32,a:P)->P;fn ar_binary(op:i32,a:P,b:P)->P;fn ar_scalar(op:i32,a:P,x:f64)->P;fn ar_slice(a:P,d:i32,l:i64,h:i64)->P;fn ar_select(a:P,d:i32,i:i64)->P;fn ar_unsqueeze(a:P,d:i32)->P;fn ar_transpose(a:P,d:i32,e:i32)->P;fn ar_reshape(a:P,s:*const i64,n:i32)->P;
fn ar_cat(a:*const P,n:i32,d:i32,stack:bool)->P;fn ar_linear(a:P,w:P,b:P)->P;fn ar_ln(a:P,n:i64,w:P,b:P)->P;fn ar_emb(w:P,i:P)->P;fn ar_softmax(a:P,d:i32)->P;fn ar_ce(a:P,y:P,none:bool)->P;fn ar_gather(a:P,d:i32,i:P)->P;
fn ar_backward(a:P)->i32;fn ar_grad(a:P)->P;fn ar_zero_grad(a:P)->i32;fn ar_no_grad(on:bool);fn ar_copy_into(a:P,b:P)->i32;fn ar_threads(n:i32);fn ar_precision();fn ar_norm(a:P)->P;
fn ar_mul_(a:P,x:f64)->i32;fn ar_lerp_(a:P,b:P,x:f64)->i32;fn ar_addcmul_(a:P,b:P,c:P,x:f64)->i32;fn ar_addcdiv_(a:P,b:P,c:P,x:f64)->i32;
}
fn error()->String{unsafe{CStr::from_ptr(ar_error()).to_string_lossy().into_owned()}}
fn ck(x:i32){if x!=0{panic!("ATen: {}",error())}}
pub struct T(P);
impl Drop for T{fn drop(&mut self){unsafe{ar_drop(self.0)}}}
fn wrap(p:P)->T{if p.is_null(){panic!("ATen: {}",error())}T(p)}
impl T{
pub fn f32(x:&[f32],s:&[i64],d:i32,req:bool)->Self{assert_eq!(x.len(),s.iter().product::<i64>()as usize);unsafe{wrap(ar_f32(x.as_ptr(),s.as_ptr(),s.len() as i32,d,req))}}
pub fn i64(x:&[i64],s:&[i64],d:i32)->Self{assert_eq!(x.len(),s.iter().product::<i64>()as usize);unsafe{wrap(ar_i64(x.as_ptr(),s.as_ptr(),s.len() as i32,d))}}
pub fn zeros(s:&[i64],d:i32)->Self{unsafe{wrap(ar_zeros(s.as_ptr(),s.len()as i32,d))}}
pub fn size(&self,d:i32)->i64{unsafe{ar_size(self.0,d)}}pub fn shape(&self)->Vec<i64>{(0..unsafe{ar_rank(self.0)}).map(|d|self.size(d)).collect()}
pub fn vec(&self)->Vec<f32>{let n=unsafe{ar_numel(self.0)};let mut x=vec![0.;n as usize];ck(unsafe{ar_copy_f32(self.0,x.as_mut_ptr(),n)});x}
pub fn i64vec(&self)->Vec<i64>{let n=unsafe{ar_numel(self.0)};let mut x=vec![0;n as usize];ck(unsafe{ar_copy_i64(self.0,x.as_mut_ptr(),n)});x}
pub fn argsort(&self,d:i32,desc:bool)->Self{unsafe{wrap(ar_argsort(self.0,d,desc))}}pub fn argmax(&self,d:i32)->Self{unsafe{wrap(ar_argmax(self.0,d))}}
pub fn sort_desc(&self,d:i32)->(Self,Self){let mut out=[ptr::null_mut();2];ck(unsafe{ar_sort(self.0,d,out.as_mut_ptr())});(wrap(out[0]),wrap(out[1]))}
pub fn cumsum(&self,d:i32)->Self{unsafe{wrap(ar_cumsum(self.0,d))}}
pub fn ge(&self,x:f64)->Self{unsafe{wrap(ar_ge(self.0,x))}}
pub fn masked_fill(&self,b:&T,x:f64)->Self{unsafe{wrap(ar_mask(self.0,b.0,x))}}
pub fn sum_dim(&self,d:i32,keep:bool)->Self{unsafe{wrap(ar_sum_dim(self.0,d,keep))}}
pub fn scatter(&self,d:i32,idx:&T,src:&T)->Self{unsafe{wrap(ar_scatter(self.0,d,idx.0,src.0))}}
pub fn item(&self)->f32{let q=self.vec();assert_eq!(q.len(),1);q[0]}
pub fn copy(&self)->Self{unsafe{wrap(ar_clone(self.0))}}pub fn detach(&self)->Self{unsafe{wrap(ar_detach(self.0))}}
pub fn u(&self,k:i32)->Self{unsafe{wrap(ar_unary(k,self.0))}}pub fn b(&self,k:i32,y:&T)->Self{unsafe{wrap(ar_binary(k,self.0,y.0))}}pub fn s(&self,k:i32,x:f64)->Self{unsafe{wrap(ar_scalar(k,self.0,x))}}
pub fn add(&self,b:&T)->Self{self.b(0,b)}pub fn mul(&self,b:&T)->Self{self.b(2,b)}pub fn div(&self,b:&T)->Self{self.b(3,b)}pub fn matmul(&self,b:&T)->Self{self.b(4,b)}
pub fn slice(&self,d:i32,l:i64,h:i64)->Self{unsafe{wrap(ar_slice(self.0,d,l,h))}}pub fn sel(&self,d:i32,i:i64)->Self{unsafe{wrap(ar_select(self.0,d,i))}}pub fn unsq(&self,d:i32)->Self{unsafe{wrap(ar_unsqueeze(self.0,d))}}pub fn tr(&self,d:i32,e:i32)->Self{unsafe{wrap(ar_transpose(self.0,d,e))}}pub fn reshape(&self,s:&[i64])->Self{unsafe{wrap(ar_reshape(self.0,s.as_ptr(),s.len()as i32))}}
pub fn cat(x:&[&T],d:i32)->Self{let p=x.iter().map(|t|t.0).collect::<Vec<_>>();unsafe{wrap(ar_cat(p.as_ptr(),p.len()as i32,d,false))}}pub fn stack(x:&[&T],d:i32)->Self{let p=x.iter().map(|t|t.0).collect::<Vec<_>>();unsafe{wrap(ar_cat(p.as_ptr(),p.len()as i32,d,true))}}
pub fn linear(&self,w:&T,b:Option<&T>)->Self{unsafe{wrap(ar_linear(self.0,w.0,b.map_or(ptr::null_mut(),|x|x.0)))}}pub fn ln(&self,n:i64,w:Option<&T>,b:Option<&T>)->Self{unsafe{wrap(ar_ln(self.0,n,w.map_or(ptr::null_mut(),|x|x.0),b.map_or(ptr::null_mut(),|x|x.0)))}}pub fn emb(&self,i:&T)->Self{unsafe{wrap(ar_emb(self.0,i.0))}}pub fn softmax(&self,d:i32)->Self{unsafe{wrap(ar_softmax(self.0,d))}}pub fn ce(&self,y:&T,none:bool)->Self{unsafe{wrap(ar_ce(self.0,y.0,none))}}pub fn gather(&self,d:i32,i:&T)->Self{unsafe{wrap(ar_gather(self.0,d,i.0))}}
pub fn scan_gpu(&self,u:&T)->Self{unsafe{wrap(ar_scan(self.0,u.0))}}pub fn backward(&self){ck(unsafe{ar_backward(self.0)})}pub fn grad(&self)->Self{unsafe{wrap(ar_grad(self.0))}}pub fn clear_grad(&self){ck(unsafe{ar_zero_grad(self.0)})}pub fn norm(&self)->Self{unsafe{wrap(ar_norm(self.0))}}
pub fn mul_(&self,x:f64){ck(unsafe{ar_mul_(self.0,x)})}pub fn lerp_(&self,b:&T,x:f64){ck(unsafe{ar_lerp_(self.0,b.0,x)})}pub fn addcmul_(&self,b:&T,c:&T,x:f64){ck(unsafe{ar_addcmul_(self.0,b.0,c.0,x)})}pub fn addcdiv_(&self,b:&T,c:&T,x:f64){ck(unsafe{ar_addcdiv_(self.0,b.0,c.0,x)})}pub fn copy_(&self,b:&T){ck(unsafe{ar_copy_into(self.0,b.0)})}
}
pub fn init(){unsafe{ar_threads(2);ar_precision();}}pub fn no_grad(on:bool){unsafe{ar_no_grad(on);}}

pub fn register_kernel(t:i32,back:bool,data:&[u8],shared:i32){ck(unsafe{ar_register_kernel(t,back,data.as_ptr(),data.len()as i64,shared)})}

#[link(name="kernel32")]
extern "system"{fn LoadLibraryW(n:*const u16)->*mut c_void;}
pub fn enable_cuda(){let name="torch_cuda.dll".encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();assert!(!unsafe{LoadLibraryW(name.as_ptr())}.is_null(),"could not load installed torch_cuda DLL")}

fn ptrs(x:&[&T])->Vec<P>{x.iter().map(|x|x.0).collect()}
pub fn foreach_scalar(op:i32,a:&[&T],v:f64){let p=ptrs(a);ck(unsafe{ar_foreach_scalar(op,p.as_ptr(),p.len()as i32,v)})}
pub fn foreach_lerp(a:&[&T],b:&[&T],v:f64){let x=ptrs(a);let y=ptrs(b);assert_eq!(x.len(),y.len());ck(unsafe{ar_foreach_lerp(x.as_ptr(),y.as_ptr(),x.len()as i32,v)})}
pub fn foreach_mul_add(a:&[&T],b:&[&T],c:&[&T],v:f64,divide:bool){let x=ptrs(a);let y=ptrs(b);let z=ptrs(c);assert_eq!(x.len(),y.len());assert_eq!(x.len(),z.len());ck(unsafe{ar_foreach_mul_add(x.as_ptr(),y.as_ptr(),z.as_ptr(),x.len()as i32,v,divide)})}
pub fn foreach_sqrt(a:&[&T])->Vec<T>{let x=ptrs(a);let mut out=vec![ptr::null_mut();x.len()];ck(unsafe{ar_foreach_sqrt(x.as_ptr(),out.as_mut_ptr(),x.len()as i32)});out.into_iter().map(wrap).collect()}

pub fn foreach_norm(a:&[&T])->Vec<T>{let x=ptrs(a);let mut out=vec![ptr::null_mut();x.len()];ck(unsafe{ar_foreach_norm(x.as_ptr(),out.as_mut_ptr(),x.len()as i32)});out.into_iter().map(wrap).collect()}
pub fn foreach_mul_tensor(a:&[&T],b:&T){let x=ptrs(a);ck(unsafe{ar_foreach_mul_tensor(x.as_ptr(),x.len()as i32,b.0)})}

pub struct Generator(P);
impl Generator{pub fn new(dev:i32,seed:u64)->Self{let p=unsafe{ar_generator(dev,seed)};if p.is_null(){panic!("generator {}",error())}Self(p)}pub fn randperm(&self,n:i64)->T{unsafe{wrap(ar_randperm(self.0,n))}}pub fn rand(&self,s:&[i64])->T{unsafe{wrap(ar_rand(self.0,s.as_ptr(),s.len()as i32))}}pub fn randint(&self,high:i64,s:&[i64])->T{unsafe{wrap(ar_randint(self.0,high,s.as_ptr(),s.len()as i32))}}pub fn multinomial(&self,p:&T,n:i64)->T{unsafe{wrap(ar_multinomial(p.0,self.0,n))}}}
impl Drop for Generator{fn drop(&mut self){unsafe{ar_generator_drop(self.0)}}}


pub fn sync(dev:i32){if dev>=0{ck(unsafe{ar_sync(dev)})}}
pub fn reset_peak(dev:i32){if dev>=0{ck(unsafe{ar_reset_peak(dev)})}}
pub fn peak(dev:i32)->i64{if dev<0{return 0}let x=unsafe{ar_peak(dev)};assert!(x>=0,"{}",error());x}

extern "C"{fn ar_fused(x:P,p:P,h:P,v:*mut P)->i32;}
impl T{
 pub fn fused(&self,p:Option<&T>,h:Option<&T>)->(T,T){
  let mut out=[ptr::null_mut();2];unsafe{ck(ar_fused(self.0,p.map_or(ptr::null_mut(),|v|v.0),h.map_or(ptr::null_mut(),|v|v.0),out.as_mut_ptr()));}(wrap(out[0]),wrap(out[1]))
 }
}
