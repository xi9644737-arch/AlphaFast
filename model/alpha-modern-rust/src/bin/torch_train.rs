#[path="../aten.rs"]mod aten;
#[path="../torchzip.rs"]mod torchzip;
#[path="../sha.rs"]mod sha; #[path="../kernels.rs"]mod kernels;
use aten::T;
use std::{path::{Path,PathBuf},fs,io::{Write,BufWriter},collections::{HashMap},time::Instant};
use torchzip::Archive;
const D:i64=128;const H:i64=64;const C:i64=16;const V:i64=256;
struct Parameter{name:String,storage:String,shape:Vec<i64>,t:T}
struct GenerationCache{completed:i64,keys:Vec<T>,values:Vec<T>,deep:Vec<T>,tails:Vec<Option<T>>,pending:T}
impl GenerationCache{fn new(n:i64,dev:i32)->Self{Self{completed:0,keys:vec![],values:vec![],deep:vec![],tails:vec![None,None,None],pending:T::zeros(&[n,1,H],dev)}}}
struct Model{p:Vec<Parameter>,index:HashMap<String,usize>,dev:i32}
impl Model{
 fn load(path:&Path,dev:i32,req:bool)->Self{
  let a=Archive::open(path).unwrap();let r=a.metadata().unwrap();let mut p=vec![];let mut index=HashMap::new();
  for (k,v) in torchzip::dict(&r).unwrap(){let name=torchzip::strval(&k).unwrap();let t=torchzip::tensor(&v).unwrap();let shape=t.shape.iter().map(|x|*x as i64).collect::<Vec<_>>();let x=a.f32s(&t).unwrap();assert_eq!(t.offset,0);assert_eq!(x.len(),t.storage.len);index.insert(name.clone(),p.len());p.push(Parameter{name,storage:t.storage.key,shape:shape.clone(),t:T::f32(&x,&shape,dev,req)});}
  assert_eq!(p.len(),40);assert_eq!(p.iter().map(|x|x.shape.iter().product::<i64>()).sum::<i64>(),693376);
  Self{p,index,dev}
 }
 fn get(&self,k:&str)->&T{&self.p[self.index[k]].t}
 fn b(&self,j:usize,k:&str)->&T{self.get(&format!("blocks.{j}.{k}"))}
 fn bn(&self,v:&T,j:usize,k:&str)->T{v.ln(D,Some(self.b(j,&format!("{k}.weight"))),Some(self.b(j,&format!("{k}.bias"))))}
 fn linear(&self,v:&T,j:usize,k:&str)->T{v.linear(self.b(j,&format!("{k}.weight")),Some(self.b(j,&format!("{k}.bias"))))}
 fn query(&self,v:&T)->T{self.bn(v,2,"n1").linear(&self.b(2,"mix.weight").slice(0,0,H),Some(&self.b(2,"mix.bias").slice(0,0,H)))}
 fn scan(&self,b:&T,u:&T)->T{
  if self.dev>=0{return b.scan_gpu(u)}
  let mut s=T::zeros(&[u.size(0),D],self.dev);let mut z=vec![];
  for t in 0..u.size(1){s=u.sel(1,t).add(&b.sel(1,t).mul(&s));z.push(s.copy());}
  T::stack(&z.iter().collect::<Vec<_>>(),1)
 }
 fn incremental(&self,i:&T,cache:&mut GenerationCache)->T{
  let n=i.size(0);let len=i.size(1); assert!(len>0 && cache.completed<=len);
  let pos=(0..len).map(|u|u%512).collect::<Vec<_>>();let pos=T::i64(&pos,&[len],self.dev);
  let x=self.get("emb.weight").emb(i).add(&self.get("pos.weight").emb(&pos));
  let mut partial=None;
  for lo in (cache.completed..len).step_by(C as usize){
   let hi=(lo+C).min(len);let mut v=x.slice(1,lo,hi);let chunk=hi-lo;
   let keys=&mut cache.keys; let values=&mut cache.values;
   let mut tails=cache.tails.iter().map(|x|x.as_ref().map(|t|t.copy())).collect::<Vec<_>>();
   let mut pending=cache.pending.copy();
   let mut last_r=None;let mut last_w=None;
   let bank=if keys.is_empty(){None}else{Some((T::cat(&keys.iter().collect::<Vec<_>>(),1).tr(1,2),T::cat(&values.iter().collect::<Vec<_>>(),1)))};
   for j in 0..3{
    let qkr=self.linear(&self.bn(&v,j,"n1"),j,"mix");let q=qkr.slice(-1,0,D);let k=qkr.slice(-1,D,2*D);let r=qkr.slice(-1,2*D,3*D);
    let a=q.u(0);let bb=a.u(1).s(4,1.);let mut u=a.mul(&k);
    if let Some(t)=&tails[j]{let first=u.slice(1,0,1).add(&bb.slice(1,0,1).mul(&t.unsq(1)));u=T::cat(&[&first,&u.slice(1,1,chunk)],1);}
    let z=self.scan(&bb,&u);tails[j]=Some(z.sel(1,chunk-1));let mut zz=z.mul(&r.u(2));
    if let Some((key,val))=&bank{let score=self.query(&v).matmul(key).s(3,8.);let w=score.softmax(-1);let rr=w.matmul(val);let R=T::cat(&[&rr,&T::zeros(&rr.shape(),self.dev)],-1);zz=zz.add(&r.u(0).mul(&R));last_w=Some(w);last_r=Some(R);}
    v=v.add(&self.linear(&zz,j,"o"));let p=self.linear(&self.bn(&v,j,"n2"),j,"mlp.0").u(3);v=v.add(&self.linear(&p,j,"mlp.2"));
   }
   let current=self.query(&v);let aa=T::cat(&[&pending,&current.slice(1,0,chunk-1)],1);pending=current.slice(1,chunk-1,chunk);
   let b0=v.slice(-1,0,H);let first=b0.s(2,0.5).add(&aa.s(2,0.5));let second=b0.s(2,-0.5).add(&aa.s(2,0.5));let pair=T::cat(&[&first,&second],-1);
   if chunk==C{let f=pair.slice(-1,0,H);let s=pair.slice(-1,H,D);keys.push(f.add(&s).ln(H,None,None));values.push(f.b(1,&s));}
   if chunk==C{cache.deep.push(v);cache.completed=hi;cache.tails=tails;cache.pending=pending;}else{partial=Some(v);}
  }
  let mut deep=cache.deep.iter().collect::<Vec<_>>();if let Some(ref v)=partial{deep.push(v);}
  T::cat(&deep,1).ln(D,Some(self.get("n.weight")),Some(self.get("n.bias"))).linear(self.get("emb.weight"),None)
 }
 fn forward(&self,i:&T,ret:bool)->(T,Option<T>,Option<T>,Option<T>){
  let len=i.size(1);let pos=(0..len).map(|u|u%512).collect::<Vec<_>>();let pos=T::i64(&pos,&[len],self.dev);self.forward_pos(i,ret,&pos)
 }
 fn forward_pos(&self,i:&T,ret:bool,pos:&T)->(T,Option<T>,Option<T>,Option<T>){
  let n=i.size(0);let len=i.size(1);
  let x=self.get("emb.weight").emb(i).add(&self.get("pos.weight").emb(pos));
  let mut hist=vec![];let mut keys:Vec<T>=vec![];let mut values:Vec<T>=vec![];let mut deep=vec![];
  let mut tails:Vec<Option<T>>=vec![None,None,None];let mut pending=T::zeros(&[n,1,H],self.dev);let mut last_r=None;let mut last_w=None;
  for lo in (0..len).step_by(C as usize){
   let hi=(lo+C).min(len);let mut v=x.slice(1,lo,hi);let chunk=hi-lo;
   let bank=if keys.is_empty(){None}else{Some((T::cat(&keys.iter().collect::<Vec<_>>(),1).tr(1,2),T::cat(&values.iter().collect::<Vec<_>>(),1)))};
   for j in 0..3{
    let qkr=self.linear(&self.bn(&v,j,"n1"),j,"mix");let q=qkr.slice(-1,0,D);let k=qkr.slice(-1,D,2*D);let r=qkr.slice(-1,2*D,3*D);
    let a=q.u(0);let bb=a.u(1).s(4,1.);let mut u=a.mul(&k);
    if let Some(t)=&tails[j]{let first=u.slice(1,0,1).add(&bb.slice(1,0,1).mul(&t.unsq(1)));u=T::cat(&[&first,&u.slice(1,1,chunk)],1);}
    let z=self.scan(&bb,&u);tails[j]=Some(z.sel(1,chunk-1));let mut zz=z.mul(&r.u(2));
    if let Some((key,val))=&bank{let score=self.query(&v).matmul(key).s(3,8.);let w=score.softmax(-1);let rr=w.matmul(val);let R=T::cat(&[&rr,&T::zeros(&rr.shape(),self.dev)],-1);zz=zz.add(&r.u(0).mul(&R));last_w=Some(w);last_r=Some(R);}
    v=v.add(&self.linear(&zz,j,"o"));let p=self.linear(&self.bn(&v,j,"n2"),j,"mlp.0").u(3);v=v.add(&self.linear(&p,j,"mlp.2"));
   }
   let current=self.query(&v);let aa=T::cat(&[&pending,&current.slice(1,0,chunk-1)],1);pending=current.slice(1,chunk-1,chunk);
   let b0=v.slice(-1,0,H);let first=b0.s(2,0.5).add(&aa.s(2,0.5));let second=b0.s(2,-0.5).add(&aa.s(2,0.5));let pair=T::cat(&[&first,&second],-1);
   if hi<len{let f=pair.slice(-1,0,H);let s=pair.slice(-1,H,D);keys.push(f.add(&s).ln(H,None,None));values.push(f.b(1,&s));}
   hist.push(pair);deep.push(v);
  }
  let logits=T::cat(&deep.iter().collect::<Vec<_>>(),1).ln(D,Some(self.get("n.weight")),Some(self.get("n.bias"))).linear(self.get("emb.weight"),None);
  if ret{(logits,Some(T::cat(&hist.iter().collect::<Vec<_>>(),1)),last_r,last_w)}else{(logits,None,None,None)}
 } fn forward_train_fused(&self,i:&T,ret:bool,pos:&T)->(T,Option<T>,Option<T>,Option<T>){
  let n=i.size(0);let len=i.size(1);assert!(self.dev==0&&len%16==0);let x=self.get("emb.weight").emb(i).add(&self.get("pos.weight").emb(&pos));
  let mut keys:Vec<T>=vec![];let mut values:Vec<T>=vec![];let mut deep=vec![];
  let mut tails:Vec<Option<T>>=vec![None,None,None];let mut pending=T::zeros(&[n,1,H],self.dev);let mut last_r=None;let mut last_w=None;
  for lo in (0..len).step_by(C as usize){
   let hi=(lo+C).min(len);let mut v=x.slice(1,lo,hi);let chunk=hi-lo;
   let bank=if keys.is_empty(){None}else{Some((T::cat(&keys.iter().collect::<Vec<_>>(),1).tr(1,2),T::cat(&values.iter().collect::<Vec<_>>(),1)))};
   for j in 0..3{
    let qkr=self.linear(&self.bn(&v,j,"n1"),j,"mix");let rr=if let Some((key,val))=&bank{
     let w=self.query(&v).matmul(key).s(3,8.).softmax(-1);let rr=w.matmul(val);last_w=Some(w);Some(rr)
    }else{None};
    let (zz,tail)=qkr.fused(tails[j].as_ref(),rr.as_ref());tails[j]=Some(tail);
    v=v.add(&self.linear(&zz,j,"o"));let p=self.linear(&self.bn(&v,j,"n2"),j,"mlp.0").u(3);v=v.add(&self.linear(&p,j,"mlp.2"));
   }
   if hi<len{
    let current=self.query(&v);let aa=T::cat(&[&pending,&current.slice(1,0,chunk-1)],1);pending=current.slice(1,chunk-1,chunk);
    let b0=v.slice(-1,0,H);let first=b0.s(2,0.5).add(&aa.s(2,0.5));let second=b0.s(2,-0.5).add(&aa.s(2,0.5));
    keys.push(first.add(&second).ln(H,None,None));values.push(first.b(1,&second));
   }
   deep.push(v);
  }
  let logits=T::cat(&deep.iter().collect::<Vec<_>>(),1).ln(D,Some(self.get("n.weight")),Some(self.get("n.bias"))).linear(self.get("emb.weight"),None);
  if ret{(logits,None,last_r,last_w)}else{(logits,None,None,None)}
 }
}
struct Adam{m:Vec<T>,v:Vec<T>,step:i32}
impl Adam{
 fn new(m:&Model)->Self{Self{m:m.p.iter().map(|x|T::zeros(&x.shape,m.dev)).collect(),v:m.p.iter().map(|x|T::zeros(&x.shape,m.dev)).collect(),step:0}}
 fn update(&mut self,m:&Model)->f32{
  let gs=m.p.iter().map(|p|p.t.grad()).collect::<Vec<_>>();let ns=aten::foreach_norm(&gs.iter().collect::<Vec<_>>());
  let norm_tensor=T::stack(&ns.iter().collect::<Vec<_>>(),0).norm();let clip=norm_tensor.s(0,1e-6).s(6,1.).s(7,1.);
  self.step+=1;let bc1=1.-0.9f64.powi(self.step);let bc2=(1.-0.999f64.powi(self.step)).sqrt();
  aten::no_grad(true);
  let gs=gs.iter().collect::<Vec<_>>();let ps=m.p.iter().map(|p|&p.t).collect::<Vec<_>>();let ms=self.m.iter().collect::<Vec<_>>();let vs=self.v.iter().collect::<Vec<_>>();aten::foreach_mul_tensor(&gs,&clip);aten::foreach_scalar(0,&ps,1.-0.001*0.01);aten::foreach_lerp(&ms,&gs,1.-0.9);aten::foreach_scalar(0,&vs,0.999);aten::foreach_mul_add(&vs,&gs,&gs,1.-0.999,false);let den=aten::foreach_sqrt(&vs);let den=den.iter().collect::<Vec<_>>();aten::foreach_scalar(2,&den,bc2);aten::foreach_scalar(1,&den,1e-8);aten::foreach_mul_add(&ps,&ms,&den,-0.001/bc1,true);
  aten::no_grad(false);norm_tensor.item()
 }
}
fn read_tensor(a:&Archive,v:&torchzip::V,dev:i32)->T{let t=torchzip::tensor(v).unwrap();let z=a.i64s(&t).unwrap();let shape=t.shape.iter().map(|x|*x as i64).collect::<Vec<_>>();T::i64(&z,&shape,dev)}
fn dump(p:&Path,x:&T){let mut f=BufWriter::new(fs::File::create(p).unwrap());for x in x.vec(){f.write_all(&x.to_le_bytes()).unwrap()}}
fn crc32(b:&[u8])->u32{let mut x=0xffffffffu32;for &v in b{x^=v as u32;for _ in 0..8{x=(x>>1)^((0u32.wrapping_sub(x&1))&0xedb88320)}}!x}
fn save_weights(src:&Path,out:&Path,m:&Model){
 assert!(!out.exists());let mut bytes=fs::read(src).unwrap();let u16at=|b:&[u8],i|u16::from_le_bytes(b[i..i+2].try_into().unwrap())as usize;let u32at=|b:&[u8],i|u32::from_le_bytes(b[i..i+4].try_into().unwrap())as usize;
 let e=bytes.windows(4).rposition(|z|z==b"PK\x05\x06").unwrap();let count=u16at(&bytes,e+10);let mut p=u32at(&bytes,e+16);let mut changed=0;
 for _ in 0..count{assert_eq!(&bytes[p..p+4],b"PK\x01\x02");let n=u16at(&bytes,p+28);let ex=u16at(&bytes,p+30);let com=u16at(&bytes,p+32);let name=String::from_utf8(bytes[p+46..p+46+n].to_vec()).unwrap();
  if let Some(param)=m.p.iter().find(|v|name.ends_with(&format!("/data/{}",v.storage))){let size=u32at(&bytes,p+24);let local=u32at(&bytes,p+42);let off=local+30+u16at(&bytes,local+26)+u16at(&bytes,local+28);let data=param.t.vec().into_iter().flat_map(f32::to_le_bytes).collect::<Vec<_>>();assert_eq!(data.len(),size);bytes[off..off+size].copy_from_slice(&data);let crc=crc32(&data).to_le_bytes();bytes[p+16..p+20].copy_from_slice(&crc);assert_eq!(&bytes[off+size..off+size+4],b"PK\x07\x08");bytes[off+size+4..off+size+8].copy_from_slice(&crc);changed+=1;}
  p+=46+n+ex+com;
 }assert_eq!(changed,m.p.len());fs::write(out,bytes).unwrap();
}
struct Source{name:String,count:usize,rows:usize,raw:Vec<u8>,order:Vec<i64>}
struct Stream{sources:Vec<Source>,syn:Vec<u8>,steps:usize}
const COUNTS:[(&str,usize);7]=[("numina",2),("deepmath",2),("openmath",2),("proof",1),("old_math",1),("story",1),("wiki",3)];
impl Stream{
 fn load(path:&Path,text:Option<&Path>)->Self{
  let a=Archive::open(path).unwrap();let r=a.metadata().unwrap();let syn= torchzip::tensor(&torchzip::get(&r,"syn").unwrap()).unwrap();
  assert_eq!(syn.shape,vec![360,3,513]);let syn=a.u8s(&syn).unwrap();
  let rng=aten::Generator::new(-1,354814);let mut sources=vec![];
  let steps=if let Some(path)=text{
   let raw=fs::read(path).unwrap();std::str::from_utf8(&raw).expect("input document must be real UTF-8");
   // Exactly full 1025-byte windows, stride1024, never bridge documents or pad absent targets.
   let mut windows=vec![];for j in (0..raw.len().saturating_sub(1024)).step_by(1024){windows.extend_from_slice(&raw[j..j+1025]);}
   let n=windows.len()/1025;assert!(n>=1,"need at least 1025 UTF8 bytes for an original full window");let count=n.min(12);let steps=(n/count).min(360);let order=rng.randperm(n as i64).i64vec();
   sources.push(Source{name:"raw_utf8_document".into(),count,rows:n,raw:windows,order});steps
  }else{
   let tr=torchzip::get(&r,"train").unwrap();
   for (name,count) in COUNTS{let t=torchzip::tensor(&torchzip::get(&tr,name).unwrap()).unwrap();assert_eq!(t.shape,vec![360*count,1025]);let rows=t.shape[0];let raw=a.u8s(&t).unwrap();let order=rng.randperm(rows as i64).i64vec();sources.push(Source{name:name.into(),count,rows,raw,order});}360
  };Self{sources,syn,steps}
 }
 fn batch(&self,step:usize,dev:i32,out:&Path)->(T,T,T,T){
  assert!(step<self.steps);let mut x=vec![];let mut plans=vec![];
  for s in &self.sources{let idx=&s.order[step*s.count..(step+1)*s.count];plans.push(format!("\"{}\":{:?}",s.name,idx));for &i in idx{assert!((i as usize)<s.rows);x.extend(s.raw[i as usize*1025..(i as usize+1)*1025].iter().map(|&v|v as i64));}}
  let b=x.len()/1025;let x=T::i64(&x,&[b as i64,1025],dev);
  let n=[4usize,8,16,32][step%4];let g=aten::Generator::new(-1,2026132200+step as u64);
  let ks=g.rand(&[3,32]).argsort(1,false).slice(1,0,n as i64).i64vec();let vs=g.rand(&[3,64]).argsort(1,false).slice(1,0,n as i64).i64vec();let j=g.randint(n as i64,&[3]).i64vec();
  let mut bx=vec![];let mut ty=vec![];let mut addr=vec![];
  for i in 0..3{let lo=(step*3+i)*513;let mut r=self.syn[lo..lo+512].iter().map(|&v|v as i64).collect::<Vec<_>>();for k in 0..n{r[2*k]=ks[i*n+k]+160;r[2*k+1]=vs[i*n+k]+32;}let k=j[i]as usize;r[510]=255;r[511]=ks[i*n+k]+160;ty.push(vs[i*n+k]+32);addr.push(2*k as i64+1);bx.extend(r);}
  let plan=format!("{{\"step\":{},\"source_indices\":{{{}}},\"binding_N\":{},\"binding_seed\":{},\"binding_target\":{:?},\"binding_address\":{:?}}}",step,plans.join(","),n,2026132200+step as u64,ty,addr);fs::write(out.join(format!("batch_{step}.json")),plan).unwrap();
  (x,T::i64(&bx,&[3,512],dev),T::i64(&ty,&[3],dev),T::i64(&addr,&[3],dev))
 }
}
fn train_step(model:&Model,adam:&mut Adam,natural:&T,binding:&T,target:&T,address:&T,lens:Option<&T>,out:&Path,step:usize,verify:bool,t:Instant){
 let bs=natural.size(0);let len=natural.size(1)-1;let x=natural.slice(1,0,len);let y=natural.slice(1,1,len+1);
 for q in &model.p{q.t.clear_grad()}
 let (z,_,_,_)=model.forward(&x,false);
 let ce=if let Some(lens)=lens{let lens=lens.i64vec();let mask=(0..bs as usize).flat_map(|i|{let n=lens[i];(0..len).map(move |j|if j<n{1.}else{0.})}).collect::<Vec<f32>>();let mask=T::f32(&mask,&[bs,len],model.dev,false);z.reshape(&[-1,V]).ce(&y.reshape(&[-1]),true).reshape(&[bs,len]).mul(&mask).u(8).div(&mask.u(8))}else{z.reshape(&[-1,V]).ce(&y.reshape(&[-1]),false)};
 let (zz,_,_,ww)=model.forward(&binding,true);let bc=zz.sel(1,binding.size(1)-1).ce(target,false);
 let w=ww.unwrap();let at=w.sel(1,w.size(1)-1).gather(1,&address.reshape(&[-1,1]));let ac=at.s(5,1e-30).u(5).u(9).s(2,-1.);
 let loss=ce.add(&bc.s(2,0.03)).add(&ac.s(2,0.01));
 if verify{dump(&out.join(format!("natural_logits_{step}.bin")),&z);dump(&out.join(format!("binding_final_logits_{step}.bin")),&zz.sel(1,binding.size(1)-1));dump(&out.join(format!("address_probability_{step}.bin")),&at);}
 loss.backward();
 if verify{for q in &model.p{dump(&out.join(format!("grad_{step}_{}.bin",q.name)),&q.t.grad())}}
 let norm=adam.update(model);
 if verify{for (i,q) in model.p.iter().enumerate(){dump(&out.join(format!("clipped_grad_{step}_{}.bin",q.name)),&q.t.grad());dump(&out.join(format!("weight_{step}_{}.bin",q.name)),&q.t);dump(&out.join(format!("moment1_{step}_{}.bin",q.name)),&adam.m[i]);dump(&out.join(format!("moment2_{step}_{}.bin",q.name)),&adam.v[i]);}}
 println!("{{\"step\":{},\"loss\":{},\"ce\":{},\"bc\":{},\"ac\":{},\"grad_norm\":{},\"natural_labels\":{},\"binding_labels\":{},\"elapsed\":{}}}",step,loss.item(),ce.item(),bc.item(),ac.item(),norm,bs*len,binding.size(0),t.elapsed().as_secs_f64());
}
fn text_input(path:&Path,dev:i32)->T{let raw=fs::read(path).unwrap();std::str::from_utf8(&raw).expect("input must be UTF8");assert!(!raw.is_empty());let v=raw.iter().map(|&x|x as i64).collect::<Vec<_>>();T::i64(&v,&[1,v.len() as i64],dev)}
fn bench_loss(m:&Model,x:&T,b:&T,y:&T,j:&T)->(T,T,T,T){
 let len=x.size(1)-1;let (z,_,_,_)=m.forward(&x.slice(1,0,len),false);let ce=z.reshape(&[-1,V]).ce(&x.slice(1,1,len+1).reshape(&[-1]),false);
 let (zz,_,_,w)=m.forward(b,true);let bc=zz.sel(1,b.size(1)-1).ce(y,false);let w=w.unwrap();let ac=w.sel(1,w.size(1)-1).gather(1,&j.reshape(&[-1,1])).s(5,1e-30).u(5).u(9).s(2,-1.);
 (ce.add(&bc.s(2,0.03)).add(&ac.s(2,0.01)),ce,bc,ac)
}
fn bench_gen(m:&Model,x:&T,sample:bool,steps:usize)->T{
 let mut cur=x.copy();let g=aten::Generator::new(m.dev,274817);
 for _ in 0..steps{let (z,_,_,_)=m.forward(&cur,false);let z=z.sel(1,cur.size(1)-1);let next=if sample{let (v,ix)=z.s(3,0.8).sort_desc(-1);let p=v.softmax(-1);let mask=p.cumsum(1).b(1,&p).ge(0.9);let p=p.masked_fill(&mask,0.);let p=p.div(&p.sum_dim(1,true));ix.gather(1,&g.multinomial(&p,1))}else{z.argmax(-1).unsq(1)};cur=T::cat(&[&cur,&next],1);}
 cur
}
fn benchmark(m:&Model,src:&Path,out:&Path,startup:f64){
 let stream=Stream::load(src,None);let (x,b,y,j)=stream.batch(0,m.dev,out);let dev=m.dev;assert_eq!(dev,0);
 aten::no_grad(true);let input=x.slice(0,0,2).slice(1,0,1024);let prefix=x.slice(0,0,2).slice(1,0,640);
 for _ in 0..2{let _=m.forward(&input,false);}aten::sync(dev);aten::reset_peak(dev);
 let mut infer=vec![];for _ in 0..3{let t=Instant::now();let z=m.forward(&input,false);aten::sync(dev);infer.push(t.elapsed().as_secs_f64());drop(z);}let infer_peak=aten::peak(dev);
 let mut generation=vec![];let mut gen_peak=vec![];for sample in [false,true]{let z=bench_gen(m,&prefix,sample,2);drop(z);aten::sync(dev);aten::reset_peak(dev);let t=Instant::now();let z=bench_gen(m,&prefix,sample,32);aten::sync(dev);generation.push(t.elapsed().as_secs_f64());gen_peak.push(aten::peak(dev));drop(z);}
 aten::no_grad(false);let mut opt=Adam::new(m);
 for _ in 0..2{for p in &m.p{p.t.clear_grad()}let (l,_,_,_)=bench_loss(m,&x,&b,&y,&j);l.backward();}
 for p in &m.p{p.t.clear_grad()}aten::sync(dev);aten::reset_peak(dev);
 let mut times=vec![];let mut loss=vec![];
 for _ in 0..3{aten::sync(dev);let t=Instant::now();for p in &m.p{p.t.clear_grad()}let (l,ce,bc,ac)=bench_loss(m,&x,&b,&y,&j);l.backward();let g=opt.update(m);let ll=l.item();let _=(ce.item(),bc.item(),ac.item(),g);aten::sync(dev);times.push(t.elapsed().as_secs_f64());loss.push(ll);}
 let peak=aten::peak(dev);
 println!("{{\"startup_seconds\":{},\"inference_seconds\":{:?},\"inference_peak_bytes\":{},\"generation_seconds\":{:?},\"generation_peak_bytes\":{:?},\"training_seconds\":{:?},\"training_peak_bytes\":{},\"true_losses\":{:?}}}",startup,infer,infer_peak,generation,gen_peak,times,peak,loss);
}

#[link(name="graph")]
extern "C"{fn graph_op(op:i32)->i32;}
fn graph(op:i32)->i32{let v=unsafe{graph_op(op)};assert!(v>=0,"CUDA Graph execution failed (no silent additional optimizer updates)");v}
fn graph_loss(m:&Model,x:&T,b:&T,y:&T,j:&T,p:&T,pb:&T,fused:bool)->(T,T,T,T,T,T,T){
 let len=x.size(1)-1;let (z,_,_,_)=if fused{m.forward_train_fused(&x.slice(1,0,len),false,p)}else{m.forward_pos(&x.slice(1,0,len),false,p)};let ce=z.reshape(&[-1,V]).ce(&x.slice(1,1,len+1).reshape(&[-1]),false);
 let (zz,_,_,w)=if fused{m.forward_train_fused(b,true,pb)}else{m.forward_pos(b,true,pb)};let bc=zz.sel(1,b.size(1)-1).ce(y,false);let w=w.unwrap();let at=w.sel(1,w.size(1)-1).gather(1,&j.reshape(&[-1,1]));let ac=at.s(5,1e-30).u(5).u(9).s(2,-1.);
 (ce.add(&bc.s(2,0.03)).add(&ac.s(2,0.01)),ce,bc,ac,z,zz,at)
}
fn train_stream_graph(m:&Model,opt:&mut Adam,stream:&Stream,out:&Path,steps:usize,verify:bool,start:Instant){
 assert!(m.dev==0&&steps>0);
 // Same audited Astra sequence: device stream, two real optimizer steps,
 // static shape and addresses, capture third forward/backward, optimizer stays eager.
 aten::sync(0);graph(0);aten::reset_peak(0);
 let(x,b,y,j)=stream.batch(0,0,out);
 assert_eq!(x.shape(),vec![12,1025]);assert_eq!(b.shape(),vec![3,512]);assert_eq!(y.shape(),vec![3]);assert_eq!(j.shape(),vec![3]);
 let indices=|len:i64|T::i64(&(0..len).map(|u|u%512).collect::<Vec<_>>(),&[len],0);let p=indices(1024);let pb=indices(512);let fused=!std::env::var("ALPHA_FUSED_C16").is_ok_and(|v|v=="0");
 let run=||{for v in &m.p{v.t.clear_grad();}let values=graph_loss(m,&x,&b,&y,&j,&p,&pb,fused);values.0.backward();values};
 let mut captured=None;
 for i in 0..steps{
  let tick=Instant::now();
  if i>0{let(xx,bb,yy,jj)=stream.batch(i,0,out);assert_eq!(xx.shape(),x.shape());assert_eq!(bb.shape(),b.shape());assert_eq!(yy.shape(),y.shape());assert_eq!(jj.shape(),j.shape());x.copy_(&xx);b.copy_(&bb);y.copy_(&yy);j.copy_(&jj);}
  if i==2{for v in &m.p{v.t.clear_grad();}aten::sync(0);graph(1);captured=Some(run());let nodes=graph(2);println!("{{\"graph_nodes\":{},\"graph_setup_ms\":{}}}",nodes,tick.elapsed().as_secs_f64()*1000.);}
  let eager;let(loss,ce,bc,ac,z,zz,at)=if let Some(v)=&captured{graph(3);v}else{eager=run();&eager};
  if verify{dump(&out.join(format!("natural_logits_{i}.bin")),z);dump(&out.join(format!("binding_final_logits_{i}.bin")),&zz.sel(1,b.size(1)-1));dump(&out.join(format!("address_probability_{i}.bin")),at);for q in &m.p{dump(&out.join(format!("grad_{i}_{}.bin",q.name)),&q.t.grad());}}
  let norm=opt.update(m);
  if verify{for(k,q)in m.p.iter().enumerate(){for(name,v)in[("clipped_grad",&q.t.grad()),("weight",&q.t),("moment1",&opt.m[k]),("moment2",&opt.v[k])]{dump(&out.join(format!("{name}_{i}_{}.bin",q.name)),v);}}}
  let ll=loss.item();let cc=ce.item();let bb=bc.item();let aa=ac.item();aten::sync(0);
  println!("{{\"step\":{},\"loss\":{},\"ce\":{},\"bc\":{},\"ac\":{},\"grad_norm\":{},\"natural_labels\":12288,\"binding_labels\":3,\"elapsed\":{}}}",i,ll,cc,bb,aa,norm,start.elapsed().as_secs_f64());
 }
 println!("{{\"graph_peak_allocator_bytes\":{}}}",aten::peak(0));aten::sync(0);
 drop(captured);if steps>2{graph(4);}
}

fn main(){
 let entry=Instant::now();let args=std::env::args().collect::<Vec<_>>();
 if args.len()==1||args.iter().any(|v|v=="--help"||v=="-h"){println!("Modern Alpha e780 Rust runtime. ALPHA_DEVICE=cuda enables original CUDA kernels; otherwise CPU.
Usage: torch_train CHECKPOINT MODE INPUT OUTDIR [STEPS] [SEED OR BINDING_DATA]
Modes: infer / infer-text / generate / sample / generate-text / sample-text / eval / eval-text / train-stream / train-text / train (verification fixture) / bench.
train-text requires UTF8 doc, output dir, positive steps, original archived binding data PT. Output dir must not exist. Checkpoint is never overwritten.");return}assert!(args.len()>=5,"use --help");aten::init();
 let p=Path::new(&args[1]);let mode=&args[2];let dev=if std::env::var("ALPHA_DEVICE").is_ok_and(|x|x=="cuda"){aten::enable_cuda();kernels::register_all();0}else{-1};let train=mode=="train"||mode=="train-stream"||mode=="train-text";let model=Model::load(p,dev,train||mode=="bench");let startup=entry.elapsed().as_secs_f64();let data=if mode.ends_with("-text")||mode=="bench-load"{None}else{Some(Archive::open(Path::new(&args[3])).unwrap())};let out=PathBuf::from(&args[4]);assert!(!out.exists());fs::create_dir(&out).unwrap();let t=Instant::now();
 if mode=="bench-load"{aten::sync(dev);println!("{{\"process_entry_to_gpu_model_ready_seconds\":{},\"parameters\":693376}}",entry.elapsed().as_secs_f64());}else if mode=="bench"{benchmark(&model,Path::new(&args[3]),&out,startup);}else if mode=="infer"||mode=="infer-text"{aten::no_grad(true);let i=if mode.ends_with("-text"){text_input(Path::new(&args[3]),dev)}else{let a=data.as_ref().unwrap();read_tensor(a,&a.metadata().unwrap(),dev)};let (z,h,R,W)=model.forward(&i,true);dump(&out.join("logits.bin"),&z);dump(&out.join("history.bin"),&h.unwrap());if let Some(r)=R{dump(&out.join("R.bin"),&r)}if let Some(w)=W{dump(&out.join("W.bin"),&w)}println!("{{\"seconds\":{},\"shape\":{:?}}}",t.elapsed().as_secs_f64(),z.shape());}
 else if mode=="generate"||mode=="sample"||mode=="generate-text"||mode=="sample-text"{
  aten::no_grad(true);let mut cur=if mode.ends_with("-text"){text_input(Path::new(&args[3]),dev)}else{let a=data.as_ref().unwrap();read_tensor(a,&a.metadata().unwrap(),dev)};let count=args[5].parse::<usize>().unwrap();let prefix=cur.size(1);let gen=aten::Generator::new(dev,args.get(6).map(|x|x.parse().unwrap()).unwrap_or(274817));let mut logits=vec![];let mut sorted=vec![];let mut probs=vec![];let mut by_byte=vec![];let mut picks=vec![];
  let use_cache=!std::env::var("ALPHA_INCREMENTAL").is_ok_and(|v|v=="0");let mut cache=GenerationCache::new(cur.size(0),dev);if std::env::var("ALPHA_GEN_WARMUP").is_ok_and(|v|v=="1"){let _=model.forward(&cur,false);aten::sync(dev);}aten::sync(dev);aten::reset_peak(dev);let start_gen=Instant::now();
  for _step in 0..count{
   let z=if use_cache{model.incremental(&cur,&mut cache)}else{model.forward(&cur,false).0};let z=z.sel(1,cur.size(1)-1);
   let (va,ix)=z.s(3,0.8).sort_desc(-1);let pp=va.softmax(-1);let mask=pp.cumsum(1).b(1,&pp).ge(0.9);let pp=pp.masked_fill(&mask,0.);let pp=pp.div(&pp.sum_dim(1,true));
   let probabilities=T::zeros(&pp.shape(),dev).scatter(1,&ix,&pp);
   let picked=if mode.starts_with("sample"){let idx=gen.multinomial(&pp,1);let p=ix.gather(1,&idx);picks.push(idx);p}else{z.argmax(-1).unsq(1)};
   logits.push(z);sorted.push(ix);probs.push(pp);by_byte.push(probabilities);cur=T::cat(&[&cur,&picked],1);
  }
  aten::sync(dev);let hot=start_gen.elapsed().as_secs_f64();let peak=aten::peak(dev);fs::write(out.join("generation_metrics.json"),format!("{{\"incremental\":{},\"synchronized_seconds\":{},\"peak_allocator_bytes\":{},\"completed_bytes\":{}}}",use_cache,hot,peak,cache.completed)).unwrap();
  let z=T::stack(&logits.iter().collect::<Vec<_>>(),1);dump(&out.join("logits.bin"),&z);dump(&out.join("sorted_probabilities.bin"),&T::stack(&probs.iter().collect::<Vec<_>>(),1));dump(&out.join("top_p_by_byte.bin"),&T::stack(&by_byte.iter().collect::<Vec<_>>(),1));
  let prompt=cur.slice(1,0,prefix).i64vec();for (i,row) in prompt.chunks(prefix as usize).enumerate(){let q=row.iter().map(|x|*x as u8).collect::<Vec<_>>();fs::write(out.join(format!("prompt_{i}.raw")),&q).unwrap();fs::write(out.join(format!("prompt_{i}.txt")),String::from_utf8_lossy(&q).as_bytes()).unwrap();}let raw=cur.slice(1,prefix,cur.size(1)).i64vec();let mut f=BufWriter::new(fs::File::create(out.join("raw_bytes.i64")).unwrap());for &x in &raw{f.write_all(&x.to_le_bytes()).unwrap();}
  let mut f=BufWriter::new(fs::File::create(out.join("sorted_indices.i64")).unwrap());for x in T::stack(&sorted.iter().collect::<Vec<_>>(),1).i64vec(){f.write_all(&x.to_le_bytes()).unwrap()}
  if !picks.is_empty(){let mut f=BufWriter::new(fs::File::create(out.join("sampled_indices.i64")).unwrap());for x in T::stack(&picks.iter().collect::<Vec<_>>(),1).i64vec(){f.write_all(&x.to_le_bytes()).unwrap()}}
  for (i,row) in raw.chunks(count).enumerate(){let q=row.iter().map(|x|*x as u8).collect::<Vec<_>>();fs::write(out.join(format!("generated_{i}.raw")),&q).unwrap();fs::write(out.join(format!("generated_{i}.txt")),String::from_utf8_lossy(&q).as_bytes()).unwrap();println!("{}",String::from_utf8_lossy(&q));}eprintln!("generation_seconds={}",t.elapsed().as_secs_f64());
 }
else if mode=="plan-stream"||mode=="plan-text"{let stream=if mode=="plan-stream"{Stream::load(Path::new(&args[3]),None)}else{Stream::load(Path::new(&args[6]),Some(Path::new(&args[3])))};let (x,b,y,j)=stream.batch(0,dev,&out);for (name,v) in [("natural",x),("binding",b),("target",y),("address",j)]{let mut f=BufWriter::new(fs::File::create(out.join(format!("{name}.i64"))).unwrap());for x in v.i64vec(){f.write_all(&x.to_le_bytes()).unwrap()}}}else if mode=="eval"||mode=="eval-text"{
 aten::no_grad(true);
 let input=if mode=="eval-text"{let raw=fs::read(&args[3]).unwrap();std::str::from_utf8(&raw).expect("UTF8 required");let mut all=vec![];for j in (0..raw.len().saturating_sub(1024)).step_by(1024){all.extend(raw[j..j+1025].iter().map(|&v|v as i64));}assert!(!all.is_empty());T::i64(&all,&[(all.len()/1025)as i64,1025],dev)}else{let a=data.as_ref().unwrap();read_tensor(a,&a.metadata().unwrap(),dev)};
 let len=input.size(1)-1;assert!(len>0);let mut loss=0f64;let mut total=0i64;let mut correct=0i64;
 for l in (0..input.size(0)).step_by(12){let r=input.slice(0,l,(l+12).min(input.size(0)));let y=r.slice(1,1,len+1);let (z,_,_,_)=model.forward(&r.slice(1,0,len),false);let b=y.size(0)*len;loss+=z.reshape(&[-1,V]).ce(&y.reshape(&[-1]),false).item() as f64*b as f64;correct+=z.argmax(-1).b(5,&y).u(8).item() as i64;total+=b;}
 println!("{{\"true_byte_labels\":{},\"correct\":{},\"accuracy\":{},\"mean_ce\":{}}}",total,correct,correct as f64/total as f64,loss/total as f64);
}
else if train{
  let steps=args[5].parse::<usize>().unwrap();assert!(steps>0);let mut adam=Adam::new(&model);
  if mode=="train"{
   let a=data.as_ref().unwrap();let root=a.metadata().unwrap();let g=|k:&str|read_tensor(a,&torchzip::get(&root,k).unwrap(),dev);
   let natural=g("natural");let binding=g("binding");let target=g("binding_target");let address=g("binding_address");let lens=g("natural_lengths");
   for step in 0..steps{train_step(&model,&mut adam,&natural,&binding,&target,&address,Some(&lens),&out,step,true,t);}
  }else{
   let stream=if mode=="train-stream"{Stream::load(Path::new(&args[3]),None)}else{Stream::load(Path::new(&args[6]),Some(Path::new(&args[3])))};
   assert!(steps<=stream.steps,"requested steps exceeds complete windows / fixed shuffle budget");let verify=std::env::var("ALPHA_VERIFY_DUMP").is_ok_and(|x|x=="1");
   let use_graph=mode=="train-stream"&&dev==0&&steps>=3&&!std::env::var("ALPHA_CUDA_GRAPH").is_ok_and(|v|v=="0");
   if use_graph{train_stream_graph(&model,&mut adam,&stream,&out,steps,verify,t);}else{for step in 0..steps{let (x,b,y,j)=stream.batch(step,dev,&out);train_step(&model,&mut adam,&x,&b,&y,&j,None,&out,step,verify,t);}}
  }
  save_weights(p,&out.join("candidate.pt"),&model);
 }else{panic!("unknown mode")}
}







