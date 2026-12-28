mod torchzip;
mod sha;
use std::{path::Path,fs,io::{self,Write},time::Instant};
use torchzip::{Archive,V,Tensor};
type R<T>=Result<T,String>;
const D:usize=128;const V:usize=256;const C:usize=16;const H:usize=64;
#[link(name="ucrt")]
extern "C"{fn erff(x:f32)->f32;}
fn gelu(x:f32)->f32{0.5*x*(1.0+unsafe{erff(x*std::f32::consts::FRAC_1_SQRT_2)})}
fn silu(x:f32)->f32{x/(1.0+(-x).exp())}
fn dot(a:&[f32],b:&[f32])->f32{a.iter().zip(b).fold(0.0,|s,(&a,&b)|s+a*b)}
fn norm(x:&[f32],w:Option<&[f32]>,b:Option<&[f32]>)->Vec<f32>{
 let n=x.len() as f64;let mean=x.iter().map(|x|*x as f64).sum::<f64>()/n;
 let var=x.iter().map(|x|(*x as f64-mean).powi(2)).sum::<f64>()/n;
 let inv=(var+1e-5).sqrt().recip();x.iter().enumerate().map(|(i,&s)|{let y=((s as f64-mean)*inv)as f32;y*w.map_or(1.,|q|q[i])+b.map_or(0.,|q|q[i])}).collect()
}
fn linear(x:&[f32],w:&[f32],b:Option<&[f32]>)->Vec<f32>{let n=x.len();w.chunks_exact(n).enumerate().map(|(j,v)|dot(x,v)+b.map_or(0.,|z|z[j])).collect()}
fn softmax(s:&mut[f32]){let m=s.iter().copied().fold(f32::NEG_INFINITY,f32::max);let mut total=0.;for x in s.iter_mut(){*x=(*x-m).exp();total+=*x;}for x in s{*x/=total;}}
fn load_tensor(a:&Archive,m:&V,k:&str,shape:&[usize])->R<Vec<f32>>{let t=torchzip::tensor(&torchzip::get(m,k)?)?;if t.shape!=shape{return Err(format!("shape {} {:?} != {:?}",k,t.shape,shape))}let z=a.f32s(&t)?;if !z.iter().all(|x|x.is_finite()){return Err(format!("nonfinite {}",k))}Ok(z)}
struct Block{n1w:Vec<f32>,n1b:Vec<f32>,n2w:Vec<f32>,n2b:Vec<f32>,mixw:Vec<f32>,mixb:Vec<f32>,ow:Vec<f32>,ob:Vec<f32>,up:Vec<f32>,ub:Vec<f32>,down:Vec<f32>,db:Vec<f32>}
impl Block{
 fn load(a:&Archive,m:&V,i:usize)->R<Self>{let p=format!("blocks.{i}.");let g=|k:&str,sz:&[usize]|load_tensor(a,m,&format!("{p}{k}"),sz);
 Ok(Self{n1w:g("n1.weight",&[D])?,n1b:g("n1.bias",&[D])?,n2w:g("n2.weight",&[D])?,n2b:g("n2.bias",&[D])?,mixw:g("mix.weight",&[3*D,D])?,mixb:g("mix.bias",&[3*D])?,ow:g("o.weight",&[D,D])?,ob:g("o.bias",&[D])?,up:g("mlp.0.weight",&[4*D,D])?,ub:g("mlp.0.bias",&[4*D])?,down:g("mlp.2.weight",&[D,4*D])?,db:g("mlp.2.bias",&[D])?})
 }
 fn query(&self,x:&[f32])->Vec<f32>{linear(&norm(x,Some(&self.n1w),Some(&self.n1b)),&self.mixw[..H*D],Some(&self.mixb[..H]))}
 fn qkr(&self,v:&[f32])->Vec<f32>{linear(&norm(v,Some(&self.n1w),Some(&self.n1b)),&self.mixw,Some(&self.mixb))}
}
struct Model{emb:Vec<f32>,pos:Vec<f32>,blocks:Vec<Block>,nw:Vec<f32>,nb:Vec<f32>}
impl Model{
 fn load(p:&Path)->R<Self>{
 let a=Archive::open(p)?;let m=a.metadata()?;
 let emb=load_tensor(&a,&m,"emb.weight",&[V,D])?;let pos=load_tensor(&a,&m,"pos.weight",&[512,D])?;
 let blocks=(0..3).map(|i|Block::load(&a,&m,i)).collect::<R<Vec<_>>>()?;
 let nw=load_tensor(&a,&m,"n.weight",&[D])?;let nb=load_tensor(&a,&m,"n.bias",&[D])?;
 let expected=693376;let actual=torchzip::dict(&m)?.iter().map(|(_,v)|torchzip::tensor(v).map(|t|t.shape.iter().product::<usize>())).collect::<R<Vec<_>>>()?.iter().sum::<usize>();if actual!=expected{return Err(format!("unknown architecture: {actual} params != {expected}"))}
 Ok(Self{emb,pos,blocks,nw,nb})
 }
 fn forward(&self,input:&[u8])->Vec<f32>{
 let mut keys:Vec<Vec<f32>>=vec![];let mut vals:Vec<Vec<f32>>=vec![];let mut tails=vec![vec![0.;D];3];let mut pending=vec![0.;H];let mut logits=Vec::with_capacity(input.len()*V);let query=&self.blocks[2];
 for (ci,tokens) in input.chunks(C).enumerate(){
 let offset=ci*C;let mut vs:Vec<Vec<f32>>=tokens.iter().enumerate().map(|(j,&u)|{let e=&self.emb[u as usize*D..(u as usize+1)*D];let pp=(offset+j)%512;let b=&self.pos[pp*D..(pp+1)*D];e.iter().zip(b).map(|(&a,&b)|a+b).collect()}).collect();
 for (j,b) in self.blocks.iter().enumerate(){
 for v in &mut vs{
 let q=b.qkr(v);let mut zz=vec![0.;D];
 for f in 0..D{let a=q[f].tanh();let bb=1.-a.abs();let u=a*q[f+D];let z=u+bb*tails[j][f];tails[j][f]=z;zz[f]=z*silu(q[f+2*D]);}
 if !keys.is_empty(){
 let qq=query.query(v);let mut s:Vec<f32>=keys.iter().map(|x|dot(&qq,x)/8.).collect();softmax(&mut s);
 for f in 0..H{let mut rr=0.;for (&u,val) in s.iter().zip(&vals){rr+=u*val[f];}zz[f]+=q[f+2*D].tanh()*rr;}
 }
 let out=linear(&zz,&b.ow,Some(&b.ob));for f in 0..D{v[f]+=out[f];}
 let hidden=linear(&norm(v,Some(&b.n2w),Some(&b.n2b)),&b.up,Some(&b.ub)).into_iter().map(gelu).collect::<Vec<_>>();let o=linear(&hidden,&b.down,Some(&b.db));for f in 0..D{v[f]+=o[f];}
 }
 }
 // The current block cannot read its own history. Last block representation only after all layers.
 for v in &vs{
 let current=query.query(v);let mut a=vec![0.;H];let mut val=vec![0.;H];
 for f in 0..H{let x=0.5*v[f]+0.5*pending[f];let y=(-0.5)*v[f]+0.5*pending[f];a[f]=x+y;val[f]=x-y;}
 keys.push(norm(&a,None,None));vals.push(val);pending=current;
 let x=norm(v,Some(&self.nw),Some(&self.nb));logits.extend(linear(&x,&self.emb,None));
 }
 }
 logits
 }
}
fn argmax(x:&[f32])->u8{let mut best=0;for i in 1..x.len(){if x[i]>x[best]{best=i;}}best as u8}
fn input_pt(p:&Path)->R<Vec<Vec<u8>>>{let a=Archive::open(p)?;let t=torchzip::tensor(&a.metadata()?)?;if t.shape.len()!=2||t.shape[0]==0||t.shape[1]==0{return Err("input tensor expected B,T".into())}let z=a.i64s(&t)?;if z.iter().any(|x|*x<0||*x>255){return Err("byte range".into())}Ok(z.chunks_exact(t.shape[1]).map(|x|x.iter().map(|x|*x as u8).collect()).collect())}
fn main()->R<()>{
 let args=std::env::args().collect::<Vec<_>>();if args.len()<3{return Err("modern_alpha_rust CHECKPOINT infer INPUT_PT OUTPUT_BIN | generate INPUT_PT COUNT OUTPUT_RAW | text UTF8 COUNT OUTPUT_RAW | inspect".into())}
 let p=Path::new(&args[1]);let sha=sha::sha256(&fs::read(p).map_err(|e|e.to_string())?);let m=Model::load(p)?;
 if args[2]=="inspect"{println!("{{\"checkpoint_sha\":\"{}\",\"params\":{},\"depth_cycle\":{}}}",sha,693376,false);return Ok(())}
 let start=Instant::now();match args[2].as_str(){
 "infer"=>{if args.len()!=5{return Err("infer INPUT_PT OUTPUT_BIN".into())}let x=input_pt(Path::new(&args[3]))?;let mut f=io::BufWriter::new(fs::File::create(&args[4]).map_err(|e|e.to_string())?);for row in &x{for q in m.forward(row){f.write_all(&q.to_le_bytes()).map_err(|e|e.to_string())?;}}println!("{{\"checkpoint_sha\":\"{}\",\"batch\":{},\"tokens\":{},\"seconds\":{}}}",sha,x.len(),x[0].len(),start.elapsed().as_secs_f64());}
 "generate"|"text"=>{if args.len()!=6{return Err("generate INPUT_PT COUNT OUTPUT_RAW | text UTF8 COUNT OUTPUT_RAW".into())}let mut x=if args[2]=="text"{vec![args[3].as_bytes().to_vec()]}else{input_pt(Path::new(&args[3]))?};let cnt:usize=args[4].parse().map_err(|_|"invalid count")?;if x.iter().any(|r|r.is_empty()){return Err("empty prefix".into())}let mut f=io::BufWriter::new(fs::File::create(&args[5]).map_err(|e|e.to_string())?);for row in &mut x{let n=row.len();for _ in 0..cnt{let z=m.forward(row);row.push(argmax(&z[z.len()-V..]));}f.write_all(&row[n..]).map_err(|e|e.to_string())?;println!("{}",String::from_utf8_lossy(&row[n..]));}eprintln!("generation_seconds={}",start.elapsed().as_secs_f64());}
 _=>return Err("unknown command".into()),
 }Ok(())
}

