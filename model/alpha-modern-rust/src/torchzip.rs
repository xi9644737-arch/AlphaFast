// Pure Rust, std-only. Native non-executing parser for the actual torch.save ZIP
// and its whitelist of protocol-2 metadata; no Python or libtorch dependency.
use std::{cell::RefCell, collections::HashMap, fs, path::Path, rc::Rc};
type R<T> = Result<T, String>;
pub type V = Rc<RefCell<Val>>;
#[derive(Debug, Clone)]
pub struct Storage { pub kind:String, pub key:String, pub len:usize }
#[derive(Debug, Clone)]
pub struct Tensor { pub storage:Storage, pub offset:usize, pub shape:Vec<usize>, pub stride:Vec<usize> }
#[derive(Debug, Clone)]
pub enum Val { Mark, Bool, None, Int(i64), Float(f64), Str(String), Global(String), Tuple(Vec<V>), List(Vec<V>), Dict(Vec<(V,V)>), Storage(Storage), Tensor(Tensor) }
fn v(a:Val)->V{Rc::new(RefCell::new(a))}
fn err(s:&str)->String{s.into()}
pub fn strval(v:&V)->R<String>{if let Val::Str(s)=&*v.borrow(){Ok(s.clone())}else{Err(err("not a string"))}}
fn int(v:&V)->R<i64>{if let Val::Int(x)=*v.borrow(){Ok(x)}else{Err(err("not int"))}}
pub fn usizeval(v:&V)->R<usize>{usize::try_from(int(v)?).map_err(|_|err("negative index"))}
pub fn floatval(v:&V)->R<f64>{match *v.borrow(){Val::Float(z)=>Ok(z),Val::Int(z)=>Ok(z as f64),_=>Err(err("not numeric"))}}
pub fn seq(v:&V)->R<Vec<V>>{match &*v.borrow(){Val::List(a)|Val::Tuple(a)=>Ok(a.clone()),_=>Err(err("not sequence"))}}
pub fn ints(v:&V)->R<Vec<usize>>{seq(v)?.iter().map(usizeval).collect()}
pub fn dict(v:&V)->R<Vec<(V,V)>>{if let Val::Dict(a)=&*v.borrow(){Ok(a.clone())}else{Err(err("not dictionary"))}}
pub fn get(v:&V,k:&str)->R<V>{for (a,b) in dict(v)?{if strval(&a).is_ok_and(|x|x==k){return Ok(b)}}Err(format!("missing key {k}"))}
pub fn tensor(v:&V)->R<Tensor>{if let Val::Tensor(t)=&*v.borrow(){Ok(t.clone())}else{Err(err("not tensor"))}}
fn take<'a>(d:&'a [u8],p:&mut usize,n:usize)->R<&'a [u8]>{let z=d.get(*p..p.checked_add(n).ok_or(err("offset overflow"))?).ok_or(err("short buffer"))?;*p+=n;Ok(z)}
fn byte(d:&[u8],p:&mut usize)->R<u8>{Ok(take(d,p,1)?[0])}
fn u16at(d:&[u8],p:usize)->R<u16>{Ok(u16::from_le_bytes(d.get(p..p+2).ok_or(err("short u16"))?.try_into().unwrap()))}
fn u32at(d:&[u8],p:usize)->R<u32>{Ok(u32::from_le_bytes(d.get(p..p+4).ok_or(err("short u32"))?.try_into().unwrap()))}
fn pop(s:&mut Vec<V>)->R<V>{s.pop().ok_or(err("empty pickle stack"))}
fn marked(s:&mut Vec<V>)->R<Vec<V>>{let i=s.iter().rposition(|v|matches!(*v.borrow(),Val::Mark)).ok_or(err("missing mark"))?;let a=s.split_off(i+1);s.pop();Ok(a)}
fn line(d:&[u8],p:&mut usize)->R<String>{let i=d.get(*p..).ok_or(err("short line"))?.iter().position(|&c|c==10).ok_or(err("no newline"))?;let s=String::from_utf8(take(d,p,i)?.to_vec()).map_err(|e|e.to_string())?;*p+=1;Ok(s)}
fn kv(d:&V,a:Vec<V>)->R<()> { if a.len()%2!=0{return Err(err("bad pairs"))} let mut r=d.borrow_mut(); if let Val::Dict(z)=&mut *r{for pair in a.chunks_exact(2){z.push((pair[0].clone(),pair[1].clone()));}Ok(())}else{Err(err("expected dict"))} }
pub fn parse_pickle(d:&[u8])->R<V>{
 let mut p=0;let mut s:Vec<V>=vec![];let mut memo:HashMap<u32,V>=HashMap::new();
 loop{
  let op=byte(d,&mut p)?;
  match op{
   0x80=>{if byte(d,&mut p)?!=2{return Err(err("only protocol2 supported"))}},
   b'.'=>return pop(&mut s), b'('=>s.push(v(Val::Mark)),b'}'=>s.push(v(Val::Dict(vec![]))),b']'=>s.push(v(Val::List(vec![]))),b')'=>s.push(v(Val::Tuple(vec![]))),
   0x88|0x89=>s.push(v(Val::Bool)),b'N'=>s.push(v(Val::None)),
   b'K'=>{let q=byte(d,&mut p)?;s.push(v(Val::Int(q as i64)))},
   b'M'=>{let q=u16::from_le_bytes(take(d,&mut p,2)?.try_into().unwrap());s.push(v(Val::Int(q as i64)))},
   b'J'=>{let q=i32::from_le_bytes(take(d,&mut p,4)?.try_into().unwrap());s.push(v(Val::Int(q as i64)))},
   b'G'=>{let q=f64::from_be_bytes(take(d,&mut p,8)?.try_into().unwrap());s.push(v(Val::Float(q)))},
   b'X'=>{let n=u32::from_le_bytes(take(d,&mut p,4)?.try_into().unwrap()) as usize;let x=String::from_utf8(take(d,&mut p,n)?.to_vec()).map_err(|e|e.to_string())?;s.push(v(Val::Str(x)))},
   b'c'=>{let module=line(d,&mut p)?;let name=line(d,&mut p)?;s.push(v(Val::Global(format!("{module} {name}"))))},
   b'q'|b'r'=>{let i=if op==b'q'{byte(d,&mut p)? as u32}else{u32::from_le_bytes(take(d,&mut p,4)?.try_into().unwrap())};memo.insert(i,s.last().ok_or(err("memo empty"))?.clone());},
   b'h'|b'j'=>{let i=if op==b'h'{byte(d,&mut p)? as u32}else{u32::from_le_bytes(take(d,&mut p,4)?.try_into().unwrap())};s.push(memo.get(&i).ok_or(err("memo miss"))?.clone())},
   b't'=>{let a=marked(&mut s)?;s.push(v(Val::Tuple(a)))},
   0x85|0x86|0x87=>{let n=(op-0x84)as usize;if s.len()<n{return Err(err("tuple short"))}let a=s.split_off(s.len()-n);s.push(v(Val::Tuple(a)))},
   b'u'=>{let a=marked(&mut s)?;kv(s.last().ok_or(err("dict missing"))?,a)?},
   b's'=>{let b=pop(&mut s)?;let a=pop(&mut s)?;kv(s.last().ok_or(err("dict missing"))?,vec![a,b])?},
   b'e'|b'a'=>{let a=if op==b'e'{marked(&mut s)?}else{vec![pop(&mut s)?]};let mut z=s.last().ok_or(err("list missing"))?.borrow_mut();if let Val::List(b)=&mut *z{b.extend(a)}else{return Err(err("bad list"))}},
   b'Q'=>{let z=pop(&mut s)?;let a=seq(&z)?;if a.len()!=5||strval(&a[0])?!="storage"{return Err(err("not storage"))}let kind=if let Val::Global(q)=&*a[1].borrow(){q.clone()}else{return Err(err("storage global"))};if kind!="torch FloatStorage"&&kind!="torch LongStorage"&&kind!="torch ByteStorage" {return Err(format!("unsupported storage {kind}"))}let st=Storage{kind,key:strval(&a[2])?,len:usizeval(&a[4])?};s.push(v(Val::Storage(st)))},
   b'b'=>{let state=pop(&mut s)?;let obj=s.last().ok_or(err("BUILD object missing"))?;
    if !matches!(*obj.borrow(),Val::Dict(_)){return Err(err("BUILD only OrderedDict"))}
    for (key,_) in dict(&state)?{if strval(&key)?!="_metadata"{return Err(err("non-whitelisted BUILD state"))}}
   },
   b'R'=>{let a=seq(&pop(&mut s)?)?;let x=pop(&mut s)?;let key=if let Val::Global(q)=&*x.borrow(){q.clone()}else{return Err(err("reduce only whitelisted globals"))};match key.as_str(){
     "collections OrderedDict"=>{if !a.is_empty(){return Err(err("nonempty OrderedDict"))}s.push(v(Val::Dict(vec![])))},
     "torch._utils _rebuild_tensor_v2" =>{if a.len()!=6{return Err(err("tensor arguments"))}let st=if let Val::Storage(q)=&*a[0].borrow(){q.clone()}else{return Err(err("storage missing"))};s.push(v(Val::Tensor(Tensor{storage:st,offset:usizeval(&a[1])?,shape:ints(&a[2])?,stride:ints(&a[3])?})))},
     _=>return Err(format!("unsupported reduction {key}"))
   }},
   _=>return Err(format!("unsupported opcode 0x{op:02x} at {}",p-1)),
  }
 }
}
pub struct Archive {bytes:Vec<u8>, entries:HashMap<String,(usize,usize)>, prefix:String}
impl Archive {
 pub fn open(path:&Path)->R<Self>{
  let bytes=fs::read(path).map_err(|e|e.to_string())?;
  let e=bytes.windows(4).rposition(|z|z==b"PK\x05\x06").ok_or(err("ZIP EOCD missing"))?;
  let count=u16at(&bytes,e+10)? as usize;let mut pos=u32at(&bytes,e+16)? as usize;let mut entries=HashMap::new();
  for _ in 0..count{
   if bytes.get(pos..pos+4)!=Some(b"PK\x01\x02"){return Err(err("bad central dir"))}
   if u16at(&bytes,pos+10)?!=0{return Err(err("only stored ZIP entries"))}
   let size=u32at(&bytes,pos+24)? as usize;let len=u16at(&bytes,pos+28)? as usize;let extra=u16at(&bytes,pos+30)? as usize;let comment=u16at(&bytes,pos+32)? as usize;let local=u32at(&bytes,pos+42)? as usize;
   let name=String::from_utf8(bytes.get(pos+46..pos+46+len).ok_or(err("bad filename"))?.to_vec()).map_err(|e|e.to_string())?;
   if bytes.get(local..local+4)!=Some(b"PK\x03\x04"){return Err(err("bad local header"))}
   let off=local+30+u16at(&bytes,local+26)? as usize+u16at(&bytes,local+28)? as usize;
   if off.checked_add(size).is_none_or(|n|n>bytes.len()){return Err(err("bad stored size"))}
   entries.insert(name,(off,size));pos+=46+len+extra+comment;
  }
  let k=entries.keys().find(|s|s.ends_with("/data.pkl")).ok_or(err("no data.pkl"))?.clone();let prefix=k.trim_end_matches("data.pkl").to_owned();
  Ok(Self{bytes,entries,prefix})
 }
 fn entry(&self,k:&str)->R<&[u8]>{let (o,n)=*self.entries.get(&format!("{}{}",self.prefix,k)).ok_or_else(||format!("missing archive entry {k}"))?;Ok(&self.bytes[o..o+n])}
 pub fn metadata(&self)->R<V>{if self.entry("byteorder")?!=b"little"{return Err(err("little-endian storage only"))}parse_pickle(self.entry("data.pkl")?)}
 pub fn f32s(&self,t:&Tensor)->R<Vec<f32>>{
  if t.storage.kind!="torch FloatStorage"{return Err(err("expected float32"))}
  let raw=self.entry(&format!("data/{}",t.storage.key))?;if raw.len()!=t.storage.len*4{return Err(err("storage byte count"))}
  self.tensor_values(t,|i|f32::from_le_bytes(raw[i*4..i*4+4].try_into().unwrap()))
 }
 pub fn u8s(&self,t:&Tensor)->R<Vec<u8>>{
  if t.storage.kind!="torch ByteStorage"{return Err(err("expected uint8"))}
  let raw=self.entry(&format!("data/{}",t.storage.key))?;if raw.len()!=t.storage.len{return Err(err("storage byte count"))}
  self.tensor_values(t,|i|raw[i])
 }
 pub fn i64s(&self,t:&Tensor)->R<Vec<i64>>{
  if t.storage.kind!="torch LongStorage"{return Err(err("expected int64"))}
  let raw=self.entry(&format!("data/{}",t.storage.key))?;if raw.len()!=t.storage.len*8{return Err(err("storage byte count"))}
  self.tensor_values(t,|i|i64::from_le_bytes(raw[i*8..i*8+8].try_into().unwrap()))
 }
 fn tensor_values<T,F:Fn(usize)->T>(&self,t:&Tensor,f:F)->R<Vec<T>>{
  if t.shape.len()!=t.stride.len(){return Err(err("tensor stride rank"))}
  let count=t.shape.iter().try_fold(1usize,|x,&y|x.checked_mul(y)).ok_or(err("tensor overflow"))?;
  let mut out=Vec::with_capacity(count);
  for mut j in 0..count{
   let mut i=t.offset;for (&n,&stride) in t.shape.iter().zip(&t.stride).rev(){i=i.checked_add((j%n).checked_mul(stride).ok_or(err("stride overflow"))?).ok_or(err("stride overflow"))?;j/=n}
   if i>=t.storage.len{return Err(err("tensor outside storage"))}out.push(f(i))
  }Ok(out)
 }
}





