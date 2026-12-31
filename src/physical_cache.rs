//! External, reversible physical source precomputation. No brain/mouth access.
//! Cache the position-independent exact lattice; the real phase, amplitude,
//! boundary and codec version remain those of each actual publication/replay.
use std::{collections::BTreeMap,fs,io::Write,path::Path,sync::{Mutex,OnceLock}};
use serde::{Serialize,Deserialize};
use sha2::{Digest,Sha256};
use tch::{Device,Kind,Tensor};
use crate::physical::{PhysicalCodec,PhysicalBlock,RawSource,SourceFormat,source_pack};

fn hash(b:&[u8])->String{format!("{:x}",Sha256::digest(b))}
fn lattice_signature(m:usize,n:usize,dtype:&str,d:&[u8],cross:&[u8])->String{
    let mut h=Sha256::new();h.update(b"undefined-physical-lattice-v1\0");h.update((m as u64).to_le_bytes());h.update((n as u64).to_le_bytes());h.update(dtype.as_bytes());h.update(d);h.update(cross);format!("{:x}",h.finalize())
}
fn tensor_bytes(t:&Tensor)->Result<Vec<u8>,String>{
    let cpu=t.detach().reshape([-1]).to_device(Device::Cpu);
    match cpu.kind(){Kind::Float=>Ok(Vec::<f32>::try_from(&cpu).map_err(|e|e.to_string())?.into_iter().flat_map(f32::to_le_bytes).collect()),Kind::Double=>Ok(Vec::<f64>::try_from(&cpu).map_err(|e|e.to_string())?.into_iter().flat_map(f64::to_le_bytes).collect()),_=>Err("invalid physical lattice coefficient dtype".into())}
}
fn dtype_name(k:Kind)->Result<&'static str,String>{match k{Kind::Float=>Ok("f32"),Kind::Double=>Ok("f64"),_=>Err("invalid physical codec dtype".into())}}
fn zero_coefficients(dtype:&str,b:&[u8])->bool{match dtype{"f32"=>b.len()%4==0&&b.chunks_exact(4).all(|v|f32::from_le_bytes(v.try_into().unwrap())==0.),"f64"=>b.len()%8==0&&b.chunks_exact(8).all(|v|f64::from_le_bytes(v.try_into().unwrap())==0.),_=>false}}
#[derive(Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
struct DiskBook{
    schema:String,source_sha256:String,checkpoint_manifest_sha256:String,
    m:usize,n:usize,dtype:String,lattice_signature:String,
    eta_d_bytes:Vec<u8>,eta_cross_bytes:Vec<u8>,entries_sha256:String,
    // Canonical physical pair components: exact grid numerator representation.
    // Each component v = (2*z-(2^m-1))/(2^m-1). NOT a token or semantic ID.
    entries:BTreeMap<String,Vec<i64>>,
}
impl DiskBook{
    fn validate(&self)->Result<(),String>{
        if self.schema!="undefined-external-canonical-physical-v1"||!(1..=4).contains(&self.m)||!(2..=65536).contains(&self.n){return Err("invalid external physical cache schema/geometry".into())}
        let width=match self.dtype.as_str(){"f32"=>4,"f64"=>8,_=>return Err("invalid cached physical precision".into())};
        if self.eta_d_bytes.len()!=12*width||self.eta_cross_bytes.len()!=8*width||!zero_coefficients(&self.dtype,&self.eta_d_bytes)||!zero_coefficients(&self.dtype,&self.eta_cross_bytes)||self.lattice_signature!=lattice_signature(self.m,self.n,&self.dtype,&self.eta_d_bytes,&self.eta_cross_bytes)||self.entries_sha256!=hash(&serde_json::to_vec(&self.entries).map_err(|e|e.to_string())?){return Err("external physical cache identity/signature/hash failure".into())}
        // Proved identity integer lifting at zero coefficients; check every
        // cached physical entry independently against the actual raw extent.
        for (raw,z) in &self.entries{if source_pack(&RawSource::text(raw),self.m)?!=*z{return Err("external physical cache raw/lattice mismatch".into())}}
        Ok(())
    }
}
/// No tensor runtime, no model, and no GPU needed for the exact zero-lift
/// theorem. Coefficient bytes come from the verified immutable checkpoint.
/// Nonzero lift must use the actual device law at runtime, never a guessed
/// host floating-point approximation.
pub fn build_identity_book(checkpoint:&Path,tasks:&Path,dest:&Path)->Result<(),String>{
    let t=std::time::Instant::now();let manifest=fs::read(checkpoint.join("manifest.json")).map_err(|e|e.to_string())?;
    let m:serde_json::Value=serde_json::from_slice(&manifest).map_err(|e|e.to_string())?;
    let payload=fs::read(checkpoint.join("tensors.bin")).map_err(|e|e.to_string())?;
    if m["payload_sha256"].as_str()!=Some(hash(&payload).as_str())||m["payload_nbytes"].as_u64()!=Some(payload.len() as u64){return Err("source checkpoint payload not verified".into())}
    let record=|name:&str|->Result<(&str,Vec<u8>),String>{let r=&m["parameters"][name];let a=r["offset"].as_u64().ok_or("missing codec offset")? as usize;let n=r["nbytes"].as_u64().ok_or("missing codec extent")? as usize;let b=payload.get(a..a.checked_add(n).ok_or("codec extent overflow")?).ok_or("codec record outside checkpoint")?;if r["sha256"].as_str()!=Some(hash(b).as_str()){return Err("codec record hash failure".into())}Ok((r["dtype"].as_str().ok_or("missing codec dtype")?,b.to_vec()))};
    let (gk,g)=record("physical_codec.geometry")?;if gk!="i64"||g.len()!=16{return Err("invalid actual physical geometry".into())}
    let m0=i64::from_le_bytes(g[..8].try_into().unwrap()) as usize;let n0=i64::from_le_bytes(g[8..].try_into().unwrap()) as usize;
    let (dk,d)=record("physical_codec.eta_d")?;let (ck,cross)=record("physical_codec.eta_cross")?;if dk!=ck||!zero_coefficients(dk,&d)||!zero_coefficients(ck,&cross){return Err("nonzero real lifting: use actual runtime rebuild, not identity precompute".into())}
    let raw=fs::read(tasks).map_err(|e|e.to_string())?;let list:Vec<crate::runner::RealTask>=serde_json::from_slice(&raw).map_err(|e|e.to_string())?;
    let mut entries=BTreeMap::new();for task in list{let raw=task.presentation;entries.insert(raw.clone(),source_pack(&RawSource::text(&raw),m0)?);}
    let count=entries.len();let components=entries.values().map(Vec::len).sum::<usize>();
    let book=DiskBook{schema:"undefined-external-canonical-physical-v1".into(),source_sha256:hash(&raw),checkpoint_manifest_sha256:hash(&manifest),m:m0,n:n0,dtype:dk.into(),lattice_signature:lattice_signature(m0,n0,dk,&d,&cross),eta_d_bytes:d,eta_cross_bytes:cross,entries_sha256:hash(&serde_json::to_vec(&entries).map_err(|e|e.to_string())?),entries};book.validate()?;
    // Immutable artifact: never replace an unrelated user file.
    let bytes=serde_json::to_vec(&book).map_err(|e|e.to_string())?;let mut f=fs::OpenOptions::new().create_new(true).write(true).open(dest).map_err(|e|e.to_string())?;f.write_all(&bytes).map_err(|e|e.to_string())?;f.sync_all().map_err(|e|e.to_string())?;
    println!("physical cache built: entries={count} pairs={} bytes={} source_sha256={} lattice_signature={} artifact_sha256={} wall_seconds={:.6}",components/2,bytes.len(),book.source_sha256,book.lattice_signature,hash(&bytes),t.elapsed().as_secs_f64());Ok(())
}
struct Cache{disk:DiskBook,rebuilt:BTreeMap<String,BTreeMap<String,Vec<i64>>>}
static CACHE:OnceLock<Result<Option<Mutex<Cache>>,String>>=OnceLock::new();
fn cache()->Result<Option<&'static Mutex<Cache>>,String>{
    match CACHE.get_or_init(||{let Some(path)=std::env::var_os("UNDEFINED_PHYSICAL_CACHE") else{return Ok(None)};let book:DiskBook=serde_json::from_slice(&fs::read(path).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;book.validate()?;Ok(Some(Mutex::new(Cache{disk:book,rebuilt:BTreeMap::new()})))}){Ok(Some(c))=>Ok(Some(c)),Ok(None)=>Ok(None),Err(e)=>Err(e.clone())}
}
/// One codec view per real independent batch / candidate replay; coefficient
/// signature computed exactly once, not once per character or eye event.
pub struct CachedEncoder{pub codec:PhysicalCodec,cache:Option<&'static Mutex<Cache>>,signature:Option<String>,pub hits:usize,pub rebuilds:usize,pub misses:usize}
impl CachedEncoder{
    pub fn new(codec:PhysicalCodec)->Result<Self,String>{let c=cache()?;let signature=if c.is_some(){Some(lattice_signature(codec.m,codec.n,dtype_name(codec.eta_d.kind())?,&tensor_bytes(&codec.eta_d)?,&tensor_bytes(&codec.eta_cross)?))}else{None};Ok(Self{codec,cache:c,signature,hits:0,rebuilds:0,misses:0})}
    pub fn signature(&self)->Option<&str>{self.signature.as_deref()}
    pub fn encode(&mut self,source:&RawSource,offset:u64)->Result<(PhysicalBlock,bool),String>{
        let (Some(cache),Some(sig))=(self.cache,self.signature.as_ref()) else{self.misses+=1;return Ok((self.codec.encode(source,offset)?,false))};
        if source.format!=SourceFormat::Utf8||source.nbits!=source.data.len()*8{self.misses+=1;return Ok((self.codec.encode(source,offset)?,false))}
        let raw=std::str::from_utf8(&source.data).map_err(|e|e.to_string())?;
        let (member,z)={let c=cache.lock().map_err(|_|"physical cache lock poisoned")?;let member=c.disk.entries.contains_key(raw);let z=if c.disk.lattice_signature==*sig{c.disk.entries.get(raw).cloned()}else{c.rebuilt.get(sig).and_then(|b|b.get(raw)).cloned()};(member,z)};
        if !member{self.misses+=1;return Ok((self.codec.encode(source,offset)?,false))}
        let z=if let Some(z)=z{self.hits+=1;z}else{
            // Actual dtype/device, exact lifting and full current signature.
            // Rebuild only sources actually requested by the external device.
            let z=self.codec.lift(&source_pack(source,self.codec.m)?,false)?;self.rebuilds+=1;
            let mut c=cache.lock().map_err(|_|"physical cache lock poisoned")?;if c.rebuilt.len()>=4&&!c.rebuilt.contains_key(sig){if let Some(key)=c.rebuilt.keys().next().cloned(){c.rebuilt.remove(&key);}}
            c.rebuilt.entry(sig.clone()).or_default().insert(raw.to_owned(),z.clone());z
        };
        // Precisely the original carrier arithmetic, including its true
        // continuous derivatives, phase, amplitude, position and boundary.
        Ok((PhysicalBlock::new(self.codec.carrier(&z,offset)?,source.format.clone(),source.nbits,offset,self.codec.version)?,true))
    }
}

/// One bounded actual-device audit of external transport only, no training.
pub fn verify_book(checkpoint:&Path,tasks:&Path,device:Device)->Result<(),String>{
    use crate::physical::PhysicalPacket;
    if !device.is_cuda(){return Err("physical cache equivalence audit requires actual CUDA".into())}
    let cp=crate::checkpoint::load_checkpoint(checkpoint,device).map_err(|e|e.to_string())?;
    let model=crate::field::Model::new_at(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength,cp.optimizer.native_geometry_version)?;
    let mut cached=CachedEncoder::new(model.codec()?)?;if cached.signature().is_none(){return Err("set UNDEFINED_PHYSICAL_CACHE for actual equivalence audit".into())}
    let list=crate::runner::load_tasks(tasks)?;let count=64.min(list.len());if count==0{return Err("empty physical cache test source".into())}
    let sources=(0..count).map(|i|RawSource::text(&list[i*list.len()/count].presentation)).collect::<Vec<_>>();
    let mut direct=Vec::new();let mut fast=Vec::new();
    let _=cached.codec.encode(&sources[0],19)?;tch::Cuda::synchronize(0);
    let t=std::time::Instant::now();for (i,s) in sources.iter().enumerate(){direct.push(cached.codec.encode(s,19+i as u64*1367)?);}tch::Cuda::synchronize(0);let direct_time=t.elapsed().as_secs_f64();
    let t=std::time::Instant::now();for (i,s) in sources.iter().enumerate(){let (block,hit)=cached.encode(s,19+i as u64*1367)?;if !hit{return Err("actual dictionary cache miss".into())}fast.push(block);}tch::Cuda::synchronize(0);let cached_time=t.elapsed().as_secs_f64();
    let mut maximum=0_f64;let mut measurement_max=0_f64;let mut g1=Vec::new();let mut g2=Vec::new();
    for (i,(a,b)) in direct.into_iter().zip(fast).enumerate(){
        if a.nbits!=b.nbits||a.version!=b.version||a.pair_offset!=b.pair_offset||a.format!=b.format||cached.codec.decode(&b)?!=sources[i]{return Err("cached physical extent/version/roundtrip differs".into())}
        maximum=maximum.max((&a.carrier-&b.carrier).abs().max().double_value(&[]));
        let pa=PhysicalPacket::new_ended(a)?;let pb=PhysicalPacket::new_ended(b)?;let n=pa.pair_count();let phase=Tensor::full([1,24],0.43,(cached.codec.eta_c.kind(),device));
        let ma=pa.acquire(i%n,i%3,0.,Some(&phase),0.1)?;let mb=pb.acquire(i%n,i%3,0.,Some(&phase),0.1)?;
        if pa.available_boundary()!=pb.available_boundary()||ma.pairs.global_pairs!=mb.pairs.global_pairs||ma.pairs.versions!=mb.pairs.versions{return Err("actual selected physical evidence/EOF differs".into())}
        measurement_max=measurement_max.max((&ma.pairs.values-&mb.pairs.values).abs().max().double_value(&[]));g1.push(ma.pairs.values.sum(cached.codec.eta_c.kind()));g2.push(mb.pairs.values.sum(cached.codec.eta_c.kind()));
    }
    let g=|v:&[Tensor]|Tensor::f_run_backward(&[Tensor::stack(v,0).sum(cached.codec.eta_c.kind())],&[&cached.codec.eta_c,&cached.codec.eta_amplitude],false,false).map_err(|e|e.to_string());
    let ga=g(&g1)?;let gb=g(&g2)?;let grad_max=ga.iter().zip(&gb).map(|(a,b)|(a-b).abs().max().double_value(&[])).fold(0_f64,f64::max);
    // Real phase/amplitude change must retain the exact same lattice, but
    // never reuse the old waveform or historical version.
    let make=|changed_lift:bool|PhysicalCodec::new(cached.codec.m,cached.codec.n,cached.codec.version+1,
        if changed_lift{&cached.codec.eta_d+2.0}else{cached.codec.eta_d.shallow_clone()},cached.codec.eta_cross.shallow_clone(),&cached.codec.eta_c+0.37,&cached.codec.eta_amplitude+0.19);
    let mut phase_changed=CachedEncoder::new(make(false)?)?;let a=phase_changed.codec.encode(&sources[0],47)?;let (b,hit)=phase_changed.encode(&sources[0],47)?;let phase_error=(&a.carrier-&b.carrier).abs().max().double_value(&[]);if !hit||phase_changed.hits!=1||phase_changed.signature()!=cached.signature()||b.version!=cached.codec.version+1{return Err("changed physical phase/amplitude cache failure".into())}
    let mut lift_changed=CachedEncoder::new(make(true)?)?;let a=lift_changed.codec.encode(&sources[0],71)?;let (b,hit)=lift_changed.encode(&sources[0],71)?;let lift_error=(&a.carrier-&b.carrier).abs().max().double_value(&[]);let (c,hit2)=lift_changed.encode(&sources[0],98)?;let a2=lift_changed.codec.encode(&sources[0],98)?;let rebuilt_error=(&a2.carrier-&c.carrier).abs().max().double_value(&[]);
    if !hit||!hit2||lift_changed.rebuilds!=1||lift_changed.hits!=1||lift_changed.signature()==cached.signature()||maximum!=0.||measurement_max!=0.||grad_max>1e-6||phase_error!=0.||lift_error!=0.||rebuilt_error!=0.{return Err(format!("cached actual physical audit failed {maximum} {measurement_max} {grad_max} {phase_error} {lift_error} {rebuilt_error}"))}
    println!("actual CUDA external physical cache audit: sources={count} hits={} direct_seconds={direct_time:.6} cached_seconds={cached_time:.6} speedup={:.3} carrier_max={maximum} selected_measurement_max={measurement_max} gradient_max={grad_max} phase_change_max={phase_error} lift_change_max={lift_error} rebuilt_max={rebuilt_error} actual_rebuilds={} new_signature={}",cached.hits,direct_time/cached_time,lift_changed.rebuilds,lift_changed.signature().unwrap_or("none"));Ok(())
}
