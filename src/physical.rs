//! Finite physical source/port boundary for the sole native event field.
//! No vocabulary, semantic state, or unselected source read is exposed.
//! Integer lifting has no pretend derivative through rounding. Carrier
//! rotations and an unquantized measurement retain their true derivatives.
use tch::{Device, Kind, Tensor};

pub const HARDWARE: usize = 48;
pub const LANES: usize = HARDWARE / 2;
pub const GAMMA: f64 = std::f64::consts::FRAC_1_SQRT_2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceFormat {
    Bits,
    Utf8,
    Bytes,
    Tensor { dtype: String, shape: Vec<usize> },
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawSource {
    pub data: Vec<u8>,
    pub nbits: usize,
    pub format: SourceFormat,
}
impl RawSource {
    pub fn text(s: &str) -> Self {
        Self { data: s.as_bytes().to_vec(), nbits: s.len() * 8, format: SourceFormat::Utf8 }
    }
    pub fn bytes(data: Vec<u8>) -> Self {
        let nbits = data.len() * 8;
        Self { data, nbits, format: SourceFormat::Bytes }
    }
    pub fn bits(data: Vec<u8>, nbits: usize) -> Result<Self, String> {
        let s = Self { data, nbits, format: SourceFormat::Bits };
        s.validate()?; Ok(s)
    }
    /// UTF-8 physical blocks can end partway through a Unicode scalar.
    /// The incremental port, not the physical codec, checks the full stream.
    pub fn utf8_chunk(data: Vec<u8>) -> Self {
        let nbits = data.len() * 8;
        Self { data, nbits, format: SourceFormat::Utf8 }
    }
    pub fn tensor(data: Vec<u8>, dtype: String, shape: Vec<usize>) -> Result<Self, String> {
        let nbits = data.len().checked_mul(8).ok_or("physical extent overflow")?;
        let s = Self { data, nbits, format: SourceFormat::Tensor { dtype, shape } };
        s.validate()?; Ok(s)
    }
    pub fn validate(&self) -> Result<(), String> {
        if self.nbits.checked_add(7).ok_or("physical extent overflow")? / 8 != self.data.len() {
            return Err("invalid raw bit extent".into());
        }
        if self.nbits % 8 != 0 {
            if self.format != SourceFormat::Bits {
                return Err("non-bit format needs whole bytes".into());
            }
            let mask = (1u8 << (8 - self.nbits % 8)) - 1;
            if self.data.last().copied().unwrap_or(0) & mask != 0 {
                return Err("nonzero raw bit padding".into());
            }
        }
        if let SourceFormat::Tensor { dtype, shape } = &self.format {
            let width = match dtype.as_str() {
                "uint8" | "int8" | "bool" => 1,
                "int16" | "float16" => 2,
                "int32" | "float32" => 4,
                "int64" | "float64" => 8,
                _ => return Err("unsupported finite source dtype".into()),
            };
            let count = shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)).ok_or("tensor extent overflow")?;
            if count.checked_mul(width) != Some(self.data.len()) {
                return Err("incorrect physical sample count".into());
            }
            let finite = match dtype.as_str() {
                "float16" => self.data.chunks_exact(2).all(|b| u16::from_le_bytes([b[0],b[1]]) & 0x7c00 != 0x7c00),
                "float32" => self.data.chunks_exact(4).all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
                "float64" => self.data.chunks_exact(8).all(|b| f64::from_le_bytes(b.try_into().unwrap()).is_finite()),
                "bool" => self.data.iter().all(|&b| b <= 1),
                _ => true,
            };
            if !finite { return Err("nonfinite/invalid physical source".into()); }
        }
        Ok(())
    }
    pub fn strict_text(&self) -> Result<String,String> {
        if self.format != SourceFormat::Utf8 {return Err("source is not UTF-8".into());}
        std::str::from_utf8(&self.data).map(str::to_owned).map_err(|e|e.to_string())
    }
}

/// Number of physical real components, including mechanical pair padding.
pub fn physical_bit_length(nbits: usize, m: usize) -> Result<usize, String> {
    if !(1..=4).contains(&m) { return Err("finite carrier width m must be 1..4".into()); }
    nbits.checked_add(2*m-1).and_then(|n| (n/(2*m)).checked_mul(2)).ok_or_else(||"physical extent overflow".into())
}
pub fn physical_length(nbytes: usize,m:usize) -> Result<usize,String>{
    physical_bit_length(nbytes.checked_mul(8).ok_or("physical extent overflow")?,m)
}
pub fn source_pack(s: &RawSource,m:usize) -> Result<Vec<i64>,String>{
    s.validate()?;
    let n=physical_bit_length(s.nbits,m)?;
    let mut z=vec![0i64;n];
    for (j,x) in z.iter_mut().enumerate(){
        for k in 0..m{
            let pos=j*m+k;
            if pos<s.nbits {
                *x|=i64::from((s.data[pos/8]>>(7-pos%8))&1)<<(m-1-k);
            }
        }
    }
    Ok(z)
}
pub fn source_unpack(z:&[i64],nbits:usize,m:usize,format:SourceFormat)->Result<RawSource,String>{
    let n=physical_bit_length(nbits,m)?;
    if n!=z.len() || z.iter().any(|&x|x<0||x>=(1<<m)) {
        return Err("invalid exact source extent or grid".into());
    }
    let mut raw=vec![0u8;nbits.checked_add(7).ok_or("physical extent overflow")?/8];
    for (j,x) in z.iter().enumerate(){
        for k in 0..m{
            let pos=j*m+k;
            let bit=((x>>(m-1-k))&1) as u8;
            if pos>=nbits{
                if bit!=0{return Err("nonzero source padding".into());}
            } else {raw[pos/8]|=bit<<(7-pos%8);}
        }
    }
    let s=RawSource{data:raw,nbits,format};
    s.validate()?;Ok(s)
}

// Frozen geometry of a physically acknowledged nonempty block. No decoded
// identity, intended text, hidden target or replacement waveform is kept.
pub struct PortGeometry {pub angles:Tensor,pub amplitude:Tensor,pub grouping:usize,pub actual_norm:Tensor}
pub(crate) struct PortGeometryFacts{pub bad:usize,pub max_normalized_distance:f64,pub mean_distance_loss:f64,pub identical:bool}
pub(crate) struct DecodedAck{pub raw:Result<RawSource,String>,pub geometry:Option<PortGeometry>,pub facts:Option<PortGeometryFacts>}
impl DecodedAck{fn error(reason:impl Into<String>)->Self{Self{raw:Err(reason.into()),geometry:None,facts:None}}}

/// Storage movement only: never casts dtype, evaluates a physical operator,
/// or keeps an autograd graph attached to an immutable actual fact.
fn fact_tensor(t:&Tensor,device:Device)->Tensor{t.detach().to_device(device)}
impl PortGeometry{
    pub(crate) fn to_fact_device(&self,device:Device)->Self{
        Self{angles:fact_tensor(&self.angles,device),amplitude:fact_tensor(&self.amplitude,device),grouping:self.grouping,actual_norm:fact_tensor(&self.actual_norm,device)}
    }
    pub fn limit(&self)->f64{1./((1usize<<self.grouping)-1) as f64}
    pub fn actual_invalid(&self)->Tensor{self.actual_norm.ge(self.limit())}
    pub(crate) fn normalized(&self,carrier:&Tensor)->Tensor{
        let c=self.angles.cos();let s=self.angles.sin();let x0=carrier.select(1,0);let x1=carrier.select(1,1);
        Tensor::stack(&[&c*&x0+&s*&x1,-&s*&x0+&c*&x1],1)/&self.amplitude
    }
    /// Euclidean distance to union of the decoder's legal grid discs.
    /// The closest grid point is piecewise constant. At a tie the selected
    /// minimizer supplies one actual limiting covector, not a round STE.
    pub fn discrepancy(&self,carrier:&Tensor)->Result<(Tensor,Tensor),String>{
        if carrier.size()!=[self.angles.numel() as i64,2]||carrier.kind()!=self.angles.kind()||carrier.device()!=self.angles.device(){return Err("actual port geometry waveform extent or physical version mismatch".into());}
        let v=self.normalized(carrier);let q=(1usize<<self.grouping)-1;
        let nearest=((&v+1.)*(q as f64/2.)).round().clamp(0.,q as f64).detach();
        let center=&nearest*2./q as f64-1.;let sq=(&v-center).square().sum_dim_intlist(&[1i64][..],false,v.kind());
        // sqrt's zero singularity lies entirely inside the zero-loss region.
        // This computational floor changes neither positive penalty nor its
        // derivative, even at an exact grid point.
        let norm=sq.clamp_min(1e-24).sqrt();let bad=norm.ge(self.limit());let loss=(norm-(self.limit()-8e-6)).clamp_min(0.).square();
        Ok((loss,bad))
    }
}
pub struct PhysicalCodec {
    pub m:usize,
    pub n:usize,
    pub version:u64,
    pub eta_d:Tensor,
    pub eta_cross:Tensor,
    pub eta_c:Tensor,
    pub eta_amplitude:Tensor,
}
fn finite(t:&Tensor)->bool{t.isfinite().all().int64_value(&[])!=0}
impl PhysicalCodec{
    /// For frozen actual codec facts only; not for the model's live parameters.
    pub(crate) fn to_fact_device(&self,device:Device)->Self{
        Self{m:self.m,n:self.n,version:self.version,eta_d:fact_tensor(&self.eta_d,device),eta_cross:fact_tensor(&self.eta_cross,device),eta_c:fact_tensor(&self.eta_c,device),eta_amplitude:fact_tensor(&self.eta_amplitude,device)}
    }
    pub fn new(m:usize,n:usize,version:u64,eta_d:Tensor,eta_cross:Tensor,eta_c:Tensor,eta_amplitude:Tensor)->Result<Self,String>{
        if !(1..=4).contains(&m)||!(2..=65536).contains(&n){return Err("invalid physical grouping".into());}
        if eta_d.size()!=[2,6]||eta_cross.size()!=[2,4]||eta_c.size()!=[4]||eta_amplitude.numel()!=1{
            return Err("invalid codec coefficient shape".into());
        }
        let device=eta_c.device();
        let kind=eta_c.kind();
        if !matches!(kind,Kind::Float|Kind::Double) ||
            [&eta_d,&eta_cross,&eta_amplitude].iter().any(|t|t.device()!=device||t.kind()!=kind) ||
            [&eta_d,&eta_cross,&eta_c,&eta_amplitude].iter().any(|t|!finite(t)){
            return Err("incompatible/nonfinite physical coefficients".into());
        }
        Ok(Self{m,n,version,eta_d,eta_cross,eta_c,eta_amplitude})
    }
    pub fn identity(m:usize,n:usize,device:Device,kind:Kind)->Result<Self,String>{
        let zeros=|s:&[i64]|Tensor::zeros(s,(kind,device));
        Self::new(m,n,0,zeros(&[2,6]),zeros(&[2,4]),zeros(&[4]),Tensor::from(3.).to_kind(kind).to_device(device))
    }
    /// Deep immutable coefficient capture for an already committed block.
    pub fn snapshot(&self)->Self{
        Self{m:self.m,n:self.n,version:self.version,
            eta_d:self.eta_d.detach().copy(),eta_cross:self.eta_cross.detach().copy(),
            eta_c:self.eta_c.detach().copy(),eta_amplitude:self.eta_amplitude.detach().copy()}
    }
    // Only a private already snapshotted actual proposal codec may fork this
    // immutable storage. No learned parameter alias is retained.
    pub(crate) fn fork_frozen(&self)->Self{
        Self{m:self.m,n:self.n,version:self.version,eta_d:self.eta_d.shallow_clone(),eta_cross:self.eta_cross.shallow_clone(),eta_c:self.eta_c.shallow_clone(),eta_amplitude:self.eta_amplitude.shallow_clone()}
    }
    pub fn q(&self)->i64{1<<self.m}
    pub fn amplitude(&self)->Tensor{(self.eta_amplitude.reshape([]).sigmoid()*0.75+0.25)*GAMMA}
    /// Exact integer reductions. The subsequent round is a discrete actuator;
    /// its true law is evaluated rather than fabricating a smooth derivative.
    pub fn lift(&self,z:&[i64],inverse:bool)->Result<Vec<i64>,String>{
        if z.len()%2!=0 || z.iter().any(|&v|v<0||v>=self.q()){
            return Err("incomplete/invalid lattice group".into());
        }
        if z.is_empty(){return Ok(Vec::new());}
        let mut z=z.to_vec();
        let layers=if inverse {[1usize,0]} else {[0usize,1]};
        for layer in layers{
            let (target,shift)=self.lift_layer_shift(&z,layer)?;
            if target.is_empty(){continue;}
            if !finite(&shift) || shift.abs().max().double_value(&[])>=i64::MAX as f64/2.{
                return Err("lattice integer shift outside exact range".into());
            }
            let shift=shift.round().to_kind(Kind::Int64).to_device(Device::Cpu);
            let shifts=Vec::<i64>::try_from(&shift).map_err(|e|e.to_string())?;
            for (&j,&s) in target.iter().zip(shifts.iter()){
                // Reduce the shift before arithmetic to avoid i64 overflow.
                let s=s.rem_euclid(self.q());
                z[j]=(if inverse {z[j]-s}else{z[j]+s}).rem_euclid(self.q());
            }
        }
        Ok(z)
    }
    fn lift_layer_shift(&self,z:&[i64],layer:usize)->Result<(Vec<usize>,Tensor),String>{
        let q0=self.q()-1;let n0=self.n as i64-1;let kind=self.eta_d.kind();let device=self.eta_d.device();
            let target:Vec<usize>=((1-layer)..z.len()).step_by(2).collect();
            if target.is_empty(){return Ok((target,Tensor::zeros([0],(kind,device))));}
            let frames=(z.len()+self.n-1)/self.n;
            let mut sums=vec![[0i64;4];frames];
            let mut counts=vec![0i64;frames];
            // The unchanged parity supplies the conditioning reduction.
            for j in (layer..z.len()).step_by(2){
                let u=2*z[j]-q0;
                let p=2*(j%self.n) as i64-n0;
                let f=j/self.n;
                sums[f][0]+=u; sums[f][1]+=u*p; sums[f][2]+=u*p*p; sums[f][3]+=u*u;
                counts[f]+=1;
            }
            let mut local_z=Vec::<i64>::with_capacity(target.len()*4);
            let mut cross_z=Vec::<i64>::with_capacity(target.len()*4);
            let mut count_vec=Vec::<i64>::with_capacity(target.len());
            let mut local_mask=Vec::<i64>::with_capacity(target.len()*4);
            for &j in &target{
                for off in [-1isize,1,-3,3] {
                    let k=j.checked_add_signed(off);
                    if let Some(k)=k.filter(|&k|k<z.len()&&k/self.n==j/self.n){
                        local_z.push(z[k]);local_mask.push(1);
                    }else{local_z.push(0);local_mask.push(0);}
                }
                let f=j/self.n;
                cross_z.extend(sums[f]);count_vec.push(counts[f].max(1));
            }
            // Apply the actual dtype tensor law (including round ties-to-even)
            // to agree with previous physical carrier math, not a second model.
            let t=|v:&[i64]|Tensor::from_slice(v).to_device(device).to_kind(kind);
            let shape=[target.len() as i64,4];
            let local=(t(&local_z).reshape(shape)*2./q0 as f64-1.)*t(&local_mask).reshape(shape);
            let l=local.select(1,0);let r=local.select(1,1);
            let l3=local.select(1,2);let r3=local.select(1,3);
            let phi=Tensor::stack(&[Tensor::ones_like(&l),l.shallow_clone(),r.shallow_clone(),&l*&r,(&l+&r).tanh(),(&l3+&r3)*0.5],1);
            let denom=t(&[q0,q0*n0,q0*n0*n0,q0*q0]);
            let cross=t(&cross_z).reshape(shape)/(t(&count_vec).reshape([-1,1])*denom);
            let shift=phi.matmul(&self.eta_d.select(0,layer as i64))+cross.matmul(&self.eta_cross.select(0,layer as i64));
        Ok((target,shift))
    }
    // Independent actual complete blocks. Execute the same per-row dtype
    // law in parity layers [1,0], collecting the actual shifts once per device.
    fn lift_inverse_batch(jobs:&[(&PhysicalCodec,Vec<i64>)])->Result<Vec<Result<Vec<i64>,String>>,String>{
        let mut z=jobs.iter().map(|(_,v)|v.clone()).collect::<Vec<_>>();
        let mut errors=vec![None::<String>;jobs.len()];
        let mut groups:Vec<(Device,Kind,Vec<usize>)>=Vec::new();
        for (i,(c,v)) in jobs.iter().enumerate(){
            if v.len()%2!=0||v.iter().any(|&x|x<0||x>=c.q()){errors[i]=Some("incomplete/invalid lattice group".into());continue;}
            let d=c.eta_d.device();let k=c.eta_d.kind();
            if let Some(g)=groups.iter_mut().find(|g|g.0==d&&g.1==k){g.2.push(i);}else{groups.push((d,k,vec![i]));}
        }
        for (_,_,ids) in groups{
            let zeros=Tensor::stack(&ids.iter().map(|&i|{let c=jobs[i].0;c.eta_d.eq(0.).all().logical_and(&c.eta_cross.eq(0.).all())}).collect::<Vec<_>>(),0).to_kind(Kind::Int64).to_device(Device::Cpu);
            let zero=Vec::<i64>::try_from(zeros).map_err(|e|e.to_string())?;
            for layer in [1usize,0]{
                let mut pending=Vec::new();let mut flags=Vec::new();let mut rounded=Vec::new();
                for (&i,&skip) in ids.iter().zip(&zero){
                    if skip!=0||errors[i].is_some()||z[i].is_empty(){continue;}
                    let (at,shift)=jobs[i].0.lift_layer_shift(&z[i],layer)?;if at.is_empty(){continue;}
                    flags.push(shift.isfinite().all().logical_and(&shift.abs().max().lt(i64::MAX as f64/2.)));
                    rounded.push(shift.round().to_kind(Kind::Int64));pending.push((i,at));
                }
                if pending.is_empty(){continue;}
                let ok=Vec::<i64>::try_from(Tensor::stack(&flags,0).to_kind(Kind::Int64).to_device(Device::Cpu)).map_err(|e|e.to_string())?;
                let shifts=Vec::<i64>::try_from(Tensor::cat(&rounded,0).to_device(Device::Cpu)).map_err(|e|e.to_string())?;
                let mut start=0usize;
                for ((i,at),good) in pending.into_iter().zip(ok){let end=start+at.len();
                    if good==0{errors[i]=Some("lattice integer shift outside exact range".into());}
                    else{let q=jobs[i].0.q();for (&j,&x) in at.iter().zip(&shifts[start..end]){z[i][j]=(z[i][j]-x.rem_euclid(q)).rem_euclid(q);}}
                    start=end;
                }
                if start!=shifts.len(){return Err("actual batched lift output extent mismatch".into());}
            }
        }
        Ok(z.into_iter().zip(errors).map(|(v,e)|e.map_or(Ok(v),Err)).collect())
    }
    /// Continuous carrier phase in global physical pair coordinates, not a
    /// token/character index. For offset zero this is the old v28 carrier.
    pub fn angles(&self,n:usize,pair_offset:u64)->Result<Tensor,String>{
        let end=pair_offset.checked_add(n as u64).ok_or("physical position overflow")?;
        if end>i64::MAX as u64{return Err("physical position overflow".into());}
        let j=Tensor::arange_start(pair_offset as i64,end as i64,(self.eta_c.kind(),self.eta_c.device()));
        let t=j.log1p();
        Ok(Tensor::stack(&[Tensor::ones_like(&t),t.sin(),t.cos(),(&t*0.37).sin()],1).matmul(&self.eta_c))
    }
    /// Actual finite-lattice constraint sets, not decoded input or model
    /// targets. Each pair intersects the physically observed component
    /// interval under its real acquisition phase and precision. None means
    /// unavailable version/no valid component; Some(empty) is contradiction.
    pub fn actual_constraint_support_batch(&self,measurements:&[&Measurement])->Result<Vec<Vec<Option<Vec<usize>>>>,String>{
        let q=self.q() as usize;let candidates=q*q;
        let kind=self.eta_c.kind();let dev=self.eta_c.device();
        let grid=(Tensor::from_slice(&(0..candidates).flat_map(|k|[(k/q) as i64,(k%q) as i64]).collect::<Vec<_>>()).to_device(dev).to_kind(kind)*2./(q-1) as f64-1.).reshape([1,candidates as i64,2]);
        let mut results=measurements.iter().map(|m|vec![None;m.pairs.global_pairs.len()]).collect::<Vec<_>>();
        // q<=16, at most 256 candidates. Limit the true pair-lattice product
        // per device chunk, not the extent of actual acquisition.
        let cap=(1_048_576/candidates).max(1);
        let mut chunks=Vec::<Vec<(usize,usize,usize)>>::new();let mut chunk=Vec::new();let mut used=0usize;
        for (i,m) in measurements.iter().enumerate(){
            let p=&m.pairs;let n=p.global_pairs.len();
            if p.local_pairs.len()!=n||p.versions.len()!=n||p.values.size()!=[n as i64,2]||p.valid.size()!=[n as i64,2]||p.valid.kind()!=Kind::Bool||p.values.kind()!=kind||p.values.device()!=dev||p.valid.device()!=dev||
                p.phase.as_ref().is_some_and(|a|a.numel()!=n||a.kind()!=kind||a.device()!=dev)||!m.quantization_bound.is_finite()||m.quantization_bound<0.{return Err("invalid actual physical constraint receipt".into())}
            let mut first=0;while first<n{let len=(n-first).min(cap-used);chunk.push((i,first,len));used+=len;first+=len;
                if used==cap{chunks.push(std::mem::take(&mut chunk));used=0;}
            }
        }
        if !chunk.is_empty(){chunks.push(chunk)}
        for chunk in chunks{
            let mut values=Vec::new();let mut validity=Vec::new();let mut phases=Vec::new();let mut has_phase=Vec::new();
            let mut globals=Vec::new();let mut versions=Vec::new();let mut bounds=Vec::new();let mut table=Vec::new();
            for (i,first,len) in chunk{
                let m=measurements[i];let p=&m.pairs;let first64=first as i64;let len64=len as i64;
                values.push(p.values.narrow(0,first64,len64));validity.push(p.valid.narrow(0,first64,len64));
                phases.push(p.phase.as_ref().map(|a|a.reshape([-1]).narrow(0,first64,len64)).unwrap_or_else(||Tensor::zeros([len64],(kind,dev))));
                has_phase.extend(std::iter::repeat_n(i64::from(p.phase.is_some()),len));
                for j in first..first+len{
                    globals.push(i64::try_from(p.global_pairs[j]).map_err(|_|"physical position overflow")?);
                    versions.push(i64::from(p.versions[j]==self.version));table.push((i,j));
                }
                let slack=if kind==Kind::Double{1e-11}else{2e-6}*(1.+m.quantization_bound);
                bounds.extend(std::iter::repeat_n(m.quantization_bound+slack,len));
            }
            let actual=Tensor::cat(&values,0);let valid=Tensor::cat(&validity,0);let phi=Tensor::cat(&phases,0);
            let has=Tensor::from_slice(&has_phase).to_device(dev).to_kind(Kind::Bool).reshape([-1,1,1]);
            // Same continuous carrier angle formula as angles(), evaluated
            // only at genuinely acquired global positions.
            let t=Tensor::from_slice(&globals).to_device(dev).to_kind(kind).log1p();
            let angle=Tensor::stack(&[Tensor::ones_like(&t),t.sin(),t.cos(),(&t*0.37).sin()],1).matmul(&self.eta_c).reshape([-1,1]);
            let c=angle.cos();let s=angle.sin();let x=grid.select(2,0);let y=grid.select(2,1);
            let carrier=Tensor::stack(&[&c*&x-&s*&y,&s*&x+&c*&y],2)*self.amplitude();
            let u=Tensor::stack(&[phi.cos(),phi.sin()],1).unsqueeze(1);
            let projected=((&carrier*&u).sum_dim_intlist(&[2i64][..],true,kind)*u).where_self(&has,&carrier);
            let b=Tensor::from_slice(&bounds).to_device(dev).to_kind(kind).reshape([-1,1,1]);
            let fits=(projected-actual.unsqueeze(1)).abs().le_tensor(&b).logical_or(&valid.unsqueeze(1).logical_not()).all_dim(2,false);
            let applicable=valid.any_dim(1,false).logical_and(&Tensor::from_slice(&versions).to_device(dev).to_kind(Kind::Bool));
            let numeric=actual.isfinite().logical_or(&valid.logical_not()).all().logical_and(&phi.isfinite().all()).logical_and(&angle.isfinite().all()).logical_and(&self.amplitude().isfinite().all());
            let packed=Tensor::cat(&[applicable.unsqueeze(-1),fits],1).to_kind(Kind::Uint8).reshape([-1]);
            let packed=Tensor::cat(&[packed,numeric.to_kind(Kind::Uint8).reshape([1])],0).to_device(Device::Cpu);
            let mask=Vec::<u8>::try_from(&packed).map_err(|e|e.to_string())?;
            if mask.last()!=Some(&1){return Err("nonfinite actual physical constraint receipt".into())}
            for (r,(i,j)) in table.into_iter().enumerate(){let off=r*(candidates+1);
                if mask[off]!=0{results[i][j]=Some((0..candidates).filter(|&k|mask[off+1+k]!=0).collect());}
            }
        }
        Ok(results)
    }
    pub fn carrier(&self,z:&[i64],pair_offset:u64)->Result<Tensor,String>{
        if z.len()%2!=0||z.iter().any(|&v|v<0||v>=self.q()){return Err("incomplete/invalid carrier input".into());}
        let v=(Tensor::from_slice(z).to_device(self.eta_c.device()).to_kind(self.eta_c.kind())*2./(self.q()-1) as f64-1.).reshape([-1,2]);
        let angle=self.angles(z.len()/2,pair_offset)?;
        let c=angle.cos();let s=angle.sin();
        let x=v.select(1,0);let y=v.select(1,1);
        Ok(self.amplitude()*Tensor::stack(&[&c*&x-&s*&y,&s*&x+&c*&y],1))
    }
    pub fn encode(&self,source:&RawSource,pair_offset:u64)->Result<PhysicalBlock,String>{
        let z=source_pack(source,self.m)?;
        let carrier=self.carrier(&self.lift(&z,false)?,pair_offset)?;
        PhysicalBlock::new(carrier,source.format.clone(),source.nbits,pair_offset,self.version)
    }
    /// Pure inverse transport; no hidden brain state or language search.
    pub fn decode(&self,block:&PhysicalBlock)->Result<RawSource,String>{self.decode_inner(block,None)}
    fn decode_ack_scalar(c:&PhysicalCodec,b:&PhysicalBlock,original:&Tensor)->DecodedAck{
        let mut geometry=None;let raw=c.decode_inner(b,Some(&mut geometry));
        let facts=geometry.as_ref().map(|g|{let limit=g.limit();PortGeometryFacts{
            bad:g.actual_invalid().to_kind(Kind::Int64).sum(Kind::Int64).int64_value(&[]) as usize,
            max_normalized_distance:g.actual_norm.max().double_value(&[]),mean_distance_loss:(&g.actual_norm-(limit-8e-6)).clamp_min(0.).square().mean(g.actual_norm.kind()).double_value(&[]),
            identical:b.carrier.equal(original)}});
        DecodedAck{raw,geometry,facts}
    }
    // Independently ready complete ACKs, original committed codec and exact
    // block metadata. A batch is not an alternate sender or language model.
    pub(crate) fn decode_ack_batch(jobs:&[(&PhysicalCodec,&PhysicalBlock,&Tensor,Option<String>)])->Result<Vec<DecodedAck>,String>{
        let mut out=(0..jobs.len()).map(|_|None).collect::<Vec<Option<DecodedAck>>>();
        let mut groups:Vec<(Device,Kind,i64,Vec<usize>)>=Vec::new();
        for(i,(c,b,original,prior_error)) in jobs.iter().enumerate(){
            let reason=if let Some(e)=prior_error{Some(e.clone())}
                else if b.version!=c.version{Some("physical version mismatch; use committed original codec".into())}
                else if b.carrier.device()!=c.eta_c.device()||b.carrier.kind()!=c.eta_c.kind(){Some("physical carrier dtype/device mismatch".into())}
                else{match physical_bit_length(b.nbits,c.m){Err(e)=>Some(e),Ok(n) if n!=b.pair_count()*2=>Some("incomplete physical extent".into()),_=>None}};
            if let Some(e)=reason{out[i]=Some(DecodedAck::error(e));continue;}
            if b.pair_count()==0{out[i]=Some(DecodedAck{raw:source_unpack(&[],b.nbits,c.m,b.format.clone()),geometry:None,facts:None});continue;}
            if original.size()!=b.carrier.size()||original.kind()!=b.carrier.kind()||original.device()!=b.carrier.device(){return Err("actual ACK original block extent mismatch".into());}
            let key=(b.carrier.device(),b.carrier.kind(),c.q());
            if let Some(g)=groups.iter_mut().find(|g|(g.0,g.1,g.2)==key){g.3.push(i);}else{groups.push((key.0,key.1,key.2,vec![i]));}
        }
        let mut lift_map=Vec::new();let mut lift_jobs=Vec::new();
        for (_,kind,q,ids) in groups{
            let mut xs=Vec::new();let mut angles=Vec::new();let mut ampli=Vec::new();let mut per_amp=Vec::new();let mut used=Vec::new();
            for i in ids{let(c,b,_,_)=&jobs[i];match c.angles(b.pair_count(),b.pair_offset){
                Ok(a)=>{let amp=c.amplitude();xs.push(b.carrier.shallow_clone());angles.push(a);per_amp.push(amp.shallow_clone());ampli.push(amp.expand([b.pair_count() as i64],true));used.push(i);}
                Err(_)=>{let mut g=None;let raw=c.decode_inner(b,Some(&mut g));if g.is_some(){return Err("unexpected physical angle failure geometry".into());}
                    out[i]=Some(DecodedAck{raw,geometry:None,facts:None});}
            }}
            if used.is_empty(){continue;}
            let actual=Tensor::cat(&xs,0);let aa=Tensor::cat(&angles,0);let amp=Tensor::cat(&ampli,0).unsqueeze(1);
            let c=aa.cos();let s=aa.sin();let x0=actual.select(1,0);let x1=actual.select(1,1);
            let v=Tensor::stack(&[&c*&x0+&s*&x1,-&s*&x0+&c*&x1],1)/amp;
            let raw_grid=(&v+1.)*((q-1) as f64/2.);let nearest=raw_grid.round();
            let rounding_margin=(raw_grid-nearest.shallow_clone()).abs().g_sub_scalar(0.5).abs();
            let bounded=nearest.clamp(0.,(q-1) as f64);let qv=&bounded*2./(q-1) as f64-1.;
            let norm=(&v-qv).square().sum_dim_intlist(&[1i64][..],false,kind).sqrt();
            let limit=1./(q-1) as f64;let mut stats=Vec::new();let mut pos=0i64;
            for &i in &used{let(_,b,original,_)=&jobs[i];let n=b.pair_count() as i64;let z=nearest.narrow(0,pos,n);let d=norm.narrow(0,pos,n);
                stats.extend([b.carrier.abs().max().to_kind(Kind::Double),z.min().to_kind(Kind::Double),z.max().to_kind(Kind::Double),d.max().to_kind(Kind::Double),
                    d.ge(limit).to_kind(Kind::Int64).sum(Kind::Int64).to_kind(Kind::Double),
                    (&d-(limit-8e-6)).clamp_min(0.).square().mean(kind).to_kind(Kind::Double),
                    b.carrier.eq_tensor(original).all().to_kind(Kind::Double),rounding_margin.narrow(0,pos,n).min().to_kind(Kind::Double)]);
                pos+=n;
            }
            let facts=Vec::<f64>::try_from(Tensor::stack(&stats,0).to_device(Device::Cpu)).map_err(|e|e.to_string())?;
            let grids=Vec::<i64>::try_from(nearest.reshape([-1]).to_kind(Kind::Int64).to_device(Device::Cpu)).map_err(|e|e.to_string())?;
            let mut pos=0i64;
            for(j,&i) in used.iter().enumerate(){let(c,b,_,_)=&jobs[i];let n=b.pair_count() as i64;let f=&facts[j*8..j*8+8];let start=pos;pos+=n;
                let epsilon=if kind==Kind::Float{8.*f32::EPSILON as f64}else{8.*f64::EPSILON};
                if (f[0]-(1.+1e-6)).abs()<=epsilon||(f[3]-limit).abs()<=epsilon||f[7]<=epsilon{
                    out[i]=Some(Self::decode_ack_scalar(c,b,jobs[i].2));continue;
                }
                if f[0]>1.+1e-6{out[i]=Some(DecodedAck::error("invalid physical amplitude"));continue;}
                let geometry=PortGeometry{angles:angles[j].detach().copy(),amplitude:per_amp[j].detach().copy(),grouping:c.m,actual_norm:norm.narrow(0,start,n).detach().copy()};
                let result=if f[1]<0.||f[2]>=q as f64{Err(format!("physical grid out of range: nearest [{},{}], legal 0..{}",f[1],f[2],q-1))}
                    else if f[3]>=limit{Err(format!("physical grid recovery margin exceeded: max residual {}, required < {limit}",f[3]))}
                    else{lift_map.push(i);lift_jobs.push((*c,grids[(start*2) as usize..(pos*2) as usize].to_vec()));Err("pending actual physical lift".into())};
                out[i]=Some(DecodedAck{raw:result,geometry:Some(geometry),facts:Some(PortGeometryFacts{bad:f[4] as usize,max_normalized_distance:f[3],mean_distance_loss:f[5],identical:f[6]!=0.})});
            }
        }
        for(i,lifted) in lift_map.into_iter().zip(Self::lift_inverse_batch(&lift_jobs)?){
            let(c,b,_,_)=&jobs[i];out[i].as_mut().ok_or("missing actual lift geometry")?.raw=lifted.and_then(|z|source_unpack(&z,b.nbits,c.m,b.format.clone()));
        }
        // Optional actual-system frozen oracle; no model resampling and no
        // extra external effect. Production uses one physical inverse.
        if std::env::var("UNDEFINED_VERIFY_SYSTEM_GRAPH").ok().as_deref()==Some("1"){
            for (j,(c,b,original,prior)) in jobs.iter().enumerate(){if prior.is_some(){continue;}
                let reference=Self::decode_ack_scalar(c,b,original);let actual=out[j].as_ref().ok_or("missing physical ACK batch oracle row")?;
                if reference.raw!=actual.raw{return Err(format!("actual ACK inverse scalar/batch mismatch row {j}"))}
                match (&reference.geometry,&actual.geometry,&reference.facts,&actual.facts){
                    (Some(a),Some(b),Some(x),Some(y))=>{
                        if a.grouping!=b.grouping||!a.angles.equal(&b.angles)||!a.amplitude.equal(&b.amplitude)||!a.actual_norm.equal(&b.actual_norm)||x.bad!=y.bad||x.identical!=y.identical||x.max_normalized_distance.to_bits()!=y.max_normalized_distance.to_bits()||x.mean_distance_loss.to_bits()!=y.mean_distance_loss.to_bits(){return Err(format!("actual ACK geometry scalar/batch mismatch row {j}"));}
                    },(None,None,None,None)=>{},_=>return Err(format!("actual ACK diagnostic presence mismatch row {j}")),
                }
            }
        }
        out.into_iter().map(|v|v.ok_or("missing physical ACK batch result".into())).collect()
    }

    fn decode_inner(&self,block:&PhysicalBlock,report:Option<&mut Option<PortGeometry>>)->Result<RawSource,String>{
        block.validate()?;
        if block.version!=self.version{return Err("physical version mismatch; use committed original codec".into());}
        if block.carrier.device()!=self.eta_c.device()||block.carrier.kind()!=self.eta_c.kind(){
            return Err("physical carrier dtype/device mismatch".into());
        }
        if physical_bit_length(block.nbits,self.m)?!=block.pair_count()*2{
            return Err("incomplete physical extent".into());
        }
        if block.pair_count()==0{return source_unpack(&[],block.nbits,self.m,block.format.clone());}
        let x=&block.carrier;
        if x.abs().max().double_value(&[])>1.+1e-6{return Err("invalid physical amplitude".into());}
        let a=self.angles(block.pair_count(),block.pair_offset)?;
        let c=a.cos();let s=a.sin();
        let x0=x.select(1,0);let x1=x.select(1,1);
        let amplitude=self.amplitude();let v=Tensor::stack(&[&c*&x0+&s*&x1,-&s*&x0+&c*&x1],1)/&amplitude;
        let nearest=((&v+1.)*((self.q()-1) as f64/2.)).round();
                let grid_min=nearest.min().double_value(&[]);let grid_max=nearest.max().double_value(&[]);
        // Compute nearest lawful geometry once even when the actual unbounded
        // nearest lattice index is outside the physically permitted set.
        let bounded=nearest.clamp(0.,(self.q()-1) as f64);
        let qv=&bounded*2./(self.q()-1) as f64-1.;let norm=(&v-qv).square().sum_dim_intlist(&[1i64][..],false,v.kind()).sqrt();
        if let Some(r)=report{*r=Some(PortGeometry{angles:a.detach().copy(),amplitude:amplitude.detach().copy(),grouping:self.m,actual_norm:norm.detach().copy()});}
        if grid_min<0.||grid_max>=self.q() as f64{
            return Err(format!("physical grid out of range: nearest [{grid_min},{grid_max}], legal 0..{}",self.q()-1));
        }
        let actual_margin=norm.max().double_value(&[]);let limit=1./(self.q()-1) as f64;if actual_margin>=limit{
            return Err(format!("physical grid recovery margin exceeded: max residual {actual_margin}, required < {limit}"));
        }
        let z=Vec::<i64>::try_from(&nearest.reshape([-1]).to_kind(Kind::Int64).to_device(Device::Cpu)).map_err(|e|e.to_string())?;
        source_unpack(&self.lift(&z,true)?,block.nbits,self.m,block.format.clone())
    }
}

pub struct PhysicalBlock{
    pub carrier:Tensor, // compact [physical pair,2], no padded sparse rows
    pub format:SourceFormat,
    pub nbits:usize,
    pub pair_offset:u64,
    pub version:u64,
}
impl PhysicalBlock{
    pub(crate) fn to_fact_device(&self,device:Device)->Self{
        Self{carrier:fact_tensor(&self.carrier,device),format:self.format.clone(),nbits:self.nbits,pair_offset:self.pair_offset,version:self.version}
    }
    pub fn new(carrier:Tensor,format:SourceFormat,nbits:usize,pair_offset:u64,version:u64)->Result<Self,String>{
        let block=Self{carrier,format,nbits,pair_offset,version};
        block.validate()?;Ok(block)
    }
    pub fn validate(&self)->Result<(),String>{
        let s=self.carrier.size();
        if s.len()!=2||s[1]!=2||!matches!(self.carrier.kind(),Kind::Float|Kind::Double)||!finite(&self.carrier){
            return Err("invalid finite physical block".into());
        }
        if self.pair_offset.checked_add(s[0] as u64).is_none(){return Err("physical position overflow".into());}
        if self.format!=SourceFormat::Bits&&self.nbits%8!=0{return Err("bad byte boundary".into());}
        Ok(())
    }
    pub(crate) fn validate_batch(blocks:&[&Self])->Result<(),String>{
        let mut checks:Vec<(Device,Vec<(usize,Tensor)>)>=Vec::new();let mut errors=vec![None::<String>;blocks.len()];
        for(i,b) in blocks.iter().enumerate(){
            let s=b.carrier.size();
            if s.len()!=2||s[1]!=2||!matches!(b.carrier.kind(),Kind::Float|Kind::Double){errors[i]=Some("invalid finite physical block".into());continue;}
            let d=b.carrier.device();let flag=b.carrier.isfinite().all();if let Some(g)=checks.iter_mut().find(|g|g.0==d){g.1.push((i,flag));}else{checks.push((d,vec![(i,flag)]));}
            if b.pair_offset.checked_add(s[0] as u64).is_none(){errors[i]=Some("physical position overflow".into());}
            else if b.format!=SourceFormat::Bits&&b.nbits%8!=0{errors[i]=Some("bad byte boundary".into());}
        }
        for(_,group) in checks{let flags=Tensor::stack(&group.iter().map(|(_,t)|t.shallow_clone()).collect::<Vec<_>>(),0).to_kind(Kind::Int64).to_device(Device::Cpu);
            let valid=Vec::<i64>::try_from(flags).map_err(|e|e.to_string())?;for ((i,_),ok) in group.into_iter().zip(valid){if ok==0{errors[i]=Some("invalid finite physical block".into());}}}
        if let Some(e)=errors.into_iter().flatten().next(){Err(e)}else{Ok(())}
    }
    pub fn pair_count(&self)->usize{self.carrier.size()[0] as usize}
    pub fn snapshot(&self)->Self{
        Self{carrier:self.carrier.detach().copy(),format:self.format.clone(),nbits:self.nbits,pair_offset:self.pair_offset,version:self.version}
    }
    /// Device layout, not an extra brain representation. Exact mandatory
    /// tail mask marks physical components that really exist.
    pub fn packed(&self)->(Tensor,Tensor){
        let len=self.pair_count()*2;
        let leading=if len==0{0}else{2*(self.pair_offset%LANES as u64) as usize};
        let rows=(leading+len+HARDWARE-1)/HARDWARE;
        let cap=rows*HARDWARE;
        let opts=(self.carrier.kind(),self.carrier.device());
        let data=Tensor::cat(&[Tensor::zeros([leading as i64],opts),self.carrier.reshape([-1]),Tensor::zeros([(cap-leading-len) as i64],opts)],0).reshape([rows as i64,HARDWARE as i64]);
        let ids=Tensor::arange(cap as i64,(Kind::Int64,self.carrier.device()));
        let mask=ids.ge(leading as i64).logical_and(&ids.lt((leading+len) as i64)).reshape([rows as i64,HARDWARE as i64]);
        (data,mask)
    }
}

/// End-of-source fact declared by the external physical device only after
/// the entire stream actually arrived and the device stopped. The exclusive
/// end pair uses global physical coordinates. nbits is the actual aggregate
/// original bit extent (physical block padding is not original data).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalBoundary{
    pub end_pair:u64,
    pub nbits:usize,
    pub version:u64,
}

/// Exact rows from a completed physical acquisition, before any lane mean or
/// position moment. The coordinates have been projected and quantized by the
/// actual device. An observed projected coordinate is not a claim of full
/// two-dimensional identifiability. No hidden carrier is retained here.
/// Access to this record belongs to the caller's actual source permission.
pub struct PairMeasurements{
    pub global_pairs:Vec<u64>,
    pub local_pairs:Vec<usize>,
    pub frames:Vec<u64>,
    pub lanes:Vec<usize>,
    pub versions:Vec<u64>,
    pub values:Tensor,
    pub phase:Option<Tensor>,
    pub valid:Tensor,
    pub precision:f64,
}
impl PairMeasurements{
    pub(crate) fn to_fact_device(&self,device:Device)->Self{
        Self{global_pairs:self.global_pairs.clone(),local_pairs:self.local_pairs.clone(),frames:self.frames.clone(),lanes:self.lanes.clone(),versions:self.versions.clone(),values:fact_tensor(&self.values,device),phase:self.phase.as_ref().map(|p|fact_tensor(p,device)),valid:fact_tensor(&self.valid,device),precision:self.precision}
    }
    pub fn snapshot(&self)->Self{
        Self{global_pairs:self.global_pairs.clone(),local_pairs:self.local_pairs.clone(),frames:self.frames.clone(),lanes:self.lanes.clone(),versions:self.versions.clone(),values:self.values.detach().copy(),phase:self.phase.as_ref().map(|p|p.detach().copy()),valid:self.valid.detach().copy(),precision:self.precision}
    }
    /// Re-read only indices of previously acquired rows, never unselected
    /// raw source values. Device permission and actual cost are caller duties.
    pub fn select(&self,indices:&[usize])->Result<Self,String>{
        if indices.iter().any(|&i|i>=self.global_pairs.len()){return Err("record index outside actual acquisition".into());}
        let ids=Tensor::from_slice(&indices.iter().map(|&i|i as i64).collect::<Vec<_>>()).to_device(self.values.device());
        Ok(Self{global_pairs:indices.iter().map(|&i|self.global_pairs[i]).collect(),local_pairs:indices.iter().map(|&i|self.local_pairs[i]).collect(),frames:indices.iter().map(|&i|self.frames[i]).collect(),lanes:indices.iter().map(|&i|self.lanes[i]).collect(),versions:indices.iter().map(|&i|self.versions[i]).collect(),values:self.values.index_select(0,&ids),phase:self.phase.as_ref().map(|p|p.index_select(0,&ids)),valid:self.valid.index_select(0,&ids),precision:self.precision})
    }
}
/// Actual visible measurement of selected physical coordinates only.
/// This is a discrete finite-memory device, not a simulated optical
/// integrator. Completion obtains the actual selected pairs once, whatever
/// the positive elapsed scheduling delay. Duration does not multiply the
/// acquired values, their precision or their sample count a second time.
pub struct Measurement{
    pub pairs:PairMeasurements,
    // Historical aggregate operands only; not sufficient physical evidence.
    pub mean:Tensor,
    pub ordered_moment:Tensor,
    pub position:Tensor,
    pub region:Vec<usize>,
    pub channel_valid:Tensor,
    /// Actual number of selected physical pair reads, not padded lanes.
    pub samples:usize,
    /// Actual representable quantization step (zero: device's finite dtype).
    pub precision:f64,
    /// Relative device work proxy, distinct from sample count and elapsed time.
    pub sample_cost:f64,
    /// Actual positive completion delay supplied by the event scheduler.
    pub duration:f64,
    /// Acquired terminal fact: present only when this measurement includes
    /// the final actually arrived pair of a source already declared ended.
    pub terminal_boundary:Option<PhysicalBoundary>,
    /// Maximum absolute per-component quantization error along the measured
    /// axis. Orthogonal components under a phase projection are unobserved.
    pub quantization_bound:f64,
    pub phase:Option<Tensor>,
}
impl Measurement{
    pub(crate) fn to_fact_device(&self,device:Device)->Self{
        Self{pairs:self.pairs.to_fact_device(device),mean:fact_tensor(&self.mean,device),ordered_moment:fact_tensor(&self.ordered_moment,device),position:fact_tensor(&self.position,device),region:self.region.clone(),channel_valid:fact_tensor(&self.channel_valid,device),samples:self.samples,precision:self.precision,sample_cost:self.sample_cost,duration:self.duration,terminal_boundary:self.terminal_boundary,quantization_bound:self.quantization_bound,phase:self.phase.as_ref().map(|p|fact_tensor(p,device))}
    }
}
/// Source handle owned by the real environment/runtime. Data stays private;
/// callers may read public extent and acquire physically selected regions.
pub struct PhysicalPacket{
    carrier:Tensor,
    pair_offset:u64,
    blocks:Vec<(usize,usize,u64)>,
    received_bits:usize,
    terminal:Option<PhysicalBoundary>,
}
impl PhysicalPacket{
    pub(crate) fn map_fact_tensors<F:FnMut(&Tensor)->Tensor>(&self,mut f:F)->Self{Self{carrier:f(&self.carrier),pair_offset:self.pair_offset,blocks:self.blocks.clone(),received_bits:self.received_bits,terminal:self.terminal}}
    pub(crate) fn move_facts_to_device(&mut self,device:Device){
        self.carrier=fact_tensor(&self.carrier,device);
    }
    pub(crate) fn to_fact_device(&self,device:Device)->Self{
        Self{carrier:fact_tensor(&self.carrier,device),pair_offset:self.pair_offset,blocks:self.blocks.clone(),received_bits:self.received_bits,terminal:self.terminal}
    }
    pub fn new(block:PhysicalBlock)->Result<Self,String>{
        block.validate()?;
        let count=block.pair_count();
        Ok(Self{carrier:block.carrier.copy(),pair_offset:block.pair_offset,blocks:vec![(0,count,block.version)],received_bits:block.nbits,terminal:None})
    }
    /// Use only when the external event really delivered and ended the whole
    /// source (e.g. a completed actual demonstration), not each full block.
    pub fn new_ended(block:PhysicalBlock)->Result<Self,String>{
        let mut p=Self::new(block)?;
        p.mark_end()?;
        Ok(p)
    }
    pub fn pair_count(&self)->usize{self.carrier.size()[0] as usize}
    pub fn pair_offset(&self)->u64{self.pair_offset}
    /// Public device metadata; this is availability, not acquisition. A
    /// caller can explicitly observe EOF, including an empty ended stream.
    pub fn available_boundary(&self)->Option<PhysicalBoundary>{self.terminal}
    /// Actual external EOF event. Never infer completion from having seen a
    /// single complete transport block; a later block may still arrive.
    pub fn mark_end(&mut self)->Result<PhysicalBoundary,String>{
        if let Some(b)=self.terminal{return Ok(b);}
        let end_pair=self.pair_offset.checked_add(self.pair_count() as u64).ok_or("physical offset overflow")?;
        let version=self.blocks.last().ok_or("no actual physical source block")?.2;
        let boundary=PhysicalBoundary{end_pair,nbits:self.received_bits,version};
        self.terminal=Some(boundary);
        Ok(boundary)
    }
    pub fn append(&mut self,block:PhysicalBlock)->Result<(),String>{
        if self.terminal.is_some(){return Err("physical source has already ended".into());}
        block.validate()?;
        let first=self.pair_count();
        if block.pair_offset!=self.pair_offset.checked_add(first as u64).ok_or("physical offset overflow")?{
            return Err("noncontiguous physical arrival".into());
        }
        if block.carrier.kind()!=self.carrier.kind()||block.carrier.device()!=self.carrier.device(){
            return Err("physical source dtype/device changed".into());
        }
        let count=block.pair_count();
        let received_bits=self.received_bits.checked_add(block.nbits).ok_or("physical bit extent overflow")?;
        self.carrier=Tensor::cat(&[self.carrier.shallow_clone(),block.carrier],0);
        self.blocks.push((first,count,block.version));
        self.received_bits=received_bits;
        Ok(())
    }
    pub fn block_extents(&self)->&[(usize,usize,u64)]{&self.blocks}
    /// Preserve actual arrived signals, while closing the consumed optimizer graph.
    pub fn detach_for_epoch(&mut self){self.carrier=self.carrier.detach().copy();}
    /// Batch actual discrete acquisitions across independent, already chosen
    /// requests. Only selected contiguous carrier slices are gathered; no
    /// full unobserved packet is concatenated or computed. All metadata stays
    /// row-local, including real arrival version and terminal fact.
    pub fn acquire_batch(requests:&[(&PhysicalPacket,usize,usize,f64,Option<&Tensor>,f64)])->Result<Vec<Measurement>,String>{
        let clipped=requests.iter().map(|&(packet,center,radius,precision,phase,duration)|
            (packet,center,radius,precision,phase,duration,packet.pair_count(),packet.available_boundary())).collect::<Vec<_>>();
        Self::acquire_batch_clipped(&clipped)
    }
    /// A real device request sees only the physical extent and EOF fact
    /// already available when it was issued. Arrival and mark_end can
    /// happen before completion; neither may enlarge the selected region,
    /// change position normalization, or donate a newly declared EOF.
    /// The request owner captures BOTH final arguments at issue time.
    pub fn acquire_batch_clipped(requests:&[(&PhysicalPacket,usize,usize,f64,Option<&Tensor>,f64,usize,Option<PhysicalBoundary>)])->Result<Vec<Measurement>,String>{
        if requests.is_empty(){return Ok(vec![])}
        let kind=requests[0].0.carrier.kind();let dev=requests[0].0.carrier.device();
        let mut selected=Vec::new();let mut angles=Vec::new();let mut phase_masks=Vec::new();
        let mut pair_angles=Vec::new();let mut scatter=Vec::new();let mut rel=Vec::new();let mut steps=Vec::new();
        let mut rows=Vec::new();let mut phase_checks=Vec::new();
        for (i,&(packet,center,radius,precision,phase,duration,n,request_boundary)) in requests.iter().enumerate(){
            if packet.carrier.kind()!=kind||packet.carrier.device()!=dev{return Err("mixed physical acquisition device".into())}
            if !duration.is_finite()||duration<=0.{return Err("zero/nonfinite physical time: no acquired measurement".into())}
            if n==0||n>packet.pair_count()||center>=n{return Err("observation outside request-time arrived physical extent".into())}
            if let Some(b)=request_boundary{
                if packet.available_boundary()!=Some(b)||packet.pair_offset.checked_add(n as u64)!=Some(b.end_pair){
                    return Err("invalid request-time terminal physical fact".into())
                }
            }
            let step=if kind==Kind::Float{precision as f32 as f64}else{precision};
            if step<0.||!step.is_finite(){return Err("invalid physical precision".into())}
            let lo=center.saturating_sub(radius);let hi=center.saturating_add(radius).min(n-1);
            let region=(lo..=hi).collect::<Vec<_>>();let samples=region.len();
            let global_pairs=region.iter().map(|&j|packet.pair_offset.checked_add(j as u64).ok_or("physical offset overflow")).collect::<Result<Vec<_>,_>>()?;
            let lane=global_pairs.iter().map(|j|(j%LANES as u64) as usize).collect::<Vec<_>>();
            let versions=region.iter().map(|&j|packet.blocks.iter().find(|(first,count,_)|j>=*first&&j-*first<*count).map(|x|x.2).ok_or("actual pair has no arrived block")).collect::<Result<Vec<_>,_>>()?;
            selected.push(packet.carrier.narrow(0,lo as i64,samples as i64));
            let ph=if let Some(ph)=phase{
                if ph.numel()!=LANES||ph.device()!=dev||ph.kind()!=kind{return Err("invalid physical observation angle".into())}
                phase_checks.push(ph.isfinite().all());Some(ph.copy())
            }else{None};
            angles.push(ph.as_ref().map(|p|p.reshape([LANES as i64])).unwrap_or_else(||Tensor::zeros([LANES as i64],(kind,dev))));
            phase_masks.extend(std::iter::repeat_n(if ph.is_some(){1i64}else{0i64},samples));
            scatter.extend(lane.iter().map(|&j|(i*LANES+j) as i64));pair_angles.extend(lane.iter().map(|&j|(i*LANES+j) as i64));
            let den=n.saturating_sub(1).max(1) as f64;let pos=2.*center as f64/den-1.;
            rel.extend(region.iter().map(|&j|2.*j as f64/den-1.-pos));steps.extend(std::iter::repeat_n(step,samples));
            let leading=(packet.pair_offset%LANES as u64) as usize;
            let frames=leading.checked_add(n).and_then(|v|v.checked_add(LANES-1)).ok_or("physical frame extent overflow")?/LANES;
            let mask_len=frames.checked_mul(HARDWARE).ok_or("physical frame mask extent overflow")?;
            let mut mask=vec![0i64;mask_len];for &j in &region{let ix=(leading+j)*2;mask[ix]=1;mask[ix+1]=1;}
            let boundary=if hi==n-1{request_boundary}else{None};
            rows.push((region,samples,global_pairs,lane,versions,ph,step,pos,frames,mask,boundary,duration));
        }
        let values=Tensor::cat(&selected,0);let total=values.size()[0];
        let lane_ix=Tensor::from_slice(&scatter).to_device(dev);
        let phi=Tensor::cat(&angles,0).index_select(0,&Tensor::from_slice(&pair_angles).to_device(dev));
        let axis=Tensor::stack(&[phi.cos(),phi.sin()],1);
        let projected=(&values*&axis).sum_dim_intlist(&[1i64][..],true,kind)*axis;
        let phase_mask=Tensor::from_slice(&phase_masks).to_device(dev).to_kind(Kind::Bool).reshape([-1,1]);
        let pairs=projected.where_self(&phase_mask,&values);
        let step=Tensor::from_slice(&steps).to_device(dev).to_kind(kind).reshape([-1,1]);let positive=step.gt(0.);
        let safe=step.where_self(&positive,&Tensor::ones_like(&step));
        let measured=((&pairs/&safe).round()*&safe).where_self(&positive,&pairs);
        let relative=Tensor::from_slice(&rel).to_device(dev).to_kind(kind).reshape([-1,1]);
        let lanes=(requests.len()*LANES) as i64;let zeros=Tensor::zeros([lanes,2],(kind,dev));
        let count=Tensor::zeros([lanes],(kind,dev)).index_add(0,&lane_ix,&Tensor::ones([total],(kind,dev))).clamp_min(1.).reshape([-1,1]);
        let mean=(zeros.index_add(0,&lane_ix,&measured)/&count).reshape([-1,HARDWARE as i64]);
        let moment=(zeros.index_add(0,&lane_ix,&(&measured*relative))/count).reshape([-1,HARDWARE as i64]);
        phase_checks.extend([measured.isfinite().all(),mean.isfinite().all(),moment.isfinite().all()]);
        if Tensor::stack(&phase_checks,0).all().int64_value(&[])==0{return Err("nonfinite actual batch acquisition".into())}
        let pos=Tensor::from_slice(&rows.iter().map(|r|r.7).collect::<Vec<_>>()).to_kind(kind).to_device(dev).reshape([-1,1]);
        let mut off=0;let mut out=Vec::with_capacity(rows.len());
        for (i,(region,samples,global_pairs,lane,versions,ph,step,_,frames,mask,boundary,duration)) in rows.into_iter().enumerate(){
            let count=samples as i64;let actual=PairMeasurements{frames:global_pairs.iter().map(|&j|j/LANES as u64).collect(),lanes:lane,global_pairs,local_pairs:region.clone(),versions,values:measured.narrow(0,off,count).copy(),phase:ph.as_ref().map(|_|phi.narrow(0,off,count)),valid:Tensor::ones([count,2],(Kind::Bool,dev)),precision:step};
            let channel_valid=Tensor::from_slice(&mask).to_device(dev).to_kind(Kind::Bool).reshape([1,frames as i64,HARDWARE as i64]);
            out.push(Measurement{pairs:actual,mean:mean.narrow(0,i as i64,1),ordered_moment:moment.narrow(0,i as i64,1),position:pos.narrow(0,i as i64,1),region,channel_valid,samples,precision:step,sample_cost:samples as f64/(1.+4.*step),duration,terminal_boundary:boundary,quantization_bound:step*0.5,phase:ph});
            off+=count;
        }Ok(out)
    }
    pub fn acquire(&self,center:usize,radius:usize,precision:f64,phase:Option<&Tensor>,duration:f64)->Result<Measurement,String>{
        let p=Tensor::from(precision).to_device(self.carrier.device()).to_kind(self.carrier.kind());
        self.acquire_tensor(center,radius,&p,phase,duration)
    }
    pub fn acquire_tensor(&self,center:usize,radius:usize,precision:&Tensor,phase:Option<&Tensor>,duration:f64)->Result<Measurement,String>{
        if !duration.is_finite()||duration<=0.{return Err("zero/nonfinite physical time: no acquired measurement".into());}
        let n=self.pair_count();
        if center>=n{return Err("observation outside arrived physical extent".into());}
        if precision.numel()!=1||precision.device()!=self.carrier.device()||precision.kind()!=self.carrier.kind(){
            return Err("invalid physical precision".into());
        }
        let precision=precision.reshape([]);
        let step=precision.double_value(&[]);
        if step<0.||!step.is_finite(){return Err("invalid physical precision".into());}
        // Gather only actual selected pair indices. No vectorized transform
        // of unselected source data, no full-content summary to policy.
        let lo=center.saturating_sub(radius);
        let hi=center.saturating_add(radius).min(n-1);
        let region:Vec<usize>=(lo..=hi).collect();
        let ids:Vec<i64>=region.iter().map(|&j|j as i64).collect();
        let lane:Vec<i64>=region.iter().map(|&j|((self.pair_offset+j as u64)%LANES as u64) as i64).collect();
        let kind=self.carrier.kind();let dev=self.carrier.device();
        let idx=Tensor::from_slice(&ids).to_device(dev);
        let lanes=Tensor::from_slice(&lane).to_device(dev);
        let mut pairs=self.carrier.index_select(0,&idx);
        let phase_copy=if let Some(ph)=phase{
            if ph.numel()!=LANES||ph.device()!=dev||ph.kind()!=kind||!finite(ph){
                return Err("invalid physical observation angle".into());
            }
            let angle=ph.reshape([LANES as i64]).index_select(0,&lanes);
            let axis=Tensor::stack(&[angle.cos(),angle.sin()],1);
            pairs=(&pairs*&axis).sum_dim_intlist(&[1i64][..],true,kind)*axis;
            Some(ph.copy())
        }else{None};
        // Actual finite quantization; unlike old STE this retains the real
        // piecewise law. Positive precision gives a discrete read; true
        // policy credit, rather than a fictitious round gradient, trains it.
        let measured=if step>0.{(&pairs/&precision).round()*&precision}else{pairs};
        if !finite(&measured){return Err("requested quantization is not representable by the device".into());}
        let den=(n.saturating_sub(1)).max(1) as f64;
        let pos=2.*center as f64/den-1.;
        let relative:Vec<f64>=region.iter().map(|&j|2.*j as f64/den-1.-pos).collect();
        let relative=Tensor::from_slice(&relative).to_device(dev).to_kind(kind).reshape([-1,1]);
        let zeros=Tensor::zeros([LANES as i64,2],(kind,dev));
        let count=Tensor::zeros([LANES as i64],(kind,dev)).index_add(0,&lanes,&Tensor::ones([region.len() as i64],(kind,dev))).clamp_min(1.).reshape([-1,1]);
        let mean=(zeros.index_add(0,&lanes,&measured)/&count).reshape([1,HARDWARE as i64]);
        let moment=(zeros.index_add(0,&lanes,&(&measured*relative))/count).reshape([1,HARDWARE as i64]);
        let leading=(self.pair_offset%LANES as u64) as usize;
        let frames=(leading+n+LANES-1)/LANES;
        let mut mask=vec![0i64;frames*HARDWARE];
        for &j in &region{let ix=(leading+j)*2;mask[ix]=1;mask[ix+1]=1;}
        let channel_valid=Tensor::from_slice(&mask).to_device(dev).to_kind(Kind::Bool).reshape([1,frames as i64,HARDWARE as i64]);
        if !finite(&mean)||!finite(&moment){return Err("finite device measurement overflow".into());}
        let samples=region.len();
        let sample_cost=samples as f64/(1.+4.*step);
        let terminal_boundary=if hi==n-1{self.terminal}else{None};
        let global_pairs:Vec<u64>=region.iter().map(|&j|self.pair_offset+j as u64).collect();
        let versions=region.iter().map(|&j|self.blocks.iter().find(|(first,count,_)|j>=*first&&j-*first<*count).map(|x|x.2).ok_or("actual pair has no arrived block")).collect::<Result<Vec<_>,_>>()?;
        let actual=PairMeasurements{frames:global_pairs.iter().map(|&j|j/LANES as u64).collect(),lanes:lane.iter().map(|&x|x as usize).collect(),global_pairs,local_pairs:region.clone(),versions,values:measured.copy(),phase:phase_copy.as_ref().map(|p|p.reshape([LANES as i64]).index_select(0,&lanes)),valid:Tensor::ones([samples as i64,2],(Kind::Bool,dev)),precision:step};
        Ok(Measurement{pairs:actual,mean,ordered_moment:moment,position:Tensor::from(pos).to_kind(kind).to_device(dev).reshape([1,1]),region,channel_valid,samples,precision:step,sample_cost,duration,terminal_boundary,quantization_bound:step*0.5,phase:phase_copy})
    }
}

/// Mechanical incremental UTF-8 output. A complete reversible physical
/// block can end in a legal partial Unicode sequence. The old sent prefix
/// never changes; pending tail is only decoder state, not semantic memory.
#[derive(Default)]
pub struct Utf8Port{
    tail:Vec<u8>,
    next_pair:Option<u64>,
    failed:bool,
}
impl Utf8Port{
    pub(crate) fn snapshot(&self)->Self{Self{tail:self.tail.clone(),next_pair:self.next_pair,failed:self.failed}}
    pub fn new()->Self{Self::default()}
    pub fn accept(&mut self,codec:&PhysicalCodec,block:&PhysicalBlock)->Result<String,String>{
        if self.failed{return Err("physical output stream previously failed; explicit reset required".into());}
        let result=self.accept_inner(codec,block,None);
        if result.is_err(){self.failed=true;}
        result
    }
    /// Actual receiver evaluation with the very same transport law. Supplies
    /// geometry even if UTF8 subsequently fails; no second decode or override.
    pub fn accept_diagnostic(&mut self,codec:&PhysicalCodec,block:&PhysicalBlock)->(Result<String,String>,Option<PortGeometry>){
        if self.failed{return (Err("physical output stream previously failed; explicit reset required".into()),None);}
        let mut geometry=None;let result=self.accept_inner(codec,block,Some(&mut geometry));if result.is_err(){self.failed=true;}(result,geometry)
    }
    fn accept_inner(&mut self,codec:&PhysicalCodec,block:&PhysicalBlock,report:Option<&mut Option<PortGeometry>>)->Result<String,String>{
        if let Some(expected)=self.next_pair{
            if block.pair_offset!=expected{return Err("noncontiguous confirmed port block".into());}
        }
        let raw=codec.decode_inner(block,report)?;
        self.consume_decoded(raw,block)
    }
    pub(crate) fn predecode_error(&self,block:&PhysicalBlock)->Option<String>{
        if self.failed{Some("physical output stream previously failed; explicit reset required".into())}
        else if self.next_pair.is_some_and(|expected|block.pair_offset!=expected){Some("noncontiguous confirmed port block".into())}else{None}
    }
    pub(crate) fn accept_decoded_ack(&mut self,block:&PhysicalBlock,raw:Result<RawSource,String>)->Result<String,String>{
        if self.failed{return Err("physical output stream previously failed; explicit reset required".into());}
        let result=if self.next_pair.is_some_and(|expected|block.pair_offset!=expected){Err("noncontiguous confirmed port block".into())}else{raw.and_then(|r|self.consume_decoded(r,block))};
        if result.is_err(){self.failed=true;}result
    }
    fn consume_decoded(&mut self,raw:RawSource,block:&PhysicalBlock)->Result<String,String>{
        if raw.format!=SourceFormat::Utf8{return Err("non-UTF8 block on UTF8 port".into());}
        let mut all=self.tail.clone();all.extend_from_slice(&raw.data);
        let (prefix,tail)=match std::str::from_utf8(&all){
            Ok(s)=>(s.to_owned(),Vec::new()),
            Err(e) if e.error_len().is_none()=>{
                let offset=e.valid_up_to();
                (std::str::from_utf8(&all[..offset]).map_err(|e|e.to_string())?.to_owned(),all[offset..].to_vec())
            }
            Err(e)=>return Err(format!("invalid physical UTF8 stream: {e}")),
        };
        self.next_pair=Some(block.pair_offset.checked_add(block.pair_count() as u64).ok_or("port offset overflow")?);
        self.tail=tail;
        Ok(prefix)
    }
    pub fn finish(&self)->Result<(),String>{
        if self.failed{Err("invalid physical stream at stop".into())}else if self.tail.is_empty(){Ok(())}else{Err("incomplete UTF8 tail at physical stop".into())}
    }
}


#[cfg(test)]
mod tests{
    use super::*;
    fn vec64(t:&Tensor)->Vec<f64>{Vec::<f64>::try_from(&t.reshape([-1]).to_kind(Kind::Double).to_device(Device::Cpu)).unwrap()}
    fn close(a:&[f64],b:&[f64],tol:f64){assert_eq!(a.len(),b.len());for (&x,&y) in a.iter().zip(b){assert!((x-y).abs()<=tol,"{x} != {y}");}}
    fn non_identity(m:usize,n:usize,kind:Kind)->PhysicalCodec{
        let t=|s:&[f64]|Tensor::from_slice(s).to_kind(kind);
        PhysicalCodec::new(m,n,17,
            t(&[0.33,-0.45,0.7,0.11,0.28,0.09,-0.37,0.52,-0.11,0.71,0.22,-0.3]).reshape([2,6]),
            t(&[1.2,-0.8,0.45,0.31,-0.8,0.7,-0.3,0.11]).reshape([2,4]),
            t(&[0.29,-0.45,0.7,0.12]),t(&[2.1]).reshape([])).unwrap()
    }
    // Independent frozen fixture from v28 physical_relation_codec.py +
    // PackedPhysicalObservationPacket with m=3,N=7, 21 actual source bits.
    // Captured before this implementation; no parameter updates.
    #[test]
    fn old_28_float_carrier_and_observation_fixture(){
        let codec=non_identity(3,7,Kind::Float);
        let source=RawSource::bits(vec![0xa0,0x7f,0xa8],21).unwrap();
        let z=source_pack(&source,3).unwrap();
        assert_eq!(z,vec![5,0,0,7,7,6,5,0]);
        assert_eq!(codec.lift(&z,false).unwrap(),vec![5,0,0,1,6,7,6,0]);
        let block=codec.encode(&source,0).unwrap();
        close(&vec64(&block.carrier),&[
            0.6954622268676758,-0.12361253052949905,
            -0.29533132910728455,-0.7411935925483704,
            0.2849316895008087,0.7452532649040222,
            0.48614999651908875,-0.6326505541801453],2e-6);
        assert_eq!(codec.decode(&block).unwrap(),source);
        let packet=PhysicalPacket::new(block).unwrap();
        let phase=Tensor::full([1,24],0.381,(Kind::Float,Device::Cpu));
        let m=packet.acquire(1,1,0.125,Some(&phase),1.).unwrap();
        close(&vec64(&m.mean)[..8],&[0.5,0.25,-0.5,-0.25,0.5,0.25,0.,0.],1e-7);
        close(&vec64(&m.ordered_moment)[..8],&[-1./3.,-1./6.,0.,0.,1./3.,1./6.,0.,0.],2e-7);
        assert!((m.sample_cost-2.).abs()<1e-12);
        assert_eq!(m.region,vec![0,1,2]);
    }
    #[test]
    fn arbitrary_groups_support_tail_and_noise(){
        let raw=vec![0,255,128,77,21,64,4,7,240,0,23,77,55,91,43,12,255,11,50,0,0,0,9];
        for m in 1..=4{
            for n in [2,3,7,48,97]{
                let c=non_identity(m,n,Kind::Double);
                for nbits in [0,1,7,8,9,15,18,21,37,127,raw.len()*8]{
                    let mut bytes=raw[..(nbits+7)/8].to_vec();
                    if nbits%8!=0{let last=bytes.last_mut().unwrap();*last&=0xff<<(8-nbits%8);}
                    let src=RawSource::bits(bytes,nbits).unwrap();
                    let b=c.encode(&src,123).unwrap();
                    assert_eq!(b.pair_count()*2,physical_bit_length(nbits,m).unwrap());
                    assert_eq!(c.decode(&b).unwrap(),src);
                    if b.pair_count()>0{
                        // Norm stays strictly within the quantitative v28
                        // inverse-grid margin, so the exact source recovers.
                        let eps=c.amplitude().double_value(&[])/(c.q()-1) as f64/8.;
                        let noisy=PhysicalBlock::new(&b.carrier+eps,b.format.clone(),b.nbits,b.pair_offset,b.version).unwrap();
                        assert_eq!(c.decode(&noisy).unwrap(),src);
                        let (packed,mask)=b.packed();
                        assert_eq!(mask.to_kind(Kind::Int64).sum(Kind::Int64).int64_value(&[]),b.pair_count() as i64*2);
                        assert_eq!(packed.size(),mask.size());
                    }
                }
            }
        }
    }
    #[test]
    fn selected_region_invariant_and_true_gradient(){
        let dev=(Kind::Double,Device::Cpu);
        let data=Tensor::arange(100,dev).reshape([50,2])/100.;
        let data=data.set_requires_grad(true);
        let original=PhysicalBlock::new(data.shallow_clone(),SourceFormat::Bits,200,0,1).unwrap();
        let packet=PhysicalPacket::new(original).unwrap();
        let phase=Tensor::full([24],0.41,dev).set_requires_grad(true);
        let m=packet.acquire(24,1,0.,Some(&phase),0.2).unwrap();
        assert_eq!(m.region,vec![23,24,25]);assert_eq!(m.channel_valid.size(),[1,3,48]);
        m.mean.sum(Kind::Double).backward();
        let g=vec64(&data.grad());
        for j in 0..50{
            if !(23..=25).contains(&j){assert_eq!(g[2*j],0.);assert_eq!(g[2*j+1],0.);}
        }
        assert!(g[46..52].iter().any(|&x|x!=0.));
        assert!(phase.grad().abs().sum(Kind::Double).double_value(&[])>0.);
        let altered=data.detach().copy();
        let _=altered.narrow(0,0,23).fill_(0.91);
        let _=altered.narrow(0,26,24).fill_(-0.91);
        let changed=PhysicalPacket::new(PhysicalBlock::new(altered,SourceFormat::Bits,200,0,1).unwrap()).unwrap();
        let other=changed.acquire(24,1,0.,Some(&phase),0.2).unwrap();
        close(&vec64(&m.mean),&vec64(&other.mean),0.);
        close(&vec64(&m.ordered_moment),&vec64(&other.ordered_moment),0.);
        assert!(packet.acquire(24,1,0.,Some(&phase),0.).is_err());
        assert!(packet.acquire(50,1,0.,None,1.).is_err());
        // No straight-through approximation: actual finite grid provides a
        // zero local phase derivative away from thresholds.
        let phase2=Tensor::full([24],0.41,dev).set_requires_grad(true);
        let detached=PhysicalPacket::new(PhysicalBlock::new(data.detach().copy(),SourceFormat::Bits,200,0,1).unwrap()).unwrap();
        let q=detached.acquire(24,1,0.125,Some(&phase2),1.).unwrap();
        q.mean.sum(Kind::Double).backward();
        assert_eq!(phase2.grad().abs().sum(Kind::Double).double_value(&[]),0.);
    }
    #[test]
    fn real_carrier_gradient_and_deep_version_snapshot(){
        let mut c=non_identity(2,7,Kind::Double);
        c.eta_c=c.eta_c.set_requires_grad(true);
        c.eta_amplitude=c.eta_amplitude.set_requires_grad(true);
        let source=RawSource::text("甲 A");
        let block=c.encode(&source,0).unwrap();
        block.carrier.sum(Kind::Double).backward();
        assert!(c.eta_c.grad().abs().sum(Kind::Double).double_value(&[])>0.);
        assert!(c.eta_amplitude.grad().abs().sum(Kind::Double).double_value(&[])>0.);
        let old=c.snapshot();
        let committed=block.snapshot();
        let before=vec64(&committed.carrier);
        tch::no_grad(||{let _=c.eta_c.fill_(1.2);let _=c.eta_amplitude.fill_(-1.);});
        c.version+=1;
        assert!(c.decode(&committed).is_err());
        assert_eq!(old.decode(&committed).unwrap(),source);
        close(&vec64(&committed.carrier),&before,0.);
    }
    #[test]
    fn stream_has_mechanical_utf8_tail_and_no_backwrite(){
        let c=non_identity(2,7,Kind::Double);
        let all="A🐱乙".as_bytes();
        let a=c.encode(&RawSource::utf8_chunk(all[..3].to_vec()),0).unwrap().snapshot();
        let b=c.encode(&RawSource::utf8_chunk(all[3..].to_vec()),a.pair_count() as u64).unwrap().snapshot();
        let a0=vec64(&a.carrier);
        let changed=c.encode(&RawSource::text("later"),a.pair_count() as u64).unwrap();
        close(&vec64(&a.carrier),&a0,0.);
        assert_ne!(vec64(&changed.carrier),vec64(&b.carrier));
        let mut port=Utf8Port::new();
        assert_eq!(port.accept(&c,&a).unwrap(),"A");
        assert!(port.finish().is_err());
        assert_eq!(port.accept(&c,&b).unwrap(),"🐱乙");
        assert!(port.finish().is_ok());
        assert!(port.accept(&c,&a).is_err()); // actual committed prefix not repeated
        let mut recv=PhysicalPacket::new(a.snapshot()).unwrap();
        let first=recv.acquire(0,0,0.,None,1.).unwrap();
        recv.append(changed).unwrap();
        let again=recv.acquire(0,0,0.,None,1.).unwrap();
        close(&vec64(&first.mean),&vec64(&again.mean),0.);
    }
    #[test]
    fn real_source_tensor_and_invalid_port_are_not_synthesized(){
        let c=non_identity(3,7,Kind::Double);
        let src=RawSource::tensor([1.5f32.to_le_bytes(),(-3.25f32).to_le_bytes()].concat(),"float32".into(),vec![2]).unwrap();
        let b=c.encode(&src,0).unwrap();
        assert_eq!(c.decode(&b).unwrap(),src);
        assert!(RawSource::tensor(f32::NAN.to_le_bytes().to_vec(),"float32".into(),vec![1]).is_err());
        assert!(RawSource::bits(vec![0xff],3).is_err());
        let invalid=c.encode(&RawSource::utf8_chunk(vec![0xff]),0).unwrap();
        let mut port=Utf8Port::new();assert!(port.accept(&c,&invalid).is_err());
        let later=c.encode(&RawSource::text("ok"),invalid.pair_count() as u64).unwrap();assert!(port.accept(&c,&later).is_err());assert!(port.finish().is_err());
        let wrong=PhysicalBlock::new(Tensor::zeros([1,2],(Kind::Double,Device::Cpu)),SourceFormat::Bits,123,0,c.version).unwrap();
        assert!(c.decode(&wrong).is_err());
    }

    #[test]
    fn discrete_memory_completion_delay_is_not_fake_exposure(){
        let c=non_identity(2,7,Kind::Double);
        let a=c.encode(&RawSource::text("甲 A"),0).unwrap();
        let p=PhysicalPacket::new_ended(a).unwrap();
        let phase=Tensor::full([1,24],0.381,(Kind::Double,Device::Cpu));
        let fast=p.acquire(1,1,0.125,Some(&phase),1e-12).unwrap();
        let slow=p.acquire(1,1,0.125,Some(&phase),2.5).unwrap();
        close(&vec64(&fast.mean),&vec64(&slow.mean),0.);
        close(&vec64(&fast.ordered_moment),&vec64(&slow.ordered_moment),0.);
        assert_eq!(fast.samples,3);
        assert_eq!(slow.samples,3);
        assert_eq!(fast.region,slow.region);
        assert_eq!(fast.precision,0.125);
        assert_eq!(fast.quantization_bound,0.0625);
        assert_eq!(fast.sample_cost,slow.sample_cost);
        assert_eq!(fast.duration,1e-12);
        assert_eq!(slow.duration,2.5);
        assert_eq!(fast.terminal_boundary,None);
        let tail=p.acquire(p.pair_count()-1,0,0.,None,1e-10).unwrap();
        assert_eq!(tail.samples,1);
        assert_eq!(tail.terminal_boundary,p.available_boundary());
        assert_eq!(tail.precision,0.);
        assert!(p.acquire(1,1,0.125,Some(&phase),0.).is_err());
    }
    #[test]
    fn batch_clipped_request_does_not_acquire_later_arrival_or_same_extent_eof(){
        let c=non_identity(3,7,Kind::Double);
        let a=c.encode(&RawSource::bits(vec![0xe0],3).unwrap(),41).unwrap();
        let n=a.pair_count();let mut p=PhysicalPacket::new(a).unwrap();
        let old=PhysicalPacket::acquire_batch(&[(&p,n-1,n,0.125,None,0.25)]).unwrap().remove(0);
        let before=p.available_boundary();assert_eq!(before,None);
        let b=c.encode(&RawSource::bits(vec![0xf0],4).unwrap(),41+n as u64).unwrap();
        p.append(b).unwrap();let current=p.pair_count();assert!(current>n);
        let end=p.mark_end().unwrap();
        let rows=PhysicalPacket::acquire_batch_clipped(&[
            (&p,n-1,n,0.125,None,0.25,n,before),
            (&p,current-1,0,0.,None,0.25,current,None),
            (&p,current-1,0,0.,None,0.25,current,Some(end)),
        ]).unwrap();
        let clipped=&rows[0];
        assert_eq!(clipped.region,old.region);assert_eq!(clipped.pairs.global_pairs,old.pairs.global_pairs);
        assert_eq!(clipped.pairs.versions,old.pairs.versions);
        assert!(clipped.pairs.values.equal(&old.pairs.values));
        assert!(clipped.mean.equal(&old.mean));assert!(clipped.ordered_moment.equal(&old.ordered_moment));
        assert!(clipped.position.equal(&old.position));assert!(clipped.channel_valid.equal(&old.channel_valid));
        assert_eq!(clipped.samples,old.samples);assert_eq!(clipped.sample_cost,old.sample_cost);
        assert_eq!(clipped.terminal_boundary,None);assert_eq!(rows[1].terminal_boundary,None);assert_eq!(rows[2].terminal_boundary,Some(end));
        assert!(PhysicalPacket::acquire_batch_clipped(&[(&p,n-1,0,0.,None,0.25,n,Some(end))]).is_err());
    }
    #[test]
    fn eof_is_actual_declared_end_not_current_arrived_tail(){
        let c=non_identity(3,7,Kind::Double);
        let a=c.encode(&RawSource::bits(vec![0xe0],3).unwrap(),41).unwrap();
        let a_count=a.pair_count();
        let mut p=PhysicalPacket::new(a).unwrap();
        assert_eq!(p.available_boundary(),None);
        let acquired=p.acquire(a_count-1,0,0.,None,0.000001).unwrap();
        assert_eq!(acquired.terminal_boundary,None);
        let b=c.encode(&RawSource::bits(vec![0xf0],4).unwrap(),41+a_count as u64).unwrap();
        let b_count=b.pair_count();
        p.append(b).unwrap();
        assert_eq!(p.available_boundary(),None);
        let end=p.mark_end().unwrap();
        assert_eq!(end,PhysicalBoundary{end_pair:41+(a_count+b_count) as u64,nbits:7,version:c.version});
        assert_eq!(p.available_boundary(),Some(end));
        // Knowing a complete source is available is not reading its terminal
        // boundary. Re-observe the old arrived tail, now an interior pair.
        assert_eq!(p.acquire(a_count-1,0,0.,None,0.25).unwrap().terminal_boundary,None);
        assert_eq!(p.acquire(p.pair_count()-1,0,0.,None,0.25).unwrap().terminal_boundary,Some(end));
        let late=c.encode(&RawSource::bits(vec![0x80],1).unwrap(),end.end_pair).unwrap();
        assert!(p.append(late).is_err());
        // A truly ended empty physical source has an EOF event but no
        // fabricated pair to acquire (the caller must actually observe EOF).
        let empty=c.encode(&RawSource::text(""),7).unwrap();
        let empty=PhysicalPacket::new_ended(empty).unwrap();
        assert_eq!(empty.pair_count(),0);
        assert_eq!(empty.available_boundary().unwrap().end_pair,7);
        assert!(empty.acquire(0,0,0.,None,1.).is_err());
    }


    fn counterexample_codec()->PhysicalCodec{
        let c=PhysicalCodec::identity(2,48,Device::Cpu,Kind::Double).unwrap();
        let p=(0.375/GAMMA-0.25)/0.75;
        PhysicalCodec::new(2,48,19,c.eta_d,c.eta_cross,c.eta_c,Tensor::from((p/(1.-p)).ln())).unwrap()
    }
    fn legal_carrier(c:&PhysicalCodec,x:&[i64])->PhysicalBlock{
        let raw=source_unpack(&c.lift(x,true).unwrap(),x.len()*c.m,c.m,SourceFormat::Bits).unwrap();
        let b=c.encode(&raw,0).unwrap();
        assert_eq!(c.decode(&b).unwrap(),raw);
        b
    }
    #[test]
    fn actual_legal_three_and_five_frame_measurement_counterexamples(){
        let c=counterexample_codec();
        let angle=Tensor::zeros([24],(Kind::Double,Device::Cpu));
        let make=|seq:&[i64]|{
            let mut z=vec![1i64;seq.len()*48];
            for (f,v) in seq.iter().enumerate(){z[48*f]=*v;}
            let p=PhysicalPacket::new_ended(legal_carrier(&c,&z)).unwrap();
            p.acquire(0,p.pair_count(),0.125,Some(&angle),1.).unwrap()
        };
        let a=make(&[1,2,1]);let b=make(&[2,0,2]);
        close(&vec64(&a.mean),&vec64(&b.mean),1e-14);
        close(&vec64(&a.ordered_moment),&vec64(&b.ordered_moment),1e-14);
        let diff=&b.pairs.values-&a.pairs.values;
        assert!((diff.square().sum(Kind::Double).double_value(&[])-3./8.).abs()<1e-14);
        assert_eq!(a.pairs.global_pairs,(0..72u64).collect::<Vec<_>>());
        let selected=a.pairs.select(&[0,24,48]).unwrap();
        assert_eq!(selected.frames,vec![0,1,2]);assert_eq!(selected.lanes,vec![0,0,0]);
        assert_eq!(selected.versions,vec![19;3]);assert!(a.pairs.select(&[72]).is_err());
        let a=make(&[0,0,1,2,0]);let b=make(&[1,2,0,0,1]);
        let diff=&b.pairs.values-&a.pairs.values;
        assert!((diff.square().sum(Kind::Double).double_value(&[])-11./16.).abs()<1e-14);
        let d=(5f64.sqrt()-1.)/2.;
        let x=vec64(&diff);let mut acc=0.;let mut moment=0.;
        for f in 0..5{acc+=d.powi(4-f as i32)*x[48*f];moment+=(f as f64)*d.powi(4-f as i32)*x[48*f];}
        assert!(acc.abs()<1e-14);assert!(moment.abs()<1e-14);
    }
    #[test]
    fn finite_lattice_single_angle_margin_and_axis_collision(){
        let c=counterexample_codec();
        let dmin=2.*c.amplitude().double_value(&[])/(3.*17f64.sqrt());
        let delta=dmin/4.;
        let phi=4f64.atan();
        let ph=Tensor::full([24],phi,(Kind::Double,Device::Cpu));
        let axis=Tensor::zeros([24],(Kind::Double,Device::Cpu));
        let mut seen=Vec::<Vec<f64>>::new();
        let mut axis_seen=Vec::<Vec<f64>>::new();
        for x in 0..4{for y in 0..4{
            let p=PhysicalPacket::new_ended(legal_carrier(&c,&[x,y])).unwrap();
            let m=p.acquire(0,0,delta,Some(&ph),1.).unwrap();
            let a=p.acquire(0,0,delta,Some(&axis),1.).unwrap();
            let v=vec64(&m.pairs.values);assert!(!seen.contains(&v));seen.push(v);
            let v=vec64(&a.pairs.values);if !axis_seen.contains(&v){axis_seen.push(v);}
            assert_eq!(m.pairs.phase.as_ref().unwrap().size(),[1]);
        }}
        assert_eq!(seen.len(),16);assert_eq!(axis_seen.len(),4);
    }


    #[test]
    fn whole_block_inverse_is_not_prefix_inverse(){
        let c=non_identity(2,7,Kind::Double);
        let source=RawSource::text("真实完整块");
        let block=c.encode(&source,0).unwrap();
        let partial=PhysicalBlock::new(block.carrier.narrow(0,0,1),block.format.clone(),block.nbits,block.pair_offset,block.version).unwrap();
        assert!(c.decode(&partial).is_err());
        assert_eq!(c.decode(&block).unwrap(),source);
        // Construct two full post-lifting lattice blocks with equal first pair
        // but different later neighbor. A nontrivial shared lifting makes
        // their first pre-lifting groups ambiguous from that common prefix.
        let base=PhysicalCodec::identity(2,8,Device::Cpu,Kind::Double).unwrap();
        let coeff=Tensor::from_slice(&[0.,0.,1.5,0.,0.,0.,0.,0.,0.,0.,0.,0.]).reshape([2,6]);
        let c=PhysicalCodec::new(2,8,20,coeff,base.eta_cross,base.eta_c,base.eta_amplitude).unwrap();
        let za=vec![1,1,1,1];let zb=vec![1,1,3,1];
        let ra=c.lift(&za,true).unwrap();let rb=c.lift(&zb,true).unwrap();
        assert_ne!(ra[1],rb[1]);
        let a=legal_carrier(&c,&za);let b=legal_carrier(&c,&zb);
        close(&vec64(&a.carrier.narrow(0,0,1)),&vec64(&b.carrier.narrow(0,0,1)),0.);
        assert_ne!(c.decode(&a).unwrap(),c.decode(&b).unwrap());
    }

}
