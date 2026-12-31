use std::collections::BTreeMap;
use tch::{Kind,Tensor};
use crate::physical::{PhysicalCodec,Measurement};

pub type FieldResult<T> = Result<T,String>;
pub struct Model {pub parameters:BTreeMap<String,Tensor>,pub residual_strength:f64,pub operator_version:u64}
pub struct ControlLatents { pub extent:Tensor,pub resolution:Tensor,pub span:Tensor,pub phase:Tensor }
pub struct Control {pub mode:usize,pub center:usize,pub radius:usize,pub precision:f64,pub duration:f64,pub phase:Tensor,pub logp:Tensor,pub mode_logits:Tensor,pub latent:Option<ControlLatents>}
impl Control {
    pub fn snapshot(&self)->Self{
        Self{mode:self.mode,center:self.center,radius:self.radius,precision:self.precision,duration:self.duration,phase:self.phase.detach().copy(),logp:self.logp.detach().copy(),mode_logits:self.mode_logits.detach().copy(),latent:self.latent.as_ref().map(|l|ControlLatents{extent:l.extent.detach().copy(),resolution:l.resolution.detach().copy(),span:l.span.detach().copy(),phase:l.phase.detach().copy()})}
    }
}
pub struct ObservationUpdate {pub working:Tensor,pub persistent:Tensor,pub message:Tensor,pub write:bool,pub logp:Tensor,pub prediction:Tensor}
pub struct Intent {pub state:Tensor,pub world:Tensor,pub goal:Tensor,pub participant:Tensor,pub duration:f64}
pub struct Drive {pub wave:Tensor,pub length:usize,pub ended:bool,pub nbits:usize,pub logp:Tensor,pub pair_offset:usize,pub raw:Option<Tensor>,pub slots:usize}
impl Drive { pub fn snapshot(&self)->Self{Self{wave:self.wave.detach().copy(),length:self.length,ended:self.ended,nbits:self.nbits,logp:self.logp.detach().copy(),pair_offset:self.pair_offset,raw:self.raw.as_ref().map(|t|t.detach().copy()),slots:self.slots}} }
pub struct Forecast {pub natural:Tensor,pub acted:Tensor,pub natural_risk:Tensor,pub action_risk:Tensor,pub natural_external:Tensor,pub external_prediction:Tensor}
fn sum_last(t:&Tensor)->Tensor{t.sum_dim_intlist(&[-1i64][..],true,t.kind())}
fn mv(x:&Tensor,b:&Tensor)->Tensor{x.matmul(&b.unsqueeze(-1)).squeeze_dim(-1)}
fn outer(a:&Tensor,b:&Tensor)->Tensor{a.unsqueeze(-1)*b.unsqueeze(-2)}
fn unit(x:&Tensor)->Tensor{
    let m=x.abs().amax([-1],true);let safe=m.where_self(&m.gt(0.),&Tensor::ones_like(&m));
    let z=x/safe;let n2=sum_last(&z.square());let safe_n=n2.where_self(&n2.gt(0.),&Tensor::ones_like(&n2)).sqrt();z/safe_n
}
fn finite(x:&Tensor)->bool{x.isfinite().all().int64_value(&[])!=0}
fn boolean(x:&Tensor)->bool{x.int64_value(&[])!=0}
fn scalar(x:&Tensor)->f64{x.double_value(&[])}
fn zero(h:&Tensor,shape:&[i64])->Tensor{Tensor::zeros(shape,(h.kind(),h.device()))}
fn ein(q:&str,xs:&[&Tensor])->Tensor{Tensor::einsum(q,xs,None::<&[i64]>)}
fn linear(x:&Tensor,w:&Tensor,b:Option<&Tensor>)->Tensor{
    let y=x.matmul(&w.transpose(-1,-2));if let Some(v)=b {y+v}else{y}
}
fn fnorm(a:&Tensor)->Tensor{a.square().sum_dim_intlist(&[-1i64,-2][..],true,a.kind()).clamp_min(1e-30).sqrt()}
pub fn in_domain(x:&Tensor)->bool{
    if !finite(x){return false}
    tch::no_grad(|| {
        let n=x.size()[x.dim()-1];
        let gram=Tensor::eye(n,(x.kind(),x.device()))-x.transpose(-1,-2).matmul(x);
        let (_,info)=gram.linalg_cholesky_ex(false,false);
        !boolean(&info.ne(0).any())
    })
}
fn bound_endpoint(q:&Tensor,d:&Tensor,radius2:&Tensor)->Tensor{
    let endpoint=q+d;let q2=sum_last(&q.square());let a=sum_last(&d.square());let b=sum_last(&(q*d));let c=(radius2-&q2).clamp_min(0.);
    let crossing=q2.lt_tensor(radius2).logical_and(&sum_last(&endpoint.square()).gt_tensor(radius2));
    let one=Tensor::ones_like(&a);
    let ac=a.where_self(&crossing,&one);let bc=b.where_self(&crossing,&one);let cc=c.where_self(&crossing,&one);
    let root=(&bc.square()+&ac*&cc).clamp_min(if q.kind()==Kind::Double{f64::MIN_POSITIVE}else{f32::MIN_POSITIVE as f64}).sqrt();
    let pos=crossing.logical_and(&bc.ge(0.));let neg=crossing.logical_and(&bc.lt(0.));
    let posden=(&root+&bc).where_self(&pos,&one);let negden=ac.where_self(&neg,&one);
    let ns=((&root-&bc)/negden).where_self(&neg,&one);
    let scale=(cc/posden).where_self(&pos,&ns).clamp(0.,1.);
    q+scale*d
}
pub fn rank_one_endpoint(x:&Tensor,target:&Tensor,b:&Tensor,rate:&Tensor,strength:f64)->FieldResult<Tensor>{
    if !in_domain(x){return Err("native initial matrix outside open J domain".into())}
    let out_kind=x.kind();
    let precision=sum_last(&mv(x,b).square()).gt(0.99).reshape([-1]);
    if x.size()[0]>1 && boolean(&precision.any())&&!boolean(&precision.all()){
        let hi=precision.nonzero().reshape([-1]);let lo=precision.logical_not().nonzero().reshape([-1]);
        let a=rank_one_endpoint(&x.index_select(0,&hi),&target.index_select(0,&hi),&b.index_select(0,&hi),&rate.index_select(0,&hi),strength)?;
        let z=rank_one_endpoint(&x.index_select(0,&lo),&target.index_select(0,&lo),&b.index_select(0,&lo),&rate.index_select(0,&lo),strength)?;
        return Ok(Tensor::zeros_like(x).index_copy(0,&hi,&a).index_copy(0,&lo,&z))
    }
    let use64=boolean(&precision.any());
    let x=if use64{x.to_kind(Kind::Double)}else{x.shallow_clone()};
    let target=target.to_kind(x.kind());let b=unit(&b.to_kind(x.kind()));let rate=rate.to_kind(x.kind());
    let q=mv(&x,&b);let mut residual=target-&q;
    if strength!=0.{
        let den=sum_last(&q.square())+sum_last(&residual.square());
        residual=&residual-strength*&q*sum_last(&(&q*&residual))/den.clamp_min(1e-30);
    }
    let disp=-(-rate.abs()).expm1()*residual;
    let q2=sum_last(&q.square());
    if boolean(&q2.ge(1.).any()){return Err("projection outside matrix ball".into())}
    let radius2=Tensor::full_like(&q2,1.-2e-5).maximum(&((&q2+1.)*0.5));
    let y=bound_endpoint(&q,&disp,&radius2);let y2=sum_last(&y.square());
    if boolean(&y2.ge(1.).any()){return Err("J endpoint outside mathematical ball".into())}
    let g0=(Tensor::ones_like(&q2)-q2).rsqrt();let g1=(Tensor::ones_like(&y2)-y2).rsqrt();
    let d=(&g1*&y-&g0*&q)/(&g1+&g0)*sum_last(&b.square()).gt(0.).to_kind(x.kind());
    let d2=sum_last(&d.square());
    if boolean(&d2.ge(1.).any()){return Err("J half-boost at precision boundary".into())}
    let v=mv(&x.transpose(-1,-2),&d);let k=(Tensor::ones_like(&d2)-&d2).reciprocal()*2.;
    let lambda=&g1/&g0;
    let coefficient=-&k*(&q+&y)/(1.+lambda);
    let orth=&v-sum_last(&(&q*&d))*&b;
    let yy=&x+outer(&(&y-&q),&b)+outer(&coefficient,&orth);
    let yy=yy.where_self(&sum_last(&b.square()).gt(0.).unsqueeze(-1),&x).to_kind(out_kind);
    if !in_domain(&yy){return Err("finite precision reached native J boundary".into())}
    Ok(yy)
}
pub fn conditional_rank_one_flow(x:&Tensor,g:&Tensor,r:&Tensor,span:&Tensor)->FieldResult<Tensor>{
    if !in_domain(x)||!finite(g)||!finite(r)||!finite(span)||boolean(&span.lt(0.).any()){return Err("invalid conditioned J flow".into())}
    let kind=x.kind();
    let q=mv(x,r);let v=mv(&x.transpose(-1,-2),g);
    let g2=sum_last(&g.square());let r2=sum_last(&r.square());let s2=span.square();
    let a2=&s2*&g2*&r2;
    let small=a2.lt(1e-4);let aa=a2.where_self(&small.logical_not(),&Tensor::ones_like(&a2)).sqrt();
    let e=(-&aa).exp();let sech=&e*2./(1.+e.square());
    let t_series:Tensor=1.-&a2/3.+a2.square()*(2./15.);
    let c_series:Tensor=0.5-&a2*(5./24.)+a2.square()*(61./720.);
    let t=span*(t_series.where_self(&small,&(&aa.tanh()/&aa)));
    let c=s2*(c_series.where_self(&small,&((Tensor::ones_like(&aa)-sech)/aa.square())));
    let gq=sum_last(&(g*&q));let den=1.+&t*&gq;
    let a=(g*(&t+2.*&c*&gq)-&q*&c*&g2)/&den;
    let b=-(g*&c*&r2+&q*&t)/&den;
    let y=x+outer(&a,r)+outer(&b,&v);
    if !finite(&y)||!in_domain(&y){
        let measure=|x:&Tensor|->f64{let x=x.to_kind(Kind::Double);let gram=Tensor::eye(x.size()[2],(x.kind(),x.device()))-x.transpose(-1,-2).matmul(&x);gram.linalg_eigvalsh("L").min().double_value(&[])};
        return Err(format!("conditioned J flow lost finite precision domain ({kind:?}); shape {:?}; start margin {:e}; result margin {:e}; span max {:e}; ||g|| max {:e}; ||r|| max {:e}; exponent max {:e}; denominator min {:e}",x.size(),measure(x),measure(&y),span.max().double_value(&[]),g2.sqrt().max().double_value(&[]),r2.sqrt().max().double_value(&[]),a2.sqrt().max().double_value(&[]),den.min().double_value(&[])))
    }
    Ok(y)
}
fn conditional_cross_rotation(pair:&Tensor,scale:&Tensor,strength:&Tensor)->FieldResult<Tensor>{
    let x=pair.select(1,0);let z=pair.select(1,1);
    let u=z.transpose(-1,-2).matmul(&x);
    let skew=(&u-u.transpose(-1,-2))*0.5;
    let mu=(u.square().sum_dim_intlist(&[-1i64,-2][..],true,u.kind())+1.).sqrt();
    let omega=strength*&skew/mu;
    let pulse=omega*scale.reshape([-1,1,1])*0.5;
    let eye=Tensor::eye(x.size()[2],(x.kind(),x.device()));
    let c=Tensor::linalg_solve(&(&eye-&pulse),&(&eye+&pulse),true);
    Ok(Tensor::stack(&[x.matmul(&c),z.matmul(&c.transpose(-1,-2))],1))
}
/// 1336 §4: exact admissible endpoint ellipsoid, single outer product.
/// Direction generated in f64, including the actual normalization, because
/// the algebra requires a true unit direction and near-boundary subtraction.
/// A float storage result must still be strictly admissible. No projection.
pub fn ellipsoid_write(x:&Tensor,raw:&Tensor,u:&Tensor,rate:&Tensor)->FieldResult<Tensor>{
    if !in_domain(x)||!finite(raw)||!finite(u)||!finite(rate)||boolean(&rate.lt(0.).any()){return Err("invalid actual ellipsoid relation write".into())}
    let kind=x.kind();let xx=x.to_kind(Kind::Double);let b=unit(&raw.to_kind(Kind::Double));let u=u.to_kind(Kind::Double);let rate=rate.to_kind(Kind::Double);
    let q=mv(&xx,&b);let z=&u-mv(&xx,&mv(&xx.transpose(-1,-2),&u))+&q*sum_last(&(&q*&u));
    let norm=sum_last(&(&u*&z));if boolean(&norm.lt(-1e-12).any()){return Err("ellipsoid positive metric lost precision".into())}
    let y=&z/(norm+1.).sqrt();let alpha=-(-rate).expm1();
    let next=(&xx+outer(&(&alpha*(&y-&q)),&b)).to_kind(kind);
    let next=next.where_self(&b.square().sum_dim_intlist(&[-1i64][..],true,b.kind()).gt(0.).unsqueeze(-1),x);
    if !in_domain(&next){return Err("ellipsoid endpoint storage exceeds actual precision; no projection applied".into())}Ok(next)
}
/// 1432 global ball -> free chart, exactly invertible in real arithmetic.
fn free_chart(x:&Tensor)->FieldResult<Tensor>{
    let kind=x.kind();let x=x.to_kind(Kind::Double);let gram=Tensor::eye(x.size()[2],(x.kind(),x.device()))-x.transpose(-1,-2).matmul(&x);
    let (e,v)=gram.linalg_eigh("L");if boolean(&e.le(0.).any()){return Err("old relation has no strictly admissible free lift".into())}
    let w=x.matmul(&((&v*e.rsqrt().unsqueeze(-2)).matmul(&v.transpose(-1,-2)))).to_kind(kind);if !finite(&w){return Err("free relation migration overflow".into())}Ok(w)
}
/// Only the actual action is bounded. The stored W has no global spectral cap.
fn local_query(r:&Tensor)->Tensor{let scale=r.abs().amax([-1],true).clamp_min(1.);let z=r/&scale;&z/(sum_last(&z.square())+scale.reciprocal().square()).sqrt()}
fn free_write_math(w:&Tensor,raw:&Tensor,u:&Tensor,rate:&Tensor)->Tensor{
    let b=unit(raw);let r=mv(w,&b);let alpha=-(-rate).expm1();w+outer(&(&alpha*(u-r)),&b)
}
fn free_write(w:&Tensor,raw:&Tensor,u:&Tensor,rate:&Tensor)->FieldResult<Tensor>{
    if !finite(w)||!finite(raw)||!finite(u)||!finite(rate)||boolean(&rate.lt(0.).any()){return Err("nonfinite free relation event".into())}
    let next=free_write_math(w,raw,u,rate);if !finite(&next){return Err("free relation exceeded finite representation".into())}Ok(next)
}
/// Exact temporal-to-spatial form for actual already-determined directions,
/// targets and rates. No adaptive future is guessed or precomputed here.
pub fn fixed_relation_sequence(w:&Tensor,b:&Tensor,u:&Tensor,alpha:&Tensor)->Tensor{
    let l=b.transpose(-1,-2).matmul(b).triu(1);let d=alpha.unsqueeze(-2);let c=Tensor::eye(b.size()[b.dim()-1],(b.kind(),b.device()))+&l*&d;
    let rhs=(u-w.matmul(b))*d;let e=Tensor::linalg_solve(&c.transpose(-1,-2),&rhs.transpose(-1,-2),true).transpose(-1,-2);w+e.matmul(&b.transpose(-1,-2))
}
pub fn local_rotation(pair:&Tensor)->Tensor{
    let xj=pair.flip([1]);let s=pair.transpose(-1,-2).matmul(pair);let sj=s.flip([1]);
    let q=xj.transpose(-1,-2).matmul(pair);let m=q.transpose(-1,-2).matmul(&q);
    let k=s.matmul(&m)-m.matmul(&s);let k=(&k-k.transpose(-1,-2))*0.5;
    let w=s.matmul(&sj).matmul(&s);let w=(&w+w.transpose(-1,-2))*0.5;
    let beta=(fnorm(&s)*fnorm(&m)).maximum(&fnorm(&w)).clamp_min(1e-12)+1.;
    let eye=Tensor::eye(32,(pair.kind(),pair.device()));
    let mut r=(&eye+(&w+&k)/beta)/2.5;
    for _ in 0..8{let z=r.transpose(-1,-2).matmul(&r);r=r.matmul(&(&eye*3.-z))*0.5;}
    r
}
pub fn unfold(x:&Tensor,rows:i64)->Tensor{x.reshape([-1,rows,8,2,2,2]).permute([0,1,3,2,4,5]).reshape([-1,rows*2,32])}
pub fn fold(x:&Tensor,rows:i64)->Tensor{x.reshape([-1,rows,2,8,2,2]).permute([0,1,3,2,4,5]).reshape([-1,rows*8,2,2,2])}
fn normal_logp(loc:&Tensor,scale:&Tensor,raw:&Tensor)->Tensor{
    (-((raw-loc)/scale).square()*0.5-scale.log()-0.5*(2.*std::f64::consts::PI).ln()).sum(loc.kind())
}
fn bernoulli_logp(logit:&Tensor,y:bool)->Tensor{(if y{logit.log_sigmoid()}else{(-logit).log_sigmoid()}).sum(logit.kind())}
fn categorical_logp(logits:&Tensor,index:usize)->Tensor{
    let z=logits.flatten(0,-1);
    z.log_softmax(-1,z.kind()).get(index as i64)
}
fn sampled_normal(loc:&Tensor,scale:&Tensor,sample:bool)->(Tensor,Tensor){
    if !sample{return (loc.shallow_clone(),loc.sum(loc.kind())*0.)}
    let raw=(loc+Tensor::randn_like(loc)*scale).detach();
    let logp=normal_logp(loc,scale,&raw);
    (raw,logp)
}
fn sampled_bernoulli(logit:&Tensor,sample:bool)->(bool,Tensor){
    let y=if sample{boolean(&logit.sigmoid().bernoulli().gt(0.5).all())}else{scalar(&logit.squeeze())>0.};
    let p=if sample{if y{logit.log_sigmoid()}else{(-logit).log_sigmoid()}.sum(logit.kind())}else{logit.sum(logit.kind())*0.};
    (y,p)
}
fn categorical(logits:&Tensor,sample:bool)->(usize,Tensor){
    let z=logits.flatten(0,-1);
    let lp=z.log_softmax(-1,z.kind());
    let v=if sample{lp.exp().multinomial(1,true).int64_value(&[0])}else{z.argmax(-1,false).int64_value(&[])};
    (v as usize,if sample{lp.get(v)}else{z.sum(z.kind())*0.})
}
impl Model {
    pub fn new(parameters:BTreeMap<String,Tensor>,residual_strength:f64)->FieldResult<Self>{Self::new_at(parameters,residual_strength,9)}
    pub fn new_at(parameters:BTreeMap<String,Tensor>,residual_strength:f64,operator_version:u64)->FieldResult<Self>{
        if !(6..=13).contains(&operator_version){return Err("unsupported explicit native relation law".into())}
        let expected=[("tensor_feedback",vec![16,480,2,2,2]),("tensor_eye_input",vec![120,48,2,2,2]),("tensor_eye_feedback",vec![120,16,2,2,2]),("tensor_eye_output",vec![48,120,2,2,2]),("tensor_target",vec![45,16,2]),("tensor_phase",vec![8,16,2,2]),("tensor_brain_read",vec![2,2,2]),("brain_motor",vec![96,360,2,2,2]),("observation_action.weight",vec![12,19]),("rec.weight",vec![48,320]),("tensor_world_intent",vec![6,2,360,2,2,2])];
        for (k,sh) in expected{match parameters.get(k){Some(t) if t.size()==sh && finite(t)=>(),_=>return Err(format!("invalid native parameter {k}"))}}
                let expected_count=if operator_version>=13{79}else if operator_version>=11{78}else{68};
        if parameters.len()!=expected_count||!(0. ..=1.).contains(&residual_strength){return Err("invalid full native checkpoint schema".into())}
        if operator_version>=11{let d=if operator_version>=13{1312}else{48};let c=2*d+91;for (name,shape) in [("query_K",vec![3,32,d]),("query_A",vec![d,d]),("query_C",vec![d,d]),("query_B",vec![d,90]),("query_D",vec![d,90]),("query_a",vec![d]),("query_V1",vec![40,c]),("query_V2",vec![40,c]),("query_V3",vec![10,c]),("query_w",vec![3,c])]{if parameters.get(name).is_none_or(|v|v.size()!=shape||!finite(v)){return Err(format!("missing explicit 1336 parameter {name}"))}}}
        if operator_version>=13&&parameters.get("query_k").is_none_or(|v|v.size()!=[3,32]||!finite(v)){return Err("missing explicit local query bias".into())}
        Ok(Self{parameters,residual_strength,operator_version})
    }
    fn p(&self,key:&str)->&Tensor{&self.parameters[key]}
    fn lin(&self,x:&Tensor,name:&str)->Tensor{let w=format!("{name}.weight");let b=format!("{name}.bias");linear(x,self.p(&w),self.parameters.get(&b))}
    pub fn codec(&self)->FieldResult<PhysicalCodec>{
        let geom=self.p("physical_codec.geometry");
        PhysicalCodec::new(geom.int64_value(&[0]) as usize,geom.int64_value(&[1]) as usize,self.p("physical_codec.version_counter").int64_value(&[]) as u64,
            self.p("physical_codec.eta_d").shallow_clone(),self.p("physical_codec.eta_cross").shallow_clone(),self.p("physical_codec.eta_c").shallow_clone(),self.p("physical_codec.eta_amplitude").shallow_clone())
    }
    /// Explicit old-state boundary migration; first 480 tensor locations
    /// remain exact. h0 is the old relation-driven 48-vector without future
    /// input, bounded via the old interaction normalization. Not a conjugacy.
    pub fn query_dimension(&self)->i64{if self.operator_version>=13{1312}else{48}}
    pub fn state_positions(&self)->i64{if self.operator_version>=11{480+self.query_dimension()/8}else{480}}
    pub fn extend_state(&self,h:&Tensor)->FieldResult<Tensor>{
        if h.size()[1]==self.state_positions(){return Ok(h.shallow_clone())}
        if self.operator_version>=13&&h.size()[1]==486{let mut parts=vec![h.narrow(1,0,120)];for (start,rows) in [(120,20),(280,20),(440,5)]{parts.push(fold(&free_chart(&unfold(&h.narrow(1,start,rows*8),rows))?,rows));}parts.push(h.narrow(1,480,6));parts.push(zero(h,&[h.size()[0],158,2,2,2]));return Ok(Tensor::cat(&parts,1))}
        if h.size()[1]!=480{return Err("invalid historical field to extend".into())}
        let scalar=ein("bixyz,xyz->bi",&[h,self.p("tensor_brain_read")]);
        let z=self.interaction(&scalar.narrow(1,120,320),&self.lin(&scalar.narrow(1,440,40),"extra_transfer"));
        let z=&z/((z.square().mean_dim(&[-1i64][..],true,z.kind()))+1.).sqrt();
        let old=Tensor::cat(&[h.shallow_clone(),z.tanh().reshape([-1,6,2,2,2])],1);if self.operator_version>=13{self.extend_state(&old)}else{Ok(old)}
    }
    fn query_read(&self,h:&Tensor,drive:&Tensor)->(Vec<Tensor>,Vec<Tensor>,Tensor){
        let mut axes=Vec::new();let mut reads=Vec::new();
        for (i,start,rows) in [(0,120,20),(1,280,20),(2,440,5)]{
            let bias=if self.operator_version>=13{Some(self.p("query_k").get(i))}else{None};let raw=linear(drive,&self.p("query_K").get(i),bias.as_ref());let b=unit(&raw);let x=unfold(&h.narrow(1,start,rows*8),rows);
            let r=mv(&x,&b);reads.push(if self.operator_version>=13{local_query(&r)}else{r});axes.push(raw);
        }
        let q=Tensor::cat(&reads.iter().map(Tensor::shallow_clone).collect::<Vec<_>>(),1);(axes,reads,q)
    }
    /// Existing eye/control/motor readouts consume the current computed q,
    /// represented in their inherited tensor coordinates as q b^T. This is
    /// a read-only view; it is never substituted for or written into X.
    fn read_view(&self,h:&Tensor)->Tensor{
        if self.operator_version<11{return h.shallow_clone()}
        let drive=h.narrow(1,480,self.query_dimension()/8).reshape([-1,self.query_dimension()]);let (axes,q,_)=self.query_read(h,&drive);
        Tensor::cat(&[h.narrow(1,0,120),fold(&outer(&q[0],&unit(&axes[0])),20),fold(&outer(&q[1],&unit(&axes[1])),20),fold(&outer(&q[2],&unit(&axes[2])),5)],1)
    }
    fn query_event(&self,h:&Tensor,external:&Tensor,scale:&Tensor,write:bool)->FieldResult<Tensor>{self.query_event_record(h,external,scale,write,None)}
    fn query_event_record(&self,h:&Tensor,external:&Tensor,scale:&Tensor,write:bool,mut known:Option<&mut [Vec<(Tensor,Tensor,Tensor)>;3]>)->FieldResult<Tensor>{
        let n=h.size()[0];if n<1||h.size()!=[n,self.state_positions(),2,2,2]||external.size()!=[n,48]||!boolean(&scale.isfinite().logical_and(&scale.ge(0.)).all())||!(scale.numel()==1||scale.numel()==n as usize){return Err("invalid explicit 1336 query event".into())}
        let span=if scale.numel()==1{scale.reshape([1,1]).expand([n,1],true)}else{scale.reshape([n,1])};
        if !boolean(&span.gt(0.).any()){return Ok(h.shallow_clone())}
        // Actual message enters the same 48-channel drive; no artificial
        // query or relation writing if exposure is zero.
        let external=if self.query_dimension()>48{Tensor::cat(&[external.shallow_clone(),zero(h,&[n,self.query_dimension()-48])],1)}else{external.shallow_clone()};
        let drive=h.narrow(1,480,self.query_dimension()/8).reshape([n,self.query_dimension()])+external;
        let (axes,_reads,q)=self.query_read(h,&drive);
        let next=(linear(&drive,self.p("query_A"),None)+linear(&q,self.p("query_B"),None)+linear(&drive,self.p("query_C"),None)*linear(&q,self.p("query_D"),None)+self.p("query_a")).tanh();
        let relation=if write{
            let c=Tensor::cat(&[drive,q,next.shallow_clone(),Tensor::ones([n,1],(h.kind(),h.device()))],1);
            let rates=linear(&c,self.p("query_w"),None).softplus()*&span;
            let mut b=Vec::new();let mut checks=vec![rates.isfinite().all(),rates.ge(0.).all()];for (i,start,rows,name) in [(0,120,20,"query_V1"),(1,280,20,"query_V2"),(2,440,5,"query_V3")]{
                let x=unfold(&h.narrow(1,start,rows*8),rows);let u=linear(&c,self.p(name),None);let rate=rates.narrow(1,i as i64,1);if self.operator_version>=13{if let Some(ref mut k)=known{k[i].push((unit(&axes[i]),u.shallow_clone(),-(-&rate).expm1()));}}b.push(fold(&if self.operator_version>=13{checks.push(x.isfinite().all());checks.push(axes[i].isfinite().all());checks.push(u.isfinite().all());let y=free_write_math(&x,&axes[i],&u,&rate);checks.push(y.isfinite().all());y}else{ellipsoid_write(&x,&axes[i],&u,&rate)?},rows));
            }if self.operator_version>=13&&!boolean(&Tensor::stack(&checks,0).all()){return Err("nonfinite free relation event or finite representation overflow".into())}Tensor::cat(&[h.narrow(1,0,120),b.remove(0),b.remove(0),b.remove(0)],1)
        }else{h.narrow(1,0,480)};
        let out=Tensor::cat(&[relation,next.reshape([n,self.query_dimension()/8,2,2,2])],1);Ok(out.where_self(&span.gt(0.).reshape([n,1,1,1,1]),h))
    }
    pub fn query_commit(&self,working:&Tensor,persistent:&Tensor)->(Tensor,bool,Tensor){
        (Tensor::cat(&[working.narrow(1,0,120),persistent.narrow(1,120,360),working.narrow(1,480,self.query_dimension()/8)],1),false,zero(working,&[]))
    }
    pub fn features(&self,h:&Tensor)->Tensor{ein("bixyz,rixyz->br",&[&self.read_view(h),self.p("tensor_feedback")])}
    pub fn brain_features(&self,h:&Tensor)->Tensor{ein("bixyz,rixyz->br",&[&self.read_view(h).narrow(1,120,360),&self.p("tensor_feedback").narrow(1,120,360)])}
    fn brain_projection(&self,h:&Tensor)->Tensor{ein("bixyz,xyz->bi",&[&self.read_view(h),self.p("tensor_brain_read")])}
    fn eye_result(&self,h:&Tensor)->Tensor{ein("bixyz,oixyz->bo",&[&h.narrow(1,0,120),self.p("tensor_eye_output")])}
    pub fn predict_observation(&self,h:&Tensor)->Tensor{self.lin(&self.brain_projection(h).narrow(1,120,360),"future_readout")}
    pub fn forecast_physical_field(&self,h:&Tensor,positions:&Tensor)->Tensor{
        let x=self.read_view(h).narrow(1,120,360).reshape([1,360,4,2]);
        let w=self.p("tensor_brain_read").reshape([4,2]);
        let j=Tensor::arange(1440,(h.kind(),h.device())).reshape([360,4]);
        let freq=(-j*(1024f64.ln()/1439.)).exp()*std::f64::consts::PI;
        let phase=positions.reshape([-1,1,1])*freq;
        let p=x.select(-1,0)*w.select(-1,0)+x.select(-1,1)*w.select(-1,1);
        let q=x.select(-1,0)*w.select(-1,1)-x.select(-1,1)*w.select(-1,0);
        let f=ein("lsk,bsk->bls",&[&phase.cos(),&p])+ein("lsk,bsk->bls",&[&phase.sin(),&q]);
        self.lin(&f,"future_readout")
    }
    pub fn predict_measurement_pairs(&self,h:&Tensor,c:&Control,n:usize,pair_offset:u64)->FieldResult<Tensor>{
        if n==0||c.center>=n{return Err("invalid physical predictive region".into())}
        let low=c.center.saturating_sub(c.radius);let high=c.center.saturating_add(c.radius).min(n-1);
        let indices=(low..=high).map(|i|pair_offset+i as u64).collect::<Vec<_>>();
        let frames=indices.iter().map(|i|(*i/24) as f64).collect::<Vec<_>>();
        let lanes=indices.iter().map(|i|(*i%24) as i64).collect::<Vec<_>>();
        let pos=Tensor::from_slice(&frames).to_kind(h.kind()).to_device(h.device());let lane=Tensor::from_slice(&lanes).to_device(h.device());
        let full=self.forecast_physical_field(h,&pos).reshape([-1,24,2]);
        let ix=Tensor::arange(indices.len() as i64,(Kind::Int64,h.device()))*24+&lane;
        let v=full.reshape([-1,2]).index_select(0,&ix);
        let phi=c.phase.flatten(0,-1).index_select(0,&lane);let u=Tensor::stack(&[phi.cos(),phi.sin()],1);
        Ok((&v*&u).sum_dim_intlist(&[-1i64][..],true,h.kind())*u)
    }
    pub fn predict_measurement(&self,h:&Tensor,c:&Control,n:usize,pair_offset:u64)->FieldResult<Tensor>{
        if n==0||c.center>=n{return Err("invalid physical predictive region".into())}
        let low=c.center.saturating_sub(c.radius);let high=c.center.saturating_add(c.radius).min(n-1);
        let indices=(low..=high).map(|i|pair_offset+i as u64).collect::<Vec<_>>();
        let frames=indices.iter().map(|i|(*i/24) as f64).collect::<Vec<_>>();
        let lanes=indices.iter().map(|i|(*i%24) as i64).collect::<Vec<_>>();
        let pos=Tensor::from_slice(&frames).to_kind(h.kind()).to_device(h.device());
        let lane=Tensor::from_slice(&lanes).to_device(h.device());
        let full=self.forecast_physical_field(h,&pos).reshape([-1,24,2]);
        let ix=Tensor::arange(indices.len() as i64,(Kind::Int64,h.device()))*24+&lane;
        let v=full.reshape([-1,2]).index_select(0,&ix);
        let phi=c.phase.flatten(0,-1).index_select(0,&lane);
        let u=Tensor::stack(&[phi.cos(),phi.sin()],1);
        let y=(&v*&u).sum_dim_intlist(&[-1i64][..],true,h.kind())*u;
        let sums=zero(h,&[24,2]).index_add(0,&lane,&y);
        let counts=zero(h,&[24,1]).index_add(0,&lane,&Tensor::ones([indices.len() as i64,1],(h.kind(),h.device()))).clamp_min(1.);
        Ok((sums/counts).reshape([1,48]))
    }
    pub fn observation_phase(&self,h:&Tensor)->Tensor{
        let a=h.narrow(1,0,24).reshape([-1,24,8]);
        let x=a.select(-1,7);let y=a.select(-1,6);let at_zero=(&x.square()+&y.square()).lt(1e-18);
        let xx=Tensor::ones_like(&x).where_self(&at_zero,&x);
        let yy=Tensor::zeros_like(&y).where_self(&at_zero,&y);
        yy.atan2(&xx)
    }
    fn with_phase(&self,h:&Tensor,angle:&Tensor)->Tensor{
        let a=h.narrow(1,0,24).reshape([-1,24,8]);
        let b=Tensor::cat(&[a.narrow(-1,0,6),angle.sin().unsqueeze(-1),angle.cos().unsqueeze(-1)],-1).reshape([-1,24,2,2,2]);
        Tensor::cat(&[b,h.narrow(1,24,h.size()[1]-24)],1)
    }
    pub fn transmission(&self,h:&Tensor)->Tensor{self.lin(&self.features(h),"feedback_gate").sigmoid()}
    fn interaction(&self,b:&Tensor,o:&Tensor)->Tensor{
        let x=b*self.p("state_scale");
        let z=self.lin(&x,"rec")+o;
        z+self.lin(&(self.lin(o,"condition_input").tanh()*self.lin(&x,"condition_state")),"condition_out")
    }
    fn tensor_open(&self,x:&Tensor,target:&Tensor,b:&Tensor,rate:&Tensor)->FieldResult<Tensor>{
        let residual=target-mv(x,b);let g=mv(&x.transpose(-1,-2),&residual);
        let g=&g-sum_last(&(b*&g))*b;
        let s=x.transpose(-1,-2).matmul(x);
        let v=&g-mv(&s,&g);
        let v=&v-sum_last(&(b*&v))*b;
        let active=sum_last(&b.square()).gt(0.);
        let b=unit(&(b+self.p("evidence_step").tanh()*v))*active.to_kind(b.kind());
        rank_one_endpoint(x,target,&b,rate,self.residual_strength)
    }
    // Exact archived v10 J law used by the observed 09k attempt.
    fn tensor_conditional(&self,x:&Tensor,target:&Tensor,raw:&Tensor,rate:&Tensor)->FieldResult<Tensor>{
        let r0=raw/(sum_last(&raw.square())+1.).sqrt();
        let p=|v:&Tensor|v-sum_last(&(&r0*v))*&r0;
        let g0=p(&mv(&x.transpose(-1,-2),&(target-mv(x,&r0))));
        let v=p(&(&g0-mv(&x.transpose(-1,-2).matmul(x),&g0)));
        let qraw=raw+self.p("evidence_step").tanh()*sum_last(&r0.square())*v;
        let r=&qraw/(sum_last(&qraw.square())+1.).sqrt();
        let q=mv(x,&r);let e=target-&q;
        let den=sum_last(&q.square())+sum_last(&e.square());
        let residual=&e-self.residual_strength*&q*sum_last(&(&q*&e))/den.clamp_min(1e-30);
        conditional_rank_one_flow(x,&residual,&r,rate)
    }
    pub fn native_step(&self,h:&Tensor,observed:&Tensor,scale:f64)->FieldResult<Tensor>{
        self.native_exposure(h,observed,&Tensor::full([],scale,(h.kind(),h.device())))
    }
    fn native_exposure(&self,h:&Tensor,observed:&Tensor,scale:&Tensor)->FieldResult<Tensor>{
        if self.operator_version>=11{return self.query_event(h,observed,scale,true)}
        let sh=h.size();let n=sh.first().copied().unwrap_or(0);
        if n<1||sh!=[n,480,2,2,2]||observed.size()!=[n,48]||!boolean(&scale.isfinite().logical_and(&scale.ge(0.)).all())||!(scale.numel()==1||scale.numel()==n as usize){return Err("invalid native step shape or duration".into())}
        let scale=if scale.numel()==1{scale.reshape([1,1]).expand([n,1],true)}else{scale.reshape([n,1])};
        if !boolean(&scale.gt(0.).any()){return Ok(h.shallow_clone())}
        let eye=h.narrow(1,0,120);let b0=h.narrow(1,120,320);let extra=h.narrow(1,440,40);
        let scalar=self.brain_projection(h);
        let z=self.interaction(&scalar.narrow(1,120,320),&(observed+self.lin(&scalar.narrow(1,440,40),"extra_transfer")));
        let z=&z/(z.square().mean_dim(&[-1i64][..],true,z.kind())+1.).sqrt();
        let ar=Tensor::cat(&[z.narrow(1,0,40),zero(h,&[n,5])],1);let br=z.narrow(1,40,8);
        let delivered_eye=ein("bo,ioxyz->bixyz",&[observed,self.p("tensor_eye_input")]);
        let active=Tensor::cat(&[delivered_eye,h.narrow(1,120,360)],1);
        let features=self.features(&active);
        let tu=self.p("tensor_unit");
        let left=ar.unsqueeze(-1)*tu.select(1,0).select(1,0)+ein("br,ira->bia",&[&features,self.p("tensor_target")]);
        let right=br.unsqueeze(-1).unsqueeze(-1)*tu.select(0,0)+ein("br,irxy->bixy",&[&features,self.p("tensor_phase")]);
        let raw=right.tanh().reshape([n,32]);let phase=unit(&raw);
        let amount=if self.operator_version>=10{self.p("duration").atan()/std::f64::consts::PI+0.5}else{self.p("duration").tanh().abs()};
        let rate=self.lin(&features,"tensor_exposure").sigmoid()*amount*&scale;
        let mut blocks=Vec::new();
        for (start,rows,source) in [(0,20,b0.narrow(1,0,160)),(20,20,b0.narrow(1,160,160)),(40,5,extra)]{
            let x=unfold(&source,rows);let tgt=left.narrow(1,start,rows).tanh().reshape([n,rows*2])/(rows as f64).sqrt();
            blocks.push(if self.operator_version>=10{self.tensor_conditional(&x,&tgt,&raw,&rate)?}else{self.tensor_open(&x,&tgt,&phase,&rate)?});
        }
        let pair=Tensor::stack(&[&blocks[0],&blocks[1]],1);
        let closed=if self.operator_version>=10{conditional_cross_rotation(&pair,&scale,&self.p("evidence_step").tanh())?}else{
            let r=local_rotation(&pair);let i=Tensor::eye(32,(h.kind(),h.device()));
            let om=Tensor::linalg_solve(&(&r+&i).transpose(-1,-2),&(&r-&i).transpose(-1,-2),true).transpose(-1,-2);
            let om=(&om-om.transpose(-1,-2))*0.5;
            let pulse=om*&scale.reshape([n,1,1,1]);
            let rotation=Tensor::linalg_solve(&(&i-&pulse),&(&i+&pulse),true);
            pair.matmul(&rotation)
        };let a=closed.select(1,0);let b=closed.select(1,1);
        if !in_domain(&a)||!in_domain(&b)||!in_domain(&blocks[2]){return Err("finite native relation domain failure".into())}
        let next=Tensor::cat(&[eye,fold(&a,20),fold(&b,20),fold(&blocks[2],5)],1);
        Ok(next.where_self(&scale.gt(0.).reshape([n,1,1,1,1]),h))
    }
    pub fn native_step_batch(&self,h:&Tensor,observed:&Tensor,scales:&Tensor)->FieldResult<Tensor>{
        self.native_exposure(h,observed,scales)
    }
    fn integrate(&self,h:&Tensor,time:f64,depth:usize)->FieldResult<Tensor>{
        if time==0.{return Ok(h.shallow_clone())}
        let z=zero(h,&[1,48]);
        let try_step=||->FieldResult<Tensor>{
            let full=self.native_step(h,&z,time)?;
            let half=self.native_step(h,&z,time/2.)?;
            let refined=self.native_step(&half,&z,time/2.)?;
            let error=scalar(&((&refined-&full).norm()/(&refined.norm()+1.)));
            if !error.is_finite()||error>0.005{return Err("numeric integration accuracy".into())}
            Ok(refined)
        };
        match try_step(){Ok(x)=>Ok(x),Err(e)=>{if depth>=6{return Err(format!("numeric integration resource exhausted: {e}"))}let left=self.integrate(h,time/2.,depth+1)?;self.integrate(&left,time/2.,depth+1)}}
    }
    pub fn think(&self,h:&Tensor,duration:f64)->FieldResult<Tensor>{
        if duration<0.||!duration.is_finite(){return Err("invalid internal duration".into())}
        if self.operator_version>=11{return self.query_event(h,&zero(h,&[h.size()[0],48]),&Tensor::full([],duration,(h.kind(),h.device())),false)}
        self.integrate(h,duration,0)
    }
    pub fn think_batch(&self,h:&Tensor,durations:&[f64])->FieldResult<Tensor>{
        let n=durations.len();if n==0||durations.iter().any(|t|!t.is_finite()||*t<0.){return Err("invalid independent internal work".into())}
        if self.operator_version>=11{return self.query_event(h,&zero(h,&[n as i64,48]),&Tensor::from_slice(durations).to_kind(h.kind()).to_device(h.device()),false)}
        if h.size()!=[n as i64,480,2,2,2]{return Err("invalid historical work shape".into())}
        if n==1{return self.think(h,durations[0])}
        let s=Tensor::from_slice(durations).to_device(h.device()).to_kind(h.kind()).reshape([n as i64,1]);
        let zero=zero(h,&[n as i64,48]);
        let full=self.native_exposure(h,&zero,&s);
        let half=self.native_exposure(h,&zero,&(&s/2.));
        if let (Ok(full),Ok(half))=(full,half){
            if let Ok(refined)=self.native_exposure(&half,&zero,&(&s/2.)){
                let e=(&refined-&full).flatten(1,-1).square().sum_dim_intlist(&[1i64][..],false,h.kind()).sqrt()/(refined.flatten(1,-1).square().sum_dim_intlist(&[1i64][..],false,h.kind()).sqrt()+1.);
                let good=e.isfinite().logical_and(&e.le(0.005));if boolean(&good.all()){return Ok(refined)}
                let bad=Vec::<i64>::try_from(&good.logical_not().nonzero().reshape([-1]).to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?;
                let mut result=refined;
                for i in bad{let q=self.think(&h.narrow(0,i,1),durations[i as usize])?;let idx=Tensor::from_slice(&[i]).to_device(h.device());result=result.index_copy(0,&idx,&q);}
                return Ok(result)
            }
        }
        let k=n/2;let left=self.think_batch(&h.narrow(0,0,k as i64),&durations[..k])?;
        let right=self.think_batch(&h.narrow(0,k as i64,(n-k) as i64),&durations[k..])?;
        Ok(Tensor::cat(&[left,right],0))
    }
    pub fn thought_control(&self,h:&Tensor,sample:bool)->(bool,f64,Tensor){
        let f=self.brain_features(h);let gate=self.lin(&f,"brain_continue").squeeze();let (yes,lp)=sampled_bernoulli(&gate,sample);
        let loc=self.lin(&f,"brain_duration").squeeze();let scale=(&loc*0.+1.).softplus();
        let (raw,dp)=sampled_normal(&loc,&scale,sample);(yes,scalar(&raw.softplus()),lp+if yes{dp}else{raw.sum(raw.kind())*0.})
    }
    pub fn terminal_control(&self,h:&Tensor,sample:bool)->(bool,Tensor){
        sampled_bernoulli(&self.communicative_effect(h).select(-1,1).squeeze(),sample)
    }
    pub fn terminal_logp_at(&self,h:&Tensor,done:bool)->Tensor{
        bernoulli_logp(&self.communicative_effect(h).select(-1,1).squeeze(),done)
    }
    fn source_features(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,evidence:Option<&Tensor>)->FieldResult<Tensor>{
        if source_len==0||!coverage.is_finite()||!(0. ..=1.).contains(&coverage)||!cost.is_finite()||cost<0.||!age.is_finite()||age<0.||!causal_relation.is_finite(){return Err("invalid publicly available physical source coordinates".into())}
        let metadata=Tensor::from_slice(&[coverage,cost.ln_1p(),(source_len as f64).ln_1p()/8.]).to_kind(h.kind()).to_device(h.device()).reshape([1,3]);
        let event=Tensor::from_slice(&[age.ln_1p(),causal_relation]).to_kind(h.kind()).to_device(h.device()).reshape([1,2]);
        let mut physical=linear(&event,self.p("position_effect.weight"),None);
        if let Some(e)=evidence{if e.size()!=[1,48]||!finite(e){return Err("invalid actual source evidence".into())}physical=physical+e;}
        let eye=ein("bo,ioxyz->bixyz",&[&physical,self.p("tensor_eye_input")]);
        let causal=ein("bixyz,rixyz->br",&[&eye,&self.p("tensor_feedback").narrow(1,0,120)]);
        let history=self.features(h);
        Ok(Tensor::cat(&[&history+(1.+&history)*causal,metadata],1))
    }
    /// Score all actual public source metadata at once. This is exactly the
    /// existing LOOK minus WAIT score, without evaluating unchosen centers,
    /// phase, duration or latent distributions. The read-only brain view is
    /// common to all those choices and is computed only once.
    pub fn observation_source_scores(&self,h:&Tensor,meta:&[(usize,f64,f64,f64,f64,Option<&Tensor>)])->FieldResult<Tensor>{
        if meta.is_empty(){return Err("no actual public sources".into())}
        let mut events=Vec::new();let mut coords=Vec::new();let mut evidence=Vec::new();
        for &(n,cover,cost,age,relation,e) in meta{
            if n==0||!cover.is_finite()||!(0. ..=1.).contains(&cover)||!cost.is_finite()||cost<0.||!age.is_finite()||age<0.||!relation.is_finite(){return Err("invalid public source coordinates".into())}
            if e.is_some_and(|v|v.size()!=[1,48]){return Err("invalid source evidence shape".into())}
            coords.extend([cover,cost.ln_1p(),(n as f64).ln_1p()/8.]);events.extend([age.ln_1p(),relation]);evidence.push(e.map(Tensor::shallow_clone).unwrap_or_else(||zero(h,&[1,48])));
        }
        let n=meta.len() as i64;let tensor=|v:&[f64],width:i64|Tensor::from_slice(v).to_kind(h.kind()).to_device(h.device()).reshape([n,width]);
        let physical=linear(&tensor(&events,2),self.p("position_effect.weight"),None)+Tensor::cat(&evidence,0);
        if !finite(&physical){return Err("invalid acquired source evidence".into())}
        let eye=ein("bo,ioxyz->bixyz",&[&physical,self.p("tensor_eye_input")]);let relative=ein("bixyz,rixyz->br",&[&eye,&self.p("tensor_feedback").narrow(1,0,120)]);
        let history=self.features(h);let f=Tensor::cat(&[&history+(1.+&history)*relative,tensor(&coords,3)],1);let raw=self.lin(&f,"observation_action");Ok(raw.select(1,0)-raw.select(1,2))
    }    pub fn observation_control(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,sample:bool)->FieldResult<Control>{self.observation_control_at(h,source_len,coverage,cost,0.,0.,sample)}
    pub fn observation_control_at(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,sample:bool)->FieldResult<Control>{
        self.observation_control_with_evidence(h,source_len,coverage,cost,age,causal_relation,None,sample)
    }
    pub fn observation_control_with_evidence(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,evidence:Option<&Tensor>,sample:bool)->FieldResult<Control>{
        let raw=self.lin(&self.source_features(h,source_len,coverage,cost,age,causal_relation,evidence)?,"observation_action").flatten(0,-1);
        let logits=raw.narrow(0,0,3);let (mode,mut logp)=categorical(&logits,sample);
        let eye=ein("bixyz,rixyz->br",&[&h.narrow(1,0,120),&self.p("tensor_feedback").narrow(1,0,120)]);
        let brain=self.brain_features(h);let mix=self.p("gaze_brain_mix").sigmoid();
        let mixed=&eye*(1.-&mix)+brain*&mix;
        let mixed=if self.operator_version>=12{mixed+self.source_features(h,source_len,coverage,cost,age,causal_relation,evidence)?.narrow(1,0,16)-self.features(h)}else{mixed};
        let center=self.lin(&mixed,"gaze_center").tanh();
        let pos=Tensor::arange(source_len as i64,(h.kind(),h.device()))*2./(source_len.saturating_sub(1).max(1) as f64)-1.;
        let scores=-(pos-center).square()*12.;let (center,clp)=categorical(&scores,sample);
        let draw=|idx:i64|sampled_normal(&raw.get(idx),&(raw.get(idx+1).softplus()+1e-3),sample);
        let (extent,ep)=draw(3);let (resolution,rp)=draw(6);let (span,dp)=draw(9);
        let radius=(scalar(&extent.sigmoid())*source_len as f64).round() as usize;
        let precision=0.25*scalar(&resolution.sigmoid());let duration=scalar(&span.softplus());
        if !duration.is_finite()||duration<=0.{return Err("no actual positive measurement time".into())}
        let phi=self.observation_phase(h)+self.lin(&self.features(h),"observation_phase_step")*duration;
        let std=resolution.sigmoid()*0.25+1e-3;
        let (phase,pp)=sampled_normal(&phi,&std,sample);
        if mode==0{logp=logp+clp+ep+rp+dp+pp}else if mode==1{logp=logp+dp}
        let latent=if sample{Some(ControlLatents{extent, resolution, span, phase:phase.shallow_clone()})}else{None};
        Ok(Control{mode,center,radius,precision,duration,phase,logp,mode_logits:logits,latent})
    }
    pub fn observation_logp_at(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,actual:&Control)->FieldResult<Tensor>{self.observation_logp_at_context(h,source_len,coverage,cost,0.,0.,actual)}
    pub fn observation_logp_at_context(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,actual:&Control)->FieldResult<Tensor>{
        self.observation_logp_with_evidence(h,source_len,coverage,cost,age,causal_relation,None,actual)
    }
    pub fn observation_logp_with_evidence(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,evidence:Option<&Tensor>,actual:&Control)->FieldResult<Tensor>{
        let Some(l)=actual.latent.as_ref()else{return Ok(h.sum(h.kind())*0.)};
        let raw=self.lin(&self.source_features(h,source_len,coverage,cost,age,causal_relation,evidence)?,"observation_action").flatten(0,-1);
        let mut p=categorical_logp(&raw.narrow(0,0,3),actual.mode);
        if actual.mode==0{
            let ef=ein("bixyz,rixyz->br",&[&h.narrow(1,0,120),&self.p("tensor_feedback").narrow(1,0,120)]);
            let bf=self.brain_features(h);let mix=self.p("gaze_brain_mix").sigmoid();
            let mixed=&ef*(1.-&mix)+bf*&mix;
            let mixed=if self.operator_version>=12{mixed+self.source_features(h,source_len,coverage,cost,age,causal_relation,evidence)?.narrow(1,0,16)-self.features(h)}else{mixed};
            let center=self.lin(&mixed,"gaze_center").tanh();
            let pos=Tensor::arange(source_len as i64,(h.kind(),h.device()))*2./(source_len.saturating_sub(1).max(1) as f64)-1.;
            p=p+categorical_logp(&(-(pos-center).square()*12.),actual.center);
            for (i,z) in [(3,&l.extent),(6,&l.resolution),(9,&l.span)]{p=p+normal_logp(&raw.get(i),&(raw.get(i+1).softplus()+1e-3),z)}
            let phi=self.observation_phase(h)+self.lin(&self.features(h),"observation_phase_step")*actual.duration;
            p=p+normal_logp(&phi,&(l.resolution.sigmoid()*0.25+1e-3),&l.phase);
        }else if actual.mode==1{p=p+normal_logp(&raw.get(9),&(raw.get(10).softplus()+1e-3),&l.span)}
        Ok(p)
    }
    pub fn thought_logp_at(&self,h:&Tensor,go:bool,duration:f64)->Tensor{
        let f=self.brain_features(h);let z=self.lin(&f,"brain_continue").squeeze();let mut p=bernoulli_logp(&z,go);
        if go{
            let loc=self.lin(&f,"brain_duration").squeeze();let scale=(&loc*0.+1.).softplus();
            let raw=if duration>20.{duration+(-(-duration).exp()).ln_1p()}else{duration.exp_m1().ln()};
            let t=Tensor::full([],raw,(h.kind(),h.device()));p=p+normal_logp(&loc,&scale,&t);
        }p
    }
    pub fn commit_logp_at(&self,working:&Tensor,message:&Tensor,write:bool)->Tensor{
        let prediction=self.predict_observation(working);
        let err=(message-&prediction).square().mean_dim(&[-1i64][..],true,working.kind());
        let z=self.lin(&Tensor::cat(&[self.brain_features(working),message.shallow_clone(),err],-1),"brain_write").squeeze();
        bernoulli_logp(&z,write)
    }
    pub fn commit(&self,working:&Tensor,persistent:&Tensor,message:&Tensor,sample:bool)->(Tensor,bool,Tensor){
        let prediction=self.predict_observation(working);let err=(message-&prediction).square().mean_dim(&[-1i64][..],true,working.kind());
        let z=self.lin(&Tensor::cat(&[self.brain_features(working),message.shallow_clone(),err],-1),"brain_write").squeeze();
        let (write,lp)=sampled_bernoulli(&z,sample);
        (if write{working.shallow_clone()}else{Tensor::cat(&[working.narrow(1,0,120),persistent.narrow(1,120,persistent.size()[1]-120)],1)},write,lp)
    }
    fn apply_message(&self,h:&Tensor,m:&Tensor)->FieldResult<Tensor>{
        let amplitude=sum_last(&m.square()).sqrt();
        if self.operator_version>=11{return self.query_event(h,m,&amplitude,true)}
        if !finite(&amplitude){return Err("nonfinite delivered signal".into())}
        let safe=amplitude.where_self(&amplitude.gt(0.),&Tensor::ones_like(&amplitude));
        self.native_exposure(h,&(m/safe),&amplitude)
    }
    fn eye_context(&self,working:&Tensor,measurement:&Measurement,source_len:usize)->FieldResult<(Tensor,Tensor)>{
        let p=&measurement.pairs;
        if measurement.samples==0||measurement.samples!=p.global_pairs.len()||p.values.size()!=[measurement.samples as i64,2]{return Err("missing actual pair receipt".into())}
        let f=self.features(working);let r=self.lin(&f,"eye_decay").softplus();
        let feedback=ein("br,irxyz->bixyz",&[&f,self.p("tensor_eye_feedback")]);
        let mut eye=working.narrow(1,0,120);let mut phase=measurement.phase.as_ref().map(Tensor::shallow_clone).unwrap_or_else(||self.observation_phase(working));
        let device=working.device();let kind=working.kind();let mut i=0;
        while i<p.frames.len(){
            let mut j=i+1;while j<p.frames.len()&&p.frames[j]==p.frames[i]{j+=1}
            let count=j-i;
            let lanes=Tensor::from_slice(&p.lanes[i..j].iter().map(|&x|x as i64).collect::<Vec<_>>()).to_device(device);
            let y=p.values.narrow(0,i as i64,count as i64);
            let midpoint=measurement.position.double_value(&[0,0]);let den=source_len.saturating_sub(1).max(1) as f64;
            let rel=Tensor::from_slice(&p.local_pairs[i..j].iter().map(|&x|2.*x as f64/den-1.-midpoint).collect::<Vec<_>>()).to_device(device).to_kind(kind).reshape([-1,1]);
            let dense=zero(working,&[24,2]).index_add(0,&lanes,&y).reshape([1,48]);
            let moment=zero(working,&[24,2]).index_add(0,&lanes,&(&y*rel)).reshape([1,48]);
            let obs=dense+self.lin(&moment,"observation_moment")+self.lin(&Tensor::cat(&[measurement.position.shallow_clone(),Tensor::full([1,1],(source_len as f64).ln_1p(),(kind,device))],1),"position_effect");
            let v=ein("bo,ioxyz->bixyz",&[&obs,self.p("tensor_eye_input")])+&feedback;
            let alpha=-(-&r*(count as f64/24.)).expm1().reshape([-1,1,1,1,1]);
            eye=&eye*(1.-&alpha)+2.*&alpha*v;
            phase=phase+self.lin(&obs,"observation_phase_feedback")*(measurement.duration*count as f64/measurement.samples as f64);
            i=j;
        }
        Ok((Tensor::cat(&[eye,working.narrow(1,120,working.size()[1]-120)],1),phase))
    }
    /// Actual acquired physical frame groups are delivered in order, rather
    /// than being exponentially forgotten before the brain ever sees them.
    /// This is one causal observation receipt, not compulsory thought ticks;
    /// no data outside the chosen actual region is accessed. Drift of the eye
    /// due solely to its old state/brain feedback is not counted as evidence.
    fn information_observation_batch(&self,working:&Tensor,persistent:&Tensor,measurements:&[&Measurement],source_lengths:&[usize],sample:bool)->FieldResult<Vec<ObservationUpdate>>{
        let n=measurements.len();let device=working.device();let kind=working.kind();
        // Each row contributes only its actual acquired groups in original order.
        // Prepare all physical contractions together; no future state coefficient
        // is inferred before the prior actual group has advanced that row.
        let mut indices=Vec::<i64>::new();let mut relative=Vec::<f64>::new();let mut vals=Vec::new();let mut meta=Vec::new();let mut spans=Vec::<f64>::new();let mut groups=Vec::new();let mut phases=Vec::new();let mut ng=0usize;
        for (mi,m) in measurements.iter().enumerate(){let p=&m.pairs;let len=source_lengths[mi];
            if m.samples==0||m.samples!=p.global_pairs.len()||p.values.size()!=[m.samples as i64,2]{return Err("missing actual information receipt".into())}
            let mid=m.position.double_value(&[0,0]);let den=len.saturating_sub(1).max(1) as f64;
            let start=ng;let mut i=0;
            while i<p.frames.len(){let mut j=i+1;while j<p.frames.len()&&p.frames[j]==p.frames[i]{j+=1}
                let count=j-i;indices.extend(p.lanes[i..j].iter().map(|&lane|(ng*24+lane) as i64));relative.extend(p.local_pairs[i..j].iter().map(|&x|2.*x as f64/den-1.-mid));
                meta.extend([mid,(len as f64).ln_1p()]);spans.push(m.duration*count as f64/m.samples as f64);ng+=1;i=j;
            }
            groups.push(start..ng);vals.push(p.values.shallow_clone());
            phases.push(m.phase.as_ref().map(Tensor::shallow_clone).unwrap_or_else(||self.observation_phase(&working.narrow(0,mi as i64,1))));
        }
        let all_y=Tensor::cat(&vals,0);let idx=Tensor::from_slice(&indices).to_device(device);let rel=Tensor::from_slice(&relative).to_device(device).to_kind(kind).reshape([-1,1]);
        let dense=zero(working,&[ng as i64*24,2]).index_add(0,&idx,&all_y).reshape([ng as i64,48]);
        let moment=zero(working,&[ng as i64*24,2]).index_add(0,&idx,&(&all_y*rel)).reshape([ng as i64,48]);
        let meta=Tensor::from_slice(&meta).to_device(device).to_kind(kind).reshape([ng as i64,2]);
        let obs=dense+self.lin(&moment,"observation_moment")+self.lin(&meta,"position_effect");
        let data=ein("bo,ioxyz->bixyz",&[&obs,self.p("tensor_eye_input")]);
        let span=Tensor::from_slice(&spans).to_device(device).to_kind(kind).reshape([ng as i64,1]);
        let phase_change=self.lin(&obs,"observation_phase_feedback")*span;
        let mut rows=(0..n).map(|i|working.narrow(0,i as i64,1)).collect::<Vec<_>>();let mut totals=(0..n).map(|_|zero(working,&[1,48])).collect::<Vec<_>>();
        let depth=groups.iter().map(|g|g.len()).max().unwrap_or(0);
        for step in 0..depth{
            let ready=(0..n).filter(|&i|step<groups[i].len()).collect::<Vec<_>>();
            let gi=Tensor::from_slice(&ready.iter().map(|&i|(groups[i].start+step) as i64).collect::<Vec<_>>()).to_device(device);
            let state=Tensor::cat(&ready.iter().map(|&i|rows[i].shallow_clone()).collect::<Vec<_>>(),0);
            let phase=Tensor::cat(&ready.iter().map(|&i|phases[i].shallow_clone()).collect::<Vec<_>>(),0)+phase_change.index_select(0,&gi);
            let view=self.read_view(&state);let f=ein("bixyz,rixyz->br",&[&view,self.p("tensor_feedback")]);let r=self.lin(&f,"eye_decay").softplus();let alpha=-(-r).expm1().reshape([-1,1,1,1,1]);
            let feedback=ein("br,irxyz->bixyz",&[&f,self.p("tensor_eye_feedback")]);let data=data.index_select(0,&gi);
            let base_eye=state.narrow(1,0,120)*(1.-&alpha)+2.*&alpha*feedback;let actual_eye=&base_eye+2.*&alpha*data;
            let brain=state.narrow(1,120,state.size()[1]-120);let base=Tensor::cat(&[base_eye,brain.shallow_clone()],1);let context=Tensor::cat(&[actual_eye,brain],1);
            let context_view=Tensor::cat(&[context.narrow(1,0,120),view.narrow(1,120,view.size()[1]-120)],1);
            let gate=self.lin(&ein("bixyz,rixyz->br",&[&context_view,self.p("tensor_feedback")]),"feedback_gate").sigmoid();
            let signal=(self.eye_result(&context)-self.eye_result(&base))*gate;
            let progressed=self.apply_message(&context,&signal)?;
            let next=self.with_phase(&progressed,&phase);
            for (r,&i) in ready.iter().enumerate(){rows[i]=next.narrow(0,r as i64,1);phases[i]=phase.narrow(0,r as i64,1);totals[i]=&totals[i]+signal.narrow(0,r as i64,1);}
        }
        // Adaptive coefficients were actually applied above in causal order.
        // The known-coefficient triangular helper remains independently callable;
        // recomputing the final free relation here adds no new actual update.
        let predictions=self.predict_observation(working);
        Ok((0..n).map(|i|{let state=rows[i].shallow_clone();let aggregate=totals[i].shallow_clone();let (durable,write,lp)=self.commit(&state,&persistent.narrow(0,i as i64,1),&aggregate,sample);ObservationUpdate{working:state,persistent:durable,message:aggregate,write,logp:lp,prediction:predictions.narrow(0,i as i64,1)}}).collect())
    }
    pub fn observation_batch(&self,working:&Tensor,persistent:&Tensor,measurements:&[&Measurement],source_lengths:&[usize],sample:bool)->FieldResult<Vec<ObservationUpdate>>{
        let n=measurements.len();if n==0||source_lengths.len()!=n||working.size()!=[n as i64,self.state_positions(),2,2,2]||persistent.size()!=working.size(){return Err("invalid independent observation batch".into())}
        if self.operator_version>=12{return self.information_observation_batch(working,persistent,measurements,source_lengths,sample)}
        let mut contexts=Vec::new();let mut phases=Vec::new();
        for i in 0..n{let (c,p)=self.eye_context(&working.narrow(0,i as i64,1),measurements[i],source_lengths[i])?;contexts.push(c);phases.push(p);}
        let context=Tensor::cat(&contexts,0);let phase=Tensor::cat(&phases,0);
        let prediction=self.predict_observation(working);let msg=(self.eye_result(&context)-self.eye_result(working))*self.transmission(&context);
        let next=self.with_phase(&self.apply_message(&context,&msg)?,&phase);
        let mut result=Vec::with_capacity(n);for i in 0..n{let w=next.narrow(0,i as i64,1);let m=msg.narrow(0,i as i64,1);
            let (durable,write,lp)=self.commit(&w,&persistent.narrow(0,i as i64,1),&m,sample);
            result.push(ObservationUpdate{working:w,persistent:durable,message:m,write,logp:lp,prediction:prediction.narrow(0,i as i64,1)});
        }Ok(result)
    }
    pub fn observation(&self,working:&Tensor,persistent:&Tensor,measurement:&Measurement,source_len:usize,sample:bool)->FieldResult<ObservationUpdate>{
        self.observation_batch(working,persistent,&[measurement],&[source_len],sample)?.pop().ok_or("missing native observation row".into())
    }
    pub fn commit_replay(&self,working:&Tensor,persistent:&Tensor,actual_write:bool)->Tensor{
        if actual_write{working.shallow_clone()}else{Tensor::cat(&[working.narrow(1,0,120),persistent.narrow(1,120,persistent.size()[1]-120)],1)}
    }
    pub fn observation_replay(&self,working:&Tensor,persistent:&Tensor,measurement:&Measurement,source_len:usize,actual_write:bool)->FieldResult<ObservationUpdate>{
        let mut x=self.observation(working,persistent,measurement,source_len,false)?;
        x.persistent=self.commit_replay(&x.working,persistent,actual_write);x.write=actual_write;Ok(x)
    }
    pub fn world_intent(&self,h:&Tensor)->(Tensor,Tensor,Tensor){
        let all=ein("bixyz,rkixyz->brk",&[&self.read_view(h).narrow(1,120,360),self.p("tensor_world_intent")])+self.p("world_intent_bias");
        (all.select(1,0),all.select(1,1).tanh(),all.select(1,3).tanh())
    }
    pub fn communicative_effect(&self,h:&Tensor)->Tensor{ein("bixyz,kixyz->bk",&[&self.read_view(h).narrow(1,120,360),self.p("tensor_expression_effect")])+self.p("expression_effect_bias")}
    pub fn risk(&self,commit:&Tensor,state:&Tensor)->Tensor{
        let x=self.read_view(state).narrow(1,120,360)*(1.+self.read_view(commit).narrow(1,120,360).tanh());
        (ein("bixyz,kixyz->bk",&[&x,self.p("brain_risk")])+self.p("brain_risk_bias")).sigmoid()
    }
    pub fn intent_duration(&self,h:&Tensor)->f64{scalar(&self.lin(&self.brain_features(h),"brain_duration").softplus().squeeze())}
    pub fn intent_at(&self,h:&Tensor,duration:f64)->FieldResult<Intent>{
        if !duration.is_finite()||duration<0.{return Err("invalid actual intent work".into())}
        self.intent_with_span(h,&Tensor::full([],duration,(h.kind(),h.device())))
    }
    pub fn intent_at_batch(&self,h:&Tensor,durations:&[f64])->FieldResult<Vec<Intent>>{
        let n=durations.len();if n==0||h.size()!=[n as i64,self.state_positions(),2,2,2]||durations.iter().any(|d|!d.is_finite()||*d<0.){return Err("invalid independent intent times".into())}
        let (world,goal,participant)=self.world_intent(h);let f=self.brain_features(h);
        let drive=self.lin(&Tensor::cat(&[f,world.shallow_clone(),goal.shallow_clone(),participant.shallow_clone()],-1),"intent_drive");
        let span=Tensor::from_slice(durations).to_device(h.device()).to_kind(h.kind()).reshape([n as i64,1]);
        let state=if self.operator_version>=11{self.query_event(h,&drive,&span,false)?}else{self.native_exposure(h,&drive,&span)?};
        Ok((0..n).map(|i|Intent{state:state.narrow(0,i as i64,1),world:world.narrow(0,i as i64,1),goal:goal.narrow(0,i as i64,1),participant:participant.narrow(0,i as i64,1),duration:durations[i]}).collect())
    }
    pub fn intent(&self,h:&Tensor)->FieldResult<Intent>{
        let span=self.lin(&self.brain_features(h),"brain_duration").softplus().squeeze();
        self.intent_with_span(h,&span)
    }
    fn intent_with_span(&self,h:&Tensor,span:&Tensor)->FieldResult<Intent>{
        let (world,goal,participant)=self.world_intent(h);let f=self.brain_features(h);
        let drive=self.lin(&Tensor::cat(&[f.shallow_clone(),world.shallow_clone(),goal.shallow_clone(),participant.shallow_clone()],-1),"intent_drive");
        let duration=scalar(span);
        let state=if self.operator_version>=11{self.query_event(h,&drive,span,false)?}else{self.native_exposure(h,&drive,span)?};
        Ok(Intent{state,world,goal,participant,duration})
    }
    pub fn motor_signal(&self,intent:&Tensor,slots:usize,slot_offset:usize)->FieldResult<Tensor>{
        if slots==0||slots>4096{return Err("physical capacity outside resource ceiling".into())}
        let x=self.read_view(intent).narrow(1,120,360).reshape([1,1440,2]);let w=self.p("brain_motor").reshape([96,1440,2]);
        let j=Tensor::arange(1440,(x.kind(),x.device()));
        let freq=(-j*(1024f64.ln()/1439.)).exp()*std::f64::consts::PI;
        let phase=(Tensor::arange(slots as i64,(x.kind(),x.device()))+slot_offset as f64).unsqueeze(-1)*freq;
        let p=x.select(-1,0).unsqueeze(-1)*w.select(-1,0).transpose(0,1)+x.select(-1,1).unsqueeze(-1)*w.select(-1,1).transpose(0,1);
        let q=x.select(-1,0).unsqueeze(-1)*w.select(-1,1).transpose(0,1)-x.select(-1,1).unsqueeze(-1)*w.select(-1,0).transpose(0,1);
        Ok(ein("lk,bko->blo",&[&phase.cos(),&p])+ein("lk,bko->blo",&[&phase.sin(),&q])+self.p("brain_motor_bias"))
    }
    pub fn drive(&self,intent:&Tensor,slots:usize,pair_offset:usize,sample:bool)->FieldResult<Drive>{
        let z=self.motor_signal(intent,slots,pair_offset/24)?.squeeze_dim(0);
        let first=2*(pair_offset%24);let cap=slots*48-first;
        let cont=z.narrow(1,0,48).flatten(0,-1).narrow(0,first as i64,cap as i64);
        let loc=z.narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,cap as i64);
        let m=self.p("physical_codec.geometry").int64_value(&[0]) as usize;
        let physical_length=|n:usize|2*((8*n+2*m-1)/(2*m));
        let mut nbytes=0;while physical_length(nbytes+1)<=loc.numel(){nbytes+=1}
        if nbytes==0{return Err("physical capacity too small".into())}
        let indices=Tensor::from_slice(&(1..=nbytes).map(|i|physical_length(i) as i64-1).collect::<Vec<_>>()).to_device(loc.device());
        let c=cont.index_select(0,&indices);let mut logp=loc.sum(loc.kind())*0.;
        let mut k=nbytes;let mut ended=false;
        for i in 0..nbytes{let (go,lp)=sampled_bernoulli(&c.get(i as i64),sample);logp=logp+lp;if !go{k=i+1;ended=true;break}}
        let n=physical_length(k);let scale=self.p("motor_logscale").softplus()+1e-4;
        let (v,amp_lp)=sampled_normal(&loc.narrow(0,0,n as i64),&scale,sample);
        Ok(Drive{wave:v.tanh(),length:n,ended,nbits:k*8,logp:logp+amp_lp,pair_offset,raw:if sample{Some(v)}else{None},slots})
    }
    pub fn demonstrated_boundary_loss(&self,intent:&Tensor,slots:usize,pair_offset:usize,observed_byte_boundaries:&[(usize,bool)])->FieldResult<Tensor>{
        if observed_byte_boundaries.is_empty(){return Ok(zero(intent,&[]))}
        let z=self.motor_signal(intent,slots,pair_offset/24)?.squeeze_dim(0);
        let first=2*(pair_offset%24);let cap=slots*48-first;
        let cont=z.narrow(1,0,48).flatten(0,-1).narrow(0,first as i64,cap as i64);
        let m=self.p("physical_codec.geometry").int64_value(&[0]) as usize;
        let mut terms=Vec::with_capacity(observed_byte_boundaries.len());let mut seen=std::collections::BTreeSet::new();
        for &(i,go) in observed_byte_boundaries{
            if i==0||!seen.insert(i){return Err("invalid/duplicate actual physical boundary".into())}
            let n=8usize.checked_mul(i).ok_or("physical boundary overflow")?;let j=2*((n+2*m-1)/(2*m));
            if j>cap{return Err("actual physical boundary beyond this proposed capacity".into())}
            terms.push(-bernoulli_logp(&cont.get(j as i64-1),go));
        }
        Ok(Tensor::stack(&terms,0).mean(cont.kind()))
    }
    pub fn drive_logp_at(&self,intent:&Tensor,actual:&Drive,slots:usize)->FieldResult<Tensor>{
        let Some(raw)=actual.raw.as_ref() else{return Ok(intent.sum(intent.kind())*0.)};
        if slots!=actual.slots{return Err("actual physical capacity mismatch".into())}
        let z=self.motor_signal(intent,slots,actual.pair_offset/24)?.squeeze_dim(0);
        let first=2*(actual.pair_offset%24);let cap=slots*48-first;
        let cont=z.narrow(1,0,48).flatten(0,-1).narrow(0,first as i64,cap as i64);
        let loc=z.narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,cap as i64);
        let m=self.p("physical_codec.geometry").int64_value(&[0]) as usize;
        let len=|n:usize|2*((8*n+2*m-1)/(2*m));
        if len(actual.nbits/8)!=actual.length{return Err("physical version changes actual decision extent".into())}
        let k=actual.nbits/8;
        let mut p=normal_logp(&loc.narrow(0,0,actual.length as i64),&(self.p("motor_logscale").softplus()+1e-4),raw);
        for i in 1..=k{p=p+bernoulli_logp(&cont.get((len(i)-1) as i64),i<k||!actual.ended);}
        Ok(p)
    }
    pub fn actuate_batch(&self,h:&Tensor,frames:&Tensor)->FieldResult<Tensor>{
        if h.size().len()!=5||frames.size()!=[h.size()[0],48]{return Err("invalid independent actual output batch".into())}
        self.apply_message(h,&self.lin(frames,"motor_return"))
    }
    pub fn actuate(&self,h:&Tensor,frame:&Tensor,elapsed:f64)->FieldResult<Tensor>{
        if frame.size()!=[1,48]||elapsed<0.||!elapsed.is_finite(){return Err("invalid actual output event".into())}
        let drive=self.lin(frame,"motor_return");
        self.apply_message(h,&drive)
    }
    pub fn intervention_logit(&self,intent:&Intent,forecast:&Forecast)->Tensor{
        (self.communicative_effect(&intent.state)+self.communicative_effect(&forecast.acted)-self.communicative_effect(&forecast.natural)).select(-1,0).squeeze()
    }
    pub fn forecast_action(&self,h:&Tensor,intent:&Intent,drive:&Drive,elapsed:f64)->FieldResult<Forecast>{
        if elapsed<0.||!elapsed.is_finite(){return Err("invalid forecast time".into())}
        let clock=Tensor::from_slice(&[0.,elapsed.ln_1p()]).to_kind(h.kind()).to_device(h.device()).reshape([1,2]);
        let time_drive=self.lin(&clock,"position_effect");
        let scratch=self.lin(&self.brain_features(&intent.state),"brain_duration").softplus().squeeze();
        let natural=if self.operator_version>=11{self.query_event(&intent.state,&time_drive,&scratch,false)?}else{self.native_exposure(&intent.state,&time_drive,&scratch)?};
        let mut acted=intent.state.shallow_clone();
        let first=2*(drive.pair_offset%24);let n=drive.length;let frames=(first+n+47)/48;
        let packed=Tensor::cat(&[zero(h,&[first as i64]),drive.wave.shallow_clone(),zero(h,&[(frames*48-first-n) as i64])],0).reshape([frames as i64,48]);
        for j in 0..frames{
            let frame=packed.get(j as i64).reshape([1,48]);
            acted=self.actuate(&acted,&frame,elapsed/frames as f64)?;
        }
        acted=if self.operator_version>=11{self.query_event(&acted,&time_drive,&scratch,false)?}else{self.native_exposure(&acted,&time_drive,&scratch)?};
        let natural_external=self.world_intent(&natural).0;
        let external_prediction=self.world_intent(&acted).0;
        Ok(Forecast{natural_risk:self.risk(h,&natural),action_risk:self.risk(h,&acted),natural,acted,natural_external,external_prediction})
    }
}

#[cfg(test)]
mod tests{
    use super::*;
    use crate::checkpoint::load_checkpoint;
    use crate::physical::{RawSource,PhysicalPacket};
    use tch::Device;
    fn actual_model(kind:Kind)->(Model,Tensor){
        let path=std::env::var_os("UNDEFINED_29_IMPORT").map(std::path::PathBuf::from).expect("set actual 09g import path");
        let ck=load_checkpoint(&path,Device::Cpu).unwrap();
        let params=ck.parameters.into_iter().map(|(k,t)|{
            let requires=t.requires_grad();let v=if t.kind()==Kind::Int64{t}else{t.to_kind(kind)};
            (k,v.detach().set_requires_grad(requires))
        }).collect();
        (Model::new(params,ck.manifest.legacy_geometry.residual_transport_strength).unwrap(),ck.initial.to_kind(kind))
    }
    fn maxdiff(a:&Tensor,b:&Tensor)->f64{scalar(&(a-b).abs().max())}
    #[test]
    fn original_f64_operator_gradient_and_time_equivalence(){
        tch::set_num_threads(1);
        let (m,h)=actual_model(Kind::Double);
        let path=std::env::var_os("UNDEFINED_29_REFERENCE").map(std::path::PathBuf::from)
            .unwrap_or_else(||std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("private/native29_reference/legacy_f64.json"));
        let j:serde_json::Value=serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let tensor=|key:&str,shape:&[i64]|Tensor::from_slice(&j[key].as_array().unwrap().iter().map(|x|x.as_f64().unwrap()).collect::<Vec<_>>()).reshape(shape);
        let msg=tensor("message",&[1,48]).set_requires_grad(true);
        let actual=m.native_step(&h,&msg,0.17).unwrap();
        let expected=tensor("actual_field",&[1,480,2,2,2]);
        let field_error=maxdiff(&actual,&expected);
        let basis=Tensor::arange(h.numel() as i64,(Kind::Double,Device::Cpu)).reshape(h.size()).sin();
        let objective=(&actual*basis).sum(Kind::Double);
        let grads=Tensor::run_backward(&[objective],&[&msg,m.p("tensor_target")],false,false);
        let input_grad_error=maxdiff(&grads[0],&tensor("message_gradient",&[1,48]));
        let target_grad_error=maxdiff(&grads[1],&tensor("target_gradient",&[45,16,2]));
        let internal_error=maxdiff(&m.think(&h,0.17).unwrap(),&tensor("think_field",&[1,480,2,2,2]));
        println!("actual old f64 field max {field_error:e}, input grad max {input_grad_error:e}, target grad max {target_grad_error:e}, independent internal max {internal_error:e}");
        assert!(field_error<2e-7 && input_grad_error<2e-6 && target_grad_error<2e-6 && internal_error<2e-7);
        assert_eq!(maxdiff(&m.think(&h,0.).unwrap(),&h),0.);
        for (a,r) in [(120,20),(280,20),(440,5)]{assert!(in_domain(&unfold(&actual.narrow(1,a,r*8),r)))}
    }
    #[test]
    fn actual_event_message_independence_and_float_gradient(){
        tch::set_num_threads(1);let (m,h)=actual_model(Kind::Float);
        let codec=m.codec().unwrap();let a=PhysicalPacket::new(codec.encode(&RawSource::text("梨"),0).unwrap()).unwrap();
        let b=PhysicalPacket::new(codec.encode(&RawSource::text("灯"),0).unwrap()).unwrap();
        let phi=Tensor::full([1,24],0.41,(Kind::Float,Device::Cpu));
        let ma=a.acquire(2,5,0.,Some(&phi),0.3).unwrap();let mb=b.acquire(2,5,0.,Some(&phi),0.3).unwrap();
        let xa=m.observation_replay(&h,&h,&ma,a.pair_count(),false).unwrap();let xb=m.observation_replay(&h,&h,&mb,b.pair_count(),false).unwrap();
        println!("observed physical distinction {:e}, delivered {:e}, actual temporary brain {:e}",scalar(&(&ma.mean-&mb.mean).norm()),scalar(&(&xa.message-&xb.message).norm()),scalar(&(xa.working.narrow(1,120,360)-xb.working.narrow(1,120,360)).norm()));
        assert!(maxdiff(&ma.mean,&mb.mean)>0. && maxdiff(&xa.message,&xb.message)>0. && maxdiff(&xa.working.narrow(1,120,360),&xb.working.narrow(1,120,360))>0.);
        assert_eq!(maxdiff(&xa.persistent.narrow(1,120,360),&h.narrow(1,120,360)),0.);
        let z=zero(&h,&[1,48]);assert_eq!(maxdiff(&m.apply_message(&h,&z).unwrap(),&h),0.);
        let objective=xa.working.narrow(1,120,360).square().mean(Kind::Float);
        let grad=Tensor::run_backward(&[objective],&[m.p("tensor_eye_input"),m.p("tensor_target"),m.p("feedback_gate.weight")],false,false);
        assert!(grad.iter().all(|v|finite(v)&&scalar(&v.norm())>0.));
        println!("frozen real measurement gradients eye/target/transfer {:?}",grad.iter().map(|v|scalar(&v.norm())).collect::<Vec<_>>());
    }
    #[test]
    fn exact_unit_and_rank_two_1251(){
        let tiny=Tensor::from_slice(&[5e-25f64,0.,0.]).reshape([1,3]);
        assert!((unit(&tiny).norm().double_value(&[])-1.).abs()<1e-14);
        assert_eq!(unit(&Tensor::zeros_like(&tiny)).norm().double_value(&[]),0.);
        let x=Tensor::from_slice(&[0.99f64,0.,0.]).reshape([1,1,3]);
        let b=unit(&tiny);let target=Tensor::from_slice(&[0.85f64]).reshape([1,1]);let rate=Tensor::from_slice(&[0.1f64]).reshape([1,1]);
        let y=rank_one_endpoint(&x,&target,&b,&rate,0.5).unwrap();
        assert!(in_domain(&y));assert!(maxdiff(&x,&y)>0.);
        let z=rank_one_endpoint(&x,&target,&Tensor::zeros_like(&b),&rate,0.5).unwrap();assert_eq!(maxdiff(&x,&z),0.);
        println!("1251 exact tiny unit direction norm 1, zero inactive; rank-two domain valid");
    }
    #[test]
    fn source_relative_history_and_identity_intervention_1251(){
        let(m,h)=actual_model(Kind::Float);let state=h.detach().set_requires_grad(true);
        let e0=Tensor::zeros([1,48],(Kind::Float,Device::Cpu));let e1=Tensor::arange(48,(Kind::Float,Device::Cpu)).sin().reshape([1,48]);
        let a=m.observation_control_with_evidence(&state,40,0.5,1.,0.,0.,Some(&e0),false).unwrap();
        let b=m.observation_control_with_evidence(&state,40,0.5,1.,0.,0.,Some(&e1),false).unwrap();
        let relative=a.mode_logits.get(0)-a.mode_logits.get(2)-b.mode_logits.get(0)+b.mode_logits.get(2);
        let g=Tensor::run_backward(&[relative],&[&state],false,false).remove(0);let n=g.norm().double_value(&[]);assert!(n>0.);
        let i=m.intent(&h).unwrap();let d=Drive{wave:Tensor::zeros([4],(Kind::Float,Device::Cpu)),length:4,ended:true,nbits:8,logp:Tensor::zeros([],(Kind::Float,Device::Cpu)),pair_offset:0,raw:None,slots:1};
        let f=m.forecast_action(&h,&i,&d,0.1).unwrap();
        assert_eq!(maxdiff(&f.natural,&f.acted),0.);assert_eq!(maxdiff(&f.natural_external,&f.external_prediction),0.);
        assert_eq!(maxdiff(&f.natural_risk,&f.action_risk),0.);
        println!("1251 relative source history derivative norm {n:e}; identical physical no-op forecast/mean/risk exactly zero difference");
    }
    #[test]
    fn actual1251_independent_mixed_duration_batch(){
        let dev=if std::env::var("UNDEFINED_TEST_CUDA").ok().as_deref()==Some("1"){assert!(crate::device::cuda_available().unwrap());Device::Cuda(0)}else{Device::Cpu};
        let (cpu,h0)=actual_model(Kind::Float);
        let params=cpu.parameters.iter().map(|(k,v)|(k.clone(),v.to_device(dev).detach().set_requires_grad(v.requires_grad()))).collect();
        let m=Model::new(params,cpu.residual_strength).unwrap();let h=h0.to_device(dev).repeat([3,1,1,1,1]).detach().set_requires_grad(true);
        let o=Tensor::arange(144,(Kind::Float,dev)).sin().reshape([3,48]);let scales=Tensor::from_slice(&[0f32,0.17,0.31]).to_device(dev);
        let batch=m.native_step_batch(&h,&o,&scales).unwrap();
        let rows=Tensor::cat(&(0..3).map(|i|m.native_step(&h.narrow(0,i,1),&o.narrow(0,i,1),scales.double_value(&[i])).unwrap()).collect::<Vec<_>>(),0);
        assert_eq!(maxdiff(&batch.narrow(0,0,1),&h.narrow(0,0,1)),0.);
        let error=maxdiff(&batch,&rows);assert!(error<2e-5);
        let g=Tensor::run_backward(&[batch.narrow(0,1,1).square().sum(Kind::Float)],&[&h],false,false).remove(0);
        assert_eq!(g.narrow(0,0,1).abs().max().double_value(&[]),0.);assert_eq!(g.narrow(0,2,1).abs().max().double_value(&[]),0.);
        println!("1251 per-row native batch {:?} independent durations [0,.17,.31]: err={error:e}; cross-row gradient exactly zero",dev);
    }
    #[test]
    fn actual30_memory_measurement_not_erased_by_dwell_time(){
        tch::set_num_threads(1);let (m,h)=actual_model(Kind::Float);
        let packet=PhysicalPacket::new_ended(m.codec().unwrap().encode(&RawSource::text("真"),0).unwrap()).unwrap();
        let phi=Tensor::full([1,24],0.41,(Kind::Float,Device::Cpu));
        let a=packet.acquire(1,1,0.125,Some(&phi),1e-12).unwrap();
        let b=packet.acquire(1,1,0.125,Some(&phi),2.5).unwrap();
        assert_eq!(a.samples,b.samples);
        let x=m.observation_replay(&h,&h,&a,packet.pair_count(),false).unwrap();
        let y=m.observation_replay(&h,&h,&b,packet.pair_count(),false).unwrap();
        assert_eq!(maxdiff(&x.message,&y.message),0.);
        assert_eq!(maxdiff(&x.working.narrow(1,120,360),&y.working.narrow(1,120,360)),0.);
        let nonzero=scalar(&x.message.norm());assert!(nonzero>0.);
        println!("actual memory acquisition same {} pairs, 1e-12 vs 2.5 sec: message norm {nonzero:e}, brain/message differences exactly zero",a.samples);
    }
    #[test]
    fn actual30_source_time_density_and_witnessed_boundary(){
        tch::set_num_threads(1);tch::manual_seed(30012);let(m,h)=actual_model(Kind::Float);
        let a=m.observation_control_at(&h,40,0.,0.,0.,0.,false).unwrap();
        let b=m.observation_control_at(&h,40,0.,0.,1.25,1.,false).unwrap();
        let context=maxdiff(&a.mode_logits,&b.mode_logits);assert!(context>0.);
        let sampled=m.observation_control_at(&h,40,0.,0.,1.25,1.,true).unwrap();
        let replay=m.observation_logp_at_context(&h,40,0.,0.,1.25,1.,&sampled.snapshot()).unwrap();
        assert!(maxdiff(&replay,&sampled.logp)<1e-4);
        let intent=m.intent(&h).unwrap();
        let missing=m.demonstrated_boundary_loss(&intent.state,2,0,&[]).unwrap();
        assert_eq!(scalar(&missing),0.);assert!(!missing.requires_grad());
        let observed=m.demonstrated_boundary_loss(&intent.state,2,0,&[(1,true),(2,false)]).unwrap();
        let grads=Tensor::run_backward(&[observed],&[m.p("brain_motor"),m.p("brain_motor_bias")],false,false);
        assert!(grads.iter().all(|g|finite(g)&&scalar(&g.norm())>0.));
        println!("same-length source event distinction {context:e}; witnessed physical boundary grad native brain {:?}, unobserved zero/no gradient",grads.iter().map(|g|scalar(&g.norm())).collect::<Vec<_>>());
    }
    #[test]
    fn actual_sampled_control_and_physical_drive_density(){
        tch::set_num_threads(1);tch::manual_seed(29117);
        let (m,h)=actual_model(Kind::Float);
        let mut found=None;
        for _ in 0..128{let c=m.observation_control(&h,18,0.,0.,true).unwrap();if c.mode==0{found=Some(c);break}}
        let c=found.expect("actual sampled look has support");
        let lp=m.observation_logp_at(&h,18,0.,0.,&c.snapshot()).unwrap();
        println!("actual full-control density replay difference {:e}",maxdiff(&lp,&c.logp));
        assert!(maxdiff(&lp,&c.logp)<1e-4);
        let gr=Tensor::run_backward(&[lp],&[m.p("observation_action.weight"),m.p("gaze_center.weight"),m.p("observation_phase_step.weight")],false,false);
        for g in &gr{assert!(finite(g)&&scalar(&g.norm())>0.)}
        let w=&gr[0];
        for row in [0,3,4,6,7,9,10]{assert!(scalar(&w.get(row).norm())>0.,"control row {row} lacks actual score")}
        let intent=m.intent(&h).unwrap();
        let d=m.drive(&intent.state,2,3,true).unwrap();
        let dl=m.drive_logp_at(&intent.state,&d.snapshot(),2).unwrap();
        println!("actual physical drive density replay difference {:e} pair offset {}",maxdiff(&dl,&d.logp),d.pair_offset);
        assert!(maxdiff(&dl,&d.logp)<1e-4 && d.pair_offset==3);
    }

    #[test]
    #[ignore = "actual CUDA hardware audit only; set UNDEFINED_TEST_CUDA=1"]
    fn cuda_actual_native_value_gradient_and_work(){
        if std::env::var("UNDEFINED_TEST_CUDA").ok().as_deref()!=Some("1"){println!("CUDA audit NOT EXECUTED");return;}
        assert!(crate::device::cuda_available().unwrap(),"requested physical CUDA backend is not available");
        tch::set_num_threads(1);
        let (cpu,h)=actual_model(Kind::Float);
        let gpu_device=Device::Cuda(0);
        let smi=||std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"]).output().ok().map(|v|String::from_utf8_lossy(&v.stdout).trim().to_string()).unwrap_or_default();
        let start_mem=smi();
        let params=cpu.parameters.iter().map(|(k,v)|(k.clone(),v.to_device(gpu_device).detach().set_requires_grad(v.requires_grad()))).collect();
        let gpu=Model::new(params,cpu.residual_strength).unwrap();let gh=h.to_device(gpu_device);
        let source=PhysicalPacket::new(cpu.codec().unwrap().encode(&RawSource::text("真实物理信号"),0).unwrap()).unwrap();
        let message=source.acquire(4,3,0.,Some(&Tensor::full([1,24],0.41,(Kind::Float,Device::Cpu))),0.3).unwrap().mean.detach();
        let cm=message.copy().set_requires_grad(true);let gm=message.to_device(gpu_device).detach().set_requires_grad(true);
        let co=cpu.native_step(&h,&cm,0.17).unwrap();let go=gpu.native_step(&gh,&gm,0.17).unwrap();
        assert_eq!(go.device(),gpu_device);tch::Cuda::synchronize(0);
        let b=Tensor::arange(h.numel() as i64,(Kind::Float,Device::Cpu)).reshape(h.size()).sin();
        let cg=Tensor::run_backward(&[(&co*&b).sum(Kind::Float)],&[&cm,cpu.p("tensor_target")],false,false);
        let gg=Tensor::run_backward(&[(&go*b.to_device(gpu_device)).sum(Kind::Float)],&[&gm,gpu.p("tensor_target")],false,false);
        tch::Cuda::synchronize(0);
        let field=maxdiff(&co,&go.to_device(Device::Cpu));
        let dg=maxdiff(&cg[0],&gg[0].to_device(Device::Cpu));let tg=maxdiff(&cg[1],&gg[1].to_device(Device::Cpu));
        let during_mem=smi();
        let n=20;let cpu_time=tch::no_grad(||{let t=std::time::Instant::now();for _ in 0..n{let _=cpu.native_step(&h,&message,0.17).unwrap();}t.elapsed().as_secs_f64()});
        let gpu_time=tch::no_grad(||{let mg=message.to_device(gpu_device);tch::Cuda::synchronize(0);let t=std::time::Instant::now();for _ in 0..n{let _=gpu.native_step(&gh,&mg,0.17).unwrap();}tch::Cuda::synchronize(0);t.elapsed().as_secs_f64()});
        let ct=cpu.think(&h,0.11).unwrap();let gt=gpu.think(&gh,0.11).unwrap();
        let temporal=maxdiff(&ct,&gt.to_device(Device::Cpu));
        println!("CUDA actual device={:?} count={} native f32 max field={field:e} input_gradient={dg:e} target_gradient={tg:e} internal_time={temporal:e}; {n} real operations CPU {cpu_time:.6}s GPU {gpu_time:.6}s, actual device memory.used/utilization before {start_mem:?} live {during_mem:?}",go.device(),tch::Cuda::device_count());
        assert!(field<2e-5&&dg<2e-4&&tg<2e-4&&temporal<2e-5);
    }

    #[test]
    #[ignore="requested actual CUDA parallel independent native operation audit"]
    fn cuda_batch_parallel_audit(){
        if std::env::var("UNDEFINED_TEST_CUDA").ok().as_deref()!=Some("1"){println!("CUDA batch audit NOT EXECUTED");return;}
        assert!(crate::device::cuda_available().unwrap());
        tch::set_num_threads(1);
        let (cpu,h)=actual_model(Kind::Float);let dev=Device::Cuda(0);
        let params=cpu.parameters.iter().map(|(k,v)|(k.clone(),v.to_device(dev).detach().set_requires_grad(v.requires_grad()))).collect();
        let gpu=Model::new(params,cpu.residual_strength).unwrap();
        let smi=||std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"]).output().ok().map(|v|String::from_utf8_lossy(&v.stdout).trim().to_string()).unwrap_or_default();
        let memory0=smi();
        for n in [1i64,8,32,128]{
            let hc=h.repeat([n,1,1,1,1]); // independent same starting H, no larger field
            let mc=(Tensor::arange(n*48,(Kind::Float,Device::Cpu)).reshape([n,48])*0.031).sin()*0.35;
            let hg=hc.to_device(dev);let mg=mc.to_device(dev);
            let repeats=if n<=8{20}else{8};
            let (v0,tc)=tch::no_grad(||{let t=std::time::Instant::now();let mut v=hc.shallow_clone();for _ in 0..repeats{v=cpu.native_step(&hc,&mc,0.17).unwrap();}(v,t.elapsed().as_secs_f64())});
            let (v1,tg)=tch::no_grad(||{tch::Cuda::synchronize(0);let t=std::time::Instant::now();let mut v=hg.shallow_clone();for _ in 0..repeats{v=gpu.native_step(&hg,&mg,0.17).unwrap();}tch::Cuda::synchronize(0);(v,t.elapsed().as_secs_f64())});
            let err=maxdiff(&v0,&v1.to_device(Device::Cpu));
            let one=cpu.native_step(&hc.narrow(0,n-1,1),&mc.narrow(0,n-1,1),0.17).unwrap();
            let sep=maxdiff(&one,&v0.narrow(0,n-1,1));
            println!("actual parallel batch {n} repeats={repeats}: CPU={:.4} states/s total={tc:.6}s; GPU={:.4} states/s total={tg:.6}s, device={:?}; CPU/GPU max={err:e}, independent batch/single max={sep:e}; actual GPU memory.used/utilization baseline {memory0:?} current {:?}",
                n as f64*repeats as f64/tc,n as f64*repeats as f64/tg,v1.device(),smi());
            assert!(err<3e-5&&sep<3e-5);
        }
    }
}

#[cfg(test)]mod conditional_v10_tests{
    use super::*;
    use tch::Device;
    use crate::{checkpoint::{load_checkpoint,save_checkpoint},physical::{RawSource,PhysicalPacket},learn::migrate_native_v10};
    fn dev()->Device{if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){assert!(crate::device::cuda_available().unwrap());Device::Cuda(0)}else{Device::Cpu}}
    fn err(a:&Tensor,b:&Tensor)->f64{(a-b).abs().max().double_value(&[])}
    fn t(v:&[f64],shape:&[i64],d:Device)->Tensor{Tensor::from_slice(v).reshape(shape).to_device(d)}
    fn dense_flow(x:&Tensor,g:&Tensor,r:&Tensor,s:f64)->Tensor{
        let a=outer(g,r);let nr=x.size()[1];let nc=x.size()[2];let d=x.device();let k=x.kind();
        let z=Tensor::cat(&[Tensor::cat(&[Tensor::zeros([1,nr,nr],(k,d)),a.shallow_clone()],2),Tensor::cat(&[a.transpose(-1,-2),Tensor::zeros([1,nc,nc],(k,d))],2)],1);
        let e=(z*s).matrix_exp();let top=e.narrow(1,0,nr);let bot=e.narrow(1,nr,nc);
        let aa=top.narrow(2,0,nr).matmul(x)+top.narrow(2,nr,nc);
        let cc=bot.narrow(2,0,nr).matmul(x)+bot.narrow(2,nr,nc);
        Tensor::linalg_solve(&cc.transpose(-1,-2),&aa.transpose(-1,-2),true).transpose(-1,-2)
    }
    #[test]fn native10_exact_rank_one_flow_and_boundary_gradient(){
        let d=dev();let x=t(&[0.2,-0.3,0.1,0.4],[1,2,2].as_slice(),d);let g=t(&[0.4,-0.1],[1,2].as_slice(),d);let r=t(&[0.7,0.3],[1,2].as_slice(),d);let s=t(&[0.61],[1,1].as_slice(),d);
        let y=conditional_rank_one_flow(&x,&g,&r,&s).unwrap();let z=dense_flow(&x,&g,&r,0.61);
        let half=conditional_rank_one_flow(&x,&g,&r,&(&s/2.)).unwrap();let double=conditional_rank_one_flow(&half,&g,&r,&(&s/2.)).unwrap();
        assert!(err(&y,&z)<1e-12);assert!(err(&y,&double)<1e-12);
        let g0=Tensor::zeros_like(&g).set_requires_grad(true);let y0=conditional_rank_one_flow(&x,&g0,&r,&s).unwrap();assert_eq!(err(&y0,&x),0.);
        let grad=Tensor::run_backward(&[y0.sum(Kind::Double)],&[&g0],false,false).remove(0);assert!(finite(&grad)&&scalar(&grad.norm())>0.);
        let gg=g.detach().set_requires_grad(true);let y=conditional_rank_one_flow(&x,&gg,&r,&s).unwrap();let grad2=Tensor::run_backward(&[y.sum(Kind::Double)],&[&gg],false,false).remove(0);
        let gg2=g.detach().set_requires_grad(true);let dense=dense_flow(&x,&gg2,&r,0.61);let gd=Tensor::run_backward(&[dense.sum(Kind::Double)],&[&gg2],false,false).remove(0);assert!(err(&grad2,&gd)<1e-11);
        let bx=t(&[0.995],[1,1,1].as_slice(),d);let bg=t(&[0.7],[1,1].as_slice(),d).set_requires_grad(true);let br=t(&[1.],[1,1].as_slice(),d);let bs=t(&[0.6],[1,1].as_slice(),d);
        let by=conditional_rank_one_flow(&bx,&bg,&br,&bs).unwrap();let bd=Tensor::run_backward(&[by.sum(Kind::Double)],&[&bg],false,false).remove(0);
        assert!(in_domain(&by)&&scalar(&bd)>0.);println!("v10 {d:?} exact dense error {:e}, frozen semigroup {:e}, gradient {:e}, zero derivative norm {:e}, near edge value {} / gradient {}",err(&y,&z),err(&y,&double),err(&grad2,&gd),scalar(&grad.norm()),scalar(&by),scalar(&bd));
    }
    #[test]fn native10_reciprocal_weak_field_and_left_gram(){
        let d=dev();let kind=Kind::Double;let a=Tensor::arange(24,(kind,d)).sin().reshape([1,3,8])*0.2;let b=Tensor::arange(24,(kind,d)).cos().reshape([1,3,8])*0.2;let mut n=vec![];
        for eps in [0.1,0.05]{let pair=Tensor::stack(&[&a*eps,&b*eps],1);let out=conditional_cross_rotation(&pair,&t(&[0.8],[1,1].as_slice(),d),&t(&[0.6],[].as_slice(),d)).unwrap();let gram=err(&pair.matmul(&pair.transpose(-1,-2)),&out.matmul(&out.transpose(-1,-2)));assert!(gram<1e-13);n.push(scalar(&(&out-pair).norm()));}
        let ratio=n[0]/n[1];assert!((ratio-8.).abs()<0.2);println!("v10 {d:?} weak-state cubic increments {:?}; doubled amplitude ratio {ratio}",n);
    }
    #[test]fn native10_actual_217_gpu_paired_flow_controls_and_migration(){
        let d=dev();tch::set_num_threads(1);let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR"));let path=root.join("private/native30_course_09i");
        let old_manifest=std::fs::read(path.join("manifest.json")).unwrap();let old_payload=std::fs::read(path.join("tensors.bin")).unwrap();let mut ck=load_checkpoint(&path,d).unwrap();assert_eq!(ck.optimizer.steps,217);
        let h=ck.runtime.as_ref().unwrap().working.detach().copy();let old_params=ck.parameters.iter().map(|(k,v)|(k.clone(),v.detach().copy().set_requires_grad(v.requires_grad()))).collect::<BTreeMap<_,_>>();let residual=ck.manifest.legacy_geometry.residual_transport_strength;
        let copy=|p:&BTreeMap<String,Tensor>|p.iter().map(|(k,v)|(k.clone(),v.detach().copy().set_requires_grad(v.requires_grad()))).collect();
        let old=Model::new_at(copy(&old_params),residual,9).unwrap();let new_uncal=Model::new_at(copy(&old_params),residual,10).unwrap();
        let (audit,scales)=migrate_native_v10(&mut ck.parameters,&mut ck.optimizer).unwrap();assert_eq!(audit.current_geometry,10);assert!(ck.optimizer.moments.is_empty());assert_eq!(ck.optimizer.steps,217);
        assert!(ck.parameters.iter().all(|(k,v)|k=="tensor_expression_effect"||k=="expression_effect_bias"||v.equal(&old_params[k])));
        let new=Model::new_at(copy(&ck.parameters),residual,10).unwrap();let scale=Tensor::from_slice(&scales).to_kind(h.kind()).to_device(d);
        let baseline=new_uncal.communicative_effect(&h);let calibrated=new.communicative_effect(&h);assert!(err(&baseline,&(&calibrated*&scale))<1e-2);
        let codec=old.codec().unwrap();let source=PhysicalPacket::new(codec.encode(&RawSource::text("新的物理条件 a7 / B2"),0).unwrap()).unwrap();let phi=Tensor::full([1,24],0.61,(h.kind(),d));let m=source.acquire(4,4,0.2,Some(&phi),0.31).unwrap();
        let mut states=Vec::new();let mut rates=Vec::new();let mut comparisons=Vec::new();
        for (label,model) in [("oldF/old_control",&old),("newF/old_control",&new_uncal),("newF/migrated_control",&new)]{
            let start=std::time::Instant::now();let obs=model.observation_replay(&h,&h,&m,source.pair_count(),false).unwrap();let working=model.think(&obs.working,0.17).unwrap();let i=model.intent_at(&working,0.15).unwrap();
            tch::manual_seed(125110);let drive=model.drive(&i.state,2,0,true).unwrap();let f=model.forecast_action(&working,&i,&drive,0.1).unwrap();let l=model.intervention_logit(&i,&f);let term=model.communicative_effect(&i.state).select(-1,1).squeeze();
            let p=(scalar(&l.sigmoid()),scalar(&term.sigmoid()));tch::manual_seed(125111);let mut accept=0;let mut done=0;for _ in 0..128{if sampled_bernoulli(&l,true).0{accept+=1;}if model.terminal_control(&i.state,true).0{done+=1;}}
            let hdiff=scalar(&(&i.state-&h).norm());let orig=scalar(&model.communicative_effect(&h).select(-1,1).squeeze());println!("v10 paired {label} {d:?}: physical acquired {} message norm {}, H update {}, scores {}/{} initial terminal {}, probabilities {:?}, actual sampled accept {accept}/128 terminal {done}/128, time {:.4}s",m.samples,scalar(&obs.message.norm()),hdiff,scalar(&l),scalar(&term),orig,p,start.elapsed().as_secs_f64());
            states.push(i.state.detach());rates.push(p);comparisons.push((accept,done));
            let q=zero(&h,&[1,48]);assert_eq!(err(&model.apply_message(&h,&q).unwrap(),&h),0.);
            let v=obs.message.detach().set_requires_grad(true);let result=model.native_step(&h,&v,0.3).unwrap();let obj=(&result*Tensor::arange(result.numel() as i64,(h.kind(),d)).sin().reshape(result.size())).sum(h.kind());
            let grad=Tensor::run_backward(&[obj],&[&v,model.p("tensor_target"),model.p("duration")],false,false);assert!(grad.iter().all(|g|finite(g)&&scalar(&g.norm())>0.));println!("v10 paired {label} actual gradient norms {:?}",grad.iter().map(|g|scalar(&g.norm())).collect::<Vec<_>>());
        }
        assert!(err(&states[0],&states[1])>1e-6);assert_eq!(err(&states[1],&states[2]),0.);assert!(rates[2].0>0.&&rates[2].0<1.&&rates[2].1>0.&&rates[2].1<1.);assert!(comparisons[2].0>0&&comparisons[2].1>0);
        let tmp=std::env::temp_dir().join(format!("undefined-v10-migration-{}",std::process::id()));assert!(!tmp.exists());save_checkpoint(&ck,&tmp).unwrap();let restored=load_checkpoint(&tmp,d).unwrap();assert_eq!(restored.optimizer.native_geometry_version,10);assert_eq!(err(&restored.runtime.as_ref().unwrap().working,&h),0.);assert_eq!(restored.optimizer.steps,217);assert!(restored.optimizer.moments.is_empty());
        std::fs::remove_file(tmp.join("manifest.json")).unwrap();std::fs::remove_file(tmp.join("tensors.bin")).unwrap();std::fs::remove_dir(&tmp).unwrap();
        assert_eq!(std::fs::read(path.join("manifest.json")).unwrap(),old_manifest);assert_eq!(std::fs::read(path.join("tensors.bin")).unwrap(),old_payload);println!("v10 old parent unchanged; 66/68 tensors exact, 2 expression rows reunitized scales {:?}, {} mixed-path moment blocks reset, actual working state and global217 clock exact",scales,audit.reset_changed_moments.len());
    }
}
#[cfg(test)]mod native10_09k_exact_failure{
    use super::*;
    use crate::{checkpoint::load_checkpoint,physical::{PhysicalPacket,RawSource},learn::migrate_native_v10};
    use tch::Device;
    #[test]fn native10_09k_reproduce_task13_actual_pending_observation(){
        let dev=if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){assert!(crate::device::cuda_available().unwrap());Device::Cuda(0)}else{Device::Cpu};tch::set_num_threads(1);
        let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR"));let mut cp=load_checkpoint(&root.join("private/native30_course_09i"),dev).unwrap();migrate_native_v10(&mut cp.parameters,&mut cp.optimizer).unwrap();
        let h=cp.runtime.as_ref().unwrap().working.detach().copy();let p=cp.runtime.as_ref().unwrap().persistent.detach().copy();let model=Model::new_at(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength,10).unwrap();
        let path=std::path::Path::new("E:/shenqi/台账/Alpha隐空间研究_20261230/复核_20261231/native32_core_09k/actual.jsonl");
        let log=std::fs::read_to_string(path).unwrap();let rows=log.lines().map(|l|serde_json::from_str::<serde_json::Value>(l).unwrap()).filter(|v|v["context"]=="independent-0013").collect::<Vec<_>>();
        let text=rows.iter().find(|v|v["event"]=="actual_attempt_before_feedback").unwrap()["presentation"].as_str().unwrap();let control=rows.iter().find(|v|v["record"]["seq"]==2).unwrap()["record"]["kind"]["ObservationChoice"].clone();
        let phase=Tensor::from_slice(&control["raw_latents"].as_array().unwrap()[3..].iter().map(|x|x.as_f64().unwrap()).collect::<Vec<_>>()).to_kind(h.kind()).to_device(dev).reshape([1,24]);
        let packet=PhysicalPacket::new(model.codec().unwrap().encode(&RawSource::text(text),0).unwrap()).unwrap();assert_eq!(packet.pair_count(),530);
        let m=packet.acquire(control["center"].as_u64().unwrap() as usize,control["radius"].as_u64().unwrap() as usize,control["precision"].as_f64().unwrap(),Some(&phase),control["duration"].as_f64().unwrap()).unwrap();assert_eq!(m.samples,423);
        let think=rows.iter().find(|v|v["record"]["seq"]==6).unwrap()["record"]["kind"]["Think"]["duration"].as_f64().unwrap();let intent=rows.iter().find(|v|v["record"]["seq"]==10).unwrap()["record"]["kind"]["IntentComputed"]["duration"].as_f64().unwrap();
        let working=model.think(&h,think).unwrap();let w=model.intent_at(&working,intent).unwrap().state;
        let (context,_)=model.eye_context(&w,&m,packet.pair_count()).unwrap();let msg=(model.eye_result(&context)-model.eye_result(&w))*model.transmission(&context);
        println!("09k exact task13 pending source1 decision2: measured {} pairs, duration {}, prior thought {}, intent {}, received amplitude {}",m.samples,m.duration,think,intent,scalar(&msg.norm()));
        let result=model.observation_replay(&w,&p,&m,packet.pair_count(),false);
        match result{Err(e)=>println!("09k actual condition reproducible: {e}"),Ok(up)=>println!("09k pending measurement replay succeeded, state diff {}",scalar(&(&up.working-&w).norm()))}
    }
}
#[cfg(test)]mod v11_1336_tests{
    use super::*;use crate::checkpoint::{load_checkpoint,save_checkpoint};use crate::physical::{RawSource,PhysicalPacket};use tch::Device;
    fn dev()->Device{if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){assert!(crate::device::cuda_available().unwrap());Device::Cuda(0)}else{Device::Cpu}}
    fn err(a:&Tensor,b:&Tensor)->f64{(a-b).abs().max().double_value(&[])}
    fn margin(x:&Tensor)->f64{let x=x.to_kind(Kind::Double);let gram=Tensor::eye(x.size()[2],(Kind::Double,x.device()))-x.transpose(-1,-2).matmul(&x);gram.linalg_eigvalsh("L").min().double_value(&[])}
    #[test]fn v11_ellipsoid_orthogonal_exact_and_gradient(){let d=dev();let x=Tensor::from_slice(&[0.5f64,0.,0.,0.]).reshape([1,2,2]).to_device(d);let b=Tensor::from_slice(&[0.,1f64]).reshape([1,2]).to_device(d);let u=Tensor::from_slice(&[0.816496580927726f64,0.]).reshape([1,2]).to_device(d).set_requires_grad(true);let s=Tensor::full([1,1],30.,(Kind::Double,d));let y=ellipsoid_write(&x,&b,&u,&s).unwrap();assert_eq!(err(&x.select(2,0),&y.select(2,0)),0.);assert!((y.double_value(&[0,0,1])-0.5).abs()<1e-12);assert!(margin(&y)>0.);let grad=Tensor::run_backward(&[y.sum(Kind::Double)],&[&u],false,false).remove(0);assert!(finite(&grad)&&scalar(&grad.norm())>0.);assert_eq!(err(&x,&ellipsoid_write(&x,&b,&u,&Tensor::zeros_like(&s)).unwrap()),0.);println!("1336 {d:?}: old orthogonal relationship exact, new value {}, margin {}, true target grad {}",y.double_value(&[0,0,1]),margin(&y),scalar(&grad.norm()));}
    #[test]fn v11_1336_actual_217_and_09k_physical_replay(){
        let d=dev();let root=std::path::Path::new(env!("CARGO_MANIFEST_DIR"));let path=root.join("private/native30_course_09i");let old=std::fs::read(path.join("manifest.json")).unwrap();let mut cp=load_checkpoint(&path,d).unwrap();let h0=cp.runtime.as_ref().unwrap().working.detach().copy();let p0=cp.runtime.as_ref().unwrap().persistent.detach().copy();let audit=crate::migrate_query_history(&mut cp).unwrap();assert_eq!(cp.optimizer.steps,217);assert_eq!(cp.parameters.len(),78);assert!(cp.optimizer.moments.is_empty());
        let h=cp.runtime.as_ref().unwrap().working.shallow_clone();let p=cp.runtime.as_ref().unwrap().persistent.shallow_clone();assert_eq!(err(&h.narrow(1,0,480),&h0),0.);assert_eq!(err(&p.narrow(1,0,480),&p0),0.);let model=Model::new_at(cp.parameters.iter().map(|(n,x)|(n.clone(),x.shallow_clone())).collect(),cp.manifest.legacy_geometry.residual_transport_strength,11).unwrap();
        let a=model.think(&h,0.17024902999401093).unwrap();let w=model.intent_at(&a,0.6594282984733582).unwrap().state;assert_eq!(err(&w.narrow(1,0,480),&h0),0.);let hdiff=err(&w.narrow(1,480,6),&h.narrow(1,480,6));assert!(hdiff>0.);
        let pathlog=std::env::var("UNDEFINED_09K_LOG").unwrap_or_else(|_|"E:/shenqi/台账/Alpha隐空间研究_20261230/复核_20261231/native32_core_09k/actual.jsonl".into());let log=std::fs::read_to_string(pathlog).unwrap();let rows=log.lines().map(|l|serde_json::from_str::<serde_json::Value>(l).unwrap()).filter(|v|v["context"]=="independent-0013").collect::<Vec<_>>();let text=rows.iter().find(|v|v["event"]=="actual_attempt_before_feedback").unwrap()["presentation"].as_str().unwrap();let control=rows.iter().find(|v|v["record"]["seq"]==2).unwrap()["record"]["kind"]["ObservationChoice"].clone();let phase=Tensor::from_slice(&control["raw_latents"].as_array().unwrap()[3..].iter().map(|x|x.as_f64().unwrap()).collect::<Vec<_>>()).to_kind(h.kind()).to_device(d).reshape([1,24]);let codec=model.codec().unwrap();let packet=PhysicalPacket::new(codec.encode(&RawSource::text(text),0).unwrap()).unwrap();let m=packet.acquire(control["center"].as_u64().unwrap() as usize,control["radius"].as_u64().unwrap() as usize,control["precision"].as_f64().unwrap(),Some(&phase),control["duration"].as_f64().unwrap()).unwrap();assert_eq!(m.samples,423);
        let obs=model.observation_replay(&w,&p,&m,packet.pair_count(),false).unwrap();let mut current=obs.working.detach();let mut min_margin=1.;for (st,r) in [(120,20),(280,20),(440,5)]{min_margin=f64::min(min_margin,margin(&unfold(&current.narrow(1,st,r*8),r)));}let truth=rows.iter().find(|v|v["event"]=="actual_verified_explanation").unwrap()["explanation"].as_str().unwrap();let feedback=PhysicalPacket::new(codec.encode(&RawSource::text(truth),530).unwrap()).unwrap();tch::manual_seed(1336);
        for _ in 0..32{let c=model.observation_control(&current,feedback.pair_count(),0.,0.,true).unwrap();if c.mode==0{let measure=feedback.acquire(c.center,c.radius,c.precision,Some(&c.phase),c.duration).unwrap();current=model.observation_replay(&current,&p,&measure,feedback.pair_count(),false).unwrap().working.detach();}else{current=model.think(&current,c.duration).unwrap().detach();}for (st,r) in [(120,20),(280,20),(440,5)]{min_margin=f64::min(min_margin,margin(&unfold(&current.narrow(1,st,r*8),r)));}}
        let gradstate=model.observation_replay(&w,&p,&m,packet.pair_count(),false).unwrap().working;let score=model.communicative_effect(&gradstate).square().sum(h.kind());let grads=Tensor::run_backward(&[score],&[model.p("query_K"),model.p("query_A"),model.p("query_V1"),model.p("query_w")],false,false);assert!(grads.iter().all(|g|finite(g)&&scalar(&g.norm())>0.));assert!(min_margin>0.);
        let tmp=std::env::temp_dir().join(format!("undefined-v11-actual-{}",std::process::id()));assert!(!tmp.exists());save_checkpoint(&cp,&tmp).unwrap();let next=load_checkpoint(&tmp,d).unwrap();assert_eq!(next.optimizer.native_geometry_version,11);assert_eq!(err(&next.runtime.as_ref().unwrap().working,&h),0.);std::fs::remove_file(tmp.join("manifest.json")).unwrap();std::fs::remove_file(tmp.join("tensors.bin")).unwrap();std::fs::remove_dir(&tmp).unwrap();assert_eq!(std::fs::read(path.join("manifest.json")).unwrap(),old);
        println!("1336 {d:?} actual217 migration, same 09k pending physical 423 pairs +32 frozen actual controls, min Gram margin {min_margin:e}, pure h advance {hdiff:e}, gradients {:?}, old state preserved; {}",grads.iter().map(|g|scalar(&g.norm())).collect::<Vec<_>>(),audit);
    }
}
#[cfg(test)]mod actual_information_v12_tests{
 use super::*;use tch::Device;use crate::{checkpoint::load_checkpoint,physical::{RawSource,PhysicalPacket},learn::migrate_native_v12};
 #[test]fn information_v12_distinct_pair_and_ordered_overlapping_frames(){
    let dev=if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){assert!(crate::device::cuda_available().unwrap());Device::Cuda(0)}else{Device::Cpu};tch::set_num_threads(1);
    let path=std::path::Path::new("private/native33_v11_09l");let mut cp=load_checkpoint(path,dev).unwrap();assert_eq!(cp.optimizer.steps,218);let h=cp.runtime.as_ref().unwrap().working.shallow_clone();let p=cp.runtime.as_ref().unwrap().persistent.shallow_clone();let copy=|p:&BTreeMap<String,Tensor>|p.iter().map(|(k,v)|(k.clone(),v.detach().copy().set_requires_grad(v.requires_grad()))).collect();let old=Model::new_at(copy(&cp.parameters),cp.manifest.legacy_geometry.residual_transport_strength,11).unwrap();let audit=migrate_native_v12(&mut cp.parameters,&mut cp.optimizer).unwrap();let new=Model::new_at(copy(&cp.parameters),cp.manifest.legacy_geometry.residual_transport_strength,12).unwrap();let codec=old.codec().unwrap();
    let a=PhysicalPacket::new(codec.encode(&RawSource::text(&format!("A{}"," same physical field ".repeat(8))),0).unwrap()).unwrap();let b=PhysicalPacket::new(codec.encode(&RawSource::text(&format!("B{}"," same physical field ".repeat(8))),0).unwrap()).unwrap();assert_eq!(a.pair_count(),b.pair_count());let n=a.pair_count();let phase=Tensor::full([1,24],0.47,(h.kind(),dev));
    let all_a=a.acquire(n/2,n,0.,Some(&phase),0.1).unwrap();let all_b=b.acquire(n/2,n,0.,Some(&phase),0.1).unwrap();let separation=(&all_a.pairs.values-&all_b.pairs.values).square().sum_dim_intlist(&[-1i64][..],false,h.kind());let key=separation.argmax(0,false).int64_value(&[]) as usize;assert!(separation.max().double_value(&[])>0.);let ma=a.acquire(key,0,0.,Some(&phase),0.1).unwrap();let mb=b.acquire(key,0,0.,Some(&phase),0.1).unwrap();
    for (name,model) in [("v11 old",&old),("v12 effective",&new)]{let mut results=vec![];for (x,y) in [(&ma,&mb),(&all_a,&all_b)]{let u=model.observation_replay(&h,&p,x,n,false).unwrap();let v=model.observation_replay(&h,&p,y,n,false).unwrap();let delta=(&u.working-&v.working).narrow(1,120,u.working.size()[1]-120).norm().double_value(&[]);let msg=(&u.message-&v.message).norm().double_value(&[]);assert!(delta.is_finite()&&delta>0.);results.push((x.samples,msg,delta));}println!("information {name} {dev:?}, same true physical single/full measured pair separation key={key}, (pairs, message difference, brain/query difference) {results:?}");}
    let v=new.think_batch(&h.repeat([2,1,1,1,1]),&[0.2,0.3]).unwrap();assert_eq!(new.intent_at_batch(&v,&[0.1,0.2]).unwrap().len(),2);println!("information v12 intent batch actual two rows, no 480-layout fault; migration steps {}, calibration rows {:?}",cp.optimizer.steps,audit.1);
 }
}
#[cfg(test)]mod wide_1432_smoke{
 use super::*;use tch::Device;use crate::{checkpoint::load_checkpoint,physical::{RawSource,PhysicalPacket}};
 #[test]fn wide_1432_actual218_gpu_and_fixed_order(){
    let dev=if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){assert!(crate::device::cuda_available().unwrap());Device::Cuda(0)}else{Device::Cpu};tch::set_num_threads(1);
    let root=std::path::Path::new("private/native34_v12_info_1m_218");let mut cp=load_checkpoint(root,dev).unwrap();let old=cp.runtime.as_ref().unwrap().working.shallow_clone();let oldp=cp.runtime.as_ref().unwrap().persistent.shallow_clone();let small=Model::new_at(cp.parameters.iter().map(|(n,x)|(n.clone(),x.shallow_clone())).collect(),cp.manifest.legacy_geometry.residual_transport_strength,12).unwrap();crate::migrate_current(&mut cp).unwrap();let wide=Model::new_at(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength,13).unwrap();let h=cp.runtime.as_ref().unwrap().working.shallow_clone();let p=cp.runtime.as_ref().unwrap().persistent.shallow_clone();assert_eq!(h.size(),[1,644,2,2,2]);assert_eq!(wide.parameters.len(),79);assert_eq!(cp.optimizer.steps,218);
    let count:usize=wide.parameters.values().map(|x|x.numel()).sum();let active:usize=wide.parameters.values().filter(|x|x.requires_grad()).map(|x|x.numel()).sum();assert_eq!(count,5013486);assert_eq!(active,4574123);
    let mut err=0f64;for (st,r) in [(120,20),(280,20),(440,5)]{let w=unfold(&h.narrow(1,st,r*8),r).to_kind(Kind::Double);let (e,v)=(Tensor::eye(32,(Kind::Double,dev))+w.transpose(-1,-2).matmul(&w)).linalg_eigh("L");let inverse=w.matmul(&((&v*e.rsqrt().unsqueeze(-2)).matmul(&v.transpose(-1,-2))));let x=unfold(&old.narrow(1,st,r*8),r).to_kind(Kind::Double);err=err.max((inverse-x).abs().max().double_value(&[]));}assert!(err<1e-5);assert!(h.narrow(1,0,120).equal(&old.narrow(1,0,120)));assert!(h.narrow(1,480,6).equal(&old.narrow(1,480,6)));assert!(p.narrow(1,0,120).equal(&oldp.narrow(1,0,120)));
    let a=Tensor::from_slice(&[0.2f64,-0.3,0.1,0.4]).reshape([1,2,2]).to_device(dev);let b=Tensor::from_slice(&[1f64,0.,0.6,0.8,0.8,-0.6]).reshape([1,3,2]).transpose(-1,-2).to_device(dev);let u=Tensor::from_slice(&[0.7f64,0.3,-0.1,0.5,0.9,-0.2]).reshape([1,2,3]).to_device(dev);let alpha=Tensor::from_slice(&[0.2f64,0.6,0.4]).reshape([1,3]).to_device(dev);let fixed=fixed_relation_sequence(&a,&b,&u,&alpha);let mut seq=a;for i in 0..3{let x=b.select(2,i);let r=mv(&seq,&x);seq=&seq+outer(&((u.select(2,i)-r)*alpha.select(1,i).unsqueeze(-1)),&x);}let tri=(&fixed-&seq).abs().max().double_value(&[]);assert!(tri<1e-12);
    let codec=wide.codec().unwrap();let packet=PhysicalPacket::new(codec.encode(&RawSource::text(&"real physical observation ".repeat(8)),0).unwrap()).unwrap();let n=packet.pair_count();let phase=Tensor::full([1,24],0.61,(h.kind(),dev));let m=packet.acquire(n/2,n,0.03,Some(&phase),0.2).unwrap();let up=wide.observation_replay(&h,&p,&m,n,false).unwrap();assert!(finite(&up.working));let z=wide.think_batch(&up.working.repeat([16,1,1,1,1]),&vec![0.25;16]).unwrap();assert_eq!(wide.intent_at_batch(&z,&vec![0.2;16]).unwrap().len(),16);assert!(z.narrow(1,120,360).equal(&up.working.narrow(1,120,360).repeat([16,1,1,1,1])));
    let obj=wide.communicative_effect(&up.working).square().sum(h.kind());let g=Tensor::run_backward(&[obj],&[wide.p("query_A"),wide.p("query_K"),wide.p("query_k"),wide.p("query_V1")],false,false);let newgrad=g[0].narrow(0,48,1264).norm().double_value(&[]);let newread=g[1].narrow(2,48,1264).norm().double_value(&[]);assert!(g.iter().all(finite)&&newgrad>0.&&newread>0.);let mem=| |std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"]).output().ok().map(|x|String::from_utf8_lossy(&x.stdout).trim().to_string()).unwrap_or_default();
    let mut throughput=vec![];for (name,model,state) in [("1M",&small,&old),("5M",&wide,&h)]{for batch in [1,16]{let start=std::time::Instant::now();tch::no_grad(||{let mut x=state.repeat([batch,1,1,1,1]);if dev.is_cuda(){tch::Cuda::synchronize(0);}for _ in 0..8{x=model.think_batch(&x,&vec![0.2;batch as usize]).unwrap();}if dev.is_cuda(){tch::Cuda::synchronize(0);}});throughput.push((name,batch,(batch*8) as f64/start.elapsed().as_secs_f64()));}}
    println!("1432 real {dev:?} 218 parent, {count} total/{active} active; reversible old X chart error {err:e}; fixed true sequence error {tri:e}; actual {} physical pairs, 16 actual batched intent, new A/K gradient {newgrad:e}/{newread:e}, k gradient {}, GPU states/s {:?}, GPU memory/util {}",m.samples,scalar(&g[2].norm()),throughput,mem());
 }
}
#[cfg(test)]mod v13_ready_observe_test{
 use super::*;use crate::{checkpoint::load_checkpoint,physical::{RawSource,PhysicalPacket}};use tch::Device;
 #[test] fn cuda_actual_v13_ready_observation_gpu_equivalence(){
   assert!(crate::device::cuda_available().unwrap());let d=Device::Cuda(0);
   let cp=load_checkpoint(std::path::Path::new("private/native35_v13_free_wide_218"),d).unwrap();
   let h=cp.runtime.as_ref().unwrap().working.shallow_clone();let p=cp.runtime.as_ref().unwrap().persistent.shallow_clone();
   let m=Model::new_at(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength,13).unwrap();let c=m.codec().unwrap();
   let mut packets=Vec::new();for i in 0..8{packets.push(PhysicalPacket::new(c.encode(&RawSource::text(&"actual observed relation xyz ".repeat(i%4+1)),0).unwrap()).unwrap());}
   let measurements=packets.iter().map(|p|{let n=p.pair_count();p.acquire(n/2,n,0.03,Some(&Tensor::full([1,24],0.61,(h.kind(),d))),0.2).unwrap()}).collect::<Vec<_>>();
   let refs=measurements.iter().collect::<Vec<_>>();let lens=packets.iter().map(PhysicalPacket::pair_count).collect::<Vec<_>>();
   let hb=h.repeat([8,1,1,1,1]);let pb=p.repeat([8,1,1,1,1]);
   tch::no_grad(||{
    let _=m.observation_batch(&hb,&pb,&refs,&lens,false).unwrap();let _=m.observation(&h,&p,&measurements[0],lens[0],false).unwrap();tch::Cuda::synchronize(0);
    let mut a=Vec::new();let t=std::time::Instant::now();for _ in 0..3{a=m.observation_batch(&hb,&pb,&refs,&lens,false).unwrap();}tch::Cuda::synchronize(0);let bt=t.elapsed().as_secs_f64()/3.;
    let mut b=Vec::new();let t=std::time::Instant::now();for _ in 0..3{b=(0..8).map(|i|m.observation(&h,&p,&measurements[i],lens[i],false).unwrap()).collect::<Vec<_>>();}tch::Cuda::synchronize(0);let st=t.elapsed().as_secs_f64()/3.;
    let mut max_rel=0f64;for i in 0..8{let norm=1.+b[i].working.norm().double_value(&[]);let e=(&a[i].working-&b[i].working).norm().double_value(&[])/norm;max_rel=max_rel.max(e);assert_eq!(a[i].write,b[i].write);}
    println!("actual unequal GPU group lengths {:?}, relative state error {max_rel:e}, batch {bt:.6}s sequential rows {st:.6}s ratio {:.3}",lens,st/bt);assert!(max_rel<1e-3);
   });
 }
}

