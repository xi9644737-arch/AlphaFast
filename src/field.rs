//! Native 480-position high-order relation field. One parameter store, no
//! language vocabulary or semantic output decoder. Rust executes all math;
//! libtorch is the numerical/autodiff backend only.
use std::collections::BTreeMap;
use tch::{Kind,Tensor};
use crate::physical::{PhysicalCodec,Measurement};

pub type FieldResult<T> = Result<T,String>;
pub struct Model {pub parameters:BTreeMap<String,Tensor>,pub residual_strength:f64}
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
pub struct Forecast {pub natural:Tensor,pub acted:Tensor,pub natural_risk:Tensor,pub action_risk:Tensor,pub external_prediction:Tensor}
fn sum_last(t:&Tensor)->Tensor{t.sum_dim_intlist(&[-1i64][..],true,t.kind())}
fn mv(x:&Tensor,b:&Tensor)->Tensor{x.matmul(&b.unsqueeze(-1)).squeeze_dim(-1)}
fn outer(a:&Tensor,b:&Tensor)->Tensor{a.unsqueeze(-1)*b.unsqueeze(-2)}
fn unit(x:&Tensor)->Tensor{x/sum_last(&x.square()).sqrt().clamp_min(1e-12)}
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
    let out_kind=x.kind();let use64=boolean(&sum_last(&mv(x,b).square()).gt(0.99).any());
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
    let d=(&g1*y-&g0*q)/(&g1+&g0)*sum_last(&b.square()).gt(0.).to_kind(x.kind());
    let d2=sum_last(&d.square());
    if boolean(&d2.ge(1.).any()){return Err("J half-boost at precision boundary".into())}
    let v=mv(&x.transpose(-1,-2),&d);let k=(Tensor::ones_like(&d2)-&d2).reciprocal()*2.;
    let yy=&x+outer(&(&k*&d),&(&b+&v));let w=&k*(&v+&d2*&b);
    let denom=sum_last(&(&w*&b))+1.;
    let yy=&yy-outer(&mv(&yy,&b),&w)/denom.unsqueeze(-1);
    let yy=yy.to_kind(out_kind);
    if !in_domain(&yy){return Err("finite precision reached native J boundary".into())}
    Ok(yy)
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
    // Same identifiable score coordinates for actual sampling and its mode.
    let lp=z.log_softmax(-1,z.kind());
    let v=if sample{lp.exp().multinomial(1,true).int64_value(&[0])}else{z.argmax(-1,false).int64_value(&[])};
    (v as usize,if sample{lp.get(v)}else{z.sum(z.kind())*0.})
}
impl Model {
    pub fn new(parameters:BTreeMap<String,Tensor>,residual_strength:f64)->FieldResult<Self>{
        let expected=[("tensor_feedback",vec![16,480,2,2,2]),("tensor_eye_input",vec![120,48,2,2,2]),("tensor_eye_feedback",vec![120,16,2,2,2]),("tensor_eye_output",vec![48,120,2,2,2]),("tensor_target",vec![45,16,2]),("tensor_phase",vec![8,16,2,2]),("tensor_brain_read",vec![2,2,2]),("brain_motor",vec![96,360,2,2,2]),("observation_action.weight",vec![12,19]),("rec.weight",vec![48,320]),("tensor_world_intent",vec![6,2,360,2,2,2])];
        for (k,sh) in expected{match parameters.get(k){Some(t) if t.size()==sh && finite(t)=>(),_=>return Err(format!("invalid native parameter {k}"))}}
        if parameters.len()!=68||!(0. ..=1.).contains(&residual_strength){return Err("invalid full native checkpoint schema".into())}
        Ok(Self{parameters,residual_strength})
    }
    fn p(&self,key:&str)->&Tensor{&self.parameters[key]}
    fn lin(&self,x:&Tensor,name:&str)->Tensor{let w=format!("{name}.weight");let b=format!("{name}.bias");linear(x,self.p(&w),self.parameters.get(&b))}
    pub fn codec(&self)->FieldResult<PhysicalCodec>{
        let geom=self.p("physical_codec.geometry");
        PhysicalCodec::new(geom.int64_value(&[0]) as usize,geom.int64_value(&[1]) as usize,self.p("physical_codec.version_counter").int64_value(&[]) as u64,
            self.p("physical_codec.eta_d").shallow_clone(),self.p("physical_codec.eta_cross").shallow_clone(),self.p("physical_codec.eta_c").shallow_clone(),self.p("physical_codec.eta_amplitude").shallow_clone())
    }
    pub fn features(&self,h:&Tensor)->Tensor{ein("bixyz,rixyz->br",&[h,self.p("tensor_feedback")])}
    pub fn brain_features(&self,h:&Tensor)->Tensor{ein("bixyz,rixyz->br",&[&h.narrow(1,120,360),&self.p("tensor_feedback").narrow(1,120,360)])}
    fn brain_projection(&self,h:&Tensor)->Tensor{ein("bixyz,xyz->bi",&[h,self.p("tensor_brain_read")])}
    fn eye_result(&self,h:&Tensor)->Tensor{ein("bixyz,oixyz->bo",&[&h.narrow(1,0,120),self.p("tensor_eye_output")])}
    pub fn predict_observation(&self,h:&Tensor)->Tensor{self.lin(&self.brain_projection(h).narrow(1,120,360),"future_readout")}
    /// Predict a physical field at arbitrary real device-frame coordinates
    /// with the existing future_readout and shared native brain, never a
    /// source identity or a language vocabulary.
    pub fn forecast_physical_field(&self,h:&Tensor,positions:&Tensor)->Tensor{
        let x=h.narrow(1,120,360).reshape([1,360,4,2]);
        let w=self.p("tensor_brain_read").reshape([4,2]);
        let j=Tensor::arange(1440,(h.kind(),h.device())).reshape([360,4]);
        let freq=(-j*(1024f64.ln()/1439.)).exp()*std::f64::consts::PI;
        let phase=positions.reshape([-1,1,1])*freq;
        let p=x.select(-1,0)*w.select(-1,0)+x.select(-1,1)*w.select(-1,1);
        let q=x.select(-1,0)*w.select(-1,1)-x.select(-1,1)*w.select(-1,0);
        let f=ein("lsk,bsk->bls",&[&phase.cos(),&p])+ein("lsk,bsk->bls",&[&phase.sin(),&q]);
        self.lin(&f,"future_readout")
    }
    /// The predictive quantity matches the actual projected local device
    /// measurement's channels. No unselected values or source contents
    /// are accessible; compare continuous prediction with actual finite
    /// measurement, without pretending rounding is differentiable.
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
        Tensor::cat(&[b,h.narrow(1,24,456)],1)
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
        let b=unit(&(b+self.p("evidence_step").tanh()*v));
        rank_one_endpoint(x,target,&b,rate,self.residual_strength)
    }
    /// Exact historical local native operation with explicit external message
    /// and explicit continuous exposure. No access to private eye content.
    pub fn native_step(&self,h:&Tensor,observed:&Tensor,scale:f64)->FieldResult<Tensor>{
        self.native_exposure(h,observed,&Tensor::full([],scale,(h.kind(),h.device())))
    }
    fn native_exposure(&self,h:&Tensor,observed:&Tensor,scale:&Tensor)->FieldResult<Tensor>{
        let a=scalar(&scale.squeeze());let sh=h.size();let n=sh.first().copied().unwrap_or(0);
        if !a.is_finite()||a<0.||n<1||sh!=[n,480,2,2,2]||observed.size()!=[n,48]{return Err("invalid native step shape or duration".into())}
        if a==0.{return Ok(h.shallow_clone())}
        let eye=h.narrow(1,0,120);let b0=h.narrow(1,120,320);let extra=h.narrow(1,440,40);
        let scalar=self.brain_projection(h);
        let z=self.interaction(&scalar.narrow(1,120,320),&(observed+self.lin(&scalar.narrow(1,440,40),"extra_transfer")));
        // Existing local direction coordinate parameterization, NOT whole H
        // normalization. Exposure and actual message magnitude independent.
        let z=&z/(z.square().mean_dim(&[-1i64][..],true,z.kind())+1.).sqrt();
        let ar=Tensor::cat(&[z.narrow(1,0,40),zero(h,&[n,5])],1);let br=z.narrow(1,40,8);
        let delivered_eye=ein("bo,ioxyz->bixyz",&[observed,self.p("tensor_eye_input")]);
        let active=Tensor::cat(&[delivered_eye,h.narrow(1,120,360)],1);
        let features=self.features(&active);
        let tu=self.p("tensor_unit");
        let left=ar.unsqueeze(-1)*tu.select(1,0).select(1,0)+ein("br,ira->bia",&[&features,self.p("tensor_target")]);
        let right=br.unsqueeze(-1).unsqueeze(-1)*tu.select(0,0)+ein("br,irxy->bixy",&[&features,self.p("tensor_phase")]);
        let phase=unit(&right.tanh().reshape([n,32]));
        let rate=self.lin(&features,"tensor_exposure").sigmoid()*self.p("duration").tanh().abs()*scale;
        let mut blocks=Vec::new();
        for (start,rows,source) in [(0,20,b0.narrow(1,0,160)),(20,20,b0.narrow(1,160,160)),(40,5,extra)]{
            let x=unfold(&source,rows);let tgt=left.narrow(1,start,rows).tanh().reshape([n,rows*2])/(rows as f64).sqrt();
            blocks.push(self.tensor_open(&x,&tgt,&phase,&rate)?);
        }
        let pair=Tensor::stack(&[&blocks[0],&blocks[1]],1);
        let r=local_rotation(&pair);let i=Tensor::eye(32,(h.kind(),h.device()));
        let om=Tensor::linalg_solve(&(&r+&i).transpose(-1,-2),&(&r-&i).transpose(-1,-2),true).transpose(-1,-2);
        let om=(&om-om.transpose(-1,-2))*0.5;
        let pulse=om*scale;
        let rotation=Tensor::linalg_solve(&(&i-&pulse),&(&i+&pulse),true);
        let closed=pair.matmul(&rotation);let a=closed.select(1,0);let b=closed.select(1,1);
        if !in_domain(&a)||!in_domain(&b)||!in_domain(&blocks[2]){return Err("finite native relation domain failure".into())}
        Ok(Tensor::cat(&[eye,fold(&a,20),fold(&b,20),fold(&blocks[2],5)],1))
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
        self.integrate(h,duration,0)
    }
    pub fn thought_control(&self,h:&Tensor,sample:bool)->(bool,f64,Tensor){
        let f=self.brain_features(h);let gate=self.lin(&f,"brain_continue").squeeze();let (yes,lp)=sampled_bernoulli(&gate,sample);
        let loc=self.lin(&f,"brain_duration").squeeze();let scale=(&loc*0.+1.).softplus();
        let (raw,dp)=sampled_normal(&loc,&scale,sample);(yes,scalar(&raw.softplus()),lp+if yes{dp}else{raw.sum(raw.kind())*0.})
    }
    /// A native decision to finish the interaction, distinct from a momentary silence.
    pub fn terminal_control(&self,h:&Tensor,sample:bool)->(bool,Tensor){
        let z=self.lin(&self.brain_features(h),"brain_continue").squeeze();
        sampled_bernoulli(&(-z),sample)
    }
    pub fn terminal_logp_at(&self,h:&Tensor,done:bool)->Tensor{
        let z=self.lin(&self.brain_features(h),"brain_continue").squeeze();bernoulli_logp(&(-z),done)
    }
    /// Physical source metadata passes through existing native eye maps in scratch.
    /// Neither future content nor source identity is provided to the model.
    fn source_features(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64)->FieldResult<Tensor>{
        if source_len==0||!coverage.is_finite()||!(0. ..=1.).contains(&coverage)||!cost.is_finite()||cost<0.||!age.is_finite()||age<0.||!causal_relation.is_finite(){return Err("invalid publicly available physical source coordinates".into())}
        let metadata=Tensor::from_slice(&[coverage,cost.ln_1p(),(source_len as f64).ln_1p()/8.]).to_kind(h.kind()).to_device(h.device()).reshape([1,3]);
        let event=Tensor::from_slice(&[age.ln_1p(),causal_relation]).to_kind(h.kind()).to_device(h.device()).reshape([1,2]);
        let physical=linear(&event,self.p("position_effect.weight"),None);
        let eye=ein("bo,ioxyz->bixyz",&[&physical,self.p("tensor_eye_input")]);
        let causal=ein("bixyz,rixyz->br",&[&eye,&self.p("tensor_feedback").narrow(1,0,120)]);
        Ok(Tensor::cat(&[self.features(h)+causal,metadata],1))
    }
    pub fn observation_control(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,sample:bool)->FieldResult<Control>{self.observation_control_at(h,source_len,coverage,cost,0.,0.,sample)}
    pub fn observation_control_at(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,sample:bool)->FieldResult<Control>{
        let raw=self.lin(&self.source_features(h,source_len,coverage,cost,age,causal_relation)?,"observation_action").flatten(0,-1);
        // Only actual three physical operations. No third unused Q alongside
        // each range/precision/time distribution.
        let logits=raw.narrow(0,0,3);let (mode,mut logp)=categorical(&logits,sample);
        let eye=ein("bixyz,rixyz->br",&[&h.narrow(1,0,120),&self.p("tensor_feedback").narrow(1,0,120)]);
        let brain=self.brain_features(h);let mix=self.p("gaze_brain_mix").sigmoid();
        let center=self.lin(&(&eye*(1.-&mix)+brain*&mix),"gaze_center").tanh();
        let pos=Tensor::arange(source_len as i64,(h.kind(),h.device()))*2./(source_len.saturating_sub(1).max(1) as f64)-1.;
        let scores=-(pos-center).square()*12.;let (center,clp)=categorical(&scores,sample);
        let draw=|idx:i64|sampled_normal(&raw.get(idx),&(raw.get(idx+1).softplus()+1e-3),sample);
        let (extent,ep)=draw(3);let (resolution,rp)=draw(6);let (span,dp)=draw(9);
        let radius=(scalar(&extent.sigmoid())*source_len as f64).round() as usize;
        let precision=0.25*scalar(&resolution.sigmoid());let duration=scalar(&span.softplus());
        if !duration.is_finite()||duration<=0.{return Err("no actual positive measurement time".into())}
        // Periodic orientation comes from the actual eye state plus its
        // state-dependent chosen angular velocity. Explore actual angle
        // alongside the sampled measurement precision/time.
        let phi=self.observation_phase(h)+self.lin(&self.features(h),"observation_phase_step")*duration;
        let std=resolution.sigmoid()*0.25+1e-3;
        let (phase,pp)=sampled_normal(&phi,&std,sample);
        if mode==0{logp=logp+clp+ep+rp+dp+pp}else if mode==1{logp=logp+dp}
        let latent=if sample{Some(ControlLatents{extent, resolution, span, phase:phase.shallow_clone()})}else{None};
        Ok(Control{mode,center,radius,precision,duration,phase,logp,mode_logits:logits,latent})
    }
    /// Evaluate the exact actual latent sampling density on a candidate
    /// model. Rounded physical radius is never inverse-guessed.
    pub fn observation_logp_at(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,actual:&Control)->FieldResult<Tensor>{self.observation_logp_at_context(h,source_len,coverage,cost,0.,0.,actual)}
    pub fn observation_logp_at_context(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,actual:&Control)->FieldResult<Tensor>{
        let Some(l)=actual.latent.as_ref()else{return Ok(h.sum(h.kind())*0.)};
        let raw=self.lin(&self.source_features(h,source_len,coverage,cost,age,causal_relation)?,"observation_action").flatten(0,-1);
        let mut p=categorical_logp(&raw.narrow(0,0,3),actual.mode);
        if actual.mode==0{
            let ef=ein("bixyz,rixyz->br",&[&h.narrow(1,0,120),&self.p("tensor_feedback").narrow(1,0,120)]);
            let bf=self.brain_features(h);let mix=self.p("gaze_brain_mix").sigmoid();
            let center=self.lin(&(&ef*(1.-&mix)+bf*&mix),"gaze_center").tanh();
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
        (if write{working.shallow_clone()}else{Tensor::cat(&[working.narrow(1,0,120),persistent.narrow(1,120,360)],1)},write,lp)
    }
    /// Actual integrated message becomes amplitude exactly once. Separate
    /// direction and strength; a zero delivery cannot change the brain.
    fn apply_message(&self,h:&Tensor,m:&Tensor)->FieldResult<Tensor>{
        let amplitude=m.norm();let a=scalar(&amplitude);if !a.is_finite(){return Err("nonfinite delivered signal".into())}
        if a==0.{return Ok(h.shallow_clone())}
        // Actual physical message already includes eye integration. The
        // exposure comes from its norm once, not a second eye time factor.
        self.native_exposure(h,&(m/&amplitude),&amplitude)
    }
    pub fn observation(&self,working:&Tensor,persistent:&Tensor,measurement:&Measurement,source_len:usize,sample:bool)->FieldResult<ObservationUpdate>{
        let obs=&measurement.mean+self.lin(&measurement.ordered_moment,"observation_moment")+
            self.lin(&Tensor::cat(&[measurement.position.shallow_clone(),Tensor::full([1,1],(source_len as f64).ln_1p(),(working.kind(),working.device()))],1),"position_effect");
        let prediction=self.predict_observation(working);
        let f=self.features(working);
        let v=ein("bo,ioxyz->bixyz",&[&obs,self.p("tensor_eye_input")])+ein("br,irxyz->bixyz",&[&f,self.p("tensor_eye_feedback")]);
        // A discrete physical memory device returns these actual selected
        // pairs at its completion event. The delay cannot make a completed
        // measurement disappear. Exposure is the acquired frame-equivalent
        // sample mass, not a minimum dwell time or prescribed coverage.
        if measurement.samples==0||measurement.samples!=measurement.region.len(){return Err("actual discrete measurement sample mass missing or inconsistent".into())}
        let acquired=measurement.samples as f64/24.;
        let alpha=-(-self.lin(&f,"eye_decay").softplus()*acquired).expm1();
        let alpha=alpha.reshape([-1,1,1,1,1]);
        let eye=working.narrow(1,0,120);
        let next_eye=&eye*(1.-&alpha)+2.*&alpha*v;
        let context=Tensor::cat(&[next_eye,working.narrow(1,120,360)],1);
        // Independently chosen gate acting on an actual integrated
        // innovation; old untransmitted private eye state cannot reappear.
        let msg=(self.eye_result(&context)-self.eye_result(working))*self.transmission(&context);
        let mut next=self.apply_message(&context,&msg)?;
        let phase=measurement.phase.as_ref().map(Tensor::shallow_clone).unwrap_or_else(||self.observation_phase(working))+self.lin(&obs,"observation_phase_feedback")*measurement.duration;
        next=self.with_phase(&next,&phase);
        let (durable,write,lp)=self.commit(&next,persistent,&msg,sample);
        Ok(ObservationUpdate{working:next,persistent:durable,message:msg,write,logp:lp,prediction})
    }
    pub fn commit_replay(&self,working:&Tensor,persistent:&Tensor,actual_write:bool)->Tensor{
        if actual_write{working.shallow_clone()}else{Tensor::cat(&[working.narrow(1,0,120),persistent.narrow(1,120,360)],1)}
    }
    pub fn observation_replay(&self,working:&Tensor,persistent:&Tensor,measurement:&Measurement,source_len:usize,actual_write:bool)->FieldResult<ObservationUpdate>{
        let mut x=self.observation(working,persistent,measurement,source_len,false)?;
        x.persistent=self.commit_replay(&x.working,persistent,actual_write);x.write=actual_write;Ok(x)
    }
    pub fn world_intent(&self,h:&Tensor)->(Tensor,Tensor,Tensor){
        let all=ein("bixyz,rkixyz->brk",&[&h.narrow(1,120,360),self.p("tensor_world_intent")])+self.p("world_intent_bias");
        (all.select(1,0),all.select(1,1).tanh(),all.select(1,3).tanh())
    }
    pub fn communicative_effect(&self,h:&Tensor)->Tensor{ein("bixyz,kixyz->bk",&[&h.narrow(1,120,360),self.p("tensor_expression_effect")])+self.p("expression_effect_bias")}
    pub fn risk(&self,commit:&Tensor,state:&Tensor)->Tensor{
        let x=state.narrow(1,120,360)*(1.+commit.narrow(1,120,360).tanh());
        (ein("bixyz,kixyz->bk",&[&x,self.p("brain_risk")])+self.p("brain_risk_bias")).sigmoid()
    }
    pub fn intent_duration(&self,h:&Tensor)->f64{scalar(&self.lin(&self.brain_features(h),"brain_duration").softplus().squeeze())}
    pub fn intent_at(&self,h:&Tensor,duration:f64)->FieldResult<Intent>{
        if !duration.is_finite()||duration<0.{return Err("invalid actual intent work".into())}
        self.intent_with_span(h,&Tensor::full([],duration,(h.kind(),h.device())))
    }
    pub fn intent(&self,h:&Tensor)->FieldResult<Intent>{
        let span=self.lin(&self.brain_features(h),"brain_duration").softplus().squeeze();
        self.intent_with_span(h,&span)
    }
    fn intent_with_span(&self,h:&Tensor,span:&Tensor)->FieldResult<Intent>{
        let (world,goal,participant)=self.world_intent(h);let f=self.brain_features(h);
        let drive=self.lin(&Tensor::cat(&[f.shallow_clone(),world.shallow_clone(),goal.shallow_clone(),participant.shallow_clone()],-1),"intent_drive");
        let duration=scalar(span);
        let state=self.native_exposure(h,&drive,span)?;
        Ok(Intent{state,world,goal,participant,duration})
    }
    pub fn motor_signal(&self,intent:&Tensor,slots:usize,slot_offset:usize)->FieldResult<Tensor>{
        if slots==0||slots>4096{return Err("physical capacity outside resource ceiling".into())}
        let x=intent.narrow(1,120,360).reshape([1,1440,2]);let w=self.p("brain_motor").reshape([96,1440,2]);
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
    /// Physically witnessed continuation/terminal boundaries only. Neither
    /// byte identity nor language target probabilities enter this objective.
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
    pub fn actuate(&self,h:&Tensor,frame:&Tensor,elapsed:f64)->FieldResult<Tensor>{
        if frame.size()!=[1,48]||elapsed<0.||!elapsed.is_finite(){return Err("invalid actual output event".into())}
        // The integrated delivered physical waveform influences the same
        // native brain. External I/O elapsed is metadata/time, not a
        // number of compulsory internal thought iterations.
        let drive=self.lin(frame,"motor_return");
        self.apply_message(h,&drive)
    }
    pub fn forecast_action(&self,h:&Tensor,intent:&Intent,drive:&Drive,elapsed:f64)->FieldResult<Forecast>{
        if elapsed<0.||!elapsed.is_finite(){return Err("invalid forecast time".into())}
        let clock=Tensor::from_slice(&[0.,elapsed.ln_1p()]).to_kind(h.kind()).to_device(h.device()).reshape([1,2]);
        let time_drive=self.lin(&clock,"position_effect");
        // Independent scratch calculation span, predicted physical horizon
        // supplied as external relation coordinate, not forced brain time.
        let scratch=self.lin(&self.brain_features(&intent.state),"brain_duration").softplus().squeeze();
        let natural=self.native_exposure(&intent.state,&time_drive,&scratch)?;
        let mut acted=intent.state.shallow_clone();
        let first=2*(drive.pair_offset%24);let n=drive.length;let frames=(first+n+47)/48;
        let packed=Tensor::cat(&[zero(h,&[first as i64]),drive.wave.shallow_clone(),zero(h,&[(frames*48-first-n) as i64])],0).reshape([frames as i64,48]);
        for j in 0..frames{
            let frame=packed.get(j as i64).reshape([1,48]);
            // Foresee actual physical action events, scratch only. Natural
            // comparison uses the same physical elapsed interval.
            acted=self.actuate(&acted,&frame,elapsed/frames as f64)?;
        }
        acted=self.native_exposure(&acted,&time_drive,&scratch)?;
        let effect=ein("bixyz,kixyz->bk",&[&(acted.narrow(1,120,360)-natural.narrow(1,120,360)),&self.p("tensor_world_intent").get(2)])+self.p("world_intent_bias").get(2);
        let external_prediction=&intent.world+2.*(effect*0.5).tanh();
        Ok(Forecast{natural_risk:self.risk(h,&natural),action_risk:self.risk(h,&acted),natural,acted,external_prediction})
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
        // Frozen sampling fixture, no parameter update or taught answer.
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
