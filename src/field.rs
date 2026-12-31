use std::collections::BTreeMap;
use tch::{Kind,Tensor};
use crate::physical::{PhysicalCodec,Measurement};

pub type FieldResult<T> = Result<T,String>;
/// Frozen actual observation-to-expression diagnostic columns; all norms
/// are Euclidean per independent row, not aggregated across experiences.
pub const NATIVE_TRANSFER_METRICS:&[&str]=&[
    "observation_eye_delta_l2","observation_relation_delta_l2","observation_query_delta_l2",
    "intent_eye_delta_l2","intent_relation_delta_l2","intent_query_delta_l2",
    "raw_axis_l2","raw_axis_delta_l2","raw_axis_radial_l2","raw_axis_tangent_l2","zero_axis_count",
    "unit_axis_jvp_l2","unit_axis_secant_l2","raw_relation_read_l2",
    "raw_relation_from_W_jvp_l2","raw_relation_from_axis_jvp_l2","raw_relation_read_jvp_l2",
    "bounded_query_jvp_l2","bounded_query_secant_l2","relation_view_jvp_l2","relation_view_secant_l2",
    "motor_raw_after_l2","motor_raw_jvp_l2","motor_raw_secant_l2",
    "motor_physical_jvp_l2","motor_physical_secant_l2",
    "motor_continue_jvp_l2","motor_continue_secant_l2",
    "relation_W_perp_delta_l2","candidate_W_over_s_l2","candidate_V1_jvp_l2","candidate_V1_secant_l2",
    "candidate_V1_query_coherence_max","candidate_motor_raw_after_l2","candidate_motor_raw_jvp_l2","candidate_motor_raw_secant_l2",
    "candidate_motor_physical_after_l2","candidate_motor_physical_jvp_l2","candidate_motor_physical_secant_l2",
    "old_brain_feature_l2","old_thought_logit","old_thought_probability","old_thought_duration",
    "old_feedback_gate_min","old_feedback_gate_max","old_feedback_gate_mean","old_terminal_logit","old_terminal_probability","old_motor_saturated_fraction",
    "candidate_brain_feature_l2","candidate_thought_logit","candidate_thought_probability","candidate_thought_duration",
    "candidate_feedback_gate_min","candidate_feedback_gate_max","candidate_feedback_gate_mean","candidate_terminal_logit","candidate_terminal_probability","candidate_motor_saturated_fraction",
];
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
pub struct RefinementReceipt{pub before:Tensor,pub after:Tensor,pub dt:f64,pub behavior_mean:Tensor,pub behavior_scale:Tensor,pub noise:Tensor,pub chosen:bool,pub behavior_choice:Tensor}
impl RefinementReceipt{pub fn snapshot(&self)->Self{Self{before:self.before.detach().copy(),after:self.after.detach().copy(),dt:self.dt,behavior_mean:self.behavior_mean.detach().copy(),behavior_scale:self.behavior_scale.detach().copy(),noise:self.noise.detach().copy(),chosen:self.chosen,behavior_choice:self.behavior_choice.detach().copy()}}}
pub struct Drive {pub wave:Tensor,pub length:usize,pub ended:bool,pub nbits:usize,pub logp:Tensor,pub pair_offset:usize,pub raw:Option<Tensor>,pub noise:Option<Tensor>,pub slots:usize,pub behavior_mean:Option<Tensor>,pub behavior_scale:Option<Tensor>,pub behavior_discrete:Option<Tensor>,pub refinement:Vec<RefinementReceipt>}
impl Drive { pub fn snapshot(&self)->Self{Self{wave:self.wave.detach().copy(),length:self.length,ended:self.ended,nbits:self.nbits,logp:self.logp.detach().copy(),pair_offset:self.pair_offset,raw:self.raw.as_ref().map(|t|t.detach().copy()),noise:self.noise.as_ref().map(|t|t.detach().copy()),slots:self.slots,behavior_mean:self.behavior_mean.as_ref().map(|t|t.detach().copy()),behavior_scale:self.behavior_scale.as_ref().map(|t|t.detach().copy()),behavior_discrete:self.behavior_discrete.as_ref().map(|t|t.detach().copy()),refinement:self.refinement.iter().map(RefinementReceipt::snapshot).collect()}} }
/// Actual raw physical Gaussian parameters and discrete boundary log mass.
pub struct DriveDensity {pub total:Tensor,pub normal_mean:Option<Tensor>,pub scale:Option<Tensor>,pub discrete:Tensor,pub path:Vec<(Tensor,Tensor)>,pub path_choice:Vec<Tensor>}
pub struct Forecast {pub natural:Tensor,pub acted:Tensor,pub natural_risk:Tensor,pub action_risk:Tensor,pub natural_risk_logit:Tensor,pub action_risk_logit:Tensor,pub natural_risk_features:Tensor,pub action_risk_features:Tensor,pub natural_external:Tensor,pub external_prediction:Tensor,intent_view:Tensor,natural_view:Tensor,acted_view:Tensor}
/// Ephemeral contractions of one actual state and parameter snapshot.
/// Caller may only reuse within that unchanged causal frontier.
pub struct NativeReadBasis{pub state:Tensor,pub view:Tensor,pub history:Tensor,pub brain:Tensor}
impl NativeReadBasis{
    pub fn select(&self,indices:&Tensor)->Self{Self{state:self.state.index_select(0,indices),view:self.view.index_select(0,indices),history:self.history.index_select(0,indices),brain:self.brain.index_select(0,indices)}}
    pub fn snapshot(&self)->Self{Self{state:self.state.shallow_clone(),view:self.view.shallow_clone(),history:self.history.shallow_clone(),brain:self.brain.shallow_clone()}}
}
pub struct SourceChoiceBasis{pub read:NativeReadBasis,features:Tensor,raw:Tensor,starts:Vec<usize>,lengths:Vec<usize>}
impl SourceChoiceBasis{
    pub fn scores(&self)->Vec<Tensor>{let score=self.raw.select(1,0)-self.raw.select(1,2);self.starts.windows(2).map(|p|score.narrow(0,p[0] as i64,(p[1]-p[0]) as i64)).collect()}
    fn chosen(&self,chosen:&[usize])->FieldResult<(Tensor,Tensor,Vec<usize>)>{
        if chosen.len()+1!=self.starts.len(){return Err("invalid actual chosen source rows".into())}
        let mut ids=Vec::new();for(i,&k)in chosen.iter().enumerate(){if k>=self.starts[i+1]-self.starts[i]{return Err("chosen source outside actual support".into())}ids.push(self.starts[i]+k);}
        let ix=Tensor::from_slice(&ids.iter().map(|&i|i as i64).collect::<Vec<_>>()).to_device(self.read.state.device());
        Ok((self.features.index_select(0,&ix),self.raw.index_select(0,&ix),ids.iter().map(|&i|self.lengths[i]).collect()))
    }
}
pub struct IntentReadBasis{pub read:NativeReadBasis,world:Tensor,goal:Tensor,participant:Tensor,drive:Tensor,duration:Tensor}
impl IntentReadBasis{
    pub fn select(&self,indices:&Tensor)->Self{Self{read:self.read.select(indices),world:self.world.index_select(0,indices),goal:self.goal.index_select(0,indices),participant:self.participant.index_select(0,indices),drive:self.drive.index_select(0,indices),duration:self.duration.index_select(0,indices)}}
}
pub(crate) struct QueryProjectionBundle{ac:Tensor,bd:Tensor,targets:Tensor}
struct QueryRead {raw_axes:Tensor,units:Tensor,matrices:Vec<Tensor>,raw_reads:Vec<Tensor>,reads:Vec<Tensor>,q:Tensor}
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
/// Exact orthogonal completion of the existing query read. This is neither
/// a new layer nor a fixed norm constraint: V b=q, while W transverse to b
/// remains visible through the original brain contractions.
fn completed_query_view(w:&Tensor,b:&Tensor,r:&Tensor,q:&Tensor)->Tensor{
    // Stable reciprocal sqrt(1+||r||^2) without overflowing r.square().
    let scale=r.abs().amax([-1i64],true).clamp_min(1.);
    let invs=scale.reciprocal()/(sum_last(&(r/&scale).square())+scale.reciprocal().square()).sqrt();
    2.*outer(q,b)-w*invs.unsqueeze(-1)
}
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
/// Replay scoring only. Native states, predictions, logits, scales and
/// actual physical draws retain their original dtype and behavior. Widen
/// BEFORE any subtract, divide, square, log or density accumulation.
fn replay_normal_elements(loc:&Tensor,scale:&Tensor,raw:&Tensor)->Tensor{
    let mu=loc.to_kind(Kind::Double);let sigma=scale.to_kind(Kind::Double);let x=raw.to_kind(Kind::Double);
    -((&x-&mu)/&sigma).square()*0.5-sigma.log()-0.5*(2.*std::f64::consts::PI).ln()
}
fn replay_normal_logp(loc:&Tensor,scale:&Tensor,raw:&Tensor)->Tensor{replay_normal_elements(loc,scale,raw).sum(Kind::Double)}
fn replay_bernoulli_elements(logit:&Tensor,y:&Tensor)->Tensor{
    let z=logit.to_kind(Kind::Double);z.log_sigmoid().where_self(y,&(-&z).log_sigmoid())
}
fn replay_bernoulli_logp(logit:&Tensor,y:bool)->Tensor{
    let z=logit.to_kind(Kind::Double);(if y{z.log_sigmoid()}else{(-z).log_sigmoid()}).sum(Kind::Double)
}
fn replay_categorical_logp(logits:&Tensor,index:usize)->Tensor{
    logits.flatten(0,-1).to_kind(Kind::Double).log_softmax(-1,Kind::Double).get(index as i64)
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
fn host_values(t:&Tensor)->FieldResult<Vec<f64>>{Vec::<f64>::try_from(&t.detach().reshape([-1]).to_kind(Kind::Double).to_device(tch::Device::Cpu)).map_err(|e|e.to_string())}
/// Exact raw actuator rectangle induced by actual certified physical
/// target and its strict inward halfwidth. This is loss support only.
pub(crate) fn certified_interval_bounds(target:&Tensor,radius:&Tensor)->(Tensor,Tensor){
    let t=target.to_kind(Kind::Double);let r=radius.to_kind(Kind::Double);
    let eps=1e-12;
    ((&t-&r).clamp(-1.+eps,1.-eps).atanh(),(&t+&r).clamp(-1.+eps,1.-eps).atanh())
}
/// Stable true scalar interval NLL and monotone log-surprisal. The reflected
/// right tail has identical mass, and expm1 avoids subtracting two CDFs.
pub(crate) fn interval_nll(mu:&Tensor,lo:&Tensor,hi:&Tensor,sigma:&Tensor)->Tensor{
    let mu=mu.to_kind(Kind::Double);let lo=lo.to_kind(Kind::Double);let hi=hi.to_kind(Kind::Double);let sigma=sigma.to_kind(Kind::Double);
    let a=(&lo-&mu)/&sigma;let b=(&hi-&mu)/&sigma;
    let right=(&a+&b).gt(0.);let upper=(-&a).where_self(&right,&b);let lower=(-&b).where_self(&right,&a);
    let u=upper.special_log_ndtr();let l=lower.special_log_ndtr();
    let ell=-(&u+(-(&l-&u).expm1()).log());
    ell
}
pub(crate) fn interval_log_surprisal(mu:&Tensor,lo:&Tensor,hi:&Tensor,sigma:&Tensor)->(Tensor,Tensor){
    let ell=interval_nll(mu,lo,hi,sigma);let psi=ell.log1p();(ell,psi)
}
/// Conditional physical log-surprisal gradients and positive local metric,
/// not the exact Psi Hessian. All are evaluated in the actual scalar normal
/// law. Invalid/cancelled curvature uses a rigorous positive upper, not
/// an artificial target or forced variance. Caller checks finite support.
pub(crate) fn interval_risk_differentials(mu:&Tensor,lo:&Tensor,hi:&Tensor,sigma:&Tensor,eta:&Tensor,log_coordinate:bool)->(Tensor,Tensor,Tensor,Tensor){
    let mu=mu.to_kind(Kind::Double);let lo=lo.to_kind(Kind::Double);let hi=hi.to_kind(Kind::Double);let sigma=sigma.to_kind(Kind::Double);let eta=eta.to_kind(Kind::Double);
    let (ell,_)=interval_log_surprisal(&mu,&lo,&hi,&sigma);let den:Tensor=1.+&ell;
    let a=(&lo-&mu)/&sigma;let b=(&hi-&mu)/&sigma;let lognorm=0.5*(2.*std::f64::consts::PI).ln();
    let la=-a.square()*0.5-lognorm+&ell;let lb=-b.square()*0.5-lognorm+&ell;
    let aa=la.exp();let bb=lb.exp();
    // Lambda=A-B, with near-equal log densities subtracted by expm1.
    let diff=&la-&lb;let lambda=la.maximum(&lb).exp()*(-(-diff.abs()).expm1())*diff.sign();
    let ac=&a*&aa;let bc=&b*&bb;
    let g_mu=-&lambda/(&sigma*&den);
    let curvature=lambda.square()-&ac+&bc;
    // For a truncated standard normal, 0<=1-Var[Z]<=1. Direct
    // cancellation of the three large terms cannot justify negative or
    // spurious curvature. 1 is a rigorous upper; reserve it when the
    // floating cancellation scale is significant or the result invalid.
    let roundoff=(lambda.square()+ac.abs()+bc.abs())*(64.*f64::EPSILON);
    let reliable=curvature.isfinite().logical_and(&curvature.ge(0.)).logical_and(&curvature.le(1.)).logical_and(&roundoff.le_tensor(&(&curvature*1e-4)));
    let h_mu=curvature.where_self(&reliable,&Tensor::ones_like(&curvature))/(&sigma.square()*&den);
    let gu:Tensor=(&bc-&ac)/&den;
    let (q,q_prime)=if log_coordinate{(Tensor::ones_like(&eta),Tensor::zeros_like(&eta))}else{
        let s_prime=eta.sigmoid();let q=&s_prime/&sigma;let q_prime:Tensor=(&s_prime*(1.-&s_prime))/&sigma-q.square();(q,q_prime)
    };
    let g_eta=&q*&gu;
    let e2:Tensor=1.+&ac-&bc;let upper_e2=a.square().maximum(&b.square());
    let e2_round:Tensor=(1.+ac.abs()+bc.abs())*(64.*f64::EPSILON);
    let reliable_e2=e2.isfinite().logical_and(&e2.ge(0.)).logical_and(&e2.le_tensor(&upper_e2)).logical_and(&e2_round.lt_tensor(&(&e2*1e-4)));
    let e2=e2.where_self(&reliable_e2,&upper_e2);
    // ell_uu=2 E[Z²]-Var[Z²] <= 2 E[Z²], u=log sigma.
    // Chain-rule q'=d²u/deta² can have either sign.
    let h_eta:Tensor=q.square()*2.*e2/&den+(q_prime*gu).abs();
    (g_mu,h_mu,g_eta,h_eta)
}
fn batch_normal(loc:&Tensor,scale:&Tensor,sample:bool)->Tensor{if sample{(loc+Tensor::randn_like(loc)*scale).detach()}else{loc.shallow_clone()}}
fn batch_normal_lp(loc:&Tensor,scale:&Tensor,raw:&Tensor,sample:bool)->Tensor{
    if sample{-((raw-loc)/scale).square()*0.5-scale.log()-0.5*(2.*std::f64::consts::PI).ln()}else{loc*0.}
}
fn batch_bernoulli_lp(z:&Tensor,y:&Tensor,sample:bool)->Tensor{if sample{z.log_sigmoid().where_self(y,&(-z).log_sigmoid())}else{z*0.}}
fn batch_categorical(z:&Tensor,sample:bool)->(Tensor,Tensor){
    let lp=z.log_softmax(-1,z.kind());let a=if sample{lp.exp().multinomial(1,true).squeeze_dim(-1)}else{z.argmax(-1,false)};
    let p=lp.gather(-1,&a.unsqueeze(-1),false).squeeze_dim(-1);
    (a,if sample{p}else{p*0.})
}
impl Model {
    pub fn new(parameters:BTreeMap<String,Tensor>,residual_strength:f64)->FieldResult<Self>{Self::new_at(parameters,residual_strength,9)}
    pub fn new_at(parameters:BTreeMap<String,Tensor>,residual_strength:f64,operator_version:u64)->FieldResult<Self>{
        if !((6..=14).contains(&operator_version)||(16..=21).contains(&operator_version)){return Err("unsupported explicit native relation law".into())}
        let brain=if operator_version>=16{524}else{360};let view=brain+120;let expected=[("tensor_feedback",vec![16,view,2,2,2]),("tensor_eye_input",vec![120,if operator_version>=17{144}else{48},2,2,2]),("tensor_eye_feedback",vec![120,16,2,2,2]),("tensor_eye_output",vec![48,120,2,2,2]),("tensor_target",vec![45,16,2]),("tensor_phase",vec![8,16,2,2]),("tensor_brain_read",vec![2,2,2]),("brain_motor",vec![96,brain,2,2,2]),("observation_action.weight",vec![12,19]),("rec.weight",vec![48,320]),("tensor_world_intent",vec![6,2,brain,2,2,2])];
        for (k,sh) in expected{match parameters.get(k){Some(t) if t.size()==sh && finite(t)=>(),_=>return Err(format!("invalid native parameter {k}"))}}
        if operator_version>=16{for(k,sh)in [("tensor_expression_effect",vec![2,brain,2,2,2]),("brain_risk",vec![1,brain,2,2,2]),("future_readout.weight",vec![48,brain])]{if parameters.get(k).is_none_or(|t|t.size()!=sh||!finite(t)){return Err(format!("invalid native expanded read parameter {k}"))}}}
                let expected_count=if operator_version>=19{83}else if operator_version>=18{80}else if operator_version>=13{79}else if operator_version>=11{78}else{68};
        if parameters.len()!=expected_count||!(0. ..=1.).contains(&residual_strength){return Err("invalid full native checkpoint schema".into())}
        if operator_version>=11{let d=if operator_version>=13{1312}else{48};let c=2*d+91;for (name,shape) in [("query_K",vec![3,32,d]),("query_A",vec![d,d]),("query_C",vec![d,d]),("query_B",vec![d,90]),("query_D",vec![d,90]),("query_a",vec![d]),("query_V1",vec![40,c]),("query_V2",vec![40,c]),("query_V3",vec![10,c]),("query_w",vec![3,c])]{if parameters.get(name).is_none_or(|v|v.size()!=shape||!finite(v)){return Err(format!("missing explicit 1336 parameter {name}"))}}}
        if operator_version>=13&&parameters.get("query_k").is_none_or(|v|v.size()!=[3,32]||!finite(v)){return Err("missing explicit local query bias".into())}
        if operator_version>=19{
            let command=parameters.get("tensor_eye_command").ok_or("missing actual native sensor command coordinate")?;
            let eye=parameters.get("tensor_eye_input").ok_or("missing native eye input")?;
            if command.size()!=[120,54,2,2,2]||command.kind()!=eye.kind()||command.device()!=eye.device()||!command.requires_grad()||!finite(command){return Err("invalid actual sensor command tensor".into())}
            for (name,shape) in [("observation_phase_dispersion.weight",vec![2,19]),("observation_phase_dispersion.bias",vec![2])]{
                if parameters.get(name).is_none_or(|t|t.size()!=shape||t.kind()!=eye.kind()||t.device()!=eye.device()||!t.requires_grad()||!finite(t)){return Err(format!("invalid independent optical phase row factor {name}"))}
            }
        }
        if operator_version>=18{
            let anchor=parameters.get("motor_scale_anchor").ok_or("missing fixed motor scale anchor")?;
            let zeta=parameters.get("motor_logscale").ok_or("missing physical log-scale coordinate")?;
            if anchor.kind()!=Kind::Float||anchor.dim()!=0||anchor.requires_grad()||zeta.kind()!=Kind::Float||zeta.dim()!=0||anchor.device()!=zeta.device()||
                !boolean(&anchor.isfinite().logical_and(&anchor.gt(0.)))||!finite(zeta){
                return Err("invalid fixed physical scale anchor or coordinate".into())
            }
            let sigma=(anchor.to_kind(Kind::Double)*zeta.to_kind(Kind::Double).exp()).to_kind(anchor.kind());
            if !boolean(&sigma.isfinite().logical_and(&sigma.gt(0.))){return Err("physical log-coordinate scale outside finite positive representation".into())}
        }
        Ok(Self{parameters,residual_strength,operator_version})
    }
    /// A session handle to the exact already validated parameter storage.
    /// This does not construct another model or revalidate unchanged values.
    /// Only the owning runner may call it immediately after Model::new_at.
    pub(crate) fn fork_validated_shared(&self)->Self{
        Self{parameters:self.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),
            residual_strength:self.residual_strength,operator_version:self.operator_version}
    }
    fn p(&self,key:&str)->&Tensor{&self.parameters[key]}
    /// One physical actuator scale, shared by real sampling, fixed-noise
    /// replay, likelihood and certificates. v18 uses the actual prior
    /// effective scale as a fixed anchor and an unfloored log coordinate.
    pub(crate) fn motor_scale(&self)->Tensor{
        let z=self.p("motor_logscale");
        if self.operator_version>=18{let anchor=self.p("motor_scale_anchor");(anchor.to_kind(Kind::Double)*z.to_kind(Kind::Double).exp()).to_kind(anchor.kind())}
        else{z.softplus()+1e-4}
    }
    /// Independent physical optical precision and phase exploration: two
    /// factored, formerly unused observation-action rows (5,8) get their
    /// own honest optimizer age, with the identical linear feature domain.
    /// At both zero, the original precision+1e-3 is exactly preserved.
    pub(crate) fn optical_phase_scale(&self,precision:&Tensor,features:&Tensor)->FieldResult<Tensor>{
        let base=precision+1e-3;
        if self.operator_version<19{return Ok(base)}
        let rows=self.lin(features,"observation_phase_dispersion");
        let exponent=rows.select(-1,0).reshape(base.size());let multiplier=rows.select(-1,1).reshape(base.size());
        let sigma=&base*(&multiplier+&exponent*base.log()).exp();
        if !boolean(&sigma.isfinite().logical_and(&sigma.gt(0.)).all()){return Err("native phase exploration scale outside finite positive representation".into())}
        Ok(sigma)
    }
    fn eye_input_value_basis(&self)->Tensor{let w=self.p("tensor_eye_input");if self.operator_version>=17{w.narrow(1,0,48)}else{w.shallow_clone()}}
    fn lin(&self,x:&Tensor,name:&str)->Tensor{let w=format!("{name}.weight");let b=format!("{name}.bias");linear(x,self.p(&w),self.parameters.get(&b))}
    pub fn physical_grouping(&self)->FieldResult<usize>{let m=self.p("physical_codec.geometry").int64_value(&[0]);if !(1..=4).contains(&m){return Err("invalid physical grouping".into())}Ok(m as usize)}
    pub fn codec(&self)->FieldResult<PhysicalCodec>{
        let geom=self.p("physical_codec.geometry");
        PhysicalCodec::new(geom.int64_value(&[0]) as usize,geom.int64_value(&[1]) as usize,self.p("physical_codec.version_counter").int64_value(&[]) as u64,
            self.p("physical_codec.eta_d").shallow_clone(),self.p("physical_codec.eta_cross").shallow_clone(),self.p("physical_codec.eta_c").shallow_clone(),self.p("physical_codec.eta_amplitude").shallow_clone())
    }
    /// Explicit old-state boundary migration; first 480 tensor locations
    /// remain exact. h0 is the old relation-driven 48-vector without future
    /// input, bounded via the old interaction normalization. Not a conjugacy.
    pub fn query_dimension(&self)->i64{if self.operator_version>=13{1312}else{48}}
    pub fn brain_read_positions(&self)->i64{if self.operator_version>=16{524}else{360}}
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
    fn query_read(&self,h:&Tensor,drive:&Tensor)->QueryRead{
        // Three disjoint row blocks of the same matrix vector law in one
        // GEMM. Unit normalization remains independently per 32-axis block.
        let n=drive.size()[0];let k=self.p("query_K").reshape([96,self.query_dimension()]);
        let bias=if self.operator_version>=13{Some(self.p("query_k").reshape([96]))}else{None};
        let raw_axes=linear(drive,&k,bias.as_ref()).reshape([n,3,32]);let units=unit(&raw_axes);
        let mut matrices=Vec::new();let mut raw_reads=Vec::new();let mut reads=Vec::new();
        for (start,rows) in [(120,20),(280,20),(440,5)]{matrices.push(unfold(&h.narrow(1,start,rows*8),rows));}
        if self.operator_version>=16{
            // 40,40,10 native rows. Padding the last 30 coordinates costs
            // just 960 temporary values per independent state, no new
            // relation entries. A single batched contraction and per-block
            // norm, followed by strict slicing, preserve the same Wb/q.
            let third=Tensor::cat(&[matrices[2].shallow_clone(),zero(h,&[n,30,32])],1);
            let padded=Tensor::stack(&[&matrices[0],&matrices[1],&third],1);
            let r=mv(&padded,&units);let q=local_query(&r);
            for (i,rows) in [(0,40),(1,40),(2,10)]{raw_reads.push(r.select(1,i).narrow(1,0,rows));reads.push(q.select(1,i).narrow(1,0,rows));}
        }else{
            for (i,x) in matrices.iter().enumerate(){let r=mv(x,&units.select(1,i as i64));reads.push(if self.operator_version>=13{local_query(&r)}else{r.shallow_clone()});raw_reads.push(r);}
        }
        let q=Tensor::cat(&reads.iter().map(Tensor::shallow_clone).collect::<Vec<_>>(),1);QueryRead{raw_axes,units,matrices,raw_reads,reads,q}
    }
    /// Existing eye/control/motor readouts consume the current computed q,
    /// represented in their inherited tensor coordinates as q b^T. This is
    /// a read-only view; it is never substituted for or written into X.
    fn read_view(&self,h:&Tensor)->Tensor{
        if self.operator_version<11{return h.shallow_clone()}
        let drive=h.narrow(1,480,self.query_dimension()/8).reshape([-1,self.query_dimension()]);let read=self.query_read(h,&drive);
        let mut parts=vec![h.narrow(1,0,120),fold(&outer(&read.reads[0],&read.units.select(1,0)),20),fold(&outer(&read.reads[1],&read.units.select(1,1)),20),fold(&outer(&read.reads[2],&read.units.select(1,2)),5)];
        // No rearranged W or added processor: v16 exposes the already
        // existing recurrent native brain field to the same contractions.
        if self.operator_version>=16{parts.push(h.narrow(1,480,self.query_dimension()/8));}
        Tensor::cat(&parts,1)
    }
    /// Ephemeral within a single native ready-sequence and one parameter
    /// epoch. Concats retain the actual autograd links to each parameter,
    /// are never cached on Model, and are amortized across actual steps.
    pub(crate) fn query_projection_bundle(&self)->QueryProjectionBundle{
        QueryProjectionBundle{ac:Tensor::cat(&[self.p("query_A"),self.p("query_C")],0),bd:Tensor::cat(&[self.p("query_B"),self.p("query_D")],0),
            targets:Tensor::cat(&[self.p("query_V1"),self.p("query_V2"),self.p("query_V3"),self.p("query_w")],0)}
    }
    fn query_event(&self,h:&Tensor,external:&Tensor,scale:&Tensor,write:bool)->FieldResult<Tensor>{self.query_event_record(h,external,scale,write,false,None,None)}
    fn query_event_record(&self,h:&Tensor,external:&Tensor,scale:&Tensor,write:bool,receipt:bool,mut known:Option<&mut [Vec<(Tensor,Tensor,Tensor)>;3]>,bundle:Option<&QueryProjectionBundle>)->FieldResult<Tensor>{
        let n=h.size()[0];
        let physical_receipt=self.operator_version>=21&&write&&receipt&&external.size()==[n,195];
        let width=if physical_receipt{195}else{48};
        if n<1||h.size()!=[n,self.state_positions(),2,2,2]||external.size()!=[n,width]||!(scale.numel()==1||scale.numel()==n as usize){return Err("invalid explicit 1336 query event".into())}
        let valid_span=scale.isfinite().logical_and(&scale.ge(0.)).all();
        // v16 write is a pure tensor candidate until its existing final
        // finite guard; combine the span guard with that same device-side
        // reduction. Faulting data never becomes a returned native state.
        if (self.operator_version<16||!write)&&!boolean(&valid_span){return Err("invalid explicit 1336 query event".into())}
        let span=if scale.numel()==1{scale.reshape([1,1]).expand([n,1],true)}else{scale.reshape([n,1])};
        if self.operator_version<14&&!boolean(&span.gt(0.).any()){return Ok(h.shallow_clone())}
        // All actual physical receipt coordinates enter the same existing
        // native recurrent field. No additional state, parameter, or head.
        let external=if self.query_dimension()>width{Tensor::cat(&[external.shallow_clone(),zero(h,&[n,self.query_dimension()-width])],1)}else{external.shallow_clone()};
        let drive=h.narrow(1,480,self.query_dimension()/8).reshape([n,self.query_dimension()])+&external;
        let read=self.query_read(h,&drive);let q=&read.q;
        let preactivation=if let Some(set)=bundle{
            let d=self.query_dimension();let ac=linear(&drive,&set.ac,None);let bd=linear(q,&set.bd,None);
            ac.narrow(1,0,d)+bd.narrow(1,0,d)+ac.narrow(1,d,d)*bd.narrow(1,d,d)+self.p("query_a")
        }else{linear(&drive,self.p("query_A"),None)+linear(q,self.p("query_B"),None)+linear(&drive,self.p("query_C"),None)*linear(q,self.p("query_D"),None)+self.p("query_a")};
        crate::factor_credit::record_site(&preactivation,&drive,q);
        let next=preactivation.tanh();
        let next=if self.operator_version>=14{
            // Finite-time endpoint for a native held target; an adaptive
            // sequence remains causal, not an exact nonlinear semigroup.
            let old=h.narrow(1,480,self.query_dimension()/8).reshape([n,self.query_dimension()]);
            let alpha=-(-&span).expm1();let next=&old+alpha*(next-&old);
            if physical_receipt{
                let v=next+&external;
                // The raw acquired 147 physical coordinates are a unit
                // receipt jump relative to the actual prior field. The
                // unrelated internal recurrence may not erase this receipt
                // within the same atomic event. Future thought remains
                // fully native and can form or forget relationships.
                Tensor::cat(&[v.narrow(1,0,48),old.narrow(1,48,147)+external.narrow(1,48,147),v.narrow(1,195,self.query_dimension()-195)],1)
            }else if self.operator_version>=16&&write&&receipt{next+&external}else{next}
        }else{next};
        let relation=if write{
            let c=Tensor::cat(&[drive,q.shallow_clone(),next.shallow_clone(),Tensor::ones([n,1],(h.kind(),h.device()))],1);
            let projected=bundle.map(|set|linear(&c,&set.targets,None));
            let kappa=projected.as_ref().map(|v|v.narrow(1,90,3)).unwrap_or_else(||linear(&c,self.p("query_w"),None)).softplus();
            let rates=&kappa*&span;
            // V20 historical receipt law is kept unchanged. V21 true
            // physical reception includes the explicit full unit source Tm;
            // use all 195 existing V columns, separate from other nonlinear
            // dependence of the native field on the same real input.
            let receipt_projection=if self.operator_version>=20&&receipt{
                let start=self.query_dimension()+90;
                let t=if let Some(set)=bundle{set.targets.narrow(0,0,90).narrow(1,start,width)}else{
                    Tensor::cat(&[self.p("query_V1").narrow(1,start,width),self.p("query_V2").narrow(1,start,width),self.p("query_V3").narrow(1,start,width)],0)
                };
                Some(linear(&external.narrow(1,0,width),&t,None))
            }else{None};
            let exposure=if physical_receipt{Tensor::ones_like(&span)}else{-(-&span).expm1()};
            let mut b=Vec::new();let mut checks=vec![rates.isfinite().all(),rates.ge(0.).all()];if self.operator_version>=16{checks.push(valid_span);}for (i,start,rows,name) in [(0,120,20,"query_V1"),(1,280,20,"query_V2"),(2,440,5,"query_V3")]{
                let x=&read.matrices[i];let raw=read.raw_axes.select(1,i as i64);let unit=read.units.select(1,i as i64);let u=projected.as_ref().map(|v|v.narrow(1,(i as i64)*40,rows*2)).unwrap_or_else(||linear(&c,self.p(name),None));let rate=rates.narrow(1,i as i64,1);let alpha=-(-&rate).expm1();
                let direct=receipt_projection.as_ref().map(|v|v.narrow(1,(i as i64)*40,rows*2));
                if self.operator_version>=13{if let Some(ref mut k)=known{
                    // For a known positive exposure, the equivalent target is
                    // u-alpha_h*T*m+T*m/tau. At tau=0 the update is identity.
                    let effective=if let Some(t)=&direct{let safe=span.where_self(&span.gt(0.),&Tensor::ones_like(&span));&u-&exposure*t+t/safe}else{u.shallow_clone()};
                    k[i].push((unit.shallow_clone(),effective,alpha.shallow_clone()));
                }}
                b.push(fold(&if self.operator_version>=13{
                    checks.push(x.isfinite().all());checks.push(raw.isfinite().all());checks.push(u.isfinite().all());
                    let increment=&alpha*(&u-&read.raw_reads[i]);
                    let increment=if let Some(t)=direct{
                        // g=kappa*exprel(-kappa*tau), continuous at zero.
                        // The small argument series has O(z^4) remainder,
                        // below f64 roundoff here; no norm floor or gain cap.
                        let k=kappa.narrow(1,i as i64,1).to_kind(Kind::Double);
                        let z=&k*span.to_kind(Kind::Double);let small=z.abs().le(1e-4);
                        let safe=z.where_self(&small.logical_not(),&Tensor::ones_like(&z));
                        let regular=-(-&z).expm1()/safe;
                        let series=Tensor::ones_like(&z)-&z*0.5+z.square()/6.-z.square()*&z/24.;
                        let g=k*series.where_self(&small,&regular);
                        let correction=(g-(&alpha*&exposure).to_kind(Kind::Double))*t.to_kind(Kind::Double);
                        increment+correction.to_kind(h.kind())
                    }else{increment};
                    let y=x+outer(&increment,&unit);checks.push(y.isfinite().all());y
                }else{ellipsoid_write(x,&raw,&u,&rate)?},rows));
            }if self.operator_version>=13&&!boolean(&Tensor::stack(&checks,0).all()){return Err("nonfinite free relation event or finite representation overflow".into())}Tensor::cat(&[h.narrow(1,0,120),b.remove(0),b.remove(0),b.remove(0)],1)
        }else{h.narrow(1,0,480)};
        let out=Tensor::cat(&[relation,next.reshape([n,self.query_dimension()/8,2,2,2])],1);if self.operator_version>=14{Ok(out)}else{Ok(out.where_self(&span.gt(0.).reshape([n,1,1,1,1]),h))}
    }
    pub fn query_commit(&self,working:&Tensor,persistent:&Tensor)->(Tensor,bool,Tensor){
        (Tensor::cat(&[working.narrow(1,0,120),persistent.narrow(1,120,360),working.narrow(1,480,self.query_dimension()/8)],1),false,zero(working,&[]))
    }
    pub fn features(&self,h:&Tensor)->Tensor{ein("bixyz,rixyz->br",&[&self.read_view(h),self.p("tensor_feedback")])}
    pub fn brain_features(&self,h:&Tensor)->Tensor{self.brain_features_view(&self.read_view(h))}
    fn brain_features_view(&self,view:&Tensor)->Tensor{ein("bixyz,rixyz->br",&[&view.narrow(1,120,self.brain_read_positions()),&self.p("tensor_feedback").narrow(1,120,self.brain_read_positions())])}
    fn brain_projection(&self,h:&Tensor)->Tensor{ein("bixyz,xyz->bi",&[&self.read_view(h),self.p("tensor_brain_read")])}
    fn eye_result(&self,h:&Tensor)->Tensor{ein("bixyz,oixyz->bo",&[&h.narrow(1,0,120),self.p("tensor_eye_output")])}
    pub fn predict_observation(&self,h:&Tensor)->Tensor{self.lin(&self.brain_projection(h).narrow(1,120,self.brain_read_positions()),"future_readout")}
    pub fn forecast_physical_field(&self,h:&Tensor,positions:&Tensor)->Tensor{
        let brain=self.brain_read_positions();let x=self.read_view(h).narrow(1,120,brain).reshape([1,brain,4,2]);
        let w=self.p("tensor_brain_read").reshape([4,2]);
        let j=Tensor::arange(brain*4,(h.kind(),h.device())).reshape([brain,4]);
        let freq=(-j*(1024f64.ln()/1439.)).exp()*std::f64::consts::PI;
        let phase=positions.reshape([-1,1,1])*freq;
        let p=x.select(-1,0)*w.select(-1,0)+x.select(-1,1)*w.select(-1,1);
        let q=x.select(-1,0)*w.select(-1,1)-x.select(-1,1)*w.select(-1,0);
        let f=ein("lsk,bsk->bls",&[&phase.cos(),&p])+ein("lsk,bsk->bls",&[&phase.sin(),&q]);
        self.lin(&f,"future_readout")
    }
    pub fn predict_measurement_pairs(&self,h:&Tensor,c:&Control,n:usize,pair_offset:u64)->FieldResult<Tensor>{
        if self.operator_version>=14{return self.predict_measurement_pairs_batch(h,&[c],&[n],&[pair_offset]).map(|mut x|x.remove(0))}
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
    /// Ragged independent actual predictive regions. Contract each distinct
    /// requested row/frame once, then select only the requested lanes.
    pub fn predict_measurement_pairs_batch(&self,h:&Tensor,controls:&[&Control],lengths:&[usize],offsets:&[u64])->FieldResult<Vec<Tensor>>{
        if controls.is_empty(){return Ok(vec![])}
        self.predict_measurement_pairs_from_view(&self.read_view(h),controls,lengths,offsets)
    }
    pub fn predict_measurement_pairs_from_view(&self,h:&Tensor,controls:&[&Control],lengths:&[usize],offsets:&[u64])->FieldResult<Vec<Tensor>>{
        let n=controls.len();if n==0{return Ok(vec![])}
        if h.size()!=[n as i64,self.brain_read_positions()+120,2,2,2]||lengths.len()!=n||offsets.len()!=n{return Err("invalid independent physical predictive view regions".into())}
        let mut frame_rows=Vec::new();let mut frame_positions=Vec::new();let mut indices=Vec::new();let mut phase_indices=Vec::new();let mut sizes=Vec::new();
        for (i,c) in controls.iter().enumerate(){
            let len=lengths[i];if len==0||c.center>=len||c.phase.numel()!=24{return Err("invalid physical predictive region".into())}
            let low=c.center.saturating_sub(c.radius);let high=c.center.saturating_add(c.radius).min(len-1);
            sizes.push(high-low+1);let mut previous=None;
            for j in low..=high{let index=offsets[i].checked_add(j as u64).ok_or("physical predictive offset overflow")?;
                let local=if self.operator_version>=14{j as u64}else{index};let frame=local/24;let lane=(local%24) as i64;
                if previous!=Some(frame){frame_rows.push(i as i64);frame_positions.push(frame as f64);previous=Some(frame);}
                indices.push((frame_rows.len() as i64-1)*24+lane);phase_indices.push(i as i64*24+(index%24) as i64);
            }
        }
        let dev=h.device();let brain=self.brain_read_positions();let x=h.narrow(1,120,brain).reshape([n as i64,brain,4,2]);let w=self.p("tensor_brain_read").reshape([4,2]);
        let j=Tensor::arange(brain*4,(h.kind(),dev)).reshape([brain,4]);let freq=(-j*(1024f64.ln()/1439.)).exp()*std::f64::consts::PI;
        let phase=Tensor::from_slice(&frame_positions).to_kind(h.kind()).to_device(dev).reshape([-1,1,1])*freq;
        let rows=Tensor::from_slice(&frame_rows).to_device(dev);
        let p=(x.select(-1,0)*w.select(-1,0)+x.select(-1,1)*w.select(-1,1)).index_select(0,&rows);
        let q=(x.select(-1,0)*w.select(-1,1)-x.select(-1,1)*w.select(-1,0)).index_select(0,&rows);
        let f=ein("lsk,lsk->ls",&[&phase.cos(),&p])+ein("lsk,lsk->ls",&[&phase.sin(),&q]);
        let v=self.lin(&f,"future_readout").reshape([-1,2]).index_select(0,&Tensor::from_slice(&indices).to_device(dev));
        let all_phase=Tensor::cat(&controls.iter().map(|c|c.phase.reshape([24])).collect::<Vec<_>>(),0);
        let phi=all_phase.index_select(0,&Tensor::from_slice(&phase_indices).to_device(dev));let u=Tensor::stack(&[phi.cos(),phi.sin()],1);
        let y=(&v*&u).sum_dim_intlist(&[-1i64][..],true,h.kind())*u;
        let mut off=0;Ok(sizes.iter().map(|&sz|{let out=y.narrow(0,off,sz as i64);off+=sz as i64;out}).collect())
    }
    pub fn predict_measurement(&self,h:&Tensor,c:&Control,n:usize,pair_offset:u64)->FieldResult<Tensor>{
        if self.operator_version>=14{
            let y=self.predict_measurement_pairs(h,c,n,pair_offset)?;
            let low=c.center.saturating_sub(c.radius);let high=c.center.saturating_add(c.radius).min(n-1);
            let lane=Tensor::from_slice(&(low..=high).map(|j|(j%24) as i64).collect::<Vec<_>>()).to_device(h.device());
            let sums=zero(h,&[24,2]).index_add(0,&lane,&y);
            let counts=zero(h,&[24,1]).index_add(0,&lane,&Tensor::ones([y.size()[0],1],(h.kind(),h.device()))).clamp_min(1.);
            return Ok((sums/counts).reshape([1,48]))
        }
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
    /// A real self-issued optical command, not a measurement or future
    /// information. Its six physical metadata coordinates and sampled
    /// absolute phase (cos,sin per lane) are captured as immutable facts.
    /// Closing/cancelling that same command uses the exact opposite vector.
    pub fn sensor_command_coordinates(&self,h:&Tensor,control:&Control,source_len:usize,open:bool)->FieldResult<Tensor>{
        if self.operator_version<19||h.size()!=[1,self.state_positions(),2,2,2]||source_len==0||control.mode!=0||control.center>=source_len||!control.precision.is_finite()||control.precision<0.||!control.duration.is_finite()||control.duration<0.||control.phase.numel()!=24||control.phase.device()!=h.device()||control.phase.kind()!=h.kind(){return Err("invalid actual optical command coordinates".into())}
        let first=control.center.saturating_sub(control.radius);let last=control.center.saturating_add(control.radius).min(source_len-1);
        let center=2.*control.center as f64/source_len.saturating_sub(1).max(1) as f64-1.;
        let width=(last-first+1) as f64/source_len as f64;
        let base=Tensor::from_slice(&[1.,(source_len as f64).ln_1p(),center,width,control.precision,control.duration.ln_1p()]).to_kind(h.kind()).to_device(h.device()).reshape([1,6]);
        let phase=control.phase.reshape([1,24]);let p=Tensor::stack(&[phase.cos(),phase.sin()],-1).reshape([1,48]);
        let coords=Tensor::cat(&[base,p],1).detach();
        let coords=if open{coords}else{-coords};
        if !finite(&coords){return Err("nonfinite actual self-issued sensor command".into())}
        Ok(coords)
    }
    /// Zero-time native receipt of an actual self-issued command. This
    /// temporary physical event changes the existing eye and recurrent h
    /// state through the same native eye output and transmission law; it does
    /// not read external data, run a thought step, or modify the W relation.
    /// Zero initial command weights preserve the original state exactly but
    /// remain differentiable. Coordinates are actual recorded facts.
    pub fn sensor_command_batch(&self,states:&Tensor,coordinates:&Tensor)->FieldResult<Tensor>{
        if self.operator_version<19||states.dim()!=5||states.size()[0]<=0||states.size()!=[states.size()[0],self.state_positions(),2,2,2]||coordinates.size()!=[states.size()[0],54]||coordinates.device()!=states.device()||coordinates.kind()!=states.kind(){return Err("invalid independent actual optical command receipt".into())}
        let n=states.size()[0];let r=coordinates.detach();
        let delta=ein("br,irxyz->bixyz",&[&r,self.p("tensor_eye_command")]);
        let eye=states.narrow(1,0,120)+&delta;
        let context=Tensor::cat(&[eye.shallow_clone(),states.narrow(1,120,self.state_positions()-120)],1);
        let signal=ein("bixyz,oixyz->bo",&[&delta,self.p("tensor_eye_output")]);
        let message=signal*self.transmission(&context);
        let d=self.query_dimension();
        let ext=Tensor::cat(&[message,zero(states,&[n,d-48])],1);
        let h=states.narrow(1,480,d/8)+ext.reshape([n,d/8,2,2,2]);
        let out=Tensor::cat(&[eye,states.narrow(1,120,360),h],1);
        if !boolean(&Tensor::stack(&[r.isfinite().all(),out.isfinite().all()],0).all()){return Err("nonfinite native optical command receipt".into())}
        Ok(out)
    }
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
        let delivered_eye=ein("bo,ioxyz->bixyz",&[observed,&self.eye_input_value_basis()]);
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
    /// One real ready batch: independent rows, common native law. Draws are
    /// vectorized independent samples (distribution preserved, not RNG order).
    pub fn thought_control_batch(&self,h:&Tensor,sample:bool)->FieldResult<Vec<(bool,f64,Tensor)>>{
        if h.size()[0]==0{return Ok(vec![])}
        let basis=self.native_read_basis(h)?;self.thought_control_from_basis(&basis,sample)
    }
    pub fn thought_control_from_basis(&self,basis:&NativeReadBasis,sample:bool)->FieldResult<Vec<(bool,f64,Tensor)>>{
        let h=&basis.state;let n=h.size()[0];if n==0{return Ok(vec![])}
        let f=&basis.brain;let gate=self.lin(f,"brain_continue").reshape([n]);
        let yes=if sample{gate.sigmoid().bernoulli().gt(0.5)}else{gate.gt(0.)};
        let loc=self.lin(f,"brain_duration").reshape([n]);let scale=(&loc*0.+1.).softplus();
        let raw=batch_normal(&loc,&scale,sample);
        let lp=batch_bernoulli_lp(&gate,&yes,sample)+batch_normal_lp(&loc,&scale,&raw,sample)*yes.to_kind(h.kind());
        let a=host_values(&Tensor::stack(&[yes.to_kind(h.kind()),raw.softplus()],1))?;
        Ok((0..n).map(|i|(a[i as usize*2]!=0.,a[i as usize*2+1],lp.get(i))).collect())
    }
    pub fn intent_duration_batch(&self,h:&Tensor)->FieldResult<Vec<f64>>{
        if h.size()[0]==0{return Ok(vec![])}
        host_values(&self.lin(&self.brain_features(h),"brain_duration").softplus())
    }
    pub fn terminal_control_batch(&self,h:&Tensor,sample:bool)->FieldResult<Vec<(bool,Tensor)>>{
        if h.size()[0]==0{return Ok(vec![])}
        let gate=self.communicative_effect(h).select(-1,1);let yes=if sample{gate.sigmoid().bernoulli().gt(0.5)}else{gate.gt(0.)};
        let lp=batch_bernoulli_lp(&gate,&yes,sample);let a=host_values(&yes.to_kind(h.kind()))?;
        Ok(a.iter().enumerate().map(|(i,y)|(*y!=0.,lp.get(i as i64))).collect())
    }
    /// Source rows and their genuinely acquired evidence only. No padding
    /// information enters the per-row score.
    fn source_batch(&self,h:&Tensor,meta:&[(usize,f64,f64,f64,f64,Option<&Tensor>)])->FieldResult<(Tensor,Tensor,Tensor)>{
        let n=meta.len() as i64;if n==0||h.size()[0]!=n{return Err("invalid actual source batch".into())}
        let view=self.read_view(h);let history=ein("bixyz,rixyz->br",&[&view,self.p("tensor_feedback")]);
        let features=self.source_batch_features(h,meta,&history)?;
        Ok((features,history,view))
    }
    fn source_batch_features(&self,h:&Tensor,meta:&[(usize,f64,f64,f64,f64,Option<&Tensor>)],history:&Tensor)->FieldResult<Tensor>{
        let n=meta.len() as i64;if n==0||history.size()!=[n,16]{return Err("invalid actual source history batch".into())}
        let mut coords=Vec::new();let mut events=Vec::new();let mut evidence=Vec::new();
        for &(len,cover,cost,age,relation,e) in meta{
            if len==0||!cover.is_finite()||!(0. ..=1.).contains(&cover)||!cost.is_finite()||cost<0.||!age.is_finite()||age<0.||!relation.is_finite(){return Err("invalid public source coordinates".into())}
            if e.is_some_and(|v|v.size()!=[1,48]){return Err("invalid source evidence shape".into())}
            coords.extend([cover,cost.ln_1p(),(len as f64).ln_1p()/8.]);events.extend([age.ln_1p(),relation]);evidence.push(e.map(Tensor::shallow_clone).unwrap_or_else(||zero(h,&[1,48])));
        }
        let tensor=|v:&[f64],width:i64|Tensor::from_slice(v).to_kind(h.kind()).to_device(h.device()).reshape([n,width]);
        let physical=linear(&tensor(&events,2),self.p("position_effect.weight"),None)+Tensor::cat(&evidence,0);
        if !finite(&physical){return Err("invalid acquired source evidence".into())}
        let eye=ein("bo,ioxyz->bixyz",&[&physical,&self.eye_input_value_basis()]);let relative=ein("bixyz,rixyz->br",&[&eye,&self.p("tensor_feedback").narrow(1,0,120)]);
        Ok(Tensor::cat(&[history+(1.+history)*relative,tensor(&coords,3)],1))
    }
    pub fn native_read_basis(&self,h:&Tensor)->FieldResult<NativeReadBasis>{
        let n=h.size()[0];if n<=0||h.size()!=[n,self.state_positions(),2,2,2]{return Err("invalid actual read basis rows".into())}
        let view=self.read_view(h);let history=ein("bixyz,rixyz->br",&[&view,self.p("tensor_feedback")]);let brain=self.brain_features_view(&view);
        Ok(NativeReadBasis{state:h.shallow_clone(),view,history,brain})
    }
    pub fn source_choice_basis(&self,basis:&NativeReadBasis,meta:&[Vec<(usize,f64,f64,f64,f64,Option<&Tensor>)>])->FieldResult<SourceChoiceBasis>{
        let h=&basis.state;if h.size()[0]!=meta.len() as i64||meta.is_empty(){return Err("invalid actual source basis rows".into())}
        let mut flat=Vec::new();let mut ids=Vec::new();let mut starts=vec![0];let mut lengths=Vec::new();
        for(i,row)in meta.iter().enumerate(){if row.is_empty(){return Err("no actual public sources".into())}for &m in row{flat.push(m);ids.push(i as i64);lengths.push(m.0);}starts.push(flat.len());}
        let ix=Tensor::from_slice(&ids).to_device(h.device());let history=basis.history.index_select(0,&ix);
        let features=self.source_batch_features(h,&flat,&history)?;let raw=self.lin(&features,"observation_action");
        Ok(SourceChoiceBasis{read:basis.snapshot(),features,raw,starts,lengths})
    }
    /// Future age is public elapsed time only. Each hypothetical unchanged-H
    /// lookahead row uses its supplied actual/public age and independent
    /// native draw; no future receipt is acquired by this method.
    pub fn observation_lookahead_from_basis(&self,basis:&NativeReadBasis,indices:&Tensor,meta:&[Vec<(usize,f64,f64,f64,f64,Option<&Tensor>)>])->FieldResult<SourceChoiceBasis>{
        self.source_choice_basis(&basis.select(indices),meta)
    }
    pub fn observation_control_from_basis(&self,basis:&SourceChoiceBasis,chosen:&[usize],sample:bool)->FieldResult<Vec<Control>>{
        let (features,raw,lengths)=basis.chosen(chosen)?;
        self.observation_control_math(&basis.read,&features,&raw,&lengths,sample)
    }
    pub fn observation_source_scores_batch(&self,h:&Tensor,meta:&[Vec<(usize,f64,f64,f64,f64,Option<&Tensor>)>])->FieldResult<Vec<Tensor>>{
        if h.size()[0]!=meta.len() as i64{return Err("invalid independent public source rows".into())}
        if meta.is_empty(){return Ok(vec![])}
        let mut flat=Vec::new();let mut ids=Vec::new();
        for (i,row) in meta.iter().enumerate(){if row.is_empty(){return Err("no actual public sources".into())}for &x in row{flat.push(x);ids.push(i as i64)}}
        let ix=Tensor::from_slice(&ids).to_device(h.device());let history=self.features(h).index_select(0,&ix);let features=self.source_batch_features(h,&flat,&history)?;
        let raw=self.lin(&features,"observation_action");let scores=raw.select(1,0)-raw.select(1,2);
        let mut off=0;Ok(meta.iter().map(|r|{let out=scores.narrow(0,off,r.len() as i64);off+=r.len() as i64;out}).collect())
    }
    pub fn observation_control_batch(&self,h:&Tensor,meta:&[(usize,f64,f64,f64,f64,Option<&Tensor>)],sample:bool)->FieldResult<Vec<Control>>{
        if meta.is_empty(){return Ok(vec![])}
        let read=self.native_read_basis(h)?;let features=self.source_batch_features(h,meta,&read.history)?;
        let raw=self.lin(&features,"observation_action");let lengths=meta.iter().map(|x|x.0).collect::<Vec<_>>();
        self.observation_control_math(&read,&features,&raw,&lengths,sample)
    }
    fn observation_control_math(&self,basis:&NativeReadBasis,features:&Tensor,raw:&Tensor,source_lengths:&[usize],sample:bool)->FieldResult<Vec<Control>>{
        let h=&basis.state;let n=source_lengths.len() as i64;let history=&basis.history;let logits=raw.narrow(1,0,3);
        let (modes,mode_lp)=batch_categorical(&logits,sample);
        let eye=ein("bixyz,rixyz->br",&[&h.narrow(1,0,120),&self.p("tensor_feedback").narrow(1,0,120)]);
        let brain=&basis.brain;let mix=self.p("gaze_brain_mix").sigmoid();let mixed=&eye*(1.-&mix)+brain*&mix;
        let mixed=if self.operator_version>=12{mixed+features.narrow(1,0,16)-history}else{mixed};
        let center=self.lin(&mixed,"gaze_center").tanh();
        let lengths=Tensor::from_slice(&source_lengths.iter().map(|x|*x as f64).collect::<Vec<_>>()).to_kind(h.kind()).to_device(h.device()).reshape([n,1]);
        let max_len=*source_lengths.iter().max().unwrap() as i64;
        let ar=Tensor::arange(max_len,(h.kind(),h.device())).reshape([1,max_len]);
        let pos=&ar*2./(&lengths-1.).clamp_min(1.)-1.;
        let scores=(-(pos-center).square()*12.).masked_fill(&ar.ge_tensor(&lengths),f64::NEG_INFINITY);
        let (centers,center_lp)=batch_categorical(&scores,sample);
        let draw=|i:i64|{let loc=raw.select(1,i);let scale=raw.select(1,i+1).softplus()+1e-3;let x=batch_normal(&loc,&scale,sample);let lp=batch_normal_lp(&loc,&scale,&x,sample);(x,lp)};
        let (extent,ep)=draw(3);let (resolution,rp)=draw(6);let (span,dp)=draw(9);
        let duration=span.softplus();let precision=resolution.sigmoid()*0.25;
        let phi=self.observation_phase(h)+self.lin(history,"observation_phase_step")*duration.unsqueeze(-1).detach();
        let std=self.optical_phase_scale(&precision.unsqueeze(-1),features)?;let phase=batch_normal(&phi,&std,sample);
        let pp=batch_normal_lp(&phi,&std,&phase,sample).sum_dim_intlist(&[-1i64][..],false,h.kind());
        let lp=mode_lp+(&center_lp+ep+rp+&dp+pp)*modes.eq(0).to_kind(h.kind())+dp*modes.eq(1).to_kind(h.kind());
        let a=host_values(&Tensor::stack(&[modes.to_kind(h.kind()),centers.to_kind(h.kind()),extent.sigmoid(),precision,duration],1))?;
        let mut out=Vec::with_capacity(source_lengths.len());
        for i in 0..n{let j=i as usize*5;let duration=a[j+4];if !duration.is_finite()||duration<=0.{return Err("no actual positive measurement time".into())}
            let p=phase.narrow(0,i,1);let latent=if sample{Some(ControlLatents{extent:extent.get(i),resolution:resolution.get(i),span:span.get(i),phase:p.shallow_clone()})}else{None};
            out.push(Control{mode:a[j] as usize,center:a[j+1] as usize,radius:(a[j+2]*source_lengths[i as usize] as f64).round() as usize,precision:a[j+3],duration,phase:p,logp:lp.get(i),mode_logits:logits.get(i),latent});
        }Ok(out)
    }
    pub fn commit_batch(&self,working:&Tensor,persistent:&Tensor,messages:&Tensor,sample:bool)->FieldResult<Vec<(Tensor,bool,Tensor)>>{
        let n=working.size()[0];if n==0{return Ok(vec![])}
        if persistent.size()!=working.size()||messages.size()!=[n,48]{return Err("invalid independent commit rows".into())}
        let view=self.read_view(working);let projection=ein("bixyz,xyz->bi",&[&view,self.p("tensor_brain_read")]);let prediction=self.lin(&projection.narrow(1,120,self.brain_read_positions()),"future_readout");let err=(messages-&prediction).square().mean_dim(&[-1i64][..],true,working.kind());
        let z=self.lin(&Tensor::cat(&[self.brain_features_view(&view),messages.shallow_clone(),err],-1),"brain_write").reshape([n]);
        let yes=if sample{z.sigmoid().bernoulli().gt(0.5)}else{z.gt(0.)};let lp=batch_bernoulli_lp(&z,&yes,sample);let a=host_values(&yes.to_kind(working.kind()))?;
        Ok((0..n).map(|i|{let write=a[i as usize]!=0.;let w=working.narrow(0,i,1);let p=persistent.narrow(0,i,1);(if write{w}else{Tensor::cat(&[w.narrow(1,0,120),p.narrow(1,120,p.size()[1]-120)],1)},write,lp.get(i))}).collect())
    }
    pub fn thought_control(&self,h:&Tensor,sample:bool)->(bool,f64,Tensor){
        let f=self.brain_features(h);let gate=self.lin(&f,"brain_continue").squeeze();let (yes,lp)=sampled_bernoulli(&gate,sample);
        let loc=self.lin(&f,"brain_duration").squeeze();let scale=(&loc*0.+1.).softplus();
        let (raw,dp)=sampled_normal(&loc,&scale,sample);(yes,scalar(&raw.softplus()),lp+if yes{dp}else{raw.sum(raw.kind())*0.})
    }
    pub fn terminal_control(&self,h:&Tensor,sample:bool)->(bool,Tensor){
        sampled_bernoulli(&self.communicative_effect(h).select(-1,1).squeeze(),sample)
    }
    /// Replay-only batched scoring of already executed native scalar choices.
    /// No action is chosen here; the real state, Bernoulli result and positive
    /// observed thought duration are immutable. One view supplies both heads.
    pub fn causal_scalar_logp_batch(&self,h:&Tensor,actual:&[(bool,bool,f64)])->FieldResult<Vec<Tensor>>{
        Ok(self.causal_scalar_policy_batch(h,actual)?.into_iter().map(|(lp,_)|lp).collect())
    }
    /// The actual terminal logit is returned from the same native read as
    /// its factual density. No extra controller or alternate state.
    pub(crate) fn causal_scalar_policy_batch(&self,h:&Tensor,actual:&[(bool,bool,f64)])->FieldResult<Vec<(Tensor,Option<Tensor>)>>{
        let n=actual.len();if n==0{return Ok(vec![])}
        if h.size()!=[n as i64,self.state_positions(),2,2,2]||actual.iter().any(|&(terminal,yes,d)|!terminal&&yes&&(!d.is_finite()||d<=0.)){return Err("invalid actual scalar policy replay receipt".into())}
        let dev=h.device();let view=self.read_view(h);
        let mut result=(0..n).map(|_|None).collect::<Vec<Option<(Tensor,Option<Tensor>)>>>();
        for terminal in [false,true]{
            let ids=actual.iter().enumerate().filter_map(|(i,a)|(a.0==terminal).then_some(i)).collect::<Vec<_>>();
            if ids.is_empty(){continue}
            let ix=Tensor::from_slice(&ids.iter().map(|&i|i as i64).collect::<Vec<_>>()).to_device(dev);
            let v=view.index_select(0,&ix);
            let yes=Tensor::from_slice(&ids.iter().map(|&i|i64::from(actual[i].1)).collect::<Vec<_>>()).to_device(dev).ne(0);
            let terminal_z=terminal.then(||self.communicative_effect_view(&v).select(-1,1));
            let lp=if let Some(z)=terminal_z.as_ref(){replay_bernoulli_elements(z,&yes)}else{
                let f=self.brain_features_view(&v);let z=self.lin(&f,"brain_continue").reshape([-1]);let mut lp=replay_bernoulli_elements(&z,&yes);
                let active=ids.iter().enumerate().filter_map(|(j,&i)|actual[i].1.then_some((j,i))).collect::<Vec<_>>();
                if !active.is_empty(){
                    let ai=Tensor::from_slice(&active.iter().map(|&(j,_)|j as i64).collect::<Vec<_>>()).to_device(dev);
                    let loc=self.lin(&f.index_select(0,&ai),"brain_duration").reshape([-1]);let scale=(&loc*0.+1.).softplus();
                    let raw=Tensor::from_slice(&active.iter().map(|&(_,i)|{let d=actual[i].2;if d>20.{d+(-(-d).exp()).ln_1p()}else{d.exp_m1().ln()}}).collect::<Vec<_>>()).to_device(dev).to_kind(Kind::Double);
                    let density=replay_normal_elements(&loc,&scale,&raw);
                    lp=lp.index_add(0,&ai,&density);
                }
                lp
            };
            for(j,&i)in ids.iter().enumerate(){result[i]=Some((lp.get(j as i64),terminal_z.as_ref().map(|z|z.get(j as i64))));}
        }
        result.into_iter().map(|x|x.ok_or_else(||"missing actual scalar policy replay density".into())).collect()
    }
    pub(crate) fn terminal_logit_at(&self,h:&Tensor)->Tensor{
        self.communicative_effect(h).select(-1,1).squeeze()
    }
    pub fn terminal_logp_at(&self,h:&Tensor,done:bool)->Tensor{
        replay_bernoulli_logp(&self.terminal_logit_at(h),done)
    }
    fn source_features(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,evidence:Option<&Tensor>)->FieldResult<Tensor>{
        if source_len==0||!coverage.is_finite()||!(0. ..=1.).contains(&coverage)||!cost.is_finite()||cost<0.||!age.is_finite()||age<0.||!causal_relation.is_finite(){return Err("invalid publicly available physical source coordinates".into())}
        let metadata=Tensor::from_slice(&[coverage,cost.ln_1p(),(source_len as f64).ln_1p()/8.]).to_kind(h.kind()).to_device(h.device()).reshape([1,3]);
        let event=Tensor::from_slice(&[age.ln_1p(),causal_relation]).to_kind(h.kind()).to_device(h.device()).reshape([1,2]);
        let mut physical=linear(&event,self.p("position_effect.weight"),None);
        if let Some(e)=evidence{if e.size()!=[1,48]||!finite(e){return Err("invalid actual source evidence".into())}physical=physical+e;}
        let eye=ein("bo,ioxyz->bixyz",&[&physical,&self.eye_input_value_basis()]);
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
        let eye=ein("bo,ioxyz->bixyz",&[&physical,&self.eye_input_value_basis()]);let relative=ein("bixyz,rixyz->br",&[&eye,&self.p("tensor_feedback").narrow(1,0,120)]);
        let history=self.features(h);let f=Tensor::cat(&[&history+(1.+&history)*relative,tensor(&coords,3)],1);let raw=self.lin(&f,"observation_action");Ok(raw.select(1,0)-raw.select(1,2))
    }    pub fn observation_control(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,sample:bool)->FieldResult<Control>{self.observation_control_at(h,source_len,coverage,cost,0.,0.,sample)}
    pub fn observation_control_at(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,sample:bool)->FieldResult<Control>{
        self.observation_control_with_evidence(h,source_len,coverage,cost,age,causal_relation,None,sample)
    }
    pub fn observation_control_with_evidence(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,evidence:Option<&Tensor>,sample:bool)->FieldResult<Control>{
        let features=self.source_features(h,source_len,coverage,cost,age,causal_relation,evidence)?;let raw=self.lin(&features,"observation_action").flatten(0,-1);
        let logits=raw.narrow(0,0,3);let (mode,mut logp)=categorical(&logits,sample);
        let eye=ein("bixyz,rixyz->br",&[&h.narrow(1,0,120),&self.p("tensor_feedback").narrow(1,0,120)]);
        let brain=self.brain_features(h);let mix=self.p("gaze_brain_mix").sigmoid();
        let mixed=&eye*(1.-&mix)+brain*&mix;
        let mixed=if self.operator_version>=12{mixed+features.narrow(1,0,16)-self.features(h)}else{mixed};
        let center=self.lin(&mixed,"gaze_center").tanh();
        let pos=Tensor::arange(source_len as i64,(h.kind(),h.device()))*2./(source_len.saturating_sub(1).max(1) as f64)-1.;
        let scores=-(pos-center).square()*12.;let (center,clp)=categorical(&scores,sample);
        let draw=|idx:i64|sampled_normal(&raw.get(idx),&(raw.get(idx+1).softplus()+1e-3),sample);
        let (extent,ep)=draw(3);let (resolution,rp)=draw(6);let (span,dp)=draw(9);
        let radius=(scalar(&extent.sigmoid())*source_len as f64).round() as usize;
        let precision=0.25*scalar(&resolution.sigmoid());let duration=scalar(&span.softplus());
        if !duration.is_finite()||duration<=0.{return Err("no actual positive measurement time".into())}
        let phi=self.observation_phase(h)+self.lin(&self.features(h),"observation_phase_step")*duration;
        let std=self.optical_phase_scale(&(resolution.sigmoid()*0.25),&features)?;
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
        Ok(self.observation_logp_parts_with_evidence(h,source_len,coverage,cost,age,causal_relation,evidence,actual)?.0)
    }
    /// Full conditional control density plus look-only geometry density.
    /// Real source choice remains a separate event.
    pub fn observation_logp_parts_with_evidence(&self,h:&Tensor,source_len:usize,coverage:f64,cost:f64,age:f64,causal_relation:f64,evidence:Option<&Tensor>,actual:&Control)->FieldResult<(Tensor,Tensor)>{
        let Some(l)=actual.latent.as_ref()else{let z=h.to_kind(Kind::Double).sum(Kind::Double)*0.;return Ok((z.shallow_clone(),z))};
        let mut geometry=h.to_kind(Kind::Double).sum(Kind::Double)*0.;
        let features=self.source_features(h,source_len,coverage,cost,age,causal_relation,evidence)?;let raw=self.lin(&features,"observation_action").flatten(0,-1);
        let mut p=replay_categorical_logp(&raw.narrow(0,0,3),actual.mode);
        if actual.mode==0{
            let ef=ein("bixyz,rixyz->br",&[&h.narrow(1,0,120),&self.p("tensor_feedback").narrow(1,0,120)]);
            let bf=self.brain_features(h);let mix=self.p("gaze_brain_mix").sigmoid();
            let mixed=&ef*(1.-&mix)+bf*&mix;
            let mixed=if self.operator_version>=12{mixed+features.narrow(1,0,16)-self.features(h)}else{mixed};
            let center=self.lin(&mixed,"gaze_center").tanh();
            let pos=Tensor::arange(source_len as i64,(h.kind(),h.device()))*2./(source_len.saturating_sub(1).max(1) as f64)-1.;
            let center_lp=replay_categorical_logp(&(-(pos-center).square()*12.),actual.center);p=p+&center_lp;geometry=center_lp;
            for (i,z) in [(3,&l.extent),(6,&l.resolution),(9,&l.span)]{let lp=replay_normal_logp(&raw.get(i),&(raw.get(i+1).softplus()+1e-3),z);p=p+&lp;geometry=geometry+lp;}
            let phi=self.observation_phase(h)+self.lin(&self.features(h),"observation_phase_step")*actual.duration;
            let std=self.optical_phase_scale(&(l.resolution.sigmoid()*0.25),&features)?;let phase_lp=replay_normal_logp(&phi,&std,&l.phase);p=p+&phase_lp;geometry=geometry+phase_lp;
        }else if actual.mode==1{p=p+replay_normal_logp(&raw.get(9),&(raw.get(10).softplus()+1e-3),&l.span)}
        Ok((p,geometry))
    }
    /// Replay actual sampled observation controls, grouped by independent
    /// row. Source-choice credit over all available sources is separate.
    pub fn observation_logp_batch(&self,h:&Tensor,meta:&[(usize,f64,f64,f64,f64,Option<&Tensor>)],actual:&[&Control])->FieldResult<Vec<Tensor>>{
        let n=actual.len();if n==0{return Ok(vec![])}
        if h.size()[0]!=n as i64||meta.len()!=n{return Err("invalid independent observation credit".into())}
        let basis=self.native_read_basis(h)?;let features=self.source_batch_features(h,meta,&basis.history)?;
        let raw=self.lin(&features,"observation_action");let lengths=meta.iter().map(|x|x.0).collect::<Vec<_>>();
        Ok(self.observation_logp_math(&basis,&features,&raw,&lengths,actual)?.into_iter().map(|(full,_)|full).collect())
    }
    pub fn observation_logp_from_basis(&self,basis:&SourceChoiceBasis,chosen:&[usize],actual:&[&Control])->FieldResult<Vec<Tensor>>{
        Ok(self.observation_logp_parts_from_basis(basis,chosen,actual)?.into_iter().map(|(full,_)|full).collect())
    }
    pub fn observation_logp_parts_from_basis(&self,basis:&SourceChoiceBasis,chosen:&[usize],actual:&[&Control])->FieldResult<Vec<(Tensor,Tensor)>>{
        let (features,raw,lengths)=basis.chosen(chosen)?;
        self.observation_logp_math(&basis.read,&features,&raw,&lengths,actual)
    }
    fn observation_logp_math(&self,basis:&NativeReadBasis,features:&Tensor,raw:&Tensor,source_lengths:&[usize],actual:&[&Control])->FieldResult<Vec<(Tensor,Tensor)>>{
        let h=&basis.state;let n=actual.len();if n==0{return Ok(vec![])}
        if h.size()[0]!=n as i64||source_lengths.len()!=n{return Err("invalid independent observation credit".into())}
        let dev=h.device();let kind=h.kind();let mut score=h.to_kind(Kind::Double).reshape([n as i64,-1]).sum_dim_intlist(&[-1i64][..],false,Kind::Double)*0.;
        let ids=(0..n).filter(|&i|actual[i].latent.is_some()).collect::<Vec<_>>();
        if ids.is_empty(){return Ok((0..n).map(|i|{let z=score.get(i as i64);(z.shallow_clone(),z)}).collect())}
        let ix=Tensor::from_slice(&ids.iter().map(|&i|i as i64).collect::<Vec<_>>()).to_device(dev);
        let selected_basis=basis.select(&ix);let states=&selected_basis.state;
        let selected=ids.iter().map(|&i|source_lengths[i]).collect::<Vec<_>>();
        let features=features.index_select(0,&ix);let raw=raw.index_select(0,&ix);let history=&selected_basis.history;let count=ids.len() as i64;
        let mut modes=Vec::new();let mut centers=Vec::new();let mut durations=Vec::new();let mut extent=Vec::new();let mut resolution=Vec::new();let mut span=Vec::new();let mut phase=Vec::new();
        for &i in &ids{let a=actual[i];let l=a.latent.as_ref().unwrap();
            if a.mode>2||a.mode==0&&a.center>=source_lengths[i]||!a.duration.is_finite(){return Err("invalid actual observation trace".into())}
            modes.push(a.mode as i64);centers.push(if a.mode==0{a.center as i64}else{0});durations.push(a.duration);
            extent.push(l.extent.reshape([]));resolution.push(l.resolution.reshape([]));span.push(l.span.reshape([]));phase.push(l.phase.reshape([1,24]));
        }
        let mode=Tensor::from_slice(&modes).to_device(dev);let center_idx=Tensor::from_slice(&centers).to_device(dev);
        let base=raw.narrow(1,0,3).to_kind(Kind::Double).log_softmax(-1,Kind::Double).gather(-1,&mode.unsqueeze(-1),false).squeeze_dim(-1);
        let ef=ein("bixyz,rixyz->br",&[&states.narrow(1,0,120),&self.p("tensor_feedback").narrow(1,0,120)]);
        let bf=&selected_basis.brain;let mix=self.p("gaze_brain_mix").sigmoid();let mixed=&ef*(1.-&mix)+bf*&mix;
        let mixed=if self.operator_version>=12{mixed+features.narrow(1,0,16)-history}else{mixed};
        let center=self.lin(&mixed,"gaze_center").tanh();
        let lengths=Tensor::from_slice(&selected.iter().map(|x|*x as f64).collect::<Vec<_>>()).to_kind(kind).to_device(dev).reshape([count,1]);
        let ar=Tensor::arange(*selected.iter().max().unwrap() as i64,(kind,dev)).reshape([1,-1]);
        let pos=&ar*2./(&lengths-1.).clamp_min(1.)-1.;
        let c_lp=(-(pos-center).square()*12.).masked_fill(&ar.ge_tensor(&lengths),f64::NEG_INFINITY).to_kind(Kind::Double).log_softmax(-1,Kind::Double).gather(-1,&center_idx.unsqueeze(-1),false).squeeze_dim(-1);
        let actual_extent=Tensor::stack(&extent,0);let actual_resolution=Tensor::stack(&resolution,0);let actual_span=Tensor::stack(&span,0);
        let lp=|i:i64,t:&Tensor|replay_normal_elements(&raw.select(1,i),&(raw.select(1,i+1).softplus()+1e-3),t);
        let ep=lp(3,&actual_extent);let rp=lp(6,&actual_resolution);let dp=lp(9,&actual_span);
        let actual_phase=Tensor::cat(&phase,0);
        let duration=Tensor::from_slice(&durations).to_kind(kind).to_device(dev).reshape([count,1]);
        let phi=self.observation_phase(states)+self.lin(history,"observation_phase_step")*duration;
        let phase_std=self.optical_phase_scale(&(actual_resolution.sigmoid().unsqueeze(-1)*0.25),&features)?;let pp=replay_normal_elements(&phi,&phase_std,&actual_phase).sum_dim_intlist(&[-1i64][..],false,Kind::Double);
        let look=c_lp+ep+rp+&dp+pp;
        // Do not multiply an inactive infinite log-density by zero; scalar
        // replay never evaluated the unselected part for that decision.
        let geometry=look.where_self(&mode.eq(0),&Tensor::zeros_like(&look));
        let credit=base+&geometry+dp.where_self(&mode.eq(1),&Tensor::zeros_like(&dp));
        let geometry=Tensor::zeros_like(&score).index_copy(0,&ix,&geometry);score=score.index_copy(0,&ix,&credit);Ok((0..n).map(|i|(score.get(i as i64),geometry.get(i as i64))).collect())
    }
    pub fn thought_logp_at(&self,h:&Tensor,go:bool,duration:f64)->Tensor{
        let f=self.brain_features(h);let z=self.lin(&f,"brain_continue").squeeze();let mut p=replay_bernoulli_logp(&z,go);
        if go{
            let loc=self.lin(&f,"brain_duration").squeeze();let scale=(&loc*0.+1.).softplus();
            let raw=if duration>20.{duration+(-(-duration).exp()).ln_1p()}else{duration.exp_m1().ln()};
            let t=Tensor::full([],raw,(Kind::Double,h.device()));p=p+replay_normal_logp(&loc,&scale,&t);
        }p
    }
    pub fn commit_logp_at(&self,working:&Tensor,message:&Tensor,write:bool)->Tensor{
        let prediction=self.predict_observation(working);
        let err=(message-&prediction).square().mean_dim(&[-1i64][..],true,working.kind());
        let z=self.lin(&Tensor::cat(&[self.brain_features(working),message.shallow_clone(),err],-1),"brain_write").squeeze();
        replay_bernoulli_logp(&z,write)
    }
    pub fn commit(&self,working:&Tensor,persistent:&Tensor,message:&Tensor,sample:bool)->(Tensor,bool,Tensor){
        let prediction=self.predict_observation(working);let err=(message-&prediction).square().mean_dim(&[-1i64][..],true,working.kind());
        let z=self.lin(&Tensor::cat(&[self.brain_features(working),message.shallow_clone(),err],-1),"brain_write").squeeze();
        let (write,lp)=sampled_bernoulli(&z,sample);
        (if write{working.shallow_clone()}else{Tensor::cat(&[working.narrow(1,0,120),persistent.narrow(1,120,persistent.size()[1]-120)],1)},write,lp)
    }
    fn apply_message(&self,h:&Tensor,m:&Tensor)->FieldResult<Tensor>{self.apply_message_with_bundle(h,m,None)}
    fn apply_message_with_bundle(&self,h:&Tensor,m:&Tensor,bundle:Option<&QueryProjectionBundle>)->FieldResult<Tensor>{
        let amplitude=if self.operator_version>=14{
            // Norm at an exactly absent message has zero chosen subgradient;
            // avoid differentiating sqrt(0) after a zero transpose signal.
            let q=if self.operator_version>=20{m.to_kind(Kind::Double)}else{m.shallow_clone()};let sq=sum_last(&q.square());let positive=sq.gt(0.);
            (sq.where_self(&positive,&Tensor::ones_like(&sq)).sqrt()*positive.to_kind(sq.kind())).to_kind(m.kind())
        }else{sum_last(&m.square()).sqrt()};
        if self.operator_version>=11{return self.query_event_record(h,m,&amplitude,true,true,None,bundle)}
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
            let v=ein("bo,ioxyz->bixyz",&[&obs,&self.eye_input_value_basis()])+&feedback;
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
    fn information_observation_batch(&self,working:&Tensor,persistent:&Tensor,measurements:&[&Measurement],source_lengths:&[usize],sample:bool,projection:Option<&QueryProjectionBundle>)->FieldResult<Vec<ObservationUpdate>>{
        let n=measurements.len();let device=working.device();let kind=working.kind();
        // Each row contributes only its actual acquired groups in original order.
        // Prepare all physical contractions together; no future state coefficient
        // is inferred before the prior actual group has advanced that row.
        let positions=host_values(&Tensor::cat(&measurements.iter().map(|m|m.position.shallow_clone()).collect::<Vec<_>>(),0))?;
        let mut indices=Vec::<i64>::new();let mut relative=Vec::<f64>::new();let mut vals=Vec::new();let mut valids=Vec::new();let mut operator_phases=Vec::new();let mut has_operator_phase=Vec::new();let mut bounds=Vec::new();let mut meta=Vec::new();let mut receipt_meta=Vec::new();let mut spans=Vec::<f64>::new();let mut groups=Vec::new();let mut phases=Vec::new();let mut ng=0usize;
        for (mi,m) in measurements.iter().enumerate(){let p=&m.pairs;let len=source_lengths[mi];
            if m.samples==0||m.samples!=p.global_pairs.len()||p.values.size()!=[m.samples as i64,2]{return Err("missing actual information receipt".into())}
            let mid=positions[mi];let den=len.saturating_sub(1).max(1) as f64;
            let start=ng;let mut i=0;
            let frame=|j:usize|if self.operator_version>=14{(p.local_pairs[j]/24) as u64}else{p.frames[j]};while i<p.frames.len(){let mut j=i+1;while j<p.frames.len()&&frame(j)==frame(i){j+=1}
                let count=j-i;indices.extend((i..j).map(|k|{let lane=if self.operator_version>=14{p.local_pairs[k]%24}else{p.lanes[k]};(ng*24+lane) as i64}));relative.extend(p.local_pairs[i..j].iter().map(|&x|2.*x as f64/den-1.-mid));
                meta.extend([mid,(len as f64).ln_1p()]);if self.operator_version>=21{receipt_meta.extend([(frame(i) as f64).ln_1p(),(len as f64).ln_1p(),mid]);}spans.push(m.duration*count as f64/m.samples as f64);ng+=1;i=j;
            }
            groups.push(start..ng);vals.push(p.values.shallow_clone());
            if self.operator_version>=17{
                if p.valid.size()!=[m.samples as i64,2]||p.valid.kind()!=Kind::Bool||p.valid.device()!=device||p.phase.as_ref().is_some_and(|a|a.numel()!=m.samples||a.kind()!=kind||a.device()!=device)||!m.quantization_bound.is_finite()||m.quantization_bound<0.{return Err("invalid actual physical receipt support".into())}
                valids.push(p.valid.shallow_clone());
                operator_phases.push(p.phase.as_ref().map(|a|a.reshape([-1])).unwrap_or_else(||zero(working,&[m.samples as i64])));
                has_operator_phase.extend(std::iter::repeat_n(i64::from(p.phase.is_some()),m.samples));
                bounds.extend(std::iter::repeat_n(m.quantization_bound,m.samples));
            }
            phases.push(m.phase.as_ref().map(Tensor::shallow_clone).unwrap_or_else(||self.observation_phase(&working.narrow(0,mi as i64,1))));
        }
        let all_y=Tensor::cat(&vals,0);let idx=Tensor::from_slice(&indices).to_device(device);let rel=Tensor::from_slice(&relative).to_device(device).to_kind(kind).reshape([-1,1]);
        // Preserve actual validity separately from numerical zero.
        let valid=if self.operator_version>=17{Some(Tensor::cat(&valids,0))}else{None};
        let all_y=if let Some(v)=valid.as_ref(){all_y.where_self(v,&Tensor::zeros_like(&all_y))}else{all_y};
        let dense=zero(working,&[ng as i64*24,2]).index_add(0,&idx,&all_y).reshape([ng as i64,48]);
        let moment=zero(working,&[ng as i64*24,2]).index_add(0,&idx,&(&all_y*rel)).reshape([ng as i64,48]);
        let meta=Tensor::from_slice(&meta).to_device(device).to_kind(kind).reshape([ng as i64,2]);
        let obs=&dense+self.lin(&moment,"observation_moment")+self.lin(&meta,"position_effect");
        let mut full_receipt=None;
        let data=if let Some(v)=valid.as_ref(){
            // Existing 48-value coordinates plus actual measurement support
            // and observed rank-one projection operator. No hidden source
            // values, inverse decoding, or extra trainable processing.
            let bound=Tensor::from_slice(&bounds).to_device(device).to_kind(kind).reshape([-1,1]);
            let support=v.to_kind(kind)/(1.+bound);
            let phi=Tensor::cat(&operator_phases,0)*2.;
            let observed=v.any_dim(1,false).logical_and(&Tensor::from_slice(&has_operator_phase).to_device(device).to_kind(Kind::Bool));
            let op=Tensor::stack(&[phi.cos(),phi.sin()],1).where_self(&observed.unsqueeze(-1),&Tensor::zeros([phi.size()[0],2],(kind,device)));
            let scatter=|z:&Tensor|zero(working,&[ng as i64*24,2]).index_add(0,&idx,z).reshape([ng as i64,48]);
            let support=scatter(&support);let op=scatter(&op);
            let physical=Tensor::cat(&[obs.shallow_clone(),support.shallow_clone(),op.shallow_clone()],1);
            if self.operator_version>=21{
                // Unmixed measured values, actual valid/precision support,
                // and actual rank-one operator. Metadata uses injective
                // log1p coordinates for frame and visible physical length.
                let receipt_meta=Tensor::from_slice(&receipt_meta).to_device(device).to_kind(kind).reshape([ng as i64,3]);
                full_receipt=Some(Tensor::cat(&[dense.shallow_clone(),support,op,receipt_meta],1));
            }
            ein("bo,ioxyz->bixyz",&[&physical,self.p("tensor_eye_input")])
        }else{ein("bo,ioxyz->bixyz",&[&obs,&self.eye_input_value_basis()])};
        let span=Tensor::from_slice(&spans).to_device(device).to_kind(kind).reshape([ng as i64,1]);
        let phase_change=self.lin(&obs,"observation_phase_feedback")*span;
        let mut rows=(0..n).map(|i|working.narrow(0,i as i64,1)).collect::<Vec<_>>();let mut totals=(0..n).map(|_|zero(working,&[1,48])).collect::<Vec<_>>();
        let depth=groups.iter().map(|g|g.len()).max().unwrap_or(0);
        let owned_bundle=if self.operator_version>=16&&depth>1&&projection.is_none(){Some(self.query_projection_bundle())}else{None};let bundle=if self.operator_version>=16&&depth>1{projection.or(owned_bundle.as_ref())}else{None};
        for step in 0..depth{
            let ready=(0..n).filter(|&i|step<groups[i].len()).collect::<Vec<_>>();
            let gi=Tensor::from_slice(&ready.iter().map(|&i|(groups[i].start+step) as i64).collect::<Vec<_>>()).to_device(device);
            let state=Tensor::cat(&ready.iter().map(|&i|rows[i].shallow_clone()).collect::<Vec<_>>(),0);
            let phase=Tensor::cat(&ready.iter().map(|&i|phases[i].shallow_clone()).collect::<Vec<_>>(),0)+phase_change.index_select(0,&gi);
            let view=self.read_view(&state);let f=ein("bixyz,rixyz->br",&[&view,self.p("tensor_feedback")]);let r=self.lin(&f,"eye_decay").softplus();let alpha=-(-r).expm1().reshape([-1,1,1,1,1]);
            let feedback=ein("br,irxyz->bixyz",&[&f,self.p("tensor_eye_feedback")]);let data=data.index_select(0,&gi);
            let base_eye=state.narrow(1,0,120)*(1.-&alpha)+2.*&alpha*feedback;let delta_eye=2.*&alpha*&data;let actual_eye=&base_eye+&delta_eye;
            let brain=state.narrow(1,120,state.size()[1]-120);let context=Tensor::cat(&[actual_eye,brain],1);
            let (signal,progressed)=if let Some(raw)=full_receipt.as_ref(){
                // Eye-state dynamics may still learn alpha and feedback.
                // The actually acquired physical transfer itself is not
                // multiplied by eye-state alpha or a learned content gate.
                let learned=ein("bixyz,oixyz->bo",&[&data,self.p("tensor_eye_output")]);
                let message=Tensor::cat(&[learned.shallow_clone(),raw.index_select(0,&gi)],1);
                let progressed=self.apply_message_with_bundle(&context,&message,bundle)?;
                // Existing 48-coordinate measurement telemetry/commit
                // history keeps its old shape. The actual H above receives
                // all 195 dimensions and cannot discard them via this API.
                (learned,progressed)
            }else{
                let context_view=Tensor::cat(&[context.narrow(1,0,120),view.narrow(1,120,view.size()[1]-120)],1);
                let gate=self.lin(&ein("bixyz,rixyz->br",&[&context_view,self.p("tensor_feedback")]),"feedback_gate").sigmoid();
                let signal=ein("bixyz,oixyz->bo",&[&delta_eye,self.p("tensor_eye_output")])*gate;
                let progressed=self.apply_message_with_bundle(&context,&signal,bundle)?;
                (signal,progressed)
            };
            let next=self.with_phase(&progressed,&phase);
            for (r,&i) in ready.iter().enumerate(){rows[i]=next.narrow(0,r as i64,1);phases[i]=phase.narrow(0,r as i64,1);totals[i]=&totals[i]+signal.narrow(0,r as i64,1);}
        }
        // Adaptive coefficients were actually applied above in causal order.
        // The known-coefficient triangular helper remains independently callable;
        // recomputing the final free relation here adds no new actual update.
        let predictions=self.predict_observation(working);
        if self.operator_version>=16{
            let commits=self.commit_batch(&Tensor::cat(&rows,0),persistent,&Tensor::cat(&totals,0),sample)?;
            return Ok(commits.into_iter().enumerate().map(|(i,(durable,write,lp))|ObservationUpdate{working:rows[i].shallow_clone(),persistent:durable,message:totals[i].shallow_clone(),write,logp:lp,prediction:predictions.narrow(0,i as i64,1)}).collect())
        }
        Ok((0..n).map(|i|{let state=rows[i].shallow_clone();let aggregate=totals[i].shallow_clone();let (durable,write,lp)=self.commit(&state,&persistent.narrow(0,i as i64,1),&aggregate,sample);ObservationUpdate{working:state,persistent:durable,message:aggregate,write,logp:lp,prediction:predictions.narrow(0,i as i64,1)}}).collect())
    }
    pub fn observation_batch(&self,working:&Tensor,persistent:&Tensor,measurements:&[&Measurement],source_lengths:&[usize],sample:bool)->FieldResult<Vec<ObservationUpdate>>{
        self.observation_batch_with_projection(working,persistent,measurements,source_lengths,sample,None)
    }
    /// A projection bundle belongs to this exact parameter epoch and graph.
    /// All real context frontiers can share it; no hidden-state value is cached.
    pub(crate) fn observation_batch_with_projection(&self,working:&Tensor,persistent:&Tensor,measurements:&[&Measurement],source_lengths:&[usize],sample:bool,projection:Option<&QueryProjectionBundle>)->FieldResult<Vec<ObservationUpdate>>{
        let n=measurements.len();if n==0||source_lengths.len()!=n||working.size()!=[n as i64,self.state_positions(),2,2,2]||persistent.size()!=working.size(){return Err("invalid independent observation batch".into())}
        if self.operator_version>=12{return self.information_observation_batch(working,persistent,measurements,source_lengths,sample,projection)}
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
    pub fn world_intent(&self,h:&Tensor)->(Tensor,Tensor,Tensor){self.world_intent_view(&self.read_view(h))}
    fn world_intent_view(&self,view:&Tensor)->(Tensor,Tensor,Tensor){
        let all=ein("bixyz,rkixyz->brk",&[&view.narrow(1,120,self.brain_read_positions()),self.p("tensor_world_intent")])+self.p("world_intent_bias");
        (all.select(1,0),all.select(1,1).tanh(),all.select(1,3).tanh())
    }
    pub fn communicative_effect(&self,h:&Tensor)->Tensor{self.communicative_effect_view(&self.read_view(h))}
    fn communicative_effect_view(&self,view:&Tensor)->Tensor{ein("bixyz,kixyz->bk",&[&view.narrow(1,120,self.brain_read_positions()),self.p("tensor_expression_effect")])+self.p("expression_effect_bias")}
    pub fn risk(&self,commit:&Tensor,state:&Tensor)->Tensor{self.risk_logit(commit,state).sigmoid()}
    pub fn risk_logit(&self,commit:&Tensor,state:&Tensor)->Tensor{self.risk_logit_views(&self.read_view(commit),&self.read_view(state))}
    fn risk_features_views(&self,commit:&Tensor,state:&Tensor)->Tensor{
        state.narrow(1,120,self.brain_read_positions())*(1.+commit.narrow(1,120,self.brain_read_positions()).tanh())
    }
    fn risk_logit_features(&self,x:&Tensor)->Tensor{ein("bixyz,kixyz->bk",&[x,self.p("brain_risk")])+self.p("brain_risk_bias")}
    fn risk_logit_views(&self,commit:&Tensor,state:&Tensor)->Tensor{
        self.risk_logit_features(&self.risk_features_views(commit,state))
    }
    pub fn intent_duration(&self,h:&Tensor)->f64{scalar(&self.lin(&self.brain_features(h),"brain_duration").softplus().squeeze())}
    pub fn intent_at(&self,h:&Tensor,duration:f64)->FieldResult<Intent>{
        if !duration.is_finite()||duration<0.{return Err("invalid actual intent work".into())}
        let view=self.read_view(h);let f=self.brain_features_view(&view);self.intent_with_view(h,&view,f,&Tensor::full([],duration,(h.kind(),h.device())),duration)
    }
    pub fn intent_read_basis(&self,basis:&NativeReadBasis)->FieldResult<IntentReadBasis>{
        let n=basis.state.size()[0];if n<=0{return Err("empty actual intent basis".into())}
        let (world,goal,participant)=self.world_intent_view(&basis.view);
        let drive=self.lin(&Tensor::cat(&[basis.brain.shallow_clone(),world.shallow_clone(),goal.shallow_clone(),participant.shallow_clone()],-1),"intent_drive");
        let duration=self.lin(&basis.brain,"brain_duration").softplus().reshape([n,1]);
        Ok(IntentReadBasis{read:basis.snapshot(),world,goal,participant,drive,duration})
    }
    pub fn intent_durations_from_basis(&self,basis:&IntentReadBasis)->FieldResult<Vec<f64>>{
        host_values(&basis.duration)
    }
    pub fn intent_at_from_basis(&self,basis:&IntentReadBasis,durations:&[f64])->FieldResult<Vec<Intent>>{
        let h=&basis.read.state;let n=durations.len();
        if n==0||h.size()[0]!=n as i64||durations.iter().any(|d|!d.is_finite()||*d<0.){return Err("invalid actual intent times".into())}
        let span=Tensor::from_slice(durations).to_device(h.device()).to_kind(h.kind()).reshape([n as i64,1]);
        let state=if self.operator_version>=11{self.query_event(h,&basis.drive,&span,false)?}else{self.native_exposure(h,&basis.drive,&span)?};
        Ok((0..n).map(|i|Intent{state:state.narrow(0,i as i64,1),world:basis.world.narrow(0,i as i64,1),goal:basis.goal.narrow(0,i as i64,1),participant:basis.participant.narrow(0,i as i64,1),duration:durations[i]}).collect())
    }
    pub fn rehearsal_intent_from_basis(&self,basis:&IntentReadBasis)->FieldResult<Tensor>{
        let h=&basis.read.state;if self.operator_version>=11{self.query_event(h,&basis.drive,&basis.duration,false)}else{self.native_exposure(h,&basis.drive,&basis.duration)}
    }
    pub fn intent_at_batch(&self,h:&Tensor,durations:&[f64])->FieldResult<Vec<Intent>>{
        let n=durations.len();if n==0||h.size()!=[n as i64,self.state_positions(),2,2,2]||durations.iter().any(|d|!d.is_finite()||*d<0.){return Err("invalid independent intent times".into())}
        let view=self.read_view(h);let (world,goal,participant)=self.world_intent_view(&view);let f=self.brain_features_view(&view);
        let drive=self.lin(&Tensor::cat(&[f,world.shallow_clone(),goal.shallow_clone(),participant.shallow_clone()],-1),"intent_drive");
        let span=Tensor::from_slice(durations).to_device(h.device()).to_kind(h.kind()).reshape([n as i64,1]);
        let state=if self.operator_version>=11{self.query_event(h,&drive,&span,false)?}else{self.native_exposure(h,&drive,&span)?};
        Ok((0..n).map(|i|Intent{state:state.narrow(0,i as i64,1),world:world.narrow(0,i as i64,1),goal:goal.narrow(0,i as i64,1),participant:participant.narrow(0,i as i64,1),duration:durations[i]}).collect())
    }
    /// Supervised replay's hypothetical rehearsal has differentiable learned
    /// duration, unlike an actual recorded intent with fixed elapsed time.
    /// Every row keeps exactly its own native state, span and gradient.
    pub fn rehearsal_intent_batch(&self,h:&Tensor)->FieldResult<Tensor>{
        let n=h.size()[0];if n<=0||h.size()!=[n,self.state_positions(),2,2,2]{return Err("invalid independent rehearsal fields".into());}
        let view=self.read_view(h);let f=self.brain_features_view(&view);let span=self.lin(&f,"brain_duration").softplus().reshape([n,1]);
        let (world,goal,participant)=self.world_intent_view(&view);let drive=self.lin(&Tensor::cat(&[f,world,goal,participant],-1),"intent_drive");
        if self.operator_version>=11{self.query_event(h,&drive,&span,false)}else{self.native_exposure(h,&drive,&span)}
    }
    pub fn intent(&self,h:&Tensor)->FieldResult<Intent>{
        let view=self.read_view(h);let f=self.brain_features_view(&view);let span=self.lin(&f,"brain_duration").softplus().squeeze();
        let duration=scalar(&span);self.intent_with_view(h,&view,f,&span,duration)
    }
    fn intent_with_view(&self,h:&Tensor,view:&Tensor,f:Tensor,span:&Tensor,duration:f64)->FieldResult<Intent>{
        let (world,goal,participant)=self.world_intent_view(view);
        let drive=self.lin(&Tensor::cat(&[f.shallow_clone(),world.shallow_clone(),goal.shallow_clone(),participant.shallow_clone()],-1),"intent_drive");
        
        let state=if self.operator_version>=11{self.query_event(h,&drive,span,false)?}else{self.native_exposure(h,&drive,span)?};
        Ok(Intent{state,world,goal,participant,duration})
    }
    pub fn motor_signal(&self,intent:&Tensor,slots:usize,slot_offset:usize)->FieldResult<Tensor>{
        self.motor_signal_batch(intent,slots,&[slot_offset])
    }
    /// Complex contraction in the equivalent fused order:
    /// (cos*xr-sin*xi) wr + (cos*xi+sin*xr) wi.
    /// Rotate the small actual input per slot before one matrix product,
    /// never materialize large [context,1440,96] p/q intermediates.
    pub fn motor_signal_batch(&self,intents:&Tensor,slots:usize,slot_offsets:&[usize])->FieldResult<Tensor>{
        let x=self.motor_linear_inputs_batch(intents,slots,slot_offsets)?;
        self.motor_signal_from_linear_inputs(&x)
    }
    /// Actual existing phase-rotated native brain coordinates, before the
    /// physical motor's final linear contraction. For v14+ local transport
    /// use offset zero, exactly as motor_signal_at_pairs_batch does.
    pub fn motor_linear_inputs_batch(&self,intents:&Tensor,slots:usize,slot_offsets:&[usize])->FieldResult<Tensor>{
        let n=slot_offsets.len();if slots==0||slots>4096||n==0||intents.size()!=[n as i64,self.state_positions(),2,2,2]{return Err("invalid independent motor fields or extent".into());}
        let brain=self.brain_read_positions();let x=self.read_view(intents).narrow(1,120,brain).reshape([n as i64,brain*4,2]);
        let j=Tensor::arange(brain*4,(x.kind(),x.device()));let freq=(-j*(1024f64.ln()/1439.)).exp()*std::f64::consts::PI;
        let offsets=Tensor::from_slice(&slot_offsets.iter().map(|v|*v as f64).collect::<Vec<_>>()).to_kind(x.kind()).to_device(x.device()).reshape([n as i64,1]);
        let phase=(Tensor::arange(slots as i64,(x.kind(),x.device())).unsqueeze(0)+offsets).unsqueeze(-1)*freq;
        let c=phase.cos();let s=phase.sin();let xr=x.select(-1,0).unsqueeze(1);let xi=x.select(-1,1).unsqueeze(1);
        let rotated=Tensor::stack(&[&c*&xr-&s*&xi,&c*&xi+&s*&xr],-1).reshape([n as i64,slots as i64,brain*8]);
        Ok(rotated)
    }
    pub fn motor_signal_from_linear_inputs(&self,inputs:&Tensor)->FieldResult<Tensor>{
        let width=self.brain_read_positions()*8;
        if inputs.dim()!=3||inputs.size()[2]!=width{return Err("invalid actual native motor linear coordinates".into())}
        let w=self.p("brain_motor").reshape([96,width]);
        if self.operator_version>=18&&inputs.kind()==Kind::Float{
            // The physical mean is a 4192-coordinate contraction, not a
            // different model. At small learned sigma the Gaussian score
            // amplifies even a one-ulp mean error by 1/sigma^2. Accumulate
            // the same linear map in f64 and round once at the existing
            // f32 physical signal boundary. Actual forward, replay and
            // certified conditional risk use this one implementation.
            let precise=inputs.to_kind(Kind::Double).matmul(&w.to_kind(Kind::Double).transpose(0,1))+self.p("brain_motor_bias").to_kind(Kind::Double);
            Ok(precise.to_kind(Kind::Float))
        }else{Ok(inputs.matmul(&w.transpose(0,1))+self.p("brain_motor_bias"))}
    }
    /// Device-side rowwise reconstruction error for exact actual local
    /// signals (prior to transport padding). Caller owns any genuine
    /// transport mask; this method does not select teacher coordinates.
    pub fn motor_linear_reconstruction_error(&self,inputs:&Tensor,actual_local_signal:&Tensor)->FieldResult<Tensor>{
        let z=self.motor_signal_from_linear_inputs(inputs)?;
        if z.size()!=actual_local_signal.size(){return Err("invalid actual motor reconstruction signal extent".into())}
        Ok((z-actual_local_signal).abs().reshape([inputs.size()[0],-1]).amax([-1i64],false))
    }
    /// v14 expresses the local physical block, independent of its transport
    /// placement. The actual device layout is restored only by leading
    /// padding; no carrier component or observation phase is rotated.
    pub fn motor_signal_at_pair(&self,intent:&Tensor,slots:usize,pair_offset:usize)->FieldResult<Tensor>{
        self.motor_signal_at_pairs_batch(intent,slots,&[pair_offset])
    }
    pub fn motor_signal_at_pairs_batch(&self,intents:&Tensor,slots:usize,pair_offsets:&[usize])->FieldResult<Tensor>{
        if self.operator_version<14{return self.motor_signal_batch(intents,slots,&pair_offsets.iter().map(|o|o/24).collect::<Vec<_>>())}
        let n=pair_offsets.len();let local=self.motor_signal_batch(intents,slots,&vec![0;n])?;
        let cap=(slots*48) as i64;let n=n as i64;
        // Same local continuation/raw sequences, gathered into the actual
        // device layout. Negative transport indices are literal padding.
        let first=Tensor::from_slice(&pair_offsets.iter().map(|o|(2*(o%24)) as i64).collect::<Vec<_>>()).to_device(intents.device()).reshape([n,1]);
        let idx=Tensor::arange(cap,(Kind::Int64,intents.device())).reshape([1,cap])-first;
        let valid=idx.ge(0).unsqueeze(1);
        let gather=idx.clamp_min(0).unsqueeze(1).expand([n,2,cap],true);
        let plane=local.reshape([n,slots as i64,2,48]).transpose(1,2).reshape([n,2,cap]);
        let shifted=plane.gather(2,&gather,false).where_self(&valid,&Tensor::zeros_like(&plane));
        Ok(shifted.reshape([n,2,slots as i64,48]).transpose(1,2).reshape([n,slots as i64,96]))
    }
    pub fn drive_batch(&self,intents:&[&Tensor],slots:&[usize],offsets:&[usize],sample:bool)->FieldResult<Vec<Drive>>{
        let n=intents.len();if n==0{return Ok(vec![])}
        if slots.len()!=n||offsets.len()!=n||slots.iter().any(|s|*s==0||*s>4096){return Err("invalid independent motor capacities".into())}
        let h=Tensor::cat(intents,0);let max_slots=*slots.iter().max().unwrap();
        let z=self.motor_signal_at_pairs_batch(&h,max_slots,offsets)?;
        let m=self.p("physical_codec.geometry").int64_value(&[0]) as usize;
        let physical_length=|k:usize|2*((8*k+2*m-1)/(2*m));
        let mut locs=Vec::new();let mut cs=Vec::new();let mut limits=Vec::new();
        let max_cap=max_slots*48;let max_bytes=max_cap*m/8;
        for i in 0..n{let first=2*(offsets[i]%24);let cap=slots[i]*48-first;let mut k=cap*m/8;while physical_length(k)>cap{k-=1}if k==0{return Err("physical capacity too small".into())}
            let zr=z.get(i as i64);let c=zr.narrow(1,0,48).flatten(0,-1).narrow(0,first as i64,cap as i64);
            let l=zr.narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,cap as i64);
            let indices=Tensor::from_slice(&(1..=k).map(|j|physical_length(j) as i64-1).collect::<Vec<_>>()).to_device(h.device());
            cs.push(Tensor::cat(&[c.index_select(0,&indices),zero(&h,&[(max_bytes-k) as i64])],0));
            locs.push(Tensor::cat(&[l,zero(&h,&[(max_cap-cap) as i64])],0));limits.push(k);
        }
        let c=Tensor::stack(&cs,0);let loc=Tensor::stack(&locs,0);
        let go=if sample{c.sigmoid().bernoulli().gt(0.5)}else{c.gt(0.)};
        let ar=Tensor::arange(max_bytes as i64,(Kind::Int64,h.device())).reshape([1,-1]);
        let limit=Tensor::from_slice(&limits.iter().map(|k|*k as i64).collect::<Vec<_>>()).to_device(h.device()).reshape([-1,1]);
        let fail=go.logical_not().logical_and(&ar.lt_tensor(&limit));
        let sentinel=Tensor::full([n as i64,max_bytes as i64],max_bytes as i64,(Kind::Int64,h.device()));
        let first=ar.expand([n as i64,max_bytes as i64],true).where_self(&fail,&sentinel).min_dim(1,false).0;
        let ended=first.lt_tensor(&limit.squeeze_dim(-1));
        let length=(&first+1).minimum(&limit.squeeze_dim(-1));
        let lp=(batch_bernoulli_lp(&c,&go,sample)*ar.lt_tensor(&length.unsqueeze(-1)).to_kind(h.kind())).sum_dim_intlist(&[-1i64][..],false,h.kind());
        let factual_discrete=sample.then(||(replay_bernoulli_elements(&c,&go)*ar.lt_tensor(&length.unsqueeze(-1)).to_kind(Kind::Double)).sum_dim_intlist(&[-1i64][..],false,Kind::Double).detach());
        let scale=self.motor_scale();let v=batch_normal(&loc,&scale,sample);
        let amp=batch_normal_lp(&loc,&scale,&v,sample);
        let meta=host_values(&Tensor::stack(&[length.to_kind(h.kind()),ended.to_kind(h.kind())],1))?;
        let mut out=Vec::with_capacity(n);
        for i in 0..n{let k=meta[2*i] as usize;let ended=meta[2*i+1]!=0.;let len=physical_length(k);let wave=v.get(i as i64).narrow(0,0,len as i64);let chosen_loc=loc.get(i as i64).narrow(0,0,len as i64);
            let noise=if sample{Some(((&wave-&chosen_loc)/&scale).detach())}else{None};
            let behavior_mean=Some(chosen_loc.detach().copy());
            let behavior_scale=sample.then(||scale.detach().copy());
            let behavior_discrete=factual_discrete.as_ref().map(|v|v.get(i as i64).detach());
            out.push(Drive{wave:wave.tanh(),length:len,ended,nbits:k*8,logp:lp.get(i as i64)+amp.get(i as i64).narrow(0,0,len as i64).sum(h.kind()),pair_offset:offsets[i],raw:if sample{Some(wave)}else{None},noise,slots:slots[i],behavior_mean,behavior_scale,behavior_discrete,refinement:Vec::new()});
        }Ok(out)
    }
    pub fn drive(&self,intent:&Tensor,slots:usize,pair_offset:usize,sample:bool)->FieldResult<Drive>{
        let z=self.motor_signal_at_pair(intent,slots,pair_offset)?.squeeze_dim(0);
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
        let n=physical_length(k);let scale=self.motor_scale();
        let chosen_loc=loc.narrow(0,0,n as i64);let (v,amp_lp)=sampled_normal(&chosen_loc,&scale,sample);let noise=if sample{Some(((&v-&chosen_loc)/&scale).detach())}else{None};
        let behavior_mean=Some(chosen_loc.detach().copy());
        let behavior_scale=sample.then(||scale.detach().copy());
        let behavior_discrete=sample.then(||{
            let y=Tensor::from_slice(&(0..k).map(|j|i64::from(j+1<k||!ended)).collect::<Vec<_>>()).to_device(c.device()).to_kind(Kind::Bool);
            replay_bernoulli_elements(&c.narrow(0,0,k as i64),&y).sum(Kind::Double).detach()
        });
        Ok(Drive{wave:v.tanh(),length:n,ended,nbits:k*8,logp:logp+amp_lp,pair_offset,raw:if sample{Some(v)}else{None},noise,slots,behavior_mean,behavior_scale,behavior_discrete,refinement:Vec::new()})
    }


    // A same-history, exchange-symmetric pair. Correlation is derived from
    // the brain's actual intended duration, not an extra learned head.
    // No candidate is external evidence until its actual execution.
    fn predicted_total_risk(&self,f:&Forecast)->Tensor{
        let pa=self.intervention_logit_for_forecast(f).to_kind(Kind::Double).sigmoid();
        let ra=f.action_risk_logit.to_kind(Kind::Double).sigmoid().reshape([]);
        let rn=f.natural_risk_logit.to_kind(Kind::Double).sigmoid().reshape([]);
        &pa*ra+(1.-pa)*rn
    }
    fn intervention_logit_for_forecast(&self,f:&Forecast)->Tensor{
        let scale=1.+(self.communicative_effect_view(&f.intent_view)+self.communicative_effect_view(&f.acted_view)-self.communicative_effect_view(&f.natural_view)).select(-1,0).squeeze().sigmoid();
        (&f.natural_risk_logit-&f.action_risk_logit).squeeze()*scale
    }
    fn refinement_drive(d:&Drive,raw:&Tensor)->Drive{
        Drive{wave:raw.tanh(),length:d.length,ended:d.ended,nbits:d.nbits,logp:zero(raw,&[]),pair_offset:d.pair_offset,
            raw:None,noise:None,slots:d.slots,behavior_mean:None,behavior_scale:None,behavior_discrete:None,refinement:Vec::new()}
    }
    fn refinement_prob_batch(&self,before:&Tensor,intents:&[&Intent],drives:&[&Drive],x:&[Tensor],y:&[Tensor],elapsed:&[f64])->FieldResult<(Vec<Tensor>,Vec<(Forecast,Forecast)>)>{
        if drives.is_empty(){return Ok((Vec::new(),Vec::new()))}
        if drives.len()!=intents.len()||drives.len()!=x.len()||x.len()!=y.len()||x.len()!=elapsed.len(){return Err("invalid native symmetric candidate batch".into())}
        let xd=drives.iter().zip(x).map(|(d,r)|Self::refinement_drive(d,r)).collect::<Vec<_>>();
        let yd=drives.iter().zip(y).map(|(d,r)|Self::refinement_drive(d,r)).collect::<Vec<_>>();
        // Both hypothetical branches share exactly the same causal prefix.
        // One batched forecast, same native field and parameter snapshot.
        let both_before=Tensor::cat(&[before,before],0);
        let mut ii=intents.to_vec();ii.extend_from_slice(intents);
        let mut dd=xd.iter().collect::<Vec<_>>();dd.extend(yd.iter());
        let mut ee=elapsed.to_vec();ee.extend_from_slice(elapsed);
        let mut f=self.forecast_action_batch(&both_before,&ii,&dd,&ee)?;
        let n=drives.len();let y=f.split_off(n);let probs=f.iter().zip(&y).map(|(x,y)|(self.predicted_total_risk(x)-self.predicted_total_risk(y)).clamp_min(0.)).collect();Ok((probs,f.into_iter().zip(y).collect()))
    }
    pub fn refine_drive_batch(&self,before:&Tensor,intents:&[&Intent],drives:&mut [Drive],elapsed:&[f64],sample:bool,eligible:&[bool])->FieldResult<Vec<Option<Forecast>>>{
        let mut selected=(0..drives.len()).map(|_|None).collect::<Vec<_>>();if self.operator_version<20||!sample{return Ok(selected)}
        if intents.len()!=drives.len()||elapsed.len()!=drives.len()||eligible.len()!=drives.len(){return Err("invalid real symmetric refinement rows".into())}
        let ids=drives.iter().enumerate().filter_map(|(i,d)|(eligible[i]&&d.length>0&&intents[i].duration>0.&&intents[i].duration.is_finite()).then_some(i)).collect::<Vec<_>>();
        if ids.is_empty(){return Ok(selected)}
        let priors=before.index_select(0,&Tensor::from_slice(&ids.iter().map(|&i|i as i64).collect::<Vec<_>>()).to_device(before.device()));
        let si=ids.iter().map(|&i|intents[i]).collect::<Vec<_>>();let times=ids.iter().map(|&i|elapsed[i]).collect::<Vec<_>>();
        let sd=ids.iter().map(|&i|&drives[i]).collect::<Vec<_>>();
        let mut x=Vec::new();let mut y=Vec::new();let mut locs=Vec::new();let mut scales=Vec::new();let mut noises=Vec::new();
        for (&d,&i) in sd.iter().zip(&ids){
            let mean=d.behavior_mean.as_ref().ok_or("missing true initial candidate location")?;
            let sigma=d.behavior_scale.as_ref().ok_or("missing true initial candidate scale")?;
            let raw=d.raw.as_ref().ok_or("missing true initial candidate sample")?;
            let dt=intents[i].duration;let rho=(-dt).exp();let scale=sigma*(-(-2.*dt).exp_m1()).sqrt();
            let loc=mean+rho*(raw-mean);let noise=Tensor::randn_like(&loc);
            y.push(&loc+&scale*&noise);x.push(raw.shallow_clone());locs.push(loc);scales.push(scale);noises.push(noise);
        }
        let (probs,forecasts)=self.refinement_prob_batch(&priors,&si,&sd,&x,&y,&times)?;
        let choices=Tensor::stack(&probs,0).bernoulli().to_kind(Kind::Int64).to_device(tch::Device::Cpu);
        let choices=Vec::<i64>::try_from(&choices).map_err(|e|e.to_string())?;
        for(k,(&i,(fx,fy))) in ids.iter().zip(forecasts).enumerate(){
            let d=&mut drives[i];let chosen=choices[k]!=0;selected[i]=Some(if chosen{fy}else{fx});
            let prob=if chosen{probs[k].shallow_clone()}else{1.-&probs[k]};
            let lp=prob.log();
            d.logp=&d.logp+(replay_normal_logp(&locs[k],&scales[k],&y[k])+&lp).to_kind(d.logp.kind());
            let raw=if chosen{&y[k]}else{&x[k]};d.raw=Some(raw.detach());d.wave=raw.tanh();
            d.refinement.push(RefinementReceipt{before:x[k].detach(),after:y[k].detach(),dt:intents[i].duration,behavior_mean:locs[k].detach(),behavior_scale:scales[k].detach(),noise:noises[k].detach(),chosen,behavior_choice:prob.detach()});
        }
        Ok(selected)
    }
    /// Joint X,Y and actual selection conditional law. The selected Z is
    /// NOT an independent Gaussian. Return its probability separately so
    /// zero candidate choice mass can saturate the finite contrast exactly.
    pub fn refinement_path_density_batch(&self,before:&Tensor,intents:&[&Intent],drives:&[&Drive],elapsed:&[f64],densities:&mut [DriveDensity])->FieldResult<Vec<Option<Forecast>>>{
        let mut selected=(0..drives.len()).map(|_|None).collect::<Vec<_>>();let ids=drives.iter().enumerate().filter_map(|(i,d)|(!d.refinement.is_empty()).then_some(i)).collect::<Vec<_>>();
        if ids.is_empty(){return Ok(selected)}
        if ids.iter().any(|&i|drives[i].refinement.len()!=1){return Err("unknown native refinement protocol".into())}
        let prior=before.index_select(0,&Tensor::from_slice(&ids.iter().map(|&i|i as i64).collect::<Vec<_>>()).to_device(before.device()));
        let si=ids.iter().map(|&i|intents[i]).collect::<Vec<_>>();let sd=ids.iter().map(|&i|drives[i]).collect::<Vec<_>>();
        let x=sd.iter().map(|d|d.refinement[0].before.shallow_clone()).collect::<Vec<_>>();
        let y=sd.iter().map(|d|d.refinement[0].after.shallow_clone()).collect::<Vec<_>>();
        let times=ids.iter().map(|&i|elapsed[i]).collect::<Vec<_>>();
        let (probs,forecasts)=self.refinement_prob_batch(&prior,&si,&sd,&x,&y,&times)?;
        for(k,(&i,(fx,fy))) in ids.iter().zip(forecasts).enumerate(){
            let s=&drives[i].refinement[0];selected[i]=Some(if s.chosen{fy}else{fx});let density=&mut densities[i];
            let mean=density.normal_mean.as_ref().ok_or("missing current initial physical density")?;
            let sigma=density.scale.as_ref().ok_or("missing current initial physical scale")?;
            let rho=(-s.dt).exp();let loc=mean+rho*(&s.before-mean);let scale=sigma*(-(-2.*s.dt).exp_m1()).sqrt();
            let prob=if s.chosen{probs[k].shallow_clone()}else{1.-&probs[k]};
            // A currently impossible recorded choice has true probability
            // zero. Its stabilized finite path ratio must use path_choice,
            // not fabricate epsilon mass. The local base score is separate.
            density.total=&density.total+replay_normal_logp(&loc,&scale,&s.after);
            density.path.push((loc,scale));density.path_choice.push(prob);
        }
        Ok(selected)
    }
    pub(crate) fn forecast_missing_batch(&self,before:&Tensor,intents:&[&Intent],drives:&[&Drive],elapsed:&[f64],mut selected:Vec<Option<Forecast>>,projection:Option<&QueryProjectionBundle>)->FieldResult<Vec<Forecast>>{
        if selected.len()!=drives.len()||intents.len()!=drives.len()||elapsed.len()!=drives.len(){return Err("factual forecast reuse extent mismatch".into())}let ids=selected.iter().enumerate().filter_map(|(i,f)|f.is_none().then_some(i)).collect::<Vec<_>>();if !ids.is_empty(){let ix=Tensor::from_slice(&ids.iter().map(|&i|i as i64).collect::<Vec<_>>()).to_device(before.device());let pre=before.index_select(0,&ix);let native=ids.iter().map(|&i|intents[i]).collect::<Vec<_>>();let dd=ids.iter().map(|&i|drives[i]).collect::<Vec<_>>();let tt=ids.iter().map(|&i|elapsed[i]).collect::<Vec<_>>();let f=self.forecast_action_batch_with_projection(&pre,&native,&dd,&tt,projection)?;for(i,v)in ids.into_iter().zip(f){selected[i]=Some(v);}}selected.into_iter().map(|f|f.ok_or("missing factual selected forecast".into())).collect()
    }
    /// Reparameterized actual chosen waveform from the original noise pair.
    /// The recorded discrete selection is fixed; its gradient lives in the
    /// actual path score, not a straight-through artificial decision.
    pub fn refined_fixed_noise_from_signal(&self,_before:&Tensor,_intent_state:&Tensor,actual:&Drive,signal:&Tensor,_elapsed:f64)->FieldResult<Option<Tensor>>{
        if actual.refinement.is_empty(){return self.fixed_noise_from_signal(signal,actual)}
        if actual.refinement.len()!=1{return Err("unknown recorded native refinement protocol".into())}
        let s=&actual.refinement[0];let noise=actual.noise.as_ref().ok_or("actual refined path lost initial noise")?;
        let first=2*(actual.pair_offset%24);let z=signal.squeeze_dim(0);
        let mean=z.narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,actual.length as i64);
        let sigma=self.motor_scale();
        let rho=(-s.dt).exp();let pair_noise=rho*noise+(-(-2.*s.dt).exp_m1()).sqrt()*&s.noise;
        let raw=if s.chosen{&mean+&sigma*pair_noise}else{&mean+&sigma*noise};
        Ok(Some(raw.tanh().reshape([-1,2])))
    }

    pub fn demonstrated_boundary_loss(&self,intent:&Tensor,slots:usize,pair_offset:usize,observed_byte_boundaries:&[(usize,bool)])->FieldResult<Tensor>{
        if observed_byte_boundaries.is_empty(){return Ok(zero(intent,&[]))}
        let z=self.motor_signal_at_pair(intent,slots,pair_offset)?;self.demonstrated_boundary_from_signal(&z,pair_offset,observed_byte_boundaries)
    }
    pub fn demonstrated_boundary_from_signal(&self,signal:&Tensor,pair_offset:usize,observed_byte_boundaries:&[(usize,bool)])->FieldResult<Tensor>{
        if observed_byte_boundaries.is_empty(){return Ok(zero(signal,&[]))}
        if signal.dim()!=3||signal.size()[0]!=1||signal.size()[2]!=96{return Err("invalid native motor signal extent".into())}
        let slots=signal.size()[1] as usize;let z=signal.squeeze_dim(0);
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
    /// True boundary BCE numerator/count across ragged actual certificates.
    pub fn demonstrated_boundaries_batch(&self,signals:&[&Tensor],offsets:&[usize],boundaries:&[Vec<(usize,bool)>])->FieldResult<Vec<(Tensor,f64)>>{
        let n=signals.len();if n==0{return Ok(vec![])}
        if offsets.len()!=n||boundaries.len()!=n{return Err("invalid independent demonstration boundaries".into())}
        let dev=signals[0].device();let kind=signals[0].kind();let m=self.physical_grouping()?;
        let mut flat=Vec::new();let mut ix=Vec::new();let mut ys=Vec::new();let mut rows=Vec::new();let mut base=0i64;
        for i in 0..n{let s=signals[i];if s.device()!=dev||s.kind()!=kind||s.dim()!=3||s.size()[0]!=1||s.size()[1]<=0||s.size()[2]!=96{return Err("invalid native motor signal extent".into())}
            let first=2*(offsets[i]%24);let cap=s.size()[1] as usize*48-first;
            flat.push(s.reshape([-1]));let mut seen=std::collections::BTreeSet::new();
            for &(b,go) in &boundaries[i]{if b==0||!seen.insert(b){return Err("invalid/duplicate actual physical boundary".into())}
                let bits=8usize.checked_mul(b).ok_or("physical boundary overflow")?;let j=2*((bits+2*m-1)/(2*m));if j>cap{return Err("actual physical boundary beyond this proposed capacity".into())}
                let k=(first+j-1) as i64;ix.push(base+(k/48)*96+k%48);ys.push(i64::from(go));rows.push(i as i64);
            }
            base+=s.numel() as i64;
        }
        if ix.is_empty(){return Ok(signals.iter().map(|s|(zero(s,&[]),0.)).collect())}
        let logits=Tensor::cat(&flat,0).index_select(0,&Tensor::from_slice(&ix).to_device(dev));let y=Tensor::from_slice(&ys).to_device(dev).to_kind(Kind::Bool);
        let terms=-logits.log_sigmoid().where_self(&y,&(-&logits).log_sigmoid());
        let sum=Tensor::zeros([n as i64],(kind,dev)).index_add(0,&Tensor::from_slice(&rows).to_device(dev),&terms);
        Ok((0..n).map(|i|(sum.get(i as i64),boundaries[i].len() as f64)).collect())
    }
    /// Differentiable reconstruction of this same sampled motor action at
    /// its actual original physical coordinates. The stored noise is a real
    /// sampled latent, not a new sample or the teacher's hidden information.
    pub fn fixed_noise_drive(&self,intent:&Tensor,actual:&Drive)->FieldResult<Option<Tensor>>{
        if actual.noise.is_none(){return Ok(None)}
        let z=self.motor_signal_at_pair(intent,actual.slots,actual.pair_offset)?;self.fixed_noise_from_signal(&z,actual)
    }
    pub fn fixed_noise_from_signal(&self,signal:&Tensor,actual:&Drive)->FieldResult<Option<Tensor>>{
        let Some(noise)=actual.noise.as_ref()else{return Ok(None)};
        if signal.size()!=[1,actual.slots as i64,96]{return Err("fixed sampled drive signal extent mismatch".into())}
        let z=signal.squeeze_dim(0);
        let first=2*(actual.pair_offset%24);let cap=actual.slots*48-first;
        if actual.length>cap||noise.numel()!=actual.length{return Err("invalid actual sampled motor coordinate extent".into())}
        let loc=z.narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,actual.length as i64);
        let scale=self.motor_scale();
        let effective=if let Some(r)=actual.refinement.first(){if actual.refinement.len()!=1{return Err("unknown actual refinement protocol".into())}if r.chosen{(-r.dt).exp()*noise+(-(-2.*r.dt).exp_m1()).sqrt()*&r.noise}else{noise.shallow_clone()}}else{noise.shallow_clone()};
        Ok(Some((loc+scale*effective).tanh().reshape([-1,2])))
    }
    /// Exact log probability of the independent raw normal actuator falling
    /// in an inward rectangle about genuinely acquired physical targets.
    /// The rectangle is inside the actual decoder's strict Euclidean ball.
    /// This is a continuous physical likelihood, never a character score.
    pub fn certified_wire_logmass(&self,signal:&Tensor,pair_offset:usize,local:&[i64],target:&Tensor,radius:f64)->FieldResult<(Tensor,f64)>{
        if local.is_empty()||!radius.is_finite()||radius<=0.||signal.dim()!=3||signal.size()[0]!=1||signal.size()[2]!=96||target.size()!=[local.len() as i64,2]{return Err("invalid actual certified physical likelihood".into())}
        let first=2*(pair_offset%24);let cap=signal.size()[1] as usize*48-first;
        if local.iter().any(|&j|j<0||j as usize>=cap/2){return Err("certified physical likelihood beyond acquired motor extent".into())}
        let ix=Tensor::from_slice(local).to_device(signal.device());
        let loc=signal.squeeze_dim(0).narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,cap as i64).reshape([-1,2]).index_select(0,&ix).to_kind(Kind::Double);
        let target=target.to_kind(Kind::Double).detach();
        let radius=Tensor::full([],radius,(Kind::Double,loc.device()));
        let (lo,hi)=certified_interval_bounds(&target,&radius);
        let scale=self.motor_scale().to_kind(Kind::Double);
        let (ell,_)=interval_log_surprisal(&loc,&lo,&hi,&scale);
        if !finite(&ell){return Err("nonfinite genuine physical interval log likelihood".into())}
        Ok((ell.sum(Kind::Double).to_kind(signal.kind()),(2*local.len()) as f64))
    }
    /// Per-component monotone physical log-surprisal numerator and exact
    /// acquired factor count. The method name is retained for interface
    /// continuity; Psi=log(1+NLL) is not a failure-probability bound.
    /// Partial support certifies only actual observed coordinates.
    pub fn certified_wire_risk_bound(&self,signal:&Tensor,pair_offset:usize,local:&[i64],target:&Tensor,radius:f64)->FieldResult<(Tensor,f64)>{
        if !radius.is_finite()||radius<=0.||signal.dim()!=3||signal.size()[0]!=1||signal.size()[1]<=0||signal.size()[2]!=96||target.size()!=[local.len() as i64,2]||target.device()!=signal.device(){
            return Err("invalid actual physical risk certificate".into())
        }
        let first=2*(pair_offset%24);let cap=signal.size()[1] as usize*48-first;
        let mut seen=std::collections::BTreeSet::new();
        if local.iter().any(|&j|j<0||j as usize>=cap/2||!seen.insert(j)){return Err("invalid/duplicate actual physical expression coordinate".into())}
        if local.is_empty(){return Ok((zero(signal,&[]),0.))}
        let ix=Tensor::from_slice(local).to_device(signal.device());
        let loc=signal.squeeze_dim(0).narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,cap as i64).reshape([-1,2]).index_select(0,&ix).to_kind(Kind::Double);
        let t=target.to_kind(Kind::Double).detach();let r=Tensor::full([],radius,(Kind::Double,loc.device()));
        let (lo,hi)=certified_interval_bounds(&t,&r);
        if !boolean(&t.isfinite().logical_and(&t.abs().le(1.)).logical_and(&lo.lt_tensor(&hi)).all()){return Err("physical certificate has no finite legal interval".into())}
        let scale=self.motor_scale().to_kind(Kind::Double);
        let (_,psi)=interval_log_surprisal(&loc,&lo,&hi,&scale);
        let risk_sum=psi.sum(Kind::Double).to_kind(signal.kind());
        if !finite(&risk_sum){return Err("nonfinite actual expression log-surprisal".into())}
        Ok((risk_sum,(2*local.len()) as f64))
    }
    /// Complete actual expression NLL and sum of monotone log-surprisals
    /// including one actual continue/stop set log-surprisal.
    /// Its average uses number of true physical components plus one observed
    /// boundary set (if any). For partial sets, no claim extends to unseen
    /// length decisions. No changed actuator law or output projection.
    pub fn certified_expression_terms(&self,signal:&Tensor,pair_offset:usize,local:&[i64],target:&Tensor,radius:f64,boundaries:&[(usize,bool)])->FieldResult<((Tensor,f64),(Tensor,f64))>{
        if local.is_empty()&&boundaries.is_empty(){return Err("empty actual expression certificate".into())}
        let (wire_risk,factors)=self.certified_wire_risk_bound(signal,pair_offset,local,target,radius)?;
        let boundary=self.demonstrated_boundary_from_signal(signal,pair_offset,boundaries)?*boundaries.len() as f64;
        let boundary_set=if boundaries.is_empty(){0.}else{1.};
        let boundary_risk=boundary.log1p();
        let physical=if local.is_empty(){zero(signal,&[])}else{self.certified_wire_logmass(signal,pair_offset,local,target,radius)?.0};
        let loss=physical+boundary;let risk=wire_risk+boundary_risk;
        if !boolean(&Tensor::stack(&[loss.isfinite().all(),risk.isfinite().all()],0).all()){return Err("nonfinite actual expression certificate".into())}
        Ok(((loss,factors+boundaries.len() as f64),(risk,factors+boundary_set)))
    }
    /// Actual expression risk across a ragged ready batch. Each selected
    /// coordinate and observed boundary is gathered from its own real row.
    /// No padding contributes to risk or denominator. All finite validity is
    /// reduced together on the device; row sums remain differentiable.
    pub fn certified_expression_risk_batch(&self,signals:&[&Tensor],offsets:&[usize],local:&[Vec<i64>],targets:&[Tensor],radii:&[f64],boundaries:&[Vec<(usize,bool)>])->FieldResult<Vec<(Tensor,f64)>>{
        Ok(self.certified_expression_batch_math(signals,offsets,local,targets,radii,boundaries,false)?.into_iter().map(|(_,u,_)|u).collect())
    }
    pub fn certified_expression_terms_batch(&self,signals:&[&Tensor],offsets:&[usize],local:&[Vec<i64>],targets:&[Tensor],radii:&[f64],boundaries:&[Vec<(usize,bool)>])->FieldResult<Vec<((Tensor,f64),(Tensor,f64),(Tensor,f64))>>{
        self.certified_expression_batch_math(signals,offsets,local,targets,radii,boundaries,true)
    }
    fn certified_expression_batch_math(&self,signals:&[&Tensor],offsets:&[usize],local:&[Vec<i64>],targets:&[Tensor],radii:&[f64],boundaries:&[Vec<(usize,bool)>],include_nll:bool)->FieldResult<Vec<((Tensor,f64),(Tensor,f64),(Tensor,f64))>>{
        let n=signals.len();if n==0{return Ok(vec![])}
        if offsets.len()!=n||local.len()!=n||targets.len()!=n||radii.len()!=n||boundaries.len()!=n{return Err("invalid independent actual risk rows".into())}
        let kind=signals[0].kind();let dev=signals[0].device();let m=self.p("physical_codec.geometry").int64_value(&[0]) as usize;
        let mut flat_signals=Vec::new();let mut wire_coordinates=Vec::new();let mut target=Vec::new();let mut radius=Vec::new();let mut wire_rows=Vec::new();
        let mut boundary_coordinates=Vec::new();let mut boundary_y=Vec::new();let mut boundary_rows=Vec::new();let mut counts=Vec::new();let mut signal_base=0i64;
        for i in 0..n{
            let s=signals[i];let r=radii[i];let ix=&local[i];let t=&targets[i];let bs=&boundaries[i];
            if !r.is_finite()||r<=0.||s.dim()!=3||s.size()[0]!=1||s.size()[1]<=0||s.size()[2]!=96||s.device()!=dev||s.kind()!=kind||t.size()!=[ix.len() as i64,2]||t.device()!=dev||(ix.is_empty()&&bs.is_empty()){
                return Err("invalid actual expression risk row".into())
            }
            let first=2*(offsets[i]%24);let cap=s.size()[1] as usize*48-first;
            flat_signals.push(s.reshape([-1]));let mut seen=std::collections::BTreeSet::new();
            if ix.iter().any(|&j|j<0||j as usize>=cap/2||!seen.insert(j)){return Err("invalid/duplicate actual physical expression coordinate".into())}
            if !ix.is_empty(){
                for &j in ix{let k=first as i64+2*j;let a=signal_base+(k/48)*96+48+k%48;wire_coordinates.extend([a,a+1]);}
                target.push(t.to_kind(Kind::Double).detach());radius.extend(std::iter::repeat_n(r,ix.len()));wire_rows.extend(std::iter::repeat_n(i as i64,ix.len()));
            }
            if !bs.is_empty(){
                let mut seen=std::collections::BTreeSet::new();
                for &(b,go) in bs{
                    if b==0||!seen.insert(b){return Err("invalid/duplicate actual physical boundary".into())}
                    let bits=8usize.checked_mul(b).ok_or("physical boundary overflow")?;let j=2*((bits+2*m-1)/(2*m));
                    if j>cap{return Err("actual physical boundary beyond this proposed capacity".into())}
                    let k=(first+j-1) as i64;boundary_coordinates.push(signal_base+(k/48)*96+k%48);boundary_y.push(if go{1i64}else{0i64});boundary_rows.push(i as i64);
                }

            }
            counts.push((2*ix.len()+usize::from(!bs.is_empty())) as f64);signal_base+=s.numel() as i64;
        }
        let all=Tensor::cat(&flat_signals,0);let mut checks=Vec::new();
        let (wire,wire_nll)=if wire_coordinates.is_empty(){(Tensor::zeros([n as i64],(kind,dev)),Tensor::zeros([n as i64],(kind,dev)))}else{
            let mu=all.index_select(0,&Tensor::from_slice(&wire_coordinates).to_device(dev)).reshape([-1,2]).to_kind(Kind::Double);let t=Tensor::cat(&target,0);let r=Tensor::from_slice(&radius).to_device(dev).reshape([-1,1]);
            let (lo,hi)=certified_interval_bounds(&t,&r);
            checks.push(t.isfinite().logical_and(&t.abs().le(1.)).logical_and(&lo.lt_tensor(&hi)).all());
            let scale=self.motor_scale().to_kind(Kind::Double);
            let (ell,psi)=interval_log_surprisal(&mu,&lo,&hi,&scale);
            let ix=Tensor::from_slice(&wire_rows).to_device(dev);
            let reduce=|x:&Tensor|Tensor::zeros([n as i64],(Kind::Double,dev)).index_add(0,&ix,x).to_kind(kind);
            let bound=reduce(&psi.sum_dim_intlist(&[-1i64][..],false,Kind::Double));
            let nll=if include_nll{reduce(&ell.sum_dim_intlist(&[-1i64][..],false,Kind::Double))}else{Tensor::zeros([n as i64],(kind,dev))};
            (bound,nll)
        };
        let boundary_nll=if boundary_coordinates.is_empty(){Tensor::zeros([n as i64],(kind,dev))}else{
            let z=all.index_select(0,&Tensor::from_slice(&boundary_coordinates).to_device(dev));let y=Tensor::from_slice(&boundary_y).to_device(dev).to_kind(Kind::Bool);
            let nll=-z.log_sigmoid().where_self(&y,&(-&z).log_sigmoid());
            Tensor::zeros([n as i64],(kind,dev)).index_add(0,&Tensor::from_slice(&boundary_rows).to_device(dev),&nll)
        };
        let u=wire+boundary_nll.log1p();let loss=wire_nll+&boundary_nll;
        checks.push(u.isfinite().all());checks.push(loss.isfinite().all());
        if !boolean(&Tensor::stack(&checks,0).all()){return Err("nonfinite or invalid actual batched expression risk".into())}
        Ok((0..n).map(|i|((loss.get(i as i64),(2*local[i].len()+boundaries[i].len()) as f64),(u.get(i as i64),counts[i]),(boundary_nll.get(i as i64),boundaries[i].len() as f64))).collect())
    }
    /// Strictly contracted, actually acquired finite candidate sets in the
    /// physical output phase. The caller supplies only surviving lattice
    /// carriers, grouped by real pair. No hidden true candidate is selected.
    /// Every inward rectangle is disjoint from the others of its own pair:
    /// hence the union mass is the sum of their actual independent-normal
    /// masses. Across the partial-support domain each pair contributes
    /// 2*log1p(joint NLL/2), with the
    /// same two physical factors. For singleton NLL equals the old joint,
    /// but Psi is not the old sum of coordinate Psi (Jensen upper). This is a partial-support revision only.
    pub fn acquired_subset_terms_batch(&self,signals:&[&Tensor],offsets:&[usize],local:&[Vec<i64>],candidate_counts:&[Vec<usize>],targets:&[Tensor],radii:&[f64])->FieldResult<Vec<((Tensor,f64),(Tensor,f64))>>{
        self.acquired_subset_batch_math(signals,offsets,local,candidate_counts,targets,radii,true)
    }
    pub fn acquired_subset_nll_batch(&self,signals:&[&Tensor],offsets:&[usize],local:&[Vec<i64>],candidate_counts:&[Vec<usize>],targets:&[Tensor],radii:&[f64])->FieldResult<Vec<(Tensor,f64)>>{
        Ok(self.acquired_subset_batch_math(signals,offsets,local,candidate_counts,targets,radii,false)?.into_iter().map(|(mass,_)|mass).collect())
    }
    fn acquired_subset_batch_math(&self,signals:&[&Tensor],offsets:&[usize],local:&[Vec<i64>],candidate_counts:&[Vec<usize>],targets:&[Tensor],radii:&[f64],legacy_compressed:bool)->FieldResult<Vec<((Tensor,f64),(Tensor,f64))>>{
        let n=signals.len();
        if offsets.len()!=n||local.len()!=n||candidate_counts.len()!=n||targets.len()!=n||radii.len()!=n{return Err("invalid ragged acquired subset rows".into())}
        if n==0{return Ok(vec![])}
        let kind=signals[0].kind();let dev=signals[0].device();
        let mut flat=Vec::new();let mut ts=Vec::new();let mut coordinates=Vec::new();let mut rows=Vec::new();
        let mut pair_radii=Vec::new();let mut candidate_radii=Vec::new();let mut candidate_pair=Vec::new();let mut lengths=Vec::new();
        let mut base=0i64;
        for i in 0..n {
            let s=signals[i];let ix=&local[i];let counts=&candidate_counts[i];let r=radii[i];let t=&targets[i];
            if s.dim()!=3||s.size()[0]!=1||s.size()[1]<=0||s.size()[2]!=96||s.kind()!=kind||s.device()!=dev||!r.is_finite()||r<=0.||ix.is_empty()||counts.len()!=ix.len()||counts.iter().any(|&k|k==0||k>256)||t.device()!=dev{return Err("invalid acquired physical subset row".into())}
            let nc=counts.iter().sum::<usize>();if t.size()!=[nc as i64,2]{return Err("invalid acquired physical candidate positions".into())}
            let first=2*(offsets[i]%24);let cap=s.size()[1] as usize*48-first;let mut seen=std::collections::BTreeSet::new();
            for (&j,&count) in ix.iter().zip(counts){
                if j<0||j as usize>=cap/2||!seen.insert(j){return Err("invalid/duplicate acquired subset coordinate".into())}
                let k=first as i64+2*j;let a=base+(k/48)*96+48+k%48;coordinates.extend([a,a+1]);
                let p=lengths.len() as i64;
                candidate_pair.extend(std::iter::repeat_n(p,count));
                candidate_radii.extend(std::iter::repeat_n(r,count));
                lengths.push(count);pair_radii.push(r);rows.push(i as i64);
            }
            flat.push(s.reshape([-1]));ts.push(t.to_kind(Kind::Double).detach());base+=s.numel() as i64;
        }
        let pairs=lengths.len();let max_candidates=*lengths.iter().max().ok_or("empty acquired subset")?;
        let all=Tensor::cat(&flat,0);
        let mu=all.index_select(0,&Tensor::from_slice(&coordinates).to_device(dev)).reshape([-1,2]).to_kind(Kind::Double);
        let centers=Tensor::cat(&ts,0);let radii=Tensor::from_slice(&candidate_radii).to_device(dev).reshape([-1,1]);
        let (lo,hi)=certified_interval_bounds(&centers,&radii);
        let m=mu.index_select(0,&Tensor::from_slice(&candidate_pair).to_device(dev));
        let sigma=self.motor_scale().to_kind(Kind::Double);
        let ell=interval_nll(&m,&lo,&hi,&sigma);
        let candidate_nll=ell.sum_dim_intlist(&[-1i64][..],false,Kind::Double);

        let mut padded_index=Vec::with_capacity(pairs*max_candidates);let mut padded_mask=Vec::with_capacity(pairs*max_candidates);
        let mut first_index=Vec::with_capacity(pairs);let mut singleton=Vec::with_capacity(pairs);let mut cursor=0i64;
        for &count in &lengths {
            first_index.push(cursor);singleton.push(if count==1{1i64}else{0i64});
            for j in 0..max_candidates {padded_index.push(cursor+if j<count{j as i64}else{0});padded_mask.push(if j<count{1i64}else{0i64});}
            cursor+=count as i64;
        }
        let padded_index=Tensor::from_slice(&padded_index).to_device(dev);
        let mask=Tensor::from_slice(&padded_mask).to_device(dev).ne(0).reshape([pairs as i64,max_candidates as i64]);
        let ln=-candidate_nll.index_select(0,&padded_index).reshape([pairs as i64,max_candidates as i64]);
        let ln=ln.where_self(&mask,&Tensor::full_like(&ln,f64::NEG_INFINITY));
        let log_union=ln.logsumexp([1],false);
        // The theoretical union mass is <=1. Only allow floating cancellation
        // at the precision boundary; a substantive excess is invalid support.
        let union_nll=(-&log_union).clamp_min(0.);
        let first_index=Tensor::from_slice(&first_index).to_device(dev);
        let singleton=Tensor::from_slice(&singleton).to_device(dev).ne(0);
        let nll=candidate_nll.index_select(0,&first_index).where_self(&singleton,&union_nll);
        let risk=if legacy_compressed{(&nll*0.5).log1p()*2.}else{Tensor::zeros_like(&nll)};
        let mut checks=vec![centers.isfinite().logical_and(&centers.abs().le(1.)).logical_and(&lo.lt_tensor(&hi)).all(),ell.isfinite().all(),nll.isfinite().all(),risk.isfinite().all(),log_union.le(128.*f64::EPSILON).all()];
        // Prove disjoint rectangles from supplied centers themselves. Padding
        // is masked before the check; pairwise temporary size is bounded.
        let c=centers.index_select(0,&padded_index).reshape([pairs as i64,max_candidates as i64,2]);
        let r=Tensor::from_slice(&pair_radii).to_device(dev);
        let order=Tensor::ones([max_candidates as i64,max_candidates as i64],(Kind::Int64,dev)).triu(1).ne(0);
        let chunk=(1_000_000usize/(max_candidates*max_candidates)).max(1);
        for start in (0..pairs).step_by(chunk) {
            let len=(pairs-start).min(chunk) as i64;let c=c.narrow(0,start as i64,len);let v=mask.narrow(0,start as i64,len);
            let gap=(&c.unsqueeze(2)-&c.unsqueeze(1)).abs().amax([-1],false);
            let selected=v.unsqueeze(2).logical_and(&v.unsqueeze(1)).logical_and(&order);
            let separated=gap.ge_tensor(&(r.narrow(0,start as i64,len).reshape([len,1,1])*2.));
            checks.push(separated.logical_or(&selected.logical_not()).all());
        }
        let row=Tensor::from_slice(&rows).to_device(dev);
        let reduce=|v:&Tensor|{let r=Tensor::zeros([n as i64],(Kind::Double,dev)).index_add(0,&row,v);if legacy_compressed{r.to_kind(kind)}else{r}};
        let loss=reduce(&nll);let score=reduce(&risk);
        checks.push(loss.isfinite().all());checks.push(score.isfinite().all());
        if !boolean(&Tensor::stack(&checks,0).all()){return Err("invalid/overlapping or nonfinite acquired physical subset".into())}
        Ok((0..n).map(|i|{let count=(2*local[i].len()) as f64;((loss.get(i as i64),count),(score.get(i as i64),count))}).collect())
    }
    /// One actual physical drive law, shared by prediction and verified
    /// external demonstrations. A scratch transition is never an ACK.
    /// Nominal known proposal fragmentation. In v14 both real device and
    /// local block boundaries constrain the nominal ACK size. Actual device
    /// ACKs may be shorter and remain separate real events, never fabricated
    /// from this forecast. The physical waveform is not changed.
    fn forecast_drive_frames(&self,state:&Tensor,drive:&Drive)->FieldResult<Tensor>{
        if self.operator_version<14{
            let first=2*(drive.pair_offset%24);let n=drive.length;let frames=(first+n+47)/48;
            if frames==0{return Err("invalid physical forecast extent".into())}
            return Ok(Tensor::cat(&[zero(state,&[first as i64]),drive.wave.shallow_clone(),zero(state,&[(frames*48-first-n) as i64])],0).reshape([frames as i64,48]))
        }
        if drive.length==0||drive.length%2!=0||drive.wave.numel()!=drive.length{return Err("invalid physical forecast extent".into())}
        let pairs=drive.length/2;let mut pos=0;let mut packed=Vec::new();
        while pos<pairs{
            let absolute=drive.pair_offset.checked_add(pos).ok_or("physical forecast offset overflow")?;
            let local=pos%24;let k=(24-absolute%24).min(24-local).min(pairs-pos);let first=2*local;
            let v=drive.wave.reshape([-1]).narrow(0,(2*pos) as i64,(2*k) as i64);
            packed.push(Tensor::cat(&[zero(state,&[first as i64]),v,zero(state,&[(48-first-2*k) as i64])],0));
            pos+=k;
        }Ok(Tensor::stack(&packed,0))
    }
    fn forecast_drive_state(&self,state:&Tensor,drive:&Drive,elapsed:f64)->FieldResult<Tensor>{
        let mut acted=state.shallow_clone();let packed=self.forecast_drive_frames(state,drive)?;let frames=packed.size()[0];
        for j in 0..frames{let frame=packed.get(j).reshape([1,48]);acted=self.actuate(&acted,&frame,elapsed/frames as f64)?;}
        Ok(acted)
    }
    /// The actual external demonstrator's independently verified complete
    /// physical action has an observed success and completed expression.
    /// Its simulated H remains scratch: it is not a sampled model action,
    /// receipt, propensity reward or replacement of actual causal state.
    pub fn verified_demonstrator_decision(&self,h:&Tensor,drive:&Drive,elapsed:f64)->FieldResult<(Tensor,f64)>{
        if !elapsed.is_finite()||elapsed<0.||drive.length==0||!drive.ended{return Err("incomplete external verified demonstration".into())}
        let intent=self.intent(h)?;let acted=self.forecast_drive_state(&intent.state,drive,elapsed)?;
        let stop=-self.terminal_logp_at(&acted,true);
        // Revision6 risk is the actual local model choice followed by the
        // real continuation of this response. A certified external complete
        // demonstration has factual boundary evidence, not that model
        // continuation. Keep the former stop contribution (half the old
        // two-factor group), but do not assign scratch risk=0.
        if self.operator_version>=19{return Ok((stop*0.5,1.))}
        let clock=Tensor::from_slice(&[0.,elapsed.ln_1p()]).to_kind(h.kind()).to_device(h.device()).reshape([1,2]);
        let time_drive=self.lin(&clock,"position_effect");let scratch=self.lin(&self.brain_features(&intent.state),"brain_duration").softplus().squeeze();
        let forecast=if self.operator_version>=11{self.query_event(&acted,&time_drive,&scratch,false)?}else{self.native_exposure(&acted,&time_drive,&scratch)?};
        let success=self.risk_logit(h,&forecast).softplus().mean(h.kind());
        Ok((success+stop,2.))
    }
    pub fn verified_demonstrator_decision_batch(&self,h:&Tensor,drives:&[&Drive],elapsed:&[f64])->FieldResult<Vec<(Tensor,f64)>>{
        let intents=self.rehearsal_intent_batch(h)?;
        self.verified_demonstrator_decision_from_intents_batch(h,&intents,drives,elapsed)
    }
    /// Same verified external action theorem at each supplied differentiable
    /// rehearsal state. Only independent ready rows share kernels; each
    /// proposal's physically known ordered fragments advance in sequence.
    pub fn verified_demonstrator_decision_from_intents_batch(&self,h:&Tensor,intents:&Tensor,drives:&[&Drive],elapsed:&[f64])->FieldResult<Vec<(Tensor,f64)>>{
        let n=drives.len();if n==0{return Ok(vec![])}
        if h.size()[0]!=n as i64||intents.size()!=h.size()||elapsed.len()!=n||elapsed.iter().any(|x|!x.is_finite()||*x<0.)||drives.iter().any(|d|d.length==0||!d.ended){return Err("incomplete independent external verified demonstration".into())}
        let mut packed=Vec::new();for d in drives{packed.push(self.forecast_drive_frames(h,d)?);}
        let bundle=if self.operator_version>=16{Some(self.query_projection_bundle())}else{None};
        let mut acted=intents.shallow_clone();
        for depth in 0..packed.iter().map(|p|p.size()[0]).max().unwrap(){
            let rows=packed.iter().enumerate().filter(|(_,p)|depth<p.size()[0]).map(|(i,_)|i as i64).collect::<Vec<_>>();
            let ix=Tensor::from_slice(&rows).to_device(h.device());
            let frame=Tensor::stack(&rows.iter().map(|&i|packed[i as usize].get(depth)).collect::<Vec<_>>(),0);
            let next=self.actuate_batch_with_bundle(&acted.index_select(0,&ix),&frame,bundle.as_ref())?;acted=acted.index_copy(0,&ix,&next);
        }
        let stop=-self.communicative_effect(&acted).select(-1,1).to_kind(Kind::Double).log_sigmoid();
        if self.operator_version>=19{return Ok((0..n).map(|i|(stop.get(i as i64)*0.5,1.)).collect())}
        let clock=Tensor::from_slice(&elapsed.iter().flat_map(|v|[0.,v.ln_1p()]).collect::<Vec<_>>()).to_kind(h.kind()).to_device(h.device()).reshape([n as i64,2]);
        let time_drive=self.lin(&clock,"position_effect");let scratch=self.lin(&self.brain_features(intents),"brain_duration").softplus().reshape([n as i64,1]);
        let forecast=if self.operator_version>=11{self.query_event_record(&acted,&time_drive,&scratch,false,false,None,bundle.as_ref())?}else{self.native_exposure(&acted,&time_drive,&scratch)?};
        let success=self.risk_logit(h,&forecast).softplus().reshape([n as i64,-1]).mean_dim(&[-1i64][..],false,h.kind());
        let loss=success+stop;Ok((0..n).map(|i|(loss.get(i as i64),2.)).collect())
    }
    pub fn drive_logp_at(&self,intent:&Tensor,actual:&Drive,slots:usize)->FieldResult<Tensor>{
        let Some(raw)=actual.raw.as_ref() else{return Ok(intent.to_kind(Kind::Double).sum(Kind::Double)*0.)};
        if slots!=actual.slots{return Err("actual physical capacity mismatch".into())}
        let signal=self.motor_signal_at_pair(intent,slots,actual.pair_offset)?;
        self.drive_logp_from_signal(intent,actual,slots,&signal)
    }
    pub fn drive_logp_from_signal(&self,intent:&Tensor,actual:&Drive,slots:usize,signal:&Tensor)->FieldResult<Tensor>{
        if !actual.refinement.is_empty(){return Err("refined actual proposal requires same-history joint path density".into())}
        Ok(self.drive_density_from_signal(intent,actual,slots,signal)?.total)
    }
    pub fn drive_density_from_signal(&self,intent:&Tensor,actual:&Drive,slots:usize,signal:&Tensor)->FieldResult<DriveDensity>{
        let Some(raw)=actual.refinement.first().map(|r|&r.before).or(actual.raw.as_ref()) else{let discrete=intent.to_kind(Kind::Double).sum(Kind::Double)*0.;return Ok(DriveDensity{total:discrete.shallow_clone(),normal_mean:None,scale:None,discrete,path:Vec::new(),path_choice:Vec::new()})};
        if slots!=actual.slots||signal.size()!=[1,slots as i64,96]{return Err("invalid equivalent actual physical capacity".into())};
        let z=signal.squeeze_dim(0);
        let first=2*(actual.pair_offset%24);let cap=slots*48-first;
        let cont=z.narrow(1,0,48).flatten(0,-1).narrow(0,first as i64,cap as i64);
        let loc=z.narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,cap as i64);
        let m=self.p("physical_codec.geometry").int64_value(&[0]) as usize;
        let len=|n:usize|2*((8*n+2*m-1)/(2*m));
        if len(actual.nbits/8)!=actual.length{return Err("physical version changes actual decision extent".into())}
        let k=actual.nbits/8;
        if actual.length>cap||raw.numel()!=actual.length{return Err("invalid actual waveform extent".into())}
        let mean=loc.narrow(0,0,actual.length as i64);let scale=self.motor_scale();
        let mut discrete=intent.to_kind(Kind::Double).sum(Kind::Double)*0.;
        for i in 1..=k{discrete=discrete+replay_bernoulli_logp(&cont.get((len(i)-1) as i64),i<k||!actual.ended);}
        let total=replay_normal_logp(&mean,&scale,raw)+&discrete;
        Ok(DriveDensity{total,normal_mean:Some(mean),scale:Some(scale),discrete,path:Vec::new(),path_choice:Vec::new()})
    }
    /// Genuine sampled drive log likelihood over its actual raw waveform and
    /// continue/stop trace; gather only the known used coordinates.
    pub fn drive_logp_from_signals_batch(&self,intents:&Tensor,actual:&[&Drive],signals:&[&Tensor])->FieldResult<Vec<Tensor>>{
        if actual.iter().any(|d|!d.refinement.is_empty()){return Err("refined actual proposals require same-history joint path density".into())}
        Ok(self.drive_density_from_signals_batch(intents,actual,signals)?.into_iter().map(|d|d.total).collect())
    }
    pub fn drive_density_from_signals_batch(&self,intents:&Tensor,actual:&[&Drive],signals:&[&Tensor])->FieldResult<Vec<DriveDensity>>{
        let n=actual.len();if n==0{return Ok(vec![])}
        if signals.len()!=n||intents.size()[0]!=n as i64{return Err("invalid independent actual drive rows".into())}
        let dev=intents.device();let kind=intents.kind();let m=self.physical_grouping()?;
        let len=|k:usize|2*((8*k+2*m-1)/(2*m));
        let mut flat=Vec::new();let mut wire_ix=Vec::new();let mut raw=Vec::new();let mut wire_rows=Vec::new();
        let mut b_ix=Vec::new();let mut b_y=Vec::new();let mut b_rows=Vec::new();let mut base=0i64;
        for i in 0..n{let d=actual[i];let s=signals[i];
            if s.device()!=dev||s.kind()!=kind||s.size()!=[1,d.slots as i64,96]{return Err("invalid actual drive signal extent".into())}
            flat.push(s.reshape([-1]));if let Some(v)=d.refinement.first().map(|r|&r.before).or(d.raw.as_ref()){
                let first=2*(d.pair_offset%24);let cap=d.slots*48-first;let k=d.nbits/8;
                if len(k)!=d.length||d.length>cap||v.numel()!=d.length{return Err("physical version changes actual decision extent".into())}
                for j in 0..d.length{let q=(first+j) as i64;wire_ix.push(base+(q/48)*96+48+q%48);wire_rows.push(i as i64);}
                raw.push(v.reshape([-1]));
                for j in 1..=k{let q=(first+len(j)-1) as i64;b_ix.push(base+(q/48)*96+q%48);b_y.push(i64::from(j<k||!d.ended));b_rows.push(i as i64);}
            }base+=s.numel() as i64;
        }
        let all=Tensor::cat(&flat,0);
        let base=intents.to_kind(Kind::Double).reshape([n as i64,-1]).sum_dim_intlist(&[-1i64][..],false,Kind::Double)*0.;
        let mut normal=base.shallow_clone();let mut discrete=base;
        let mu=if wire_ix.is_empty(){None}else{Some(all.index_select(0,&Tensor::from_slice(&wire_ix).to_device(dev)))};
        let scale=mu.as_ref().map(|_|self.motor_scale());
        if let (Some(mu),Some(scale))=(&mu,&scale){let v=Tensor::cat(&raw,0);
            let lp=replay_normal_elements(mu,scale,&v);normal=normal.index_add(0,&Tensor::from_slice(&wire_rows).to_device(dev),&lp);}
        if !b_ix.is_empty(){let z=all.index_select(0,&Tensor::from_slice(&b_ix).to_device(dev));let y=Tensor::from_slice(&b_y).to_device(dev).to_kind(Kind::Bool);
            let lp=replay_bernoulli_elements(&z,&y);discrete=discrete.index_add(0,&Tensor::from_slice(&b_rows).to_device(dev),&lp);}
        let mut offset=0i64;let mut out=Vec::with_capacity(n);
        for i in 0..n{let ds=discrete.get(i as i64);
            let (normal_mean,scale)=if actual[i].raw.is_some(){
                let len=actual[i].length as i64;
                let mean=mu.as_ref().ok_or("sampled drive has no actual physical coordinates")?.narrow(0,offset,len);offset+=len;
                (Some(mean),scale.as_ref().map(Tensor::shallow_clone))
            }else{(None,None)};
            out.push(DriveDensity{total:normal.get(i as i64)+&ds,normal_mean,scale,discrete:ds,path:Vec::new(),path_choice:Vec::new()});
        }
        Ok(out)
    }
    pub fn actuate_batch(&self,h:&Tensor,frames:&Tensor)->FieldResult<Tensor>{
        self.actuate_batch_with_bundle(h,frames,None)
    }
    fn actuate_batch_with_bundle(&self,h:&Tensor,frames:&Tensor,bundle:Option<&QueryProjectionBundle>)->FieldResult<Tensor>{
        if h.size().len()!=5||frames.size()!=[h.size()[0],48]{return Err("invalid independent actual output batch".into())}
        self.apply_message_with_bundle(h,&self.lin(frames,"motor_return"),bundle)
    }
    pub fn actuate(&self,h:&Tensor,frame:&Tensor,elapsed:f64)->FieldResult<Tensor>{
        if frame.size()!=[1,48]||elapsed<0.||!elapsed.is_finite(){return Err("invalid actual output event".into())}
        let drive=self.lin(frame,"motor_return");
        self.apply_message(h,&drive)
    }
    pub fn intervention_logit(&self,intent:&Intent,forecast:&Forecast)->Tensor{
                // Identical conditional risk ordering in training and deployment.
        // The previous communicative coordinate now controls a finite,
        // strictly positive sensitivity in (1,2), never an opposing sign.
        let sensitivity=1.+(self.communicative_effect_view(&forecast.intent_view)+self.communicative_effect_view(&forecast.acted_view)-self.communicative_effect_view(&forecast.natural_view)).select(-1,0).squeeze().sigmoid();
        (&forecast.natural_risk_logit-&forecast.action_risk_logit).squeeze()*sensitivity
    }
    pub fn forecast_action_batch(&self,before:&Tensor,intents:&[&Intent],drives:&[&Drive],elapsed:&[f64])->FieldResult<Vec<Forecast>>{
        self.forecast_action_batch_with_projection(before,intents,drives,elapsed,None)
    }
    pub(crate) fn forecast_action_batch_with_projection(&self,before:&Tensor,intents:&[&Intent],drives:&[&Drive],elapsed:&[f64],projection:Option<&QueryProjectionBundle>)->FieldResult<Vec<Forecast>>{
        let n=intents.len();if n==0{return Ok(vec![])}
        if before.size()[0]!=n as i64||drives.len()!=n||elapsed.len()!=n||elapsed.iter().any(|e|*e<0.||!e.is_finite()){return Err("invalid independent forecast time".into())}
        let states=Tensor::cat(&intents.iter().map(|i|&i.state).collect::<Vec<_>>(),0);
        let clock=Tensor::from_slice(&elapsed.iter().flat_map(|v|[0.,v.ln_1p()]).collect::<Vec<_>>()).to_kind(before.kind()).to_device(before.device()).reshape([n as i64,2]);
        let td=self.lin(&clock,"position_effect");let iv=self.read_view(&states);let pv=self.read_view(before);
        let scratch=self.lin(&self.brain_features_view(&iv),"brain_duration").softplus().reshape([n as i64,1]);
        let owned_bundle=if self.operator_version>=16&&projection.is_none(){Some(self.query_projection_bundle())}else{None};let bundle=if self.operator_version>=16{projection.or(owned_bundle.as_ref())}else{None};
        let natural=if self.operator_version>=11{self.query_event_record(&states,&td,&scratch,false,false,None,bundle)?}else{self.native_exposure(&states,&td,&scratch)?};
        let mut packed=Vec::new();
        for d in drives{packed.push(self.forecast_drive_frames(before,d)?);}
        let mut acted=states.shallow_clone();
        for depth in 0..packed.iter().map(|p|p.size()[0]).max().unwrap(){
            let rows=packed.iter().enumerate().filter(|(_,p)|depth<p.size()[0]).map(|(i,_)|i as i64).collect::<Vec<_>>();
            let ix=Tensor::from_slice(&rows).to_device(before.device());let frame=Tensor::stack(&rows.iter().map(|&i|packed[i as usize].get(depth)).collect::<Vec<_>>(),0);
            let next=self.actuate_batch_with_bundle(&acted.index_select(0,&ix),&frame,bundle)?;acted=acted.index_copy(0,&ix,&next);
        }
        acted=if self.operator_version>=11{self.query_event_record(&acted,&td,&scratch,false,false,None,bundle)?}else{self.native_exposure(&acted,&td,&scratch)?};
        let nv=self.read_view(&natural);let av=self.read_view(&acted);let ne=self.world_intent_view(&nv).0;let ae=self.world_intent_view(&av).0;
        let nf=self.risk_features_views(&pv,&nv);let af=self.risk_features_views(&pv,&av);let nr=self.risk_logit_features(&nf);let ar=self.risk_logit_features(&af);let ns=nr.sigmoid();let asig=ar.sigmoid();
        Ok((0..n as i64).map(|i|Forecast{natural:natural.narrow(0,i,1),acted:acted.narrow(0,i,1),natural_risk:ns.narrow(0,i,1),action_risk:asig.narrow(0,i,1),natural_risk_logit:nr.narrow(0,i,1),action_risk_logit:ar.narrow(0,i,1),natural_risk_features:nf.narrow(0,i,1),action_risk_features:af.narrow(0,i,1),natural_external:ne.narrow(0,i,1),external_prediction:ae.narrow(0,i,1),intent_view:iv.narrow(0,i,1),natural_view:nv.narrow(0,i,1),acted_view:av.narrow(0,i,1)}).collect())
    }
    /// Reuse the actual same-causal-replay natural branch; shallow clones
    /// deliberately keep its current parameter graph for control-variate AD.
    pub fn control_variate_natural(&self,f:&Forecast)->(Tensor,Tensor){
        (f.natural_view.shallow_clone(),f.natural_risk_logit.shallow_clone())
    }
    /// Counterfactual acted-branch score only. These supplied waves remain
    /// differentiable hypothetical physical signals: no sampling, emission,
    /// source acquisition, external target or persistent state update occurs.
    /// At the factual wave this is algebraically the batched intervention logit.
    pub fn control_variate_intervention_logits(&self,before:&Tensor,intent_states:&Tensor,natural_views:&Tensor,natural_risk_logits:&Tensor,drives:&[&Drive],elapsed:&[f64])->FieldResult<Tensor>{
        let n=drives.len();
        if n==0{return Ok(zero(before,&[0]))}
        let state_shape=[n as i64,self.state_positions(),2,2,2];
        let view_shape=[n as i64,120+self.brain_read_positions(),2,2,2];
        if before.size()!=state_shape||intent_states.size()!=state_shape||natural_views.size()!=view_shape||
            natural_risk_logits.numel()!=n||elapsed.len()!=n||elapsed.iter().any(|e|*e<0.||!e.is_finite())||
            [intent_states,natural_views,natural_risk_logits].iter().any(|x|x.device()!=before.device()||x.kind()!=before.kind())||
            drives.iter().any(|d|d.wave.device()!=before.device()||d.wave.kind()!=before.kind()){
            return Err("invalid actual causal control-variate forecast rows".into())
        }
        let clock=Tensor::from_slice(&elapsed.iter().flat_map(|v|[0.,v.ln_1p()]).collect::<Vec<_>>()).to_kind(before.kind()).to_device(before.device()).reshape([n as i64,2]);
        let td=self.lin(&clock,"position_effect");let iv=self.read_view(intent_states);let pv=self.read_view(before);
        let scratch=self.lin(&self.brain_features_view(&iv),"brain_duration").softplus().reshape([n as i64,1]);
        let bundle=if self.operator_version>=16{Some(self.query_projection_bundle())}else{None};
        let mut packed=Vec::with_capacity(n);
        for d in drives{packed.push(self.forecast_drive_frames(before,d)?);}
        let mut acted=intent_states.shallow_clone();
        for depth in 0..packed.iter().map(|p|p.size()[0]).max().unwrap(){
            let rows=packed.iter().enumerate().filter(|(_,p)|depth<p.size()[0]).map(|(i,_)|i as i64).collect::<Vec<_>>();
            let ix=Tensor::from_slice(&rows).to_device(before.device());
            let frame=Tensor::stack(&rows.iter().map(|&i|packed[i as usize].get(depth)).collect::<Vec<_>>(),0);
            let next=self.actuate_batch_with_bundle(&acted.index_select(0,&ix),&frame,bundle.as_ref())?;acted=acted.index_copy(0,&ix,&next);
        }
        acted=if self.operator_version>=11{self.query_event_record(&acted,&td,&scratch,false,false,None,bundle.as_ref())?}else{self.native_exposure(&acted,&td,&scratch)?};
        let av=self.read_view(&acted);let ar=self.risk_logit_views(&pv,&av);
        let sensitivity=1.+(self.communicative_effect_view(&iv)+self.communicative_effect_view(&av)-self.communicative_effect_view(natural_views)).select(-1,0).sigmoid();
        Ok((natural_risk_logits.reshape([-1])-ar.reshape([-1]))*sensitivity)
    }
    pub fn intervention_logits_batch(&self,forecasts:&[&Forecast])->Tensor{
        let get=|f:fn(&Forecast)->&Tensor|Tensor::cat(&forecasts.iter().map(|x|f(x)).collect::<Vec<_>>(),0);
        let iv=get(|f|&f.intent_view);let av=get(|f|&f.acted_view);let nv=get(|f|&f.natural_view);
        let sensitivity=1.+(self.communicative_effect_view(&iv)+self.communicative_effect_view(&av)-self.communicative_effect_view(&nv)).select(-1,0).sigmoid();
        (get(|f|&f.natural_risk_logit)-get(|f|&f.action_risk_logit)).reshape([-1])*sensitivity
    }
    pub fn forecast_action(&self,h:&Tensor,intent:&Intent,drive:&Drive,elapsed:f64)->FieldResult<Forecast>{
        if elapsed<0.||!elapsed.is_finite(){return Err("invalid forecast time".into())}
        let clock=Tensor::from_slice(&[0.,elapsed.ln_1p()]).to_kind(h.kind()).to_device(h.device()).reshape([1,2]);
        let time_drive=self.lin(&clock,"position_effect");
        let intent_view=self.read_view(&intent.state);let prior_view=self.read_view(h);let scratch=self.lin(&self.brain_features_view(&intent_view),"brain_duration").softplus().squeeze();
        let natural=if self.operator_version>=11{self.query_event(&intent.state,&time_drive,&scratch,false)?}else{self.native_exposure(&intent.state,&time_drive,&scratch)?};
        let mut acted=self.forecast_drive_state(&intent.state,drive,elapsed)?;
        acted=if self.operator_version>=11{self.query_event(&acted,&time_drive,&scratch,false)?}else{self.native_exposure(&acted,&time_drive,&scratch)?};
        let natural_view=self.read_view(&natural);let acted_view=self.read_view(&acted);let natural_external=self.world_intent_view(&natural_view).0;
        let external_prediction=self.world_intent_view(&acted_view).0;
        let natural_risk_features=self.risk_features_views(&prior_view,&natural_view);let action_risk_features=self.risk_features_views(&prior_view,&acted_view);let natural_risk_logit=self.risk_logit_features(&natural_risk_features);let action_risk_logit=self.risk_logit_features(&action_risk_features);Ok(Forecast{natural_risk:natural_risk_logit.sigmoid(),action_risk:action_risk_logit.sigmoid(),natural_risk_logit,action_risk_logit,natural_risk_features,action_risk_features,natural,acted,natural_external,external_prediction,intent_view,natural_view,acted_view})
    }
    /// Frozen mathematical comparison at local physical slot zero, whose
    /// phase is exactly zero. Neither waveform is executed or treated as an
    /// acquired target. The proposed V1 is not an active native read.
    pub fn native_completion_local_views(&self,h:&Tensor)->FieldResult<(Tensor,Tensor)>{
        let n=h.size()[0];if self.operator_version!=14||n<=0||h.size()!=[n,self.state_positions(),2,2,2]{return Err("invalid frozen native completion comparison".into())}
        tch::no_grad(||->FieldResult<(Tensor,Tensor)>{
            let drive=h.narrow(1,480,self.query_dimension()/8).reshape([n,self.query_dimension()]);
            let read=self.query_read(h,&drive);
            let mut old=Vec::new();let mut candidate=Vec::new();
            for (i,rows) in [(0i64,20),(1,20),(2,5)]{
                let b=read.units.select(1,i);let q=&read.reads[i as usize];
                let v0=outer(q,&b);old.push(fold(&v0,rows));
                let v1=completed_query_view(&read.matrices[i as usize],&b,&read.raw_reads[i as usize],q);
                candidate.push(fold(&v1,rows));
            }
            let p=Tensor::cat(&old,1).reshape([n,2880]);let q=Tensor::cat(&candidate,1).reshape([n,2880]);
            if !boolean(&Tensor::stack(&[p.isfinite().all(),q.isfinite().all()],0).all()){return Err("nonfinite mathematical completion view".into())}
            Ok((p,q))
        })
    }
    pub fn native_completion_local_means(&self,h:&Tensor)->FieldResult<(Tensor,Tensor)>{
        let (old,candidate)=self.native_completion_local_views(h)?;
        let n=h.size()[0];
        tch::no_grad(||->FieldResult<(Tensor,Tensor)>{
            let weight=self.p("brain_motor").reshape([96,2880]).narrow(0,48,48);let bias=self.p("brain_motor_bias").narrow(0,48,48);
            let measure=|v:&Tensor|linear(v,&weight,Some(&bias)).tanh().reshape([n,24,2]);
            let p=measure(&old);let q=measure(&candidate);
            if !boolean(&Tensor::stack(&[p.isfinite().all(),q.isfinite().all()],0).all()){return Err("nonfinite mathematical completion prediction".into())}
            Ok((p,q))
        })
    }
    /// Read-only Jacobian/finite-secant diagnostic on genuinely paired
    /// observation and rehearsal states. No learned coordinate, weight,
    /// state update, loss, source acquisition or future target is supplied.
    /// Analytic JVP is evaluated at the actual after-intent state along the
    /// observed finite before→after displacement, not a local linearization
    /// asserted to equal that finite displacement.
    pub fn native_transfer_probe(&self,before:&Tensor,after:&Tensor,intent_before:&Tensor,intent_after:&Tensor)->FieldResult<Tensor>{
        let n=before.size()[0];let shape=[n,self.state_positions(),2,2,2];
        if self.operator_version!=14||n<=0||before.size()!=shape||after.size()!=shape||intent_before.size()!=shape||intent_after.size()!=shape||
            [after,intent_before,intent_after].iter().any(|x|x.kind()!=before.kind()||x.device()!=before.device()){
            return Err("invalid actual native transfer probe rows".into())
        }
        tch::no_grad(||->FieldResult<Tensor>{
            let norm=|x:&Tensor|x.to_kind(Kind::Double).reshape([n,-1]).norm_scalaropt_dim(2.,[1i64],false);
            let observed=after.to_kind(Kind::Double)-before.to_kind(Kind::Double);
            let idelta=intent_after.to_kind(Kind::Double)-intent_before.to_kind(Kind::Double);
            let mut out=Vec::new();
            for d in [&observed,&idelta]{for (start,len) in [(0,120),(120,360),(480,self.query_dimension()/8)]{out.push(norm(&d.narrow(1,start,len)));}}
            let h0=intent_before.narrow(1,480,self.query_dimension()/8).reshape([n,self.query_dimension()]);
            let h1=intent_after.narrow(1,480,self.query_dimension()/8).reshape([n,self.query_dimension()]);
            let read0=self.query_read(intent_before,&h0);let read1=self.query_read(intent_after,&h1);
            // Real native endpoint a and b; tangent arithmetic in float64
            // avoids mistaking finite precision subtraction for the law.
            let a=read1.raw_axes.to_kind(Kind::Double);let b=read1.units.to_kind(Kind::Double);
            let dh=idelta.narrow(1,480,self.query_dimension()/8).reshape([n,self.query_dimension()]);
            let da=linear(&dh,&self.p("query_K").reshape([96,self.query_dimension()]).to_kind(Kind::Double),None).reshape([n,3,32]);
            let raw_norm=a.norm_scalaropt_dim(2.,[-1i64],true);let nz=raw_norm.gt(0.);
            let radial=sum_last(&(&b*&da));let tangent=&da-&b*&radial;
            let den=raw_norm.where_self(&nz,&Tensor::ones_like(&raw_norm));
            // Exactly zero raw axes have no differentiable unit direction;
            // exclude their undefined directional derivative and report count.
            let db=(&tangent/den)*nz.to_kind(Kind::Double);
            out.extend([norm(&a),norm(&da),norm(&radial),norm(&tangent),nz.logical_not().to_kind(Kind::Double).reshape([n,3]).sum_dim_intlist(&[1i64][..],false,Kind::Double),norm(&db),norm(&(&b-read0.units.to_kind(Kind::Double)))]);
            let mut rw=Vec::new();let mut rb=Vec::new();let mut drs=Vec::new();let mut dqs=Vec::new();let mut dviews=Vec::new();let mut actual_view0=Vec::new();let mut actual_view1=Vec::new();let mut raw_reads=Vec::new();
            let mut dwperp=Vec::new();let mut wscaled=Vec::new();let mut v1before=Vec::new();let mut v1after=Vec::new();let mut dv1=Vec::new();let mut coherence=Vec::new();
            for (i,start,rows) in [(0i64,120,20),(1,280,20),(2,440,5)]{
                let w=read1.matrices[i as usize].to_kind(Kind::Double);let dw=unfold(&idelta.narrow(1,start,rows*8),rows);
                let bi=b.select(1,i);let dbi=db.select(1,i);let r=read1.raw_reads[i as usize].to_kind(Kind::Double);
                let dwb=mv(&dw,&bi);let wdb=mv(&w,&dbi);let dr=&dwb+&wdb;
                let denom=(sum_last(&r.square())+1.).sqrt();let q=&r/&denom;
                let dq=(&dr-&q*sum_last(&(&q*&dr)))/&denom;
                let dv_native=outer(&dq,&bi)+outer(&q,&dbi);
                let dv=fold(&dv_native,rows);
                // Candidate-only orthogonal completion, not an active field
                // read: V1=2(q b^T)-W/s. Both endpoints are actual frozen
                // states; no new source, target, action or feedback.
                let b0=read0.units.select(1,i).to_kind(Kind::Double);let w0=read0.matrices[i as usize].to_kind(Kind::Double);
                let r0=read0.raw_reads[i as usize].to_kind(Kind::Double);let s0=(sum_last(&r0.square())+1.).sqrt();
                let q0=&r0/&s0;
                let ws=&w/&denom.unsqueeze(-1);let cand1=completed_query_view(&w,&bi,&r,&q);
                let cand0=completed_query_view(&w0,&b0,&r0,&q0);
                let dscale=sum_last(&(&r*&dr))/(&denom.square()*&denom);
                let dcand=2.*dv_native-&dw/denom.unsqueeze(-1)+&w*dscale.unsqueeze(-1);
                coherence.push((mv(&cand1,&bi)-&q).abs().amax([-1i64],false));
                dwperp.push(&dw-outer(&dwb,&bi));wscaled.push(ws);
                v1before.push(fold(&cand0,rows));v1after.push(fold(&cand1,rows));dv1.push(fold(&dcand,rows));
                rw.push(dwb);rb.push(wdb);drs.push(dr);dqs.push(dq);raw_reads.push(r);
                dviews.push(dv);
                actual_view0.push(fold(&outer(&read0.reads[i as usize],&read0.units.select(1,i)),rows));
                actual_view1.push(fold(&outer(&read1.reads[i as usize],&read1.units.select(1,i)),rows));
            }
            out.extend([norm(&Tensor::cat(&raw_reads,1)),norm(&Tensor::cat(&rw,1)),norm(&Tensor::cat(&rb,1)),norm(&Tensor::cat(&drs,1)),norm(&Tensor::cat(&dqs,1)),norm(&(read1.q.to_kind(Kind::Double)-read0.q.to_kind(Kind::Double)))]);
            let dv=Tensor::cat(&dviews,1);let v0=Tensor::cat(&actual_view0,1);let v1=Tensor::cat(&actual_view1,1);
            out.extend([norm(&dv),norm(&(v1.to_kind(Kind::Double)-v0.to_kind(Kind::Double)))]);
            // Local physical slot zero has phase zero exactly. Its actual
            // motor contraction is linear in the brain view, with raw carrier
            // and continue channels separated by the native interface.
            let weight=self.p("brain_motor").reshape([96,2880]);
            let bias=self.p("brain_motor_bias");let z0=linear(&v0.reshape([n,2880]),&weight,Some(bias));
            let z1=linear(&v1.reshape([n,2880]),&weight,Some(bias));
            let dz=linear(&dv.reshape([n,2880]),&weight.to_kind(Kind::Double),None);
            let raw0=z0.narrow(1,48,48);let raw1=z1.narrow(1,48,48);let draw=dz.narrow(1,48,48);
            let wave0=raw0.tanh();let wave1=raw1.tanh();let dphysical=(1.-wave1.to_kind(Kind::Double).square())*&draw;
            out.extend([norm(&raw1),norm(&draw),norm(&(raw1.to_kind(Kind::Double)-raw0.to_kind(Kind::Double))),norm(&dphysical),norm(&(wave1.to_kind(Kind::Double)-wave0.to_kind(Kind::Double))),norm(&dz.narrow(1,0,48)),norm(&(z1.narrow(1,0,48).to_kind(Kind::Double)-z0.narrow(1,0,48).to_kind(Kind::Double)))]);
            let vc0=Tensor::cat(&v1before,1);let vc1=Tensor::cat(&v1after,1);let dvc=Tensor::cat(&dv1,1);
            let w64=weight.to_kind(Kind::Double);let b64=bias.to_kind(Kind::Double);
            let c0=linear(&vc0.reshape([n,2880]),&w64,Some(&b64)).narrow(1,48,48);
            let c1=linear(&vc1.reshape([n,2880]),&w64,Some(&b64)).narrow(1,48,48);
            let dc=linear(&dvc.reshape([n,2880]),&w64,None).narrow(1,48,48);
            let u0=c0.tanh();let u1=c1.tanh();let du=(1.-u1.square())*&dc;
            // W blocks have unequal row heights; flatten only within each
            // independent sample before concatenation for Euclidean norms.
            let all_blocks=|xs:&[Tensor]|Tensor::cat(&xs.iter().map(|x|x.reshape([n,-1])).collect::<Vec<_>>(),1);
            out.extend([norm(&all_blocks(&dwperp)),norm(&all_blocks(&wscaled)),norm(&dvc),norm(&(&vc1-&vc0)),Tensor::stack(&coherence,1).amax([1i64],false),
                norm(&c1),norm(&dc),norm(&(&c1-&c0)),norm(&u1),norm(&du),norm(&(&u1-&u0))]);
            // Existing controllers only, at the same actual post-intent
            // state. Candidate V1 control scores are hypothetical frozen
            // calculations; neither their actions nor feedback are realized.
            let eye=intent_after.narrow(1,0,120);
            for (brain,wave) in [(&v1,&wave1),(&vc1,&u1)]{
                let view=Tensor::cat(&[eye.shallow_clone(),brain.to_kind(intent_after.kind())],1);
                let feat=self.brain_features_view(&view);
                let cont=self.lin(&feat,"brain_continue").reshape([n]).to_kind(Kind::Double);
                let dur=self.lin(&feat,"brain_duration").softplus().reshape([n]).to_kind(Kind::Double);
                let common=ein("bixyz,rixyz->br",&[&view,self.p("tensor_feedback")]);
                let gate=self.lin(&common,"feedback_gate").sigmoid().to_kind(Kind::Double).reshape([n,-1]);
                let term=self.communicative_effect_view(&view).select(-1,1).to_kind(Kind::Double).reshape([n]);
                let sat=wave.abs().ge(0.99).to_kind(Kind::Double).reshape([n,-1]).mean_dim(&[-1i64][..],false,Kind::Double);
                out.extend([norm(&feat),cont.shallow_clone(),cont.sigmoid(),dur,gate.amin([-1i64],false),gate.amax([-1i64],false),gate.mean_dim(&[-1i64][..],false,Kind::Double),term.shallow_clone(),term.sigmoid(),sat]);
            }
            let metrics=Tensor::stack(&out,1);
            if metrics.size()!=[n,NATIVE_TRANSFER_METRICS.len() as i64]||!finite(&metrics){return Err("nonfinite actual native transfer diagnostic".into())}
            Ok(metrics)
        })
    }
    /// Frozen physical-receipt check only. No new model behavior is claimed
    /// from this fixture and no optimizer or persistent state is modified.
    /// One frozen, non-training numerical witness for the V20 receipt law.
    /// Uses the same inherited W, h and parameters, not external task labels.
    pub fn verify_v20_weak_receipt(&self,h:&Tensor)->FieldResult<[f64;7]>{
        if self.operator_version!=20||h.size()[0]<1{return Err("weak-receipt witness requires v20 frozen parent".into())}
        tch::no_grad(||{
            let state=h.narrow(0,0,1).detach();let d=self.query_dimension();let old=self.p("query_V1");
            let t=Tensor::cat(&[old.narrow(1,d+90,48),self.p("query_V2").narrow(1,d+90,48),self.p("query_V3").narrow(1,d+90,48)],0);
            let strongest=t.square().sum_dim_intlist(&[0i64][..],false,t.kind()).argmax(None,false).int64_value(&[]);
            let direction=Tensor::arange(48,(Kind::Int64,state.device())).eq(strongest).to_kind(state.kind()).reshape([1,48]);
            let zero_message=Tensor::zeros_like(&direction);
            let fixed_zero=self.apply_message(&state,&zero_message)?;
            let silent_thought=self.think(&state,0.137)?;
            let zero_error=(&fixed_zero-&state).abs().max().double_value(&[]);
            let thought_error=(silent_thought.narrow(1,120,360)-state.narrow(1,120,360)).abs().max().double_value(&[]);
            // Actual fixed-H parameters, constructed opposite perturbations only
            // to expose the small-message numerical order. No fabricated ACK.
            let legacy=Self{parameters:self.parameters.iter().map(|(name,t)|(name.clone(),t.shallow_clone())).collect(),residual_strength:self.residual_strength,operator_version:19};
            let relation=|x:&Tensor|x.narrow(1,120,360);
            let mut slopes=[0.;4];let mut approx=0.;let mut target=0.;
            for (j,eps) in [0.01f64,0.001].into_iter().enumerate(){
                let m=&direction*eps;
                let a=self.apply_message(&state,&m)?;let b=self.apply_message(&state,&(-&m))?;
                let l=legacy.apply_message(&state,&m)?;let r=legacy.apply_message(&state,&(-&m))?;
                slopes[2*j]=(&relation(&l)-&relation(&r)).norm().double_value(&[])/(2.*eps);
                slopes[2*j+1]=(&relation(&a)-&relation(&b)).norm().double_value(&[])/(2.*eps);
                if j==1{
                    // Independent first-order coefficient at tau=0.
                    let drive=state.narrow(1,480,d/8).reshape([1,d]);let read=self.query_read(&state,&drive);
                    let c=Tensor::cat(&[drive.shallow_clone(),read.q.shallow_clone(),drive,Tensor::ones([1,1],(state.kind(),state.device()))],1);
                    let k=linear(&c,self.p("query_w"),None).softplus();
                    let mut rows=Vec::new();
                    for (i,n) in [(0,40),(1,40),(2,10)]{let value=linear(&direction,&t.narrow(0,40*i,n),None)*k.narrow(1,i,1);rows.push(fold(&outer(&value,&read.units.select(1,i)),n/2));}
                    let derivative=Tensor::cat(&rows,1);target=derivative.norm().double_value(&[]);
                    approx=((relation(&a)-relation(&b))/(2.*eps)-&derivative).norm().double_value(&[]);
                }
            }
            let report=[zero_error,thought_error,slopes[0],slopes[1],slopes[2],slopes[3],approx/(1.+target)];
            if report.iter().any(|v|!v.is_finite())||zero_error!=0.||thought_error!=0.{return Err(format!("weak message identity/pure thought witness failed {report:?}"))}
            // Report rather than claim a nonzero direction for every possible
            // learned T or a universal epsilon accuracy in finite precision.
            println!("native V20 frozen weak receipt: eps=.01/.001 old/new directional slopes {:?}; analytic coefficient norm {target:.9e}, relative finite-epsilon deviation {:.9e}; zero/think relation unchanged",slopes,report[6]);
            Ok(report)
        })
    }
    pub fn verify_v17_physical_receipt(&self,h:&Tensor)->FieldResult<[f64;8]>{
        if self.operator_version!=17||h.size()[0]<1{return Err("physical receipt verification requires explicit v17".into())}
        use crate::physical::{PhysicalPacket,RawSource};
        let state=h.narrow(0,0,1).detach();let maxdiff=|a:&Tensor,b:&Tensor|(a-b).abs().max().double_value(&[]);
        let (working_error,message_error,prediction_error,support_difference,operator_difference,value_difference,m,n)=tch::no_grad(||->FieldResult<_>{
            let mut old=BTreeMap::new();let mut lifted=BTreeMap::new();
            for (name,t) in &self.parameters{if name=="tensor_eye_input"{
                let p=t.narrow(1,0,48);old.insert(name.clone(),p.shallow_clone());
                lifted.insert(name.clone(),Tensor::cat(&[p,zero(t,&[120,96,2,2,2])],1));
            }else{old.insert(name.clone(),t.shallow_clone());lifted.insert(name.clone(),t.shallow_clone());}}
            let old=Self::new_at(old,self.residual_strength,16)?;let lifted=Self::new_at(lifted,self.residual_strength,17)?;
            let codec=self.codec()?;let raw=RawSource::bytes((0..80).map(|i|((i*59+17)%256) as u8).collect());let p=PhysicalPacket::new_ended(codec.encode(&raw,73)?)?;
            let n=p.pair_count();if n<24{return Err("actual receipt fixture too short".into())}
            let phase_a=Tensor::full([1,24],0.37,(state.kind(),state.device()));let phase_b=Tensor::full([1,24],1.19,(state.kind(),state.device()));
            let a=p.acquire(5,0,0.1,Some(&phase_a),0.2)?;let b=p.acquire(5,0,0.1,Some(&phase_b),0.2)?;let c=p.acquire(5,1,0.1,Some(&phase_a),0.2)?;
            let oa=old.observation(&state,&state,&a,n,false)?;let na=lifted.observation(&state,&state,&a,n,false)?;
            let support=|m:&Measurement|m.pairs.valid.to_kind(state.kind()).sum(state.kind()).double_value(&[])/(1.+m.quantization_bound);
            let op=|m:&Measurement|{let phi=m.pairs.phase.as_ref().unwrap()*2.;Tensor::stack(&[phi.cos(),phi.sin()],1)};
            Ok((maxdiff(&oa.working,&na.working),maxdiff(&oa.message,&na.message),maxdiff(&oa.prediction,&na.prediction),(support(&c)-support(&a)).abs(),(&op(&a)-&op(&b)).norm().double_value(&[]),(&a.pairs.values-&b.pairs.values).norm().double_value(&[]),a,n))
        })?;
        let (support_grad,operator_grad)=tch::with_grad(||->FieldResult<(f64,f64)>{
            let w=self.p("tensor_eye_input").detach().set_requires_grad(true);let params=self.parameters.iter().map(|(k,v)|(k.clone(),if k=="tensor_eye_input"{w.shallow_clone()}else{v.detach()})).collect::<BTreeMap<_,_>>();
            let model=Self::new_at(params,self.residual_strength,17)?;let up=model.observation(&state,&state,&m,n,false)?;
            let probe=Tensor::arange(48,(state.kind(),state.device())).sin().reshape([1,48]);let objective=(&up.message*&probe).sum(state.kind());
            let g=Tensor::f_run_backward(&[&objective],&[&w],false,false).map_err(|e|e.to_string())?.remove(0);
            Ok((g.narrow(1,48,48).norm().double_value(&[]),g.narrow(1,96,48).norm().double_value(&[])))
        })?;
        let metrics=[working_error,message_error,prediction_error,support_difference,operator_difference,value_difference,support_grad,operator_grad];
        if metrics.iter().any(|v|!v.is_finite())||working_error>3e-5||message_error>3e-5||prediction_error>3e-5||support_difference<=0.||operator_difference<=0.||support_grad<=0.||operator_grad<=0.{return Err(format!("v17 frozen physical receipt failure: {metrics:?}"))}
        Ok(metrics)
    }
    /// Single frozen v16 verification: migration read extension, actual
    /// physical receipt equation and distinct real physical target gradients.
    /// No parameter update, no fabricated outcome, no ability claim.
    pub fn verify_v16_read_receipt(&self,h:&Tensor)->FieldResult<[f64;12]>{
        if self.operator_version!=16||h.size()[0]<1{return Err("read/receipt verification requires explicit v16".into())}
        use crate::physical::{PhysicalPacket,RawSource};
        let state=h.narrow(0,0,1).detach();
        let maxdiff=|a:&Tensor,b:&Tensor|(a-b).abs().max().double_value(&[]);
        // Zero-extension proof uses the same actual first-axis weights; no
        // saved historical checkpoint or current parameters are modified.
        let (migration_control,migration_predict,migration_motor,receipt_error,receipt_norm,zero_error,source_delta,target_delta,ha,hb,ta,tb)=tch::no_grad(||->FieldResult<_>{
            let mut old=BTreeMap::new();let mut lifted=BTreeMap::new();
            for (name,t) in &self.parameters{
                let cut=match name.as_str(){"tensor_feedback"=>Some((1,480)),"tensor_world_intent"=>Some((2,360)),"tensor_expression_effect"|"brain_risk"|"brain_motor"|"future_readout.weight"=>Some((1,360)),_=>None};
                if let Some((axis,base))=cut{
                    let prefix=t.narrow(axis,0,base);let mut tail=t.size();tail[axis as usize]-=base;
                    let plus=Tensor::cat(&[prefix.shallow_clone(),zero(t,&tail)],axis);
                    old.insert(name.clone(),prefix);lifted.insert(name.clone(),plus);
                }else{old.insert(name.clone(),t.shallow_clone());lifted.insert(name.clone(),t.shallow_clone());}
            }
            let old=Self::new_at(old,self.residual_strength,14)?;let lifted=Self::new_at(lifted,self.residual_strength,16)?;
            let (ow,og,op)=old.world_intent(&state);let (nw,ng,np)=lifted.world_intent(&state);
            let features=maxdiff(&old.features(&state),&lifted.features(&state)).max(maxdiff(&old.brain_features(&state),&lifted.brain_features(&state)));
            let (ot,od,_)=old.thought_control(&state,false);let (nt,nd,_)=lifted.thought_control(&state,false);
            if ot!=nt{return Err("zero-appended read migration changed frozen thought decision".into())}
            let control=features.max(maxdiff(&ow,&nw)).max(maxdiff(&og,&ng)).max(maxdiff(&op,&np))
                .max(maxdiff(&old.communicative_effect(&state),&lifted.communicative_effect(&state))).max(maxdiff(&old.risk_logit(&state,&state),&lifted.risk_logit(&state,&state))).max((od-nd).abs());
            let pos=Tensor::from_slice(&[0f64,1.,3.]).to_kind(state.kind()).to_device(state.device());
            let pred=maxdiff(&old.predict_observation(&state),&lifted.predict_observation(&state)).max(maxdiff(&old.forecast_physical_field(&state,&pos),&lifted.forecast_physical_field(&state,&pos)));
            let motor=maxdiff(&old.motor_signal_at_pair(&state,3,73)?,&lifted.motor_signal_at_pair(&state,3,73)?);
            let c=self.codec()?;let a=RawSource::bytes((0..80).map(|i|((i*59+17)%256) as u8).collect());let b=RawSource::bytes((0..80).map(|i|((i*37+91)%256) as u8).collect());
            let pa=PhysicalPacket::new_ended(c.encode(&a,0)?)?;let pb=PhysicalPacket::new_ended(c.encode(&b,0)?)?;
            if pa.pair_count()<24||pb.pair_count()<24{return Err("actual receipt fixture source too short".into())}
            let phase=Tensor::full([1,24],0.37,(state.kind(),state.device()));
            let ma=pa.acquire(11,12,0.,Some(&phase),0.2)?;let mb=pb.acquire(11,12,0.,Some(&phase),0.2)?;
            let oa=self.observation(&state,&state,&ma,pa.pair_count(),false)?;let ob=self.observation(&state,&state,&mb,pb.pair_count(),false)?;
            // Exactly one local frame in each acquired receipt: compare the
            // full actual h update against independent held-target formula.
            let h0=state.narrow(1,480,self.query_dimension()/8).reshape([1,self.query_dimension()]);
            let ext=Tensor::cat(&[oa.message.shallow_clone(),zero(&state,&[1,self.query_dimension()-48])],1);
            let drv=&h0+&ext;let q=self.query_read(&state,&drv).q;
            let phi=(linear(&drv,self.p("query_A"),None)+linear(&q,self.p("query_B"),None)+linear(&drv,self.p("query_C"),None)*linear(&q,self.p("query_D"),None)+self.p("query_a")).tanh();
            let span=sum_last(&oa.message.square()).sqrt();let alpha=-(-span).expm1();
            let base=&h0+alpha*(phi-&h0);let expected=&base+&ext;
            let actual=oa.working.narrow(1,480,self.query_dimension()/8).reshape([1,self.query_dimension()]);
            let err=maxdiff(&actual,&expected);let residual=(&actual-&base).norm().double_value(&[]);
            let zero_state=self.apply_message(&state,&zero(&state,&[1,48]))?;
            let zeroerr=maxdiff(&state,&zero_state);
            let diff=(&oa.working.narrow(1,480,self.query_dimension()/8)-&ob.working.narrow(1,480,self.query_dimension()/8)).norm().double_value(&[]);
            let target_a=ma.pairs.values.reshape([1,48]).detach();let target_b=mb.pairs.values.reshape([1,48]).detach();let td=(&target_a-&target_b).norm().double_value(&[]);
            Ok((control,pred,motor,err,residual,zeroerr,diff,td,oa.working.detach(),ob.working.detach(),target_a,target_b))
        })?;
        let (ga,gb,gd,motor_delta)=tch::with_grad(||->FieldResult<(f64,f64,f64,f64)>{
            // Same frozen actual expanded brain_motor values; independent
            // variable only to inspect derivatives, never mutate moments.
            let w=self.p("brain_motor").detach().set_requires_grad(true);
            let raw_w=w.reshape([96,self.brain_read_positions()*8]).narrow(0,48,48);let bias=self.p("brain_motor_bias").narrow(0,48,48);
            let a=self.read_view(&ha).narrow(1,120,self.brain_read_positions()).detach().reshape([1,-1]);
            let b=self.read_view(&hb).narrow(1,120,self.brain_read_positions()).detach().reshape([1,-1]);
            let ya=linear(&a,&raw_w,Some(&bias)).tanh();let yb=linear(&b,&raw_w,Some(&bias)).tanh();
            let la=(&ya-&ta).square().mean(state.kind());let lb=(&yb-&tb).square().mean(state.kind());
            let ga=Tensor::f_run_backward(&[&la],&[&w],true,false).map_err(|e|e.to_string())?.remove(0).narrow(1,360,164);
            let gb=Tensor::f_run_backward(&[&lb],&[&w],false,false).map_err(|e|e.to_string())?.remove(0).narrow(1,360,164);
            Ok((ga.norm().double_value(&[]),gb.norm().double_value(&[]),(&ga-&gb).norm().double_value(&[]),(&ya-&yb).norm().double_value(&[])))
        })?;
        let metrics=[migration_control,migration_predict,migration_motor,receipt_error,receipt_norm,zero_error,source_delta,target_delta,ga,gb,gd,motor_delta];
        if metrics.iter().any(|v|!v.is_finite())||migration_control>5e-5||migration_predict>5e-5||migration_motor>5e-5||receipt_error>5e-5||zero_error!=0.||receipt_norm<=0.||source_delta<=0.||target_delta<=0.||ga<=0.||gb<=0.||gd<=0.{
            return Err(format!("v16 frozen read/receipt mechanism failed: {metrics:?}"))
        }
        Ok(metrics)
    }
    /// Lightweight frozen v14 transport/time fixture, not training, not
    /// evidence of semantic generalization. Return maximum absolute errors:
    /// physical projection, observation state, delivered message, motor
    /// prefix, zero-time state, pure-thought relations, held-target formula;
    /// then positive-time change norm, autodiff duration, analytic duration.
    pub fn verify_local_transport_time(&self,h:&Tensor)->FieldResult<[f64;10]>{
        if self.operator_version<14||h.size()[0]<1{return Err("local transport verification requires v14+ frozen state".into())}
        use crate::physical::{PhysicalBlock,PhysicalPacket,RawSource};
        let state=h.narrow(0,0,1).detach();
        let maxdiff=|a:&Tensor,b:&Tensor|(a-b).abs().max().double_value(&[]);
        let (physical_error,working_error,message_error,motor_error)=tch::no_grad(||->FieldResult<(f64,f64,f64,f64)>{
            // Real encoding once: relocate only the acquired physical block
            // address. Equal constant actual optical angle makes every
            // selected physical projection identical at both addresses.
            let codec=self.codec()?;
            let raw=RawSource::bytes((0..80).map(|i|((i*59+17)%256) as u8).collect());
            let a=codec.encode(&raw,0)?;
            let b=PhysicalBlock::new(a.carrier.detach().copy(),a.format.clone(),a.nbits,73,a.version)?;
            let p=PhysicalPacket::new_ended(a)?;let q=PhysicalPacket::new_ended(b)?;let n=p.pair_count();
            let phase=Tensor::full([1,24],0.37,(state.kind(),state.device()));
            let m=p.acquire(n/2,n,0.01,Some(&phase),0.42)?;
            let k=q.acquire(n/2,n,0.01,Some(&phase),0.42)?;
            let pe=maxdiff(&m.pairs.values,&k.pairs.values);
            let oa=self.observation(&state,&state,&m,n,false)?;let ob=self.observation(&state,&state,&k,n,false)?;
            let he=maxdiff(&oa.working,&ob.working);let me=maxdiff(&oa.message,&ob.message);
            let slots=3;let x=self.motor_signal_at_pair(&state,slots,0)?.squeeze_dim(0);let y=self.motor_signal_at_pair(&state,slots,73)?.squeeze_dim(0);
            let pad=2*(73%24);let cap=slots*48-pad;
            let prefix=|z:&Tensor,head:i64,first:usize|z.narrow(1,head,48).flatten(0,-1).narrow(0,first as i64,cap as i64);
            let we=maxdiff(&prefix(&x,0,0),&prefix(&y,0,pad)).max(maxdiff(&prefix(&x,48,0),&prefix(&y,48,pad)));
            Ok((pe,he,me,we))
        })?;
        let ext=zero(&state,&[1,48]);let old=state.narrow(1,480,self.query_dimension()/8).reshape([1,self.query_dimension()]);
        let read=self.query_read(&state,&old);let q=&read.q;
        let phi=(linear(&old,self.p("query_A"),None)+linear(q,self.p("query_B"),None)+linear(&old,self.p("query_C"),None)*linear(q,self.p("query_D"),None)+self.p("query_a")).tanh();
        let delta=(&phi-&old).detach();let delta_norm=delta.norm().double_value(&[]);
        if !delta_norm.is_finite()||delta_norm<=0.{return Err("actual frozen duration fixture has zero target displacement".into())}
        let epsilon=0.01f64;
        let (ze,re,fe,change,actual)=tch::with_grad(||->FieldResult<(f64,f64,f64,f64,f64)>{
            let z=self.query_event(&state,&ext,&zero(&state,&[]),false)?;
            let span=Tensor::full([],epsilon,(state.kind(),state.device())).set_requires_grad(true);
            let next=self.query_event(&state,&ext,&span,false)?;
            let nexth=next.narrow(1,480,self.query_dimension()/8).reshape([1,self.query_dimension()]);
            let expected=&old+(-(-epsilon).exp_m1())*&delta;
            let probe=&delta/delta_norm;
            let loss=((&nexth-&old)*probe).sum(state.kind());
            let derivative=Tensor::f_run_backward(&[&loss],&[&span],false,false).map_err(|e|e.to_string())?.remove(0).double_value(&[]);
            Ok((maxdiff(&z,&state),maxdiff(&next.narrow(1,0,480),&state.narrow(1,0,480)),maxdiff(&nexth,&expected),(&nexth-&old).norm().double_value(&[]),derivative))
        })?;
        let analytic=(-epsilon).exp()*delta_norm;
        let metrics=[physical_error,working_error,message_error,motor_error,ze,re,fe,change,actual,analytic];
        if metrics.iter().any(|x|!x.is_finite())||ze!=0.||re!=0.||change<=0.||actual<=0.||analytic<=0.||(actual-analytic).abs()>2e-5*(1.+analytic.abs())||physical_error>2e-6||working_error>2e-5||message_error>2e-5||motor_error>2e-5||fe>2e-5{
            return Err(format!("v14 frozen local transport/time fixture failed: {metrics:?}"))
        }
        Ok(metrics)
    }
    #[cfg(test)]
    pub(crate) fn audit_fused_native(&self,h:&Tensor,external:&Tensor)->FieldResult<(f64,f64,f64,f64,f64)>{
        // Reference is the prior exact primitive algebra, on these same
        // actual acquired states and same parameter storage, not another model.
        let n=h.size()[0];let drive=h.narrow(1,480,self.query_dimension()/8).reshape([n,self.query_dimension()]);
        let old_view=|field:&Tensor,drive:&Tensor|{
            let mut r=Vec::new();for(i,start,rows)in[(0,120,20),(1,280,20),(2,440,5)]{
                let raw=linear(drive,&self.p("query_K").get(i),Some(&self.p("query_k").get(i)));let b=unit(&raw);let x=unfold(&field.narrow(1,start,rows*8),rows);let q=local_query(&mv(&x,&b));r.push(fold(&outer(&q,&b),rows));}
            Tensor::cat(&[field.narrow(1,0,120),r.remove(0),r.remove(0),r.remove(0)],1)
        };
        let oldv=old_view(h,&drive);let newv=self.read_view(h);let view_error=(&oldv-&newv).abs().max().double_value(&[]);
        let ext=Tensor::cat(&[external.shallow_clone(),zero(h,&[n,self.query_dimension()-48])],1);let d=&drive+ext;
        let mut old_axes=Vec::new();let mut old_reads=Vec::new();for(i,start,rows)in[(0,120,20),(1,280,20),(2,440,5)]{
            let raw=linear(&d,&self.p("query_K").get(i),Some(&self.p("query_k").get(i)));let x=unfold(&h.narrow(1,start,rows*8),rows);old_reads.push(local_query(&mv(&x,&unit(&raw))));old_axes.push(raw);}
        let q=Tensor::cat(&old_reads,1);let next=(linear(&d,self.p("query_A"),None)+linear(&q,self.p("query_B"),None)+linear(&d,self.p("query_C"),None)*linear(&q,self.p("query_D"),None)+self.p("query_a")).tanh();
        let ctx=Tensor::cat(&[d,q,next.shallow_clone(),Tensor::ones([n,1],(h.kind(),h.device()))],1);let span=Tensor::full([n,1],0.21,(h.kind(),h.device()));let rates=linear(&ctx,self.p("query_w"),None).softplus()*&span;
        let mut old_blocks=Vec::new();for(i,start,rows,name)in[(0,120,20,"query_V1"),(1,280,20,"query_V2"),(2,440,5,"query_V3")]{
            let x=unfold(&h.narrow(1,start,rows*8),rows);let u=linear(&ctx,self.p(name),None);old_blocks.push(fold(&free_write_math(&x,&old_axes[i],&u,&rates.narrow(1,i as i64,1)),rows));}
        let old_state=Tensor::cat(&[h.narrow(1,0,120),old_blocks.remove(0),old_blocks.remove(0),old_blocks.remove(0),next.reshape([n,self.query_dimension()/8,2,2,2])],1);
        let new_state=self.query_event(h,external,&span,true)?;let state_error=(&new_state-&old_state).abs().max().double_value(&[]);
        let offsets=(0..n as usize).map(|i|i+3).collect::<Vec<_>>();
        let old_motor=||{
            let x=old_view(h,&drive).narrow(1,120,360).reshape([n,1440,2]);let w=self.p("brain_motor").reshape([96,1440,2]);let j=Tensor::arange(1440,(h.kind(),h.device()));let freq=(-j*(1024f64.ln()/1439.)).exp()*std::f64::consts::PI;
            let off=Tensor::from_slice(&offsets.iter().map(|&x|x as f64).collect::<Vec<_>>()).to_kind(h.kind()).to_device(h.device()).reshape([n,1]);let phase=(Tensor::arange(2,(h.kind(),h.device())).unsqueeze(0)+off).unsqueeze(-1)*freq;
            let p=x.select(-1,0).unsqueeze(-1)*w.select(-1,0).transpose(0,1)+x.select(-1,1).unsqueeze(-1)*w.select(-1,1).transpose(0,1);
            let q=x.select(-1,0).unsqueeze(-1)*w.select(-1,1).transpose(0,1)-x.select(-1,1).unsqueeze(-1)*w.select(-1,0).transpose(0,1);
            phase.cos().bmm(&p)+phase.sin().bmm(&q)+self.p("brain_motor_bias")
        };
        let a=old_motor();let b=self.motor_signal_batch(h,2,&offsets)?;let motor_error=(&a-&b).abs().max().double_value(&[]);
        let params=[self.p("brain_motor"),self.p("query_K"),self.p("query_A")];let old_loss=a.square().mean(a.kind())+old_state.square().mean(old_state.kind());let new_loss=b.square().mean(b.kind())+new_state.square().mean(new_state.kind());
        let go=Tensor::f_run_backward(&[&old_loss],&params,true,false).map_err(|e|e.to_string())?;let gn=Tensor::f_run_backward(&[&new_loss],&params,false,false).map_err(|e|e.to_string())?;
        let gradient=go.iter().zip(&gn).map(|(x,y)|(x-y).abs().max().double_value(&[])/(1.+x.abs().max().double_value(&[]))).fold(0f64,f64::max);
        let speed=tch::no_grad(||->FieldResult<f64>{tch::Cuda::synchronize(0);let t=std::time::Instant::now();for _ in 0..8{let _=old_motor();}tch::Cuda::synchronize(0);let a=t.elapsed().as_secs_f64();let t=std::time::Instant::now();for _ in 0..8{let _=self.motor_signal_batch(h,2,&offsets)?;}tch::Cuda::synchronize(0);Ok(a/t.elapsed().as_secs_f64())})?;
        Ok((view_error,state_error,motor_error,gradient,speed))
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
        let i=m.intent(&h).unwrap();let d=Drive{wave:Tensor::zeros([4],(Kind::Float,Device::Cpu)),length:4,ended:true,nbits:8,logp:Tensor::zeros([],(Kind::Float,Device::Cpu)),pair_offset:0,raw:None,noise:None,slots:1,behavior_mean:None,behavior_scale:None,behavior_discrete:None,refinement:Vec::new()};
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


#[cfg(test)]
mod interval_surprisal_checks {
    use super::*;
    #[test]
    fn true_interval_surprisal_near_noise_floor_and_sign(){
        let mu=Tensor::from_slice(&[0f64,-2.,2.]);
        let lo=Tensor::full([3],-0.2,(Kind::Double,tch::Device::Cpu));let hi=Tensor::full([3],0.2,(Kind::Double,tch::Device::Cpu));
        let eta=Tensor::full([3],-20.,(Kind::Double,tch::Device::Cpu));let sigma=eta.softplus()+1e-4;
        let (ell,psi)=interval_log_surprisal(&mu,&lo,&hi,&sigma);
        let (gm,hm,ge,he)=interval_risk_differentials(&mu,&lo,&hi,&sigma,&eta,false);
        assert!([&ell,&psi,&gm,&hm,&ge,&he].iter().all(|x|finite(x)));
        assert!(scalar(&psi.get(0))<1e-12&&scalar(&psi.get(1))>0.&&scalar(&psi.get(2))>0.);
        assert!(scalar(&gm.get(1))<0.&&scalar(&gm.get(2))>0.);
        // Genuine task likelihood wants greater variance when the mean is
        // far outside; it is not an artificial always-shrink noise reward.
        assert!(scalar(&ge.get(1))<0.&&scalar(&ge.get(2))<0.);
        assert!(boolean(&hm.ge(0.).all())&&boolean(&he.ge(0.).all()));
        for i in 0..3{
            let (a,b)=interval_log_surprisal(&mu.get(i),&lo.get(i),&hi.get(i),&sigma.get(i));
            assert!((scalar(&a)-scalar(&ell.get(i))).abs()<1e-8);
            assert!((scalar(&b)-scalar(&psi.get(i))).abs()<1e-10);
        }
        let eta=Tensor::from(-2f64);let sigma=eta.softplus()+1e-4;
        let (_,_,g,_)=interval_risk_differentials(&mu.get(0),&lo.get(0),&hi.get(0),&sigma,&eta,false);
        assert!(scalar(&g)>0.);
    }
    #[test]
    fn true_interval_analytic_gradients_match_autodiff(){
        let mu=Tensor::from_slice(&[-0.6f64,0.,0.8]).set_requires_grad(true);
        let eta=Tensor::from_slice(&[-2f64,-1.,-3.]).set_requires_grad(true);
        let lo=Tensor::full([3],-0.2,(Kind::Double,tch::Device::Cpu));let hi=Tensor::full([3],0.2,(Kind::Double,tch::Device::Cpu));
        let sigma=eta.softplus()+1e-4;
        let (_,psi)=interval_log_surprisal(&mu,&lo,&hi,&sigma);
        let (gm,hm,ge,he)=interval_risk_differentials(&mu,&lo,&hi,&sigma,&eta,false);
        let grad=Tensor::run_backward(&[psi.sum(Kind::Double)],&[&mu,&eta],false,false);
        assert!([&gm,&hm,&ge,&he].iter().all(|x|finite(x)));
        assert!(scalar(&(&gm-&grad[0]).abs().max())<1e-9);
        assert!(scalar(&(&ge-&grad[1]).abs().max())<1e-9);
    }
    #[test]
    fn acquired_subset_union_is_restriction_monotone(){
        // Isolate only the identical physical actuator law; no model
        // forward state, training or external action is simulated here.
        let mut parameters=BTreeMap::new();
        parameters.insert("motor_scale_anchor".into(),Tensor::from(0.2f64));
        parameters.insert("motor_logscale".into(),Tensor::from(0f64).set_requires_grad(true));
        let model=Model{parameters,residual_strength:0.,operator_version:18};
        let signal=Tensor::zeros([1,1,96],(Kind::Double,tch::Device::Cpu)).set_requires_grad(true);
        let t=Tensor::from_slice(&[-0.5f64,0.2,0.5,0.2]).reshape([2,2]);
        let u=t.narrow(0,0,1);
        let row=model.acquired_subset_terms_batch(&[&signal,&signal],&[0,0],&[vec![0],vec![0]],&[vec![2],vec![1]],&[t.shallow_clone(),u.shallow_clone()],&[0.1,0.1]).unwrap();
        let ((wide,n),(risk_wide,m))=&row[0];let ((narrow,_),(risk_narrow,_))=&row[1];
        assert_eq!((*n,*m),(2.,2.));
        assert!(scalar(wide)<scalar(narrow)&&scalar(risk_wide)<scalar(risk_narrow));
        let old=model.certified_wire_logmass(&signal,0,&[0],&u,0.1).unwrap().0;
        assert!((scalar(narrow)-scalar(&old)).abs()<1e-12);
        assert!((scalar(risk_narrow)-2.*(scalar(narrow)/2.).ln_1p()).abs()<1e-12);
        let g=Tensor::run_backward(&[risk_wide+risk_narrow],&[&signal,model.p("motor_logscale")],false,false);
        assert!(g.iter().all(finite));
        let overlap=Tensor::from_slice(&[-0.5f64,0.2,-0.45,0.2]).reshape([2,2]);
        assert!(model.acquired_subset_terms_batch(&[&signal],&[0],&[vec![0]],&[vec![2]],&[overlap],&[0.1]).is_err());
    }
    #[test]
    fn native19_command_receipt_and_factored_phase_scale(){
        let dev=tch::Device::Cpu;let opts=(Kind::Float,dev);
        let mut parameters=BTreeMap::new();
        for (name,shape) in [
            ("query_K",vec![3,32,1312]),("query_k",vec![3,32]),
            ("tensor_feedback",vec![16,644,2,2,2]),("feedback_gate.weight",vec![48,16]),("feedback_gate.bias",vec![48]),
            ("tensor_eye_command",vec![120,54,2,2,2]),
            ("observation_phase_dispersion.weight",vec![2,19]),("observation_phase_dispersion.bias",vec![2])
        ]{parameters.insert(name.into(),Tensor::zeros(shape,opts).set_requires_grad(true));}
        parameters.insert("tensor_eye_output".into(),Tensor::ones([48,120,2,2,2],opts));
        let mut model=Model{parameters,residual_strength:0.,operator_version:19};
        let h=Tensor::zeros([1,644,2,2,2],opts);
        let control=Control{mode:0,center:0,radius:1,precision:0.2,duration:0.3,phase:Tensor::zeros([1,24],opts),logp:Tensor::zeros([],opts),mode_logits:Tensor::zeros([3],opts),latent:None};
        let open=model.sensor_command_coordinates(&h,&control,4,true).unwrap();
        let close=model.sensor_command_coordinates(&h,&control,4,false).unwrap();
        assert_eq!(open.size(),[1,54]);assert!(close.equal(&(-&open)));assert_eq!(scalar(&open.get(0).get(3)),0.5);
        let out=model.sensor_command_batch(&h,&open).unwrap();assert!(out.equal(&h));
        let g=Tensor::run_backward(&[out.narrow(1,480,6).sum(Kind::Float)],&[model.p("tensor_eye_command")],false,false).remove(0);
        assert!(finite(&g)&&scalar(&g.abs().sum(Kind::Float))>0.);
        let coord=Tensor::cat(&[Tensor::ones([1,1],opts),Tensor::zeros([1,53],opts)],1);
        model.parameters.insert("tensor_eye_command".into(),Tensor::ones([120,54,2,2,2],opts).set_requires_grad(true));
        let q=model.sensor_command_batch(&h,&coord).unwrap();
        assert!(q.narrow(1,120,360).equal(&h.narrow(1,120,360)));
        assert_eq!(scalar(&q.get(0).get(480).reshape([-1]).get(0)),480.);
        assert!(model.sensor_command_batch(&q,&(-&coord)).unwrap().equal(&h));
        let step=Tensor::from_slice(&[0.01f32,0.2]).reshape([2,1]);let f=Tensor::ones([2,19],opts);
        let sigma=model.optical_phase_scale(&step,&f).unwrap();
        assert!(sigma.equal(&(&step+1e-3)));
        let gg=Tensor::run_backward(&[sigma.sum(Kind::Float)],&[model.p("observation_phase_dispersion.bias")],false,false).remove(0);
        assert!(finite(&gg)&&scalar(&gg.abs().min())>0.);
        model.parameters.insert("observation_phase_dispersion.bias".into(),Tensor::from_slice(&[-1f32,0.]).set_requires_grad(true));
        let independent=model.optical_phase_scale(&step,&f).unwrap();
        assert!(scalar(&(&independent-1.).abs().max())<2e-7);
    }
    #[test]
    fn anchored_log_coordinate_preserves_scale_and_true_gradient(){
        let anchor=Tensor::from(0.173f32);let z=Tensor::from(0f32).set_requires_grad(true);
        let sigma=(anchor.to_kind(Kind::Double)*z.to_kind(Kind::Double).exp()).to_kind(Kind::Float);
        assert!(sigma.equal(&anchor));
        let mu=Tensor::from_slice(&[-0.6f64,0.,0.8]);let lo=Tensor::full([3],-0.2,(Kind::Double,tch::Device::Cpu));let hi=Tensor::full([3],0.2,(Kind::Double,tch::Device::Cpu));
        let (_,psi)=interval_log_surprisal(&mu,&lo,&hi,&sigma);
        let (_,_,g,_)=interval_risk_differentials(&mu,&lo,&hi,&sigma,&z,true);
        let actual=Tensor::run_backward(&[psi.sum(Kind::Double)],&[&z],false,false).remove(0);
        assert!((scalar(&g.sum(Kind::Double))-scalar(&actual)).abs()<1e-5);
        // A positive representable smaller scale is allowed, below the
        // historical floor. There is no min/max clip in log coordinates.
        let z=Tensor::from(-10f32);let low=(anchor.to_kind(Kind::Double)*z.to_kind(Kind::Double).exp()).to_kind(Kind::Float);
        assert!(scalar(&low)>0.&&scalar(&low)<1e-4);
    }
}
#[cfg(test)]
mod replay_density_precision_checks {
    use super::*;
    #[test]
    fn raw_replay_widens_before_square_and_reduces_in_double(){
        let mu=Tensor::from_slice(&[1e20f32,0.4,-0.2]);let sigma=Tensor::from(1e-12f32);let raw=Tensor::from_slice(&[-1e20f32,0.3,-0.1]);
        let terms=replay_normal_elements(&mu,&sigma,&raw);let total=replay_normal_logp(&mu,&sigma,&raw);
        assert_eq!(terms.kind(),Kind::Double);assert!(finite(&terms)&&finite(&total));
        assert!(scalar(&terms.get(0))< -1e60);
        let scalar_total=(0..3).map(|i|scalar(&replay_normal_logp(&mu.get(i),&sigma,&raw.get(i)))).sum::<f64>();
        assert!((scalar(&total)-scalar_total).abs()/(1.+scalar_total.abs())<1e-14);
        let logits=Tensor::from_slice(&[100f32,-80.,0.2]);let chosen=Tensor::from_slice(&[1i64,0,1]).ne(0);
        let b=replay_bernoulli_elements(&logits,&chosen);assert_eq!(b.kind(),Kind::Double);
        for i in 0..3{assert!((scalar(&b.get(i))-scalar(&replay_bernoulli_logp(&logits.get(i),i!=1))).abs()<1e-12);}
        let c=replay_categorical_logp(&logits,1);assert_eq!(c.kind(),Kind::Double);assert!(finite(&c));
    }
}