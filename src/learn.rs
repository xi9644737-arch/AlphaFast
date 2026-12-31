//! One causally-scored, transactional optimizer for the shared native field.
//! Historical covariance coordinates are preserved; no token target, future
//! target before its event, or fabricated inactive branch enters this path.
use std::collections::{BTreeMap, BTreeSet};
use crate::checkpoint::{Moment, OptimizerState};
use tch::{no_grad, Kind, Tensor};

type R<T> = Result<T, String>;
const CHART: [&str;4] = ["code","rec.weight","sensor.weight","visual_residual"];
const VERSION: &str = "physical_codec.version_counter";
pub const NATIVE_GEOMETRY_VERSION:u64=8;
pub const NATIVE_COORDINATE_SYSTEM:&str="native_relation_event_direct_v2";
/// Kept as exact archival tensors in the 68-value checkpoint schema. None
/// participates in the current native model; never compensate or optimize them.
pub const DORMANT_PARAMETERS:[&str;7]=["code","sensor.weight","visual_residual","read_norm.weight","read_norm.bias","action_delta","extra_language.weight"];
const LEGACY_SPLIT_MOMENTS:[&str;2]=["readout_W","input_O"];
fn live_native(params:&BTreeMap<String,Tensor>)->bool{
    ["tensor_feedback","tensor_eye_input","tensor_target","tensor_world_intent"].iter().all(|name|params.contains_key(*name))
}
/// Explicit one-time reset list. Same underlying relation F, rec/condition,
/// basis and rate operators retain their compatible effective covariances.
const REVISED_MOMENTS:[&str;24]=[
    // Three-mode + actual complete physical choice instead of pseudo Q / only-mode exploration.
    "observation_action.weight","observation_action.bias","gaze_center.weight","gaze_center.bias","gaze_brain_mix",
    // Position/external clock metadata and transfer/risk objectives now score actual events.
    // The eye tensor maps, decay, physical moment map, and angular velocity
    // retain precisely their physical-coordinate meanings and moments.
    "position_effect.weight",
    "feedback_gate.weight","feedback_gate.bias","future_readout.weight","future_readout.bias",
    // Persistence no longer suppresses independently selected internal time.
    "brain_write.weight","brain_write.bias","brain_continue.weight","brain_continue.bias","brain_duration.weight","brain_duration.bias",
    // Actual natural/intervened horizon and own/other goal; actual physical output event, not implied whole-answer/next-unit result.
    "intent_drive.weight","brain_risk","brain_risk_bias","tensor_world_intent","world_intent_bias",
    "tensor_expression_effect","expression_effect_bias","brain_motor",
];
const REVISED_PORT_MOMENTS:[&str;5]=["brain_motor_bias","motor_logscale","motor_return.weight","physical_codec.eta_c","physical_codec.eta_amplitude"];
#[derive(Clone,Debug)]
pub struct MigrationAudit {pub previous_geometry:u64,pub current_geometry:u64,pub steps:u64,pub dormant_parameters:Vec<String>,pub archived_dormant_moments:Vec<String>,pub reset_changed_moments:Vec<String>,pub retained_moments:Vec<String>}
/// Migrate a *loaded copy* of the exact v6 original. No file mutation, no
/// model warm-up/training. A v7 checkpoint retains subsequently learned
/// active moments on reload. Dormant values are preserved bit-exact; only
/// requires_grad flags change in the new live checkpoint, not the raw import.
pub fn migrate_native_v7(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{
    if !live_native(params){return Err("native migration requires complete high-order field".into());}
    if DORMANT_PARAMETERS.iter().any(|name|!params.contains_key(*name)){return Err("missing archived historical parameter".into());}
    let previous=optimizer.native_geometry_version;
    match previous {
        6 if optimizer.coordinate_system=="multimode_effective_gradient_v1"=>{},
        7 if optimizer.coordinate_system==NATIVE_COORDINATE_SYSTEM=>{},
        _=>return Err("unsupported native optimizer geometry/coordinate system".into()),
    }
    let stale=|name:&str|DORMANT_PARAMETERS.contains(&name)||LEGACY_SPLIT_MOMENTS.contains(&name);
    if previous==7 && (optimizer.moments.keys().any(|k|stale(k))||DORMANT_PARAMETERS.iter().any(|k|params[*k].requires_grad())){
        return Err("geometry v7 checkpoint still has live historical coordinates".into());
    }
    let mut dormant_moments=vec![];let mut changed=vec![];
    if previous==6 {
        let keys:Vec<_>=optimizer.moments.keys().cloned().collect();
        for n in keys{
            if stale(&n){optimizer.moments.remove(&n);dormant_moments.push(n);}
            else if REVISED_MOMENTS.contains(&n.as_str())||REVISED_PORT_MOMENTS.contains(&n.as_str()) {optimizer.moments.remove(&n);changed.push(n);}
        }
        for name in DORMANT_PARAMETERS {let frozen=params[name].detach();params.insert(name.into(),frozen);}
        optimizer.coordinate_system=NATIVE_COORDINATE_SYSTEM.into();optimizer.native_geometry_version=7;
    }
    Ok(MigrationAudit{previous_geometry:previous,current_geometry:optimizer.native_geometry_version,steps:optimizer.steps,dormant_parameters:DORMANT_PARAMETERS.iter().map(|x|(*x).into()).collect(),archived_dormant_moments:dormant_moments,reset_changed_moments:changed,retained_moments:optimizer.moments.keys().cloned().collect()})
}

/// Only coordinates whose physical role or actual decision density changed
/// from the v7 runtime. Keep identical native F and all remaining moments.
pub const REVISED_V8_MOMENTS:[&str;10]=[
    "eye_decay.weight","eye_decay.bias", // actual acquired sample mass, not virtual seconds
    "observation_action.weight","observation_action.bias","gaze_center.weight","gaze_center.bias", // raw shared actual categorical distribution / context causal metadata
    "brain_continue.weight","brain_continue.bias", // genuine learned terminal signal, independent of speaking
    "brain_motor","brain_motor_bias", // separately supervised actual physical continuation boundary
];
/// One-time v7->8 role migration, also allows exact historical v6 import via
/// the explicit v7 migration. Chart remains the same direct native coordinates;
/// only revised event objectives reset their obsolete moment blocks. Parameter
/// values, old checkpoint bytes, per-block times of retained moments and global
/// steps are never changed. A later v8 reload must not reset newly learned rows.
pub fn migrate_native_v8(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{
    let prior=optimizer.native_geometry_version;
    let mut audit=if prior==6||prior==7 {migrate_native_v7(params,optimizer)?}else if prior==8 {
        if optimizer.coordinate_system!=NATIVE_COORDINATE_SYSTEM||!live_native(params)||DORMANT_PARAMETERS.iter().any(|n|params.get(*n).map(|t|t.requires_grad()).unwrap_or(true))||optimizer.moments.keys().any(|n|DORMANT_PARAMETERS.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str())) {return Err("invalid direct native geometry8 continuation".into());}
        MigrationAudit{previous_geometry:8,current_geometry:8,steps:optimizer.steps,dormant_parameters:DORMANT_PARAMETERS.iter().map(|x|(*x).into()).collect(),archived_dormant_moments:vec![],reset_changed_moments:vec![],retained_moments:optimizer.moments.keys().cloned().collect()}
    }else{return Err("unsupported native geometry version".into())};
    if prior<8 {
        for n in REVISED_V8_MOMENTS{if optimizer.moments.remove(n).is_some(){audit.reset_changed_moments.push(n.into());}}
        audit.reset_changed_moments.sort();audit.reset_changed_moments.dedup();optimizer.native_geometry_version=8;audit.current_geometry=8;audit.retained_moments=optimizer.moments.keys().cloned().collect();
    }Ok(audit)
}
/// Log-density of exactly the sampled full physical decision. A deterministic
/// component contributes no policy gradient; no alternate-policy probability.
pub struct DecisionCredit { pub decision_id:u64, pub event_seq:u64, pub log_prob:Tensor }
/// Must be supplied by the actual post-action environment event, not a forecast.
pub struct OutcomeReceipt { pub decision_id:u64, pub event_seq:u64, pub actual_loss:f64 }
fn causal(decision_id:u64, seq:u64, outcome:&OutcomeReceipt)->R<()> {
    if decision_id != outcome.decision_id || outcome.event_seq <= seq || !outcome.actual_loss.is_finite() {
        return Err("outcome has not causally occurred for this decision".into());
    } Ok(())
}
/// Loss convention: positive actual loss relative to a past-only baseline lowers
/// the probability of the actual chosen action. Detach numerical reward/baseline.
pub fn causal_score_loss(credit:&DecisionCredit, outcome:&OutcomeReceipt, baseline:f64)->R<Tensor> {
    causal(credit.decision_id,credit.event_seq,outcome)?;
    if !baseline.is_finite() || credit.log_prob.numel()!=1 || !finite(&credit.log_prob) {return Err("invalid actual decision density or pre-decision baseline".into());}
    Ok(&credit.log_prob * (outcome.actual_loss-baseline))
}
/// A baseline already fixed before the first action sampling. It can be a
/// prediction made from the actual past or a previously measured conditional
/// estimate. `known_at_seq` must precede the action, not its feedback.
#[derive(Clone,Copy,Debug)]
pub struct PastBaseline { pub known_at_seq:u64,pub value:f64 }
/// One whole independently executed trajectory, not one of its many sampled
/// sub-decisions. `condition_id` is a matching *actual* initial condition and
/// physical scene id; same topic, text length or arbitrary task class is NOT
/// evidence of an independent matched comparison. It must be supplied by the
/// actual environment/replay owner, never derived from hidden correct answers.
#[derive(Clone,Copy,Debug)]
pub struct PolicyTrial {pub trial_id:u64,pub condition_id:u64,pub first_decision_seq:u64,pub outcome_seq:u64,pub actual_loss:f64,pub past_baseline:Option<PastBaseline>}
/// Fixed actual advantages, detached from the candidate parameter replay. If
/// n>=2 independent trajectories share a genuinely matching condition, use
/// leave-one-out b_i = sum_{j!=i} L_j/(n-1). Identical observed losses give
/// exactly zero (including all failures) without claiming the whole policy
/// support is known. A singleton may have informative credit against a real
/// pre-action baseline. Otherwise its task-policy gradient is unidentified:
/// None, not a false zero-loss label and not an assumed b=0. Actual risk and
/// conditional physical losses remain legitimate even when this is None.
pub fn policy_advantages(trials:&[PolicyTrial])->R<Vec<Option<f64>>>{
    let mut ids=BTreeSet::new();let mut conditions:BTreeMap<u64,Vec<usize>>=BTreeMap::new();
    for (i,t) in trials.iter().enumerate(){
        if !ids.insert(t.trial_id)||!t.actual_loss.is_finite()||t.outcome_seq<=t.first_decision_seq{return Err("need distinct actual trial and causally later result".into());}
        if let Some(b)=t.past_baseline {if !b.value.is_finite()||b.known_at_seq>=t.first_decision_seq{return Err("baseline must be fixed from the past before sampling".into());}}
        conditions.entry(t.condition_id).or_default().push(i);
    }
    let mut result=vec![None;trials.len()];
    for indices in conditions.values(){
        if indices.len()>=2 {
            // Avoid cancellation and preserve exact zero for equal result
            // support. Each trial gets equal weight irrespective of how many
            // physical controls the actual trajectory happened to contain.
            let same=indices.iter().all(|&i|trials[i].actual_loss==trials[indices[0]].actual_loss);
            for &i in indices{
                result[i]=Some(if same{0.}else{let total=indices.iter().filter(|&&j|j!=i).map(|&j|trials[i].actual_loss-trials[j].actual_loss).sum::<f64>();total/((indices.len()-1) as f64)});
            }
        }else{let i=indices[0];result[i]=trials[i].past_baseline.map(|b|trials[i].actual_loss-b.value);}
    }
    if result.iter().flatten().any(|x|!x.is_finite()){return Err("invalid detached actual credit".into());}Ok(result)
}
/// The actual selected log-density on a candidate replay receives the fixed
/// trajectory advantage. `weight` belongs to the external objective's actual
/// independent sample weighting, not the number of physical control events.
pub fn weighted_causal_score_loss(credit:&DecisionCredit,outcome:&OutcomeReceipt,advantage:f64,weight:f64)->R<Tensor>{
    causal(credit.decision_id,credit.event_seq,outcome)?;
    if !advantage.is_finite()||!weight.is_finite()||weight<0.||credit.log_prob.numel()!=1||!finite(&credit.log_prob){return Err("invalid actual trajectory advantage/density/weight".into());}
    Ok(&credit.log_prob*(advantage*weight))
}
/// Sum the actual sampled control log densities for one trajectory, then
/// average across independent trajectories using externally explicit weights.
/// This avoids length-biased averaging over all controls. No receipt can be
/// counted twice in one actual trajectory.
pub struct WeightedPolicyTrajectory<'a>{pub trial:PolicyTrial,pub credits:&'a[DecisionCredit],pub receipts:&'a[OutcomeReceipt],pub weight:f64}
pub fn shared_policy_loss(trajectories:&[WeightedPolicyTrajectory<'_>])->R<Option<Tensor>>{
    let trials:Vec<_>=trajectories.iter().map(|x|x.trial).collect();let coeffs=policy_advantages(&trials)?;
    let mut terms=vec![];let mut mass=0.;
    for (t,adv) in trajectories.iter().zip(coeffs){
        if !t.weight.is_finite()||t.weight<0.{return Err("invalid actual independent trajectory weight".into());}
        let Some(adv)=adv else {continue};if t.receipts.is_empty()||t.weight==0.{continue}
        let mut seen=BTreeSet::new();let mut row=vec![];
        for receipt in t.receipts{
            if receipt.event_seq!=t.trial.outcome_seq||receipt.actual_loss!=t.trial.actual_loss||!seen.insert(receipt.decision_id){return Err("inconsistent actual trajectory outcome/credit identity".into());}
            let c=t.credits.iter().find(|x|x.decision_id==receipt.decision_id).ok_or("missing actual control density")?;
            if c.event_seq<t.trial.first_decision_seq{return Err("control precedes actual trajectory origin".into());}
            row.push(weighted_causal_score_loss(c,receipt,adv,t.weight)?);
        }
        let kind=row[0].kind();terms.push(Tensor::stack(&row,0).sum(kind));mass+=t.weight;
    }
    if terms.is_empty(){return Ok(None)}
    let kind=terms[0].kind();Ok(Some(Tensor::stack(&terms,0).sum(kind)/mass))
}
pub fn prediction_loss(decision_id:u64, prediction_seq:u64, predicted:&Tensor, outcome:&OutcomeReceipt, observed:&Tensor)->R<Tensor> {
    causal(decision_id,prediction_seq,outcome)?;
    if predicted.size()!=observed.size() || !finite(predicted) || !finite(observed) {return Err("invalid actually observed prediction target".into());}
    Ok((predicted-observed.detach()).square().mean(predicted.kind()))
}

/// Record actual conditional categorical log probability, including physical
/// address/radius choices; index sampled from these logits by the caller.
pub fn categorical_log_prob(logits:&Tensor, chosen:i64)->R<Tensor> {
    if logits.dim()!=1 || chosen<0 || chosen>=logits.size()[0] {return Err("invalid physical categorical choice".into());}
    let x=logits.log_softmax(-1, logits.kind()).get(chosen);
    if !finite(&x) {return Err("chosen categorical action had no support".into());} Ok(x)
}
/// Gaussian density of the actually sampled latent coordinate (not its mean);
/// mappings to discrete device boundaries belong to the executed action record.
pub fn gaussian_log_prob(mu:&Tensor, sigma:&Tensor, sample:&Tensor)->R<Tensor> {
    if mu.size()!=sigma.size() || mu.size()!=sample.size() || !finite(mu) || !finite(sigma) || !finite(sample) || sigma.min().double_value(&[])<=0. { return Err("invalid actual physical sampling distribution".into()); }
    let z=(sample.detach()-mu)/sigma;
    Ok((-0.5_f64*z.square()-sigma.log()-0.5_f64*(2.*std::f64::consts::PI).ln()).sum(mu.kind()))
}
pub fn bernoulli_log_prob(logit:&Tensor, actual:bool)->R<Tensor> {
    if logit.numel()!=1 || !finite(logit) {return Err("invalid sampled Bernoulli action".into());}
    Ok(if actual {logit.log_sigmoid()} else {(-logit).log_sigmoid()})
}

pub struct LossGroup { pub name:String, pub loss:Tensor }
#[derive(Clone,Debug)]
pub struct VerifiedLoss { pub name:String,pub value:f64 }
#[derive(Clone,Debug)]
pub struct UpdateReport { pub accepted:bool,pub actual_scale:f64,pub reason:String,pub gradient_norms:Vec<f64>,pub slopes:Vec<f64>,pub verified_before:Vec<VerifiedLoss>,pub verified_after:Vec<VerifiedLoss>,pub codec_version:Option<i64>,pub objective_names:Vec<String>,pub objective_values:Vec<f64>,pub accepted_update_norm:f64 }
impl UpdateReport {
    fn rejected(reason:&str)->Self {Self{accepted:false,actual_scale:0.,reason:reason.into(),gradient_norms:vec![],slopes:vec![],verified_before:vec![],verified_after:vec![],codec_version:None,objective_names:vec![],objective_values:vec![],accepted_update_norm:0.}}
}
fn finite(t:&Tensor)->bool {t.defined() && t.isfinite().all().int64_value(&[])!=0}
fn norm(t:&Tensor)->f64 {t.norm().double_value(&[])}
fn clone_map(m:&BTreeMap<String,Tensor>)->BTreeMap<String,Tensor>{m.iter().map(|(k,v)|(k.clone(),v.detach_copy())).collect()}
fn clone_moments(m:&BTreeMap<String,Moment>)->BTreeMap<String,Moment>{m.iter().map(|(k,v)|(k.clone(),Moment{m:v.m.detach_copy(),v:v.v.detach_copy(),covariance:v.covariance.iter().map(|x|x.detach_copy()).collect(),t:v.t})).collect()}

/// W/O and S/V are the genuine effective coordinates: O=W A^T+R,
/// V=S^T A^T+VR. Their covectors and writes compensate recurrent variation.
struct EffectiveChart {
    names:Vec<String>, sizes:Vec<usize>, base:BTreeMap<String,Tensor>,
    effective:Option<(i64,i64,Tensor,Tensor)>,
}
impl EffectiveChart {
    fn new(params:&BTreeMap<String,Tensor>)->R<Self> {
        let native=live_native(params);let hits=if native{0}else{CHART.iter().filter(|k|params.contains_key(**k)).count()};
        if hits!=0 && hits!=CHART.len(){return Err("incomplete inherited W/O,S/V coordinate chart".into());}
        let mut names=vec![];let mut sizes=vec![];
        for (name,p) in params {if native && DORMANT_PARAMETERS.contains(&name.as_str()){continue;}if p.requires_grad() || (hits==4 && CHART.contains(&name.as_str())) {if !matches!(p.kind(),Kind::Double|Kind::Float){return Err(format!("nonfloating update coordinate {name}"));}names.push(name.clone());sizes.push(p.numel());}}
        if names.is_empty(){return Err("no trainable parameters".into());}
        let base=clone_map(params);
        let effective=if hits==4 {
            let a=&base["rec.weight"];let code=&base["code"];let s=&base["sensor.weight"];let vr=&base["visual_residual"];
            if a.dim()!=2 || code.dim()!=2 || s.dim()!=2 || vr.dim()!=2 {return Err("wrong chart ranks".into());}
            let (o,d)=(a.size()[0],a.size()[1]);
            if code.size()[1]!=d+o || s.size()[0]!=d || vr.size()!=[s.size()[1],o] {return Err("wrong chart shapes".into());}
            let w=code.narrow(1,0,d);let r=code.narrow(1,d,o);
            Some((d,o,w.matmul(&a.transpose(0,1))+r,s.transpose(0,1).matmul(&a.transpose(0,1))+vr))
        }else{None};
        Ok(Self{names,sizes,base,effective})
    }
    fn row(&self,params:&BTreeMap<String,Tensor>,loss:&Tensor,keep_graph:bool)->R<Tensor>{
        if loss.numel()!=1 || !finite(loss){return Err("nonfinite/non-scalar actual objective".into());}
        let grad_names:Vec<_>=self.names.iter().filter(|n|params[*n].requires_grad()).collect();
        let inputs:Vec<_>=grad_names.iter().map(|n|&params[*n]).collect();
        let calculated=if loss.requires_grad(){Tensor::f_run_backward(&[loss],&inputs,keep_graph,false).map_err(|e|e.to_string())?}else{vec![]};
        let mut gs:BTreeMap<String,Tensor>=self.names.iter().map(|n|(n.clone(),Tensor::zeros_like(&self.base[n]))).collect();
        for (n,g) in grad_names.into_iter().zip(calculated){if g.defined(){gs.insert(n.clone(),g.detach());}}
        if let Some((d,o,_,_))=&self.effective {
            let a=&self.base["rec.weight"];let s=&self.base["sensor.weight"];let w=self.base["code"].narrow(1,0,*d);
            let gw=gs["code"].narrow(1,0,*d);let go=gs["code"].narrow(1,*d,*o);let gv=gs["visual_residual"].shallow_clone();
            let newc=Tensor::cat(&[gw-go.matmul(a),go.shallow_clone()],1);
            let news=&gs["sensor.weight"]-a.transpose(0,1).matmul(&gv.transpose(0,1));
            let newa=&gs["rec.weight"]-go.transpose(0,1).matmul(&w)-gv.transpose(0,1).matmul(&s.transpose(0,1));
            gs.insert("code".into(),newc);gs.insert("sensor.weight".into(),news);gs.insert("rec.weight".into(),newa);
        }
        let row=Tensor::cat(&self.names.iter().map(|n|gs[n].flatten(0,-1)).collect::<Vec<_>>(),0);
        if !finite(&row){return Err("nonfinite effective coordinate covector".into());}Ok(row)
    }
    fn restore(&self,params:&mut BTreeMap<String,Tensor>)->R<()> {
        no_grad(|| {for (name,base) in &self.base {params.get_mut(name).ok_or_else(||format!("missing {name}"))?.f_copy_(base).map_err(|e|e.to_string())?;} Ok(())})
    }
    fn write(&self,params:&mut BTreeMap<String,Tensor>,delta:&Tensor,scale:f64)->R<()> {
        if scale==0. {return self.restore(params)}
        if delta.numel()!=self.sizes.iter().sum::<usize>() || !finite(delta){return Err("bad finite proposal".into());}
        no_grad(|| {
            let mut off=0;let mut pieces=BTreeMap::new();
            for (name,count) in self.names.iter().zip(&self.sizes){let p=delta.narrow(0,off,*count as i64).reshape(self.base[name].size())*scale;off+=*count as i64;let val=&self.base[name]+&p;params.get_mut(name).unwrap().f_copy_(&val).map_err(|e|e.to_string())?;pieces.insert(name.clone(),p);}
            if let Some((d,o,old_o,old_v))=&self.effective {
                let w=self.base["code"].narrow(1,0,*d)+pieces["code"].narrow(1,0,*d);
                let new_o=old_o+pieces["code"].narrow(1,*d,*o);let a=&params["rec.weight"];
                let code=Tensor::cat(&[w.shallow_clone(),new_o-w.matmul(&a.transpose(0,1))],1);
                let vr=old_v+&pieces["visual_residual"]-params["sensor.weight"].transpose(0,1).matmul(&a.transpose(0,1));
                params.get_mut("code").unwrap().f_copy_(&code).map_err(|e|e.to_string())?;params.get_mut("visual_residual").unwrap().f_copy_(&vr).map_err(|e|e.to_string())?;
            }
            Ok(())
        })
    }
}
fn tensor_axes(name:&str)->usize{
    match name {"tensor_feedback"|"tensor_eye_input"|"tensor_eye_feedback"|"tensor_eye_output"|"tensor_brain_read"|"tensor_expression_effect"|"tensor_world_intent"|"brain_motor"|"brain_risk"=>3,"tensor_target"=>1,"tensor_phase"=>2,_=>0}
}
fn direction(name:&str,g:&Tensor,axes:usize,b1:f64,b2:f64,steps:u64,moments:&mut BTreeMap<String,Moment>)->R<Tensor>{
    if !finite(g){return Err(format!("nonfinite covector {name}"));}if norm(g)==0.{return Ok(Tensor::zeros_like(g));}
    let old=moments.get(name);let t=old.map(|m|m.t).unwrap_or(0).checked_add(1).ok_or("moment overflow")?;
    if t>steps+1 {return Err(format!("moment {name} is ahead of optimizer"));}
    if let Some(o)=old{if o.m.size()!=g.size() || o.covariance.len()!=axes || (axes==0 && o.v.size()!=g.size()) || (axes>0 && o.v.numel()!=1){return Err(format!("incompatible effective moment {name}; explicit migration required"));}}
    let m0=old.map(|x|x.m.shallow_clone()).unwrap_or_else(||Tensor::zeros_like(g));let m=m0*b1+g*(1.-b1);
    let v0=old.map(|x|x.v.shallow_clone()).unwrap_or_else(||if axes==0{Tensor::zeros_like(g)}else{Tensor::zeros([],(g.kind(),g.device()))});
    let v=v0*b2+if axes==0{g.square()*(1.-b2)}else{g.square().mean(g.kind())*(1.-b2)};
    let mut d=(&m/(1.-b1.powf(t as f64)))/((&v/(1.-b2.powf(t as f64))).sqrt()+1e-8);
    let mut cs=vec![];
    if axes>0 {
        if axes>g.dim(){return Err("invalid covariance axes".into());}
        let n0=norm(&d);
        for (k,axis) in (g.dim()-axes..g.dim()).enumerate(){
            let sh=g.size()[axis];let rows=g.movedim_int(axis as i64,-1).reshape([-1,sh]);
            let cov=rows.transpose(0,1).matmul(&rows)/(rows.size()[0].max(1) as f64);
            let prev=old.map(|x|x.covariance[k].shallow_clone()).unwrap_or_else(||Tensor::zeros_like(&cov));
            if prev.size()!=cov.size(){return Err(format!("incompatible mode covariance {name}"));}
            let cc=prev*b2+cov*(1.-b2);
            let scale=cc.diagonal(0,-2,-1).mean(cc.kind()).clamp_min(1e-20);
            let reg=&cc/scale+Tensor::eye(sh,(g.kind(),g.device()))*0.1;
            let (eig,q)=reg.linalg_eigh("L");let p=(&q*eig.clamp_min(0.1).pow_tensor_scalar(-0.5/(axes as f64))).matmul(&q.transpose(0,1));
            d=d.movedim_int(axis as i64,-1).matmul(&p).movedim_int(-1,axis as i64);cs.push(cc);
        }
        d=&d*(n0/norm(&d).max(1e-20));if (&d*g).sum(g.kind()).double_value(&[])<0.{d=g/(g.square().mean(g.kind()).sqrt()+1e-8);}
    }
    if !finite(&d) || !finite(&m) || !finite(&v) || cs.iter().any(|x|!finite(x)){return Err(format!("invalid moment proposal {name}"));}
    moments.insert(name.into(),Moment{m:m.detach(),v:v.detach(),covariance:cs.into_iter().map(|x|x.detach()).collect(),t});Ok(-d)
}
/// Exact small active-set simplex minimum in normalized actual covectors.
/// A zero active direction means conflict or missing identifiable credit.
pub fn common_direction(rows:&Tensor)->R<(Tensor,Vec<f64>)>{
    if rows.dim()!=2 || rows.size()[0]==0 || rows.size()[1]==0 || !finite(rows){return Err("invalid actual covectors".into());}
    let all_norms:Vec<f64>=(0..rows.size()[0]).map(|i|norm(&rows.get(i))).collect();
    let active:Vec<i64>=all_norms.iter().enumerate().filter(|(_,n)|**n>1e-12).map(|(i,_)|i as i64).collect();
    if active.is_empty(){return Ok((Tensor::zeros_like(&rows.get(0)),all_norms))}
    if active.len()>64{return Err("too many independent objective groups for finite common-direction verification".into());}
    let u=Tensor::stack(&active.iter().map(|i|rows.get(*i)/all_norms[*i as usize]).collect::<Vec<_>>(),0);
    let gram=u.matmul(&u.transpose(0,1)).to_kind(Kind::Double);let k=active.len();
    if k>8 {
        // Same convex minimum as the small exact simplex, solved by pairwise
        // mass exchanges for many real independent outcome groups. No need to
        // delete an actually measured group merely because edge/world/physical
        // supervision adds one more. Validate true final slopes separately.
        let cpu=gram.to_device(tch::Device::Cpu);let mut g=vec![0f64;k*k];cpu.copy_data(&mut g,k*k);
        let mut a=vec![1./k as f64;k];let mut grad=vec![0f64;k];
        for i in 0..k{for j in 0..k{grad[i]+=g[i*k+j]*a[j];}}
        for _ in 0..30000{
            let i=(0..k).min_by(|&x,&y|grad[x].total_cmp(&grad[y])).unwrap();let j=(0..k).filter(|&x|a[x]>1e-14).max_by(|&x,&y|grad[x].total_cmp(&grad[y])).unwrap();
            let gap=grad[j]-grad[i];if gap<=1e-10||i==j{break;}
            let curvature=(g[i*k+i]+g[j*k+j]-2.*g[i*k+j]).max(0.);let delta=if curvature>1e-16{(gap/curvature).min(a[j])}else{a[j]};
            if delta<=1e-15{break;}a[i]+=delta;a[j]-=delta;for r in 0..k{grad[r]+=delta*(g[r*k+i]-g[r*k+j]);}
        }
        let d=Tensor::from_slice(&a).to_kind(u.kind()).to_device(u.device()).unsqueeze(0).matmul(&u).squeeze_dim(0);
        if !finite(&d)||u.matmul(&d).min().double_value(&[])< -1e-7{return Err("no numerically valid common descent across actual groups".into());}return Ok((-d,all_norms));
    }
    let mut best:Option<(f64,Tensor)>=None;
    for mask in 1..(1usize<<k){
        let ix:Vec<i64>=(0..k).filter(|i|mask&(1<<i)!=0).map(|i|i as i64).collect();
        let ti=Tensor::from_slice(&ix).to_device(gram.device());let m=ix.len() as i64;
        let g=gram.index_select(0,&ti).index_select(1,&ti);let a=&g+Tensor::eye(m,(Kind::Double,gram.device()))*1e-12;
        let ones=Tensor::ones([m,1],(Kind::Double,gram.device()));let w=Tensor::linalg_solve(&a,&ones,true).squeeze_dim(-1);
        let w=&w/w.sum(Kind::Double);if !finite(&w) || w.min().double_value(&[])< -1e-8{continue;}
        let w=w.clamp_min(0.);let w=&w/w.sum(Kind::Double);let v=w.unsqueeze(0).matmul(&g).matmul(&w.unsqueeze(1)).double_value(&[0,0]);
        if best.as_ref().map(|b|v<b.0).unwrap_or(true){let dir=w.to_kind(u.kind()).unsqueeze(0).matmul(&u.index_select(0,&ti)).squeeze_dim(0);best=Some((v,dir));}
    }
    let Some((_,d))=best else{return Err("no finite common simplex direction".into())};
    if u.matmul(&d).min().double_value(&[])< -1e-7{return Err("no common descent".into())}Ok((-d,all_norms))
}
fn evaluate<F>(replay:&mut F,params:&BTreeMap<String,Tensor>,names:&BTreeSet<String>)->R<Vec<VerifiedLoss>> where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>> {
    let mut values=no_grad(||replay(params))?;values.sort_by(|a,b|a.name.cmp(&b.name));
    let got:BTreeSet<_>=values.iter().map(|x|x.name.clone()).collect();
    if got!=*names || values.len()!=names.len() || values.iter().any(|x|!x.value.is_finite()){return Err("finite verification must measure the same actual objective groups, with no missing-as-zero labels".into());}Ok(values)
}
fn codec_version(p:&BTreeMap<String,Tensor>)->Option<i64>{p.get(VERSION).map(|v|v.int64_value(&[]))}
fn set_candidate_version(chart:&EffectiveChart,params:&mut BTreeMap<String,Tensor>)->R<()> {
    if let Some(v)=chart.base.get(VERSION){
        let changed=["physical_codec.eta_c","physical_codec.eta_amplitude","physical_codec.eta_d","physical_codec.eta_cross","physical_codec.geometry"].iter().any(|k|chart.base.get(*k).zip(params.get(*k)).map(|(a,b)|!a.equal(b)).unwrap_or(false));
        let n=v.int64_value(&[]).checked_add(if changed{1}else{0}).ok_or("codec version overflow")?;
        let new=Tensor::from(n).to_device(v.device()).to_kind(v.kind());params.get_mut(VERSION).unwrap().f_copy_(&new).map_err(|e|e.to_string())?;
    }Ok(())
}
/// Verified finite update. The callback must replay the *actual* real evidence
/// and actual selected decisions (candidate codec re-presentation is explicitly
/// a new physical presentation), no future result before its event. A trial
/// callback is mandatory; no unconditional parameter update path exists.
/// A rejection restores parameters, codec version, and all optimizer moments;
/// the owning session commits its persistent state/event pointer only on accept.
pub fn verified_step<F>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],mut replay:F)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>> {
    if groups.is_empty() || groups.iter().any(|g|g.loss.numel()!=1||!finite(&g.loss)){return Err("no valid scalar real outcome groups".into());} if optimizer.steps==u64::MAX || !optimizer.beta1.is_finite() || !optimizer.beta2.is_finite() || !(0.0..1.0).contains(&optimizer.beta1) || !(0.0..1.0).contains(&optimizer.beta2) {return Err("invalid optimizer state before transaction".into());}
    let names:BTreeSet<_>=groups.iter().map(|g|g.name.clone()).collect();if names.len()!=groups.len(){return Err("duplicate actual objective names".into());}
    if live_native(params) && (optimizer.native_geometry_version!=NATIVE_GEOMETRY_VERSION || optimizer.coordinate_system!=NATIVE_COORDINATE_SYSTEM || DORMANT_PARAMETERS.iter().any(|k|params.get(*k).map(|t|t.requires_grad()).unwrap_or(true)) || optimizer.moments.keys().any(|n|DORMANT_PARAMETERS.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str()))) {return Err("live native optimization requires explicit one-time geometry v8 migration".into());} let chart=EffectiveChart::new(params)?;
    let mut report=UpdateReport::rejected("no strict common improvement");report.objective_names=groups.iter().map(|g|g.name.clone()).collect();report.objective_values=groups.iter().map(|g|g.loss.reshape([]).double_value(&[])).collect();
    let run=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->R<Option<BTreeMap<String,Moment>>>{
        let rows=Tensor::stack(&groups.iter().enumerate().map(|(i,g)|chart.row(params,&g.loss,i+1<groups.len())).collect::<R<Vec<_>>>()?,0);
        let (common,norms)=common_direction(&rows)?;report.gradient_norms=norms;
        if norm(&common)<1e-8{return Ok(None);}
        let raw=-&common;let mut moments=clone_moments(&optimizer.moments);let mut off=0;let mut pieces=vec![];
        for (name,size) in chart.names.iter().zip(&chart.sizes){let g=raw.narrow(0,off,*size as i64).reshape(chart.base[name].size());off+=*size as i64;
            let d=if name=="code" && chart.effective.is_some(){let (d,o,_,_)=chart.effective.as_ref().unwrap();Tensor::cat(&[direction("readout_W",&g.narrow(1,0,*d),0,optimizer.beta1,optimizer.beta2,optimizer.steps,&mut moments)?,direction("input_O",&g.narrow(1,*d,*o),0,optimizer.beta1,optimizer.beta2,optimizer.steps,&mut moments)?],1)}else{direction(name,&g,tensor_axes(name),optimizer.beta1,optimizer.beta2,optimizer.steps,&mut moments)?};pieces.push(d.flatten(0,-1));}
        let mut change=Tensor::cat(&pieces,0)*optimizer.lr;
        if !finite(&change) || !optimizer.lr.is_finite() || optimizer.lr<=0.{return Err("invalid actual update".into());}
        let bad=|slopes:&Tensor|->bool {(0..groups.len()).any(|i|report.gradient_norms[i]>1e-12 && slopes.double_value(&[i as i64])>1e-10)};
        if bad(&rows.matmul(&change)){change=&common/norm(&common)*norm(&change);}
        if bad(&rows.matmul(&change)){report.reason="moment/preconditioner conflict with actual common descent".into();return Ok(None);}
        report.verified_before=evaluate(&mut replay,params,&names)?;
        for scale in [1.,0.5,0.25,0.125,0.0625,0.03125,0.015625]{
            chart.write(params,&change,scale)?;set_candidate_version(&chart,params)?;
            let current=match evaluate(&mut replay,params,&names){Ok(v)=>v,Err(e)=>{report.reason=e;chart.restore(params)?;continue;}};
            let good=current.iter().zip(&report.verified_before).all(|(a,b)|a.value<=b.value+1e-8) && current.iter().zip(&report.verified_before).any(|(a,b)|a.value<b.value-1e-8);
            if good {report.accepted=true;report.actual_scale=scale;report.verified_after=current;report.reason="finite same-event objective replay passed; real capability improvement requires new actual tasks".into();report.accepted_update_norm=norm(&(&change*scale));let slopes=rows.matmul(&(&change*scale));report.slopes=(0..groups.len()).map(|i|slopes.double_value(&[i as i64])).collect();report.codec_version=codec_version(params);return Ok(Some(moments));}
        }Ok(None)
    }));
    match run {Ok(Ok(Some(moments)))=>{optimizer.steps=optimizer.steps.checked_add(1).ok_or("optimizer step overflow")?;optimizer.moments=moments;Ok(report)},Ok(Ok(None))=>{chart.restore(params)?;Ok(report)},Ok(Err(e))=>{chart.restore(params)?;Err(e)},Err(_)=>{chart.restore(params)?;Err("tensor backend panic; complete parameter/codec rollback".into())}}
}

/// Actual repeated physical presentations from a real matched scene. `support`
/// counts independent *distinguishable acquired* source conditions, not views.
#[derive(Clone,Debug)]
pub struct PhysicalAssessment {pub losses:Vec<VerifiedLoss>,pub support:usize}
#[derive(Clone,Debug)]
pub struct PhysicalUpdateReport {pub accepted:bool,pub reason:String,pub before:PhysicalAssessment,pub probes:Vec<PhysicalAssessment>,pub codec_version:Option<i64>}
fn physical_check(a:&PhysicalAssessment,names:&BTreeSet<String>)->R<Vec<f64>>{
    let mut sorted=a.losses.clone();sorted.sort_by(|x,y|x.name.cmp(&y.name));
    let got:BTreeSet<_>=sorted.iter().map(|x|x.name.clone()).collect();
    if sorted.len()!=names.len() || got!=*names || sorted.iter().any(|x|!x.value.is_finite()){return Err("invalid actual physical feedback".into());}
    Ok(sorted.into_iter().map(|x|x.value).collect())
}
fn improved(old:&[f64],new:&[f64])->bool {old.iter().zip(new).all(|(a,b)|*b<=*a+1e-8)&&old.iter().zip(new).any(|(a,b)|*b<*a-1e-8)}
/// Actual centered perturbation in a caller-sampled integer-lifting parameter
/// direction. Rounding is never differentiated. Caller re-presents the same
/// original real source with each candidate version; no cached latent answer.
/// A changed encoding is committed only with genuine independent support and
/// better actual matched outcomes, otherwise codec and moments roll back.
pub fn verified_representation_step<F>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,epsilon:&Tensor,sigma:f64,mut measure:F)->R<PhysicalUpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<PhysicalAssessment> {
    if !sigma.is_finite()||sigma<=0.||!finite(epsilon)||norm(epsilon)==0.{return Err("invalid physical perturbation".into());}
    let base=clone_map(params);let fields=["physical_codec.eta_d","physical_codec.eta_cross"];
    if fields.iter().any(|n|!base.contains_key(*n))||!base.contains_key(VERSION){return Err("missing inherited reversible codec".into());}
    let n=fields.iter().map(|x|base[*x].numel()).sum::<usize>();if epsilon.numel()!=n{return Err("perturbation must cover complete lifting parameter chart".into());}
    let restore=|p:&mut BTreeMap<String,Tensor>|->R<()>{no_grad(||{for (k,v) in &base{p.get_mut(k).unwrap().f_copy_(v).map_err(|e|e.to_string())?;}Ok(())})};
    let assign=|p:&mut BTreeMap<String,Tensor>,delta:&Tensor|->R<()>{no_grad(||{let mut off=0;for k in fields{let old=&base[k];let size=old.numel() as i64;let new=old+delta.flatten(0,-1).narrow(0,off,size).reshape(old.size()).to_kind(old.kind()).to_device(old.device());off+=size;p.get_mut(k).unwrap().f_copy_(&new).map_err(|e|e.to_string())?;}let version=base[VERSION].int64_value(&[]).checked_add(1).ok_or("codec version overflow")?;let vv=Tensor::from(version).to_device(base[VERSION].device());p.get_mut(VERSION).unwrap().f_copy_(&vv).map_err(|e|e.to_string())?;Ok(())})};
    let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->R<PhysicalUpdateReport>{
        let before=no_grad(||measure(params))?;let names:BTreeSet<_>=before.losses.iter().map(|g|g.name.clone()).collect();if names.is_empty(){return Err("missing real representation objectives".into());}
        let bv=physical_check(&before,&names)?;
        let mut probes=vec![];
        assign(params,&(epsilon*sigma))?;probes.push(no_grad(||measure(params))?);restore(params)?;
        assign(params,&(epsilon*(-sigma)))?;probes.push(no_grad(||measure(params))?);restore(params)?;
        let pv=physical_check(&probes[0],&names)?;let mv=physical_check(&probes[1],&names)?;
        let no_support=before.support<2 || probes.iter().any(|x|x.support<2);
        let diffs:Vec<f64>=pv.iter().zip(mv).map(|(p,m)|(p-m)/(2.*sigma)).collect();
        if no_support||diffs.iter().all(|x|x.abs()<1e-12){return Ok(PhysicalUpdateReport{accepted:false,reason:"no independent distinguishable actual support or no real matched effect".into(),before,probes,codec_version:codec_version(params)});}
        let rows=Tensor::stack(&diffs.iter().map(|d|epsilon.flatten(0,-1)*(*d)).collect::<Vec<_>>(),0);
        let (direction,_)=common_direction(&rows)?;
        if norm(&direction)<1e-8{return Ok(PhysicalUpdateReport{accepted:false,reason:"actual physical outcomes disagree".into(),before,probes,codec_version:codec_version(params)});}
        let delta=&direction/norm(&direction)*sigma;assign(params,&delta)?;let trial=no_grad(||measure(params))?;let tv=physical_check(&trial,&names)?;probes.push(trial);
        let accepted=probes.last().unwrap().support>=2&&improved(&bv,&tv);
        Ok(PhysicalUpdateReport{accepted,reason:if accepted{"actual joint physical effects improved"}else{"actual re-presentation did not improve"}.into(),before,probes,codec_version:codec_version(params)})
    }));
    match result{Ok(Ok(mut report))=>{if report.accepted{
        // Integer encoder changes physical coordinate meaning. Its coefficients
        // are discrete-probed and have no moments; compatible native field
        // moments remain. Changed sensor/actuator coordinates retain original
        // history in imported checkpoint, reset only explicitly incompatible.
        for n in ["physical_codec.eta_c","physical_codec.eta_amplitude","tensor_eye_input","tensor_eye_output","motor_return.weight","brain_motor","brain_motor_bias"]{optimizer.moments.remove(n);}
    }else{restore(params)?;report.codec_version=codec_version(params);}Ok(report)},Ok(Err(e))=>{restore(params)?;Err(e)},Err(_)=>{restore(params)?;Err("physical proposal panic; restored entire chart".into())}}
}

#[cfg(test)] mod tests {
    use super::*;
    fn optimizer()->OptimizerState{OptimizerState{steps:0,lr:0.03,beta1:0.9,beta2:0.98,coordinate_system:"multimode_effective_gradient_v1".into(),native_geometry_version:6,moments:BTreeMap::new()}}
    fn vals(name:&str,value:f64)->Vec<VerifiedLoss>{vec![VerifiedLoss{name:name.into(),value}]}
    #[test]fn causality_and_actual_density(){
        let logits=Tensor::from_slice(&[0.2_f64, -0.3]).set_requires_grad(true);let credit=DecisionCredit{decision_id:3,event_seq:7,log_prob:categorical_log_prob(&logits,1).unwrap()};
        assert!(causal_score_loss(&credit,&OutcomeReceipt{decision_id:3,event_seq:7,actual_loss:1.},0.).is_err());
        assert!(causal_score_loss(&credit,&OutcomeReceipt{decision_id:4,event_seq:8,actual_loss:1.},0.).is_err());
        let loss=causal_score_loss(&credit,&OutcomeReceipt{decision_id:3,event_seq:8,actual_loss:1.},0.).unwrap();let grad=Tensor::run_backward(&[loss],&[logits],false,false).remove(0);assert!(grad.double_value(&[1])>0.&&grad.double_value(&[0])<0.);
        let mu=Tensor::from(0.2_f64).set_requires_grad(true);let sig=Tensor::from(0.8_f64);let g=gaussian_log_prob(&mu,&sig,&Tensor::from(1.0_f64)).unwrap();let d=Tensor::run_backward(&[g],&[mu],false,false).remove(0).double_value(&[]);assert!((d-1.25).abs()<1e-12);
    }
    #[test]fn shared_chart_preserves_effective_coordinates_and_gradients(){
        let mut p=BTreeMap::new();p.insert("code".into(),Tensor::from_slice(&[0.3_f64,0.4,0.5,0.6,0.7,0.8]).reshape([2,3]).set_requires_grad(true));p.insert("rec.weight".into(),Tensor::from_slice(&[0.1_f64,0.2]).reshape([1,2]).set_requires_grad(true));p.insert("sensor.weight".into(),Tensor::from_slice(&[0.2_f64,0.4]).reshape([2,1]).set_requires_grad(true));p.insert("visual_residual".into(),Tensor::from_slice(&[0.8_f64]).reshape([1,1]).set_requires_grad(true));
        let measure=|p:&BTreeMap<String,Tensor>|{let a=&p["rec.weight"];let code=&p["code"];let s=&p["sensor.weight"];let v=&p["visual_residual"];let o=code.narrow(1,0,2).matmul(&a.transpose(0,1))+code.narrow(1,2,1);let v=s.transpose(0,1).matmul(&a.transpose(0,1))+v;o.square().sum(Kind::Double)+v.square().sum(Kind::Double)};
        let c=EffectiveChart::new(&p).unwrap();let row=c.row(&p,&measure(&p),false).unwrap();let d=Tensor::zeros_like(&row);let off=c.sizes[..c.names.iter().position(|x|x=="rec.weight").unwrap()].iter().sum::<usize>();let _=d.narrow(0,off as i64,2).fill_(0.7);
        assert!(row.narrow(0,off as i64,2).norm().double_value(&[])<1e-12);let base=measure(&p).double_value(&[]);c.write(&mut p,&d,1.).unwrap();assert!((measure(&p).double_value(&[])-base).abs()<1e-12);c.restore(&mut p).unwrap();assert_eq!(p["rec.weight"].double_value(&[0,0]),0.1);
    }
    #[test]fn strict_group_transaction_and_covariance(){
        let mut p=BTreeMap::new();p.insert("tensor_phase".into(),Tensor::from_slice(&[1_f64,2.,3.,4.]).reshape([1,1,2,2]).set_requires_grad(true));p.insert("physical_codec.eta_c".into(),Tensor::from(1_f64).set_requires_grad(true));p.insert(VERSION.into(),Tensor::from(8_i64));let mut opt=optimizer();
        let objective=|p:&BTreeMap<String,Tensor>|p["tensor_phase"].square().mean(Kind::Double)+p["physical_codec.eta_c"].square();let g=LossGroup{name:"real".into(),loss:objective(&p)};
        let report=verified_step(&mut p,&mut opt,&[g],|p|Ok(vals("real",objective(p).double_value(&[])))).unwrap();assert!(report.accepted);assert_eq!(opt.steps,1);assert_eq!(p[VERSION].int64_value(&[]),9);assert_eq!(opt.moments["tensor_phase"].covariance.len(),2);assert!(opt.moments["tensor_phase"].covariance[0].double_value(&[0,1]).abs()>0.);
        let saved=clone_map(&p);let mom=clone_moments(&opt.moments);let g=LossGroup{name:"real".into(),loss:objective(&p)};
        let rejection=verified_step(&mut p,&mut opt,&[g],|_|Ok(vals("real",1.))).unwrap();assert!(!rejection.accepted);assert_eq!(opt.steps,1);for (k,v) in saved{assert!(p[&k].equal(&v));}for(k,v)in mom{assert!(opt.moments[&k].m.equal(&v.m));}assert_eq!(p[VERSION].int64_value(&[]),9);
        let g=LossGroup{name:"real".into(),loss:objective(&p)};assert!(verified_step(&mut p,&mut opt,&[g],|_|Ok(vals("another",0.))).is_err());assert_eq!(opt.steps,1);
    }
    #[test]fn common_conflict(){let r=Tensor::from_slice(&[1_f64,0.,-1.,0.]).reshape([2,2]);let (d,_)=common_direction(&r).unwrap();assert!(norm(&d)<1e-8);}
}



/// Actual conditional physical measurement after its selected control. The mask
/// describes only channels actually acquired by the physical device. This is
/// one real measured event, not the unobserved full packet or a future label.
pub struct MeasurementReceipt {pub decision_id:u64,pub measured_event:u64,pub observed:Tensor,pub actual_mask:Tensor}
pub struct InformationLoss {pub proper_fit:Tensor,pub actual_gain:f64,pub control_credit:Tensor}
pub fn actual_information_loss(credit:&DecisionCredit,before:&Tensor,after:&Tensor,actual:&MeasurementReceipt)->R<InformationLoss>{
    if credit.decision_id!=actual.decision_id||actual.measured_event<=credit.event_seq{return Err("physical measurement not causally acquired for the choice".into());}
    if before.size()!=after.size()||before.size()!=actual.observed.size()||actual.actual_mask.size()!=actual.observed.size()||actual.actual_mask.kind()!=Kind::Bool||!finite(before)||!finite(after)||!finite(&actual.observed){return Err("invalid actual conditional observation shapes".into());}
    let count=actual.actual_mask.to_kind(after.kind()).sum(after.kind()).double_value(&[]);if count<=0.{return Err("no acquired physical information; not a zero-loss observation".into());}
    let target=actual.observed.detach();let pre=(before-target.shallow_clone()).square().masked_select(&actual.actual_mask).mean(before.kind());let proper_fit=(after-target).square().masked_select(&actual.actual_mask).mean(after.kind());let gain=pre.double_value(&[])-proper_fit.double_value(&[]);
    // This reward is the genuine conditional information-gain objective, not
    // a claim that pre-error is an action-independent policy baseline. The
    // prior predictor is not optimized to manufacture large surprise.
    let control_credit=&credit.log_prob*(-gain);Ok(InformationLoss{proper_fit,actual_gain:gain,control_credit})
}
/// Combine log-density of every actual contributing preceding control once;
/// optional past-only baselines are looked up on decision id. Receipt matching
/// prevents crediting unexecuted/replaced plans or decisions after feedback.
pub fn joint_causal_credit(credits:&[DecisionCredit],receipts:&[OutcomeReceipt],baselines:&BTreeMap<u64,f64>)->R<Tensor>{
    if receipts.is_empty(){return Err("no actual outcome credit receipts".into());}
    let mut terms=vec![];let mut seen=BTreeSet::new();for r in receipts{if !seen.insert(r.decision_id){return Err("duplicate actual decision credit".into());}let c=credits.iter().find(|c|c.decision_id==r.decision_id).ok_or("missing original selected action log-density")?;terms.push(causal_score_loss(c,r,*baselines.get(&r.decision_id).ok_or("missing causal baseline; use actual matched contrast or omit unidentified credit")?)?);}
    let k=terms[0].kind();Ok(Tensor::stack(&terms,0).sum(k))
}
#[cfg(test)]mod measurement_tests{
 use super::*;
 #[test]fn actual_mask_and_gain(){
    let lp=Tensor::from(0.3_f64).set_requires_grad(true);let credit=DecisionCredit{decision_id:1,event_seq:4,log_prob:lp.shallow_clone()};
    let before=Tensor::from_slice(&[1_f64,1.]);let post=Tensor::from_slice(&[3_f64,7.]).set_requires_grad(true);
    let receipt=MeasurementReceipt{decision_id:1,measured_event:5,observed:Tensor::from_slice(&[3_f64,1000.]),actual_mask:Tensor::from_slice(&[true,false])};
    let score=actual_information_loss(&credit,&before,&post,&receipt).unwrap();assert_eq!(score.actual_gain,4.);assert_eq!(score.proper_fit.double_value(&[]),0.);
    let grad=Tensor::run_backward(&[score.control_credit],&[lp],false,false).remove(0);assert_eq!(grad.double_value(&[]),-4.);
    let empty=MeasurementReceipt{decision_id:1,measured_event:6,observed:receipt.observed,actual_mask:Tensor::from_slice(&[false,false])};assert!(actual_information_loss(&credit,&before,&post,&empty).is_err());
 }
}



#[cfg(test)]mod geometry7_tests{
 use super::*;
 fn native_fixture()->(BTreeMap<String,Tensor>,OptimizerState){
    let mut p=BTreeMap::new();for n in DORMANT_PARAMETERS.iter().copied().chain(["tensor_feedback","tensor_eye_input","tensor_target","tensor_world_intent","rec.weight","brain_write.weight","eye_decay.bias"]){p.insert(n.into(),Tensor::from(1.0_f64).set_requires_grad(true));}
    let mut moments=BTreeMap::new();for n in ["code","readout_W","sensor.weight","rec.weight","brain_write.weight","eye_decay.bias"]{moments.insert(n.into(),Moment{m:Tensor::from(0.1_f64),v:Tensor::from(0.2_f64),covariance:vec![],t:2});}
    (p,OptimizerState{steps:189,lr:0.03,beta1:0.9,beta2:0.98,coordinate_system:"multimode_effective_gradient_v1".into(),native_geometry_version:6,moments})
 }
 #[test]fn active_native_is_direct_and_migration_is_exact_once(){
    let(mut p,mut opt)=native_fixture();let original=clone_map(&p);let rec_m=opt.moments["rec.weight"].m.detach_copy();let first=migrate_native_v7(&mut p,&mut opt).unwrap();
    assert_eq!(first.previous_geometry,6);assert_eq!(first.current_geometry,7);assert_eq!(first.steps,189);assert_eq!(first.archived_dormant_moments.len(),3);assert_eq!(first.reset_changed_moments.len(),1);assert_eq!(first.retained_moments,["eye_decay.bias","rec.weight"]);assert_eq!(opt.steps,189);assert!(opt.moments["rec.weight"].m.equal(&rec_m));
    for name in DORMANT_PARAMETERS {assert!(p[name].equal(&original[name]));assert!(!p[name].requires_grad());}
    let chart=EffectiveChart::new(&p).unwrap();assert!(chart.effective.is_none());assert!(!chart.names.iter().any(|n|DORMANT_PARAMETERS.contains(&n.as_str())));
    // Re-established active moments on later loads must never be reset again.
    opt.moments.insert("brain_write.weight".into(),Moment{m:Tensor::from(0.4_f64),v:Tensor::from(0.2_f64),covariance:vec![],t:1});
    let again=migrate_native_v7(&mut p,&mut opt).unwrap();assert!(again.archived_dormant_moments.is_empty()&&again.reset_changed_moments.is_empty());assert_eq!(opt.moments["brain_write.weight"].m.double_value(&[]),0.4);
    migrate_native_v8(&mut p,&mut opt).unwrap();let g=LossGroup{name:"real".into(),loss:p["rec.weight"].square()};let report=verified_step(&mut p,&mut opt,&[g],|m|Ok(vec![VerifiedLoss{name:"real".into(),value:m["rec.weight"].square().double_value(&[])}])).unwrap();
    assert!(report.accepted);assert_eq!(opt.steps,190);assert!(p["rec.weight"].double_value(&[])<1.);for n in DORMANT_PARAMETERS{assert!(p[n].equal(&original[n]));}assert!(!opt.moments.contains_key("readout_W")&&!opt.moments.contains_key("input_O"));
 }
 #[test]fn direct_optimizer_rejects_unmigrated_native_field(){let(mut p,mut opt)=native_fixture();let g=LossGroup{name:"real".into(),loss:p["rec.weight"].square()};assert!(verified_step(&mut p,&mut opt,&[g],|_|Ok(vec![VerifiedLoss{name:"real".into(),value:1.}])).is_err());assert_eq!(opt.steps,189);}
}


#[cfg(test)]mod actual_geometry7_migration{
 use super::*;
 fn bytes(t:&Tensor)->Vec<u8>{let v=t.to_device(tch::Device::Cpu).contiguous();let mut b=vec![0_u8;v.numel()*v.kind().elt_size_in_bytes()];v.f_copy_data_u8(&mut b,v.numel()).unwrap();b}
 #[test]#[ignore="actual frozen 09g archive required; never writes or trains it"]fn exact_09g_moment_migration(){
    let path=std::path::PathBuf::from(std::env::var_os("UNDEFINED_29_IMPORT").expect("exact frozen 09g import"));
    let manifest0=std::fs::read(path.join("manifest.json")).unwrap();let payload0=std::fs::read(path.join("tensors.bin")).unwrap();
    let mut ck=crate::checkpoint::load_checkpoint(&path,tch::Device::Cpu).unwrap();
    let data:BTreeMap<_,_>=ck.parameters.iter().map(|(n,t)|(n.clone(),bytes(t))).collect();let initial=bytes(&ck.initial);let old=clone_moments(&ck.optimizer.moments);
    assert_eq!(old.len(),52);assert_eq!(data.len(),68);assert_eq!(ck.optimizer.steps,189);
    let audit=migrate_native_v7(&mut ck.parameters,&mut ck.optimizer).unwrap();assert_eq!(audit.archived_dormant_moments.len(),6);assert_eq!(audit.reset_changed_moments.len(),23);assert_eq!(audit.retained_moments.len(),23);assert_eq!(audit.steps,189);
    assert_eq!(ck.parameters.len(),68);assert_eq!(bytes(&ck.initial),initial);
    for (n,t) in &ck.parameters{assert_eq!(bytes(t),data[n],"changed archived parameter {n}");}
    for (n,m) in &ck.optimizer.moments{let o=&old[n];assert_eq!(m.t,o.t);assert_eq!(bytes(&m.m),bytes(&o.m));assert_eq!(bytes(&m.v),bytes(&o.v));for (a,b) in m.covariance.iter().zip(&o.covariance){assert_eq!(bytes(a),bytes(b));}}
    assert_eq!(std::fs::read(path.join("manifest.json")).unwrap(),manifest0);assert_eq!(std::fs::read(path.join("tensors.bin")).unwrap(),payload0);
    println!("actual 09g v7 migration: parameters unchanged 68/68; live 23 retained, 23 reset, 6 archived; optimizer step {}",audit.steps);
 }
}




#[cfg(test)]mod causal30_tests{
 use super::*;
 fn trial(id:u64,condition:u64,loss:f64,past:Option<PastBaseline>)->PolicyTrial {PolicyTrial{trial_id:id,condition_id:condition,first_decision_seq:id*10+3,outcome_seq:id*10+9,actual_loss:loss,past_baseline:past}}
 #[test]fn equal_actual_failures_have_exact_zero_task_credit(){
    let theta=Tensor::from(0.31_f64).set_requires_grad(true);let trials=[trial(1,4,1.,None),trial(2,4,1.,None),trial(3,4,1.,None)];
    let credits:Vec<_>=trials.iter().enumerate().map(|(i,t)|vec![DecisionCredit{decision_id:t.trial_id,event_seq:t.first_decision_seq,log_prob:bernoulli_log_prob(&theta,i!=1).unwrap()}]).collect();
    let receipts:Vec<_>=trials.iter().map(|t|vec![OutcomeReceipt{decision_id:t.trial_id,event_seq:t.outcome_seq,actual_loss:t.actual_loss}]).collect();
    let rows:Vec<_>=trials.iter().enumerate().map(|(i,t)|WeightedPolicyTrajectory{trial:*t,credits:&credits[i],receipts:&receipts[i],weight:1.}).collect();
    assert_eq!(policy_advantages(&trials).unwrap(),vec![Some(0.),Some(0.),Some(0.)]);let loss=shared_policy_loss(&rows).unwrap().unwrap();let d=Tensor::run_backward(&[loss],&[theta],false,false).remove(0);assert_eq!(d.double_value(&[]),0.);
 }
 #[test]fn actual_matched_success_failure_changes_probability_in_correct_direction(){
    let theta=Tensor::from(0.2_f64).set_requires_grad(true);let trials=[trial(1,8,0.,None),trial(2,8,1.,None)];
    let credits=vec![vec![DecisionCredit{decision_id:1,event_seq:13,log_prob:bernoulli_log_prob(&theta,true).unwrap()}],vec![DecisionCredit{decision_id:2,event_seq:23,log_prob:bernoulli_log_prob(&theta,false).unwrap()}]];
    let receipts=vec![vec![OutcomeReceipt{decision_id:1,event_seq:19,actual_loss:0.}],vec![OutcomeReceipt{decision_id:2,event_seq:29,actual_loss:1.}]];
    let rows:Vec<_>=trials.iter().enumerate().map(|(i,t)|WeightedPolicyTrajectory{trial:*t,credits:&credits[i],receipts:&receipts[i],weight:1.}).collect();
    assert_eq!(policy_advantages(&trials).unwrap(),vec![Some(-1.),Some(1.)]);let loss=shared_policy_loss(&rows).unwrap().unwrap();let d=Tensor::run_backward(&[loss],&[theta],false,false).remove(0).double_value(&[]);assert!((d+0.5).abs()<1e-12,"successful actual choice must gain probability under descent: {d}");
 }
 #[test]fn unrelated_or_singleton_trials_require_actual_past_baseline(){
    assert_eq!(policy_advantages(&[trial(1,1,1.,None),trial(2,2,0.,None)]).unwrap(),vec![None,None]);
    let t=trial(1,1,1.,Some(PastBaseline{known_at_seq:8,value:0.2}));assert_eq!(policy_advantages(&[t]).unwrap(),vec![Some(0.8)]); // real nonzero contrast not suppressed just because this attempt failed
    assert!(policy_advantages(&[trial(1,1,1.,Some(PastBaseline{known_at_seq:13,value:1.}))]).is_err());
    assert!(policy_advantages(&[trial(1,1,1.,None),trial(1,1,1.,None)]).is_err());
 }
 #[test]fn many_actual_groups_common_descent(){let rows=Tensor::ones([11,3],(Kind::Double,tch::Device::Cpu));let(d,_)=common_direction(&rows).unwrap();assert!(rows.matmul(&d).max().double_value(&[])<0.);let bad=Tensor::cat(&[rows,-Tensor::ones([1,3],(Kind::Double,tch::Device::Cpu))],0);let(d,_)=common_direction(&bad).unwrap();assert!(norm(&d)<1e-7);}
}
#[cfg(test)]mod actual_geometry8_migration{
 use super::*;
 fn bytes(t:&Tensor)->Vec<u8>{let v=t.to_device(tch::Device::Cpu).contiguous();let mut b=vec![0_u8;v.numel()*v.kind().elt_size_in_bytes()];v.f_copy_data_u8(&mut b,v.numel()).unwrap();b}
 #[test]#[ignore="actual frozen 09h checkpoint required; never writes or trains it"]fn exact_09h_geometry8_moments(){
    let path=std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("private/native29_course_09h");
    let manifest=std::fs::read(path.join("manifest.json")).unwrap();let payload=std::fs::read(path.join("tensors.bin")).unwrap();let mut ck=crate::checkpoint::load_checkpoint(&path,tch::Device::Cpu).unwrap();
    assert_eq!(ck.optimizer.native_geometry_version,7);assert_eq!(ck.optimizer.steps,209);let params=clone_map(&ck.parameters);let old=clone_moments(&ck.optimizer.moments);let initial=bytes(&ck.initial);
    let audit=migrate_native_v8(&mut ck.parameters,&mut ck.optimizer).unwrap();assert_eq!(audit.previous_geometry,7);assert_eq!(audit.current_geometry,8);assert_eq!(audit.reset_changed_moments.len(),10);assert!(audit.archived_dormant_moments.is_empty());assert_eq!(ck.optimizer.moments.len()+10,old.len());assert_eq!(ck.optimizer.steps,209);assert_eq!(bytes(&ck.initial),initial);
    for (n,t) in &ck.parameters{assert_eq!(bytes(t),bytes(&params[n]));}for(n,m)in &ck.optimizer.moments{let o=&old[n];assert_eq!(m.t,o.t);assert_eq!(bytes(&m.m),bytes(&o.m));assert_eq!(bytes(&m.v),bytes(&o.v));for(a,b)in m.covariance.iter().zip(&o.covariance){assert_eq!(bytes(a),bytes(b));}}
    let again=migrate_native_v8(&mut ck.parameters,&mut ck.optimizer).unwrap();assert!(again.reset_changed_moments.is_empty());assert_eq!(std::fs::read(path.join("manifest.json")).unwrap(),manifest);assert_eq!(std::fs::read(path.join("tensors.bin")).unwrap(),payload);
    println!("actual 09h geometry8: {} untouched tensors, {} retained moments, {} reset changed roles, step {}",ck.parameters.len(),ck.optimizer.moments.len(),audit.reset_changed_moments.len(),audit.steps);
 }
}
