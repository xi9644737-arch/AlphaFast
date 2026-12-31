//! One causally-scored, transactional optimizer for the shared native field.
//! Historical covariance coordinates are preserved; no token target, future
//! target before its event, or fabricated inactive branch enters this path.
use std::collections::{BTreeMap, BTreeSet};
use crate::checkpoint::{Moment, OptimizerState};
use tch::{no_grad, Kind, Tensor};

type R<T> = Result<T, String>;
const CHART: [&str;4] = ["code","rec.weight","sensor.weight","visual_residual"];
const VERSION: &str = "physical_codec.version_counter";
pub const NATIVE_GEOMETRY_VERSION:u64=13;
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
/// 1251 unified manuscript changed physical source interaction, measured
/// frame fold, pairwise prediction and actual terminal-policy roles. Nothing
/// else is reset, and all retained coordinates keep their accepted block clock.
pub const REVISED_V9_MOMENTS:[&str;11]=["observation_action.weight","observation_action.bias","tensor_expression_effect","expression_effect_bias","eye_decay.weight","eye_decay.bias","tensor_eye_input","tensor_eye_feedback","tensor_eye_output","future_readout.weight","future_readout.bias"];
pub fn migrate_native_v9(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{
 let prior=optimizer.native_geometry_version;
 let mut audit=if prior>=6&&prior<=8{migrate_native_v8(params,optimizer)?}else if prior==9{if optimizer.coordinate_system!=NATIVE_COORDINATE_SYSTEM||!live_native(params)||DORMANT_PARAMETERS.iter().any(|n|params.get(*n).map(|t|t.requires_grad()).unwrap_or(true))||optimizer.moments.keys().any(|n|DORMANT_PARAMETERS.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str())){return Err("invalid direct geometry9 continuation".into());}MigrationAudit{previous_geometry:9,current_geometry:9,steps:optimizer.steps,dormant_parameters:DORMANT_PARAMETERS.iter().map(|x|(*x).into()).collect(),archived_dormant_moments:vec![],reset_changed_moments:vec![],retained_moments:optimizer.moments.keys().cloned().collect()}}else{return Err("unsupported native geometry version".into())};
 if prior<9{for n in REVISED_V9_MOMENTS{if optimizer.moments.remove(n).is_some(){audit.reset_changed_moments.push(n.into());}}audit.reset_changed_moments.sort();audit.reset_changed_moments.dedup();optimizer.native_geometry_version=9;audit.current_geometry=9;audit.retained_moments=optimizer.moments.keys().cloned().collect();}Ok(audit)
}
/// One-time positive row-unit rescaling of the inherited expression scores.
/// This is a parameter-coordinate migration, not runtime normalization or a
/// target probability. For every h the old score/sign/order is preserved up
/// to a positive row-dependent factor. Actual probability law necessarily
/// changes, so historical mixed path gradients cannot be reused.
pub fn migrate_native_v10(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<(MigrationAudit,Vec<f64>)>{
    let prior=optimizer.native_geometry_version;
    if prior==10{
        if optimizer.coordinate_system!=NATIVE_COORDINATE_SYSTEM||!live_native(params)||DORMANT_PARAMETERS.iter().any(|n|params.get(*n).is_none_or(|t|t.requires_grad()))||optimizer.moments.keys().any(|n|DORMANT_PARAMETERS.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str())){return Err("invalid native conditional flow continuation".into());}
        return Ok((MigrationAudit{previous_geometry:10,current_geometry:10,steps:optimizer.steps,dormant_parameters:DORMANT_PARAMETERS.iter().map(|x|(*x).into()).collect(),archived_dormant_moments:vec![],reset_changed_moments:vec![],retained_moments:optimizer.moments.keys().cloned().collect()},vec![]))
    }
    let mut audit=migrate_native_v9(params,optimizer)?;
    let w=params.get("tensor_expression_effect").ok_or("missing inherited expression score")?;
    let b=params.get("expression_effect_bias").ok_or("missing inherited expression bias")?;
    let norms=(w.to_kind(Kind::Double).flatten(1,-1).square().sum_dim_intlist(&[1i64][..],false,Kind::Double)+b.to_kind(Kind::Double).square()).sqrt();
    let divisor=norms.where_self(&norms.gt(0.),&Tensor::ones_like(&norms));
    let scales=Vec::<f64>::try_from(&divisor.to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?;
    if !scales.iter().all(|v|v.is_finite()&&*v>0.){return Err("nonfinite control coordinate unit".into())}
    let nw=(w/&divisor.to_kind(w.kind()).reshape([2,1,1,1,1])).detach().set_requires_grad(w.requires_grad());
    let nb=(b/&divisor.to_kind(b.kind())).detach().set_requires_grad(b.requires_grad());
    params.insert("tensor_expression_effect".into(),nw);params.insert("expression_effect_bias".into(),nb);
    // F changed globally: no old accumulated gradient block has proven
    // independence of the new causal trajectory. Reset all live mixed-path
    // moments, not θ or H or global steps. Original checkpoint retains them.
    audit.reset_changed_moments.extend(optimizer.moments.keys().cloned());audit.reset_changed_moments.sort();audit.reset_changed_moments.dedup();
    optimizer.moments.clear();optimizer.native_geometry_version=10;audit.previous_geometry=prior;audit.current_geometry=10;audit.retained_moments.clear();
    Ok((audit,scales))
}
/// Retired nonlinear field role parameters; retained as exact history.
pub const V11_RETIRED:[&str;12]=["tensor_target","tensor_phase","tensor_exposure.weight","tensor_exposure.bias","duration","evidence_step","rec.weight","rec.bias","condition_input.weight","condition_state.weight","condition_out.weight","extra_transfer.weight"];
pub const QUERY_PARAMETER_SHAPES:[(&str,&[i64]);10]=[
 ("query_K",&[3,32,48]),("query_A",&[48,48]),("query_C",&[48,48]),
 ("query_B",&[48,90]),("query_D",&[48,90]),("query_a",&[48]),
 ("query_V1",&[40,187]),("query_V2",&[40,187]),("query_V3",&[10,187]),("query_w",&[3,187]),
];
/// Deterministic initialization, not a claim of functional equivalence.
/// Enumerate inherited coefficients row-major, repeat/truncate, and map the
/// coefficient RMS to a small fan-in-scaled unit. This carries signs and
/// variation from prior learning without a hand-assigned semantic axis.
fn inherited_query(source:&Tensor,shape:&[i64])->R<Tensor>{
    let n: i64=shape.iter().product();let flat=source.detach().flatten(0,-1);
    if !finite(&flat)||flat.numel()==0{return Err("missing finite inherited query coefficients".into())}
    let candidate=flat.repeat([(n+flat.numel() as i64-1)/(flat.numel() as i64)]).narrow(0,0,n);
    let rms=candidate.to_kind(Kind::Double).square().mean(Kind::Double).sqrt().double_value(&[]);
    if !rms.is_finite()||rms<=0.{return Err("no nonzero inherited query coefficients".into())}
    let fan=*shape.last().unwrap_or(&1) as f64;
    Ok((candidate*(0.25/(rms*fan.sqrt()))).reshape(shape).detach().set_requires_grad(true))
}
/// Native replacement changes the entire path measure, hence every mixed
/// historical moment is obsolete, while global accepted updates and every
/// historical parameter value remain intact. Reload is validation only.
pub fn migrate_native_v11(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{
    let prior=optimizer.native_geometry_version;
    if optimizer.coordinate_system!=NATIVE_COORDINATE_SYSTEM||!(9..=11).contains(&prior)||!live_native(params){return Err("unsupported query field source geometry".into())}
    let dormant:Vec<_>=DORMANT_PARAMETERS.iter().chain(V11_RETIRED.iter()).copied().collect();
    if dormant.iter().any(|n|!params.contains_key(*n)){return Err("missing inherited archived field parameter".into())}
    let sources=["rec.weight","condition_out.weight","condition_state.weight","tensor_target","tensor_phase","tensor_target","tensor_eye_input","tensor_eye_feedback","tensor_feedback","tensor_expression_effect"];
    let template=params.get("rec.weight").ok_or("missing original relation")?;
    if prior==11 {
        for (n,shape) in QUERY_PARAMETER_SHAPES {let x=params.get(n).ok_or("missing live query parameter")?;if x.size()!=shape||!x.requires_grad()||x.kind()!=template.kind()||x.device()!=template.device()||!finite(x){return Err(format!("invalid live query coordinate {n}"))}}
        if dormant.iter().any(|n|params[*n].requires_grad())||optimizer.moments.keys().any(|n|dormant.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str())){return Err("v11 dormant coordinates must be frozen".into())}
        return Ok(MigrationAudit{previous_geometry:prior,current_geometry:11,steps:optimizer.steps,dormant_parameters:dormant.iter().map(|n|(*n).into()).collect(),archived_dormant_moments:vec![],reset_changed_moments:vec![],retained_moments:optimizer.moments.keys().cloned().collect()})
    }
    if QUERY_PARAMETER_SHAPES.iter().any(|(n,_)|params.contains_key(*n)){return Err("partially migrated query coordinates".into())}
    let mut generated=Vec::new();
    for ((n,shape),source) in QUERY_PARAMETER_SHAPES.iter().zip(sources){
        let inherited=params.get(source).ok_or_else(||format!("missing inherited map {source}"))?;
        generated.push(((*n).to_string(),inherited_query(inherited,shape)?));
    }
    let reset=optimizer.moments.keys().cloned().collect();
    let archived=optimizer.moments.keys().filter(|n|dormant.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str())).cloned().collect();
    for n in &dormant{params.insert((*n).into(),params[*n].detach());}
    for (n,x) in generated{params.insert(n,x);}
    optimizer.moments.clear();optimizer.native_geometry_version=11;
    Ok(MigrationAudit{previous_geometry:prior,current_geometry:11,steps:optimizer.steps,dormant_parameters:dormant.iter().map(|n|(*n).into()).collect(),archived_dormant_moments:archived,reset_changed_moments:reset,retained_moments:vec![]})
}
/// One-time control coordinate rescaling. Preserve each affine row's sign
/// and direction while bounding its joint Euclidean coefficient norm by 1.
/// No physical range floor, forced read, added reward or hidden information.
/// This changes sampling probabilities, so all mixed path moments reset.
pub fn migrate_native_v12(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<(MigrationAudit,Vec<f64>)>{
    let prior=optimizer.native_geometry_version;
    if !(11..=12).contains(&prior)||optimizer.coordinate_system!=NATIVE_COORDINATE_SYSTEM||!live_native(params){return Err("v12 requires explicit native query field".into())}
    let dormant:Vec<_>=DORMANT_PARAMETERS.iter().chain(V11_RETIRED.iter()).copied().collect();
    if dormant.iter().any(|n|params.get(*n).is_none_or(|t|t.requires_grad()))||optimizer.moments.keys().any(|n|dormant.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str()))||QUERY_PARAMETER_SHAPES.iter().any(|(n,s)|params.get(*n).is_none_or(|t|!t.requires_grad()||t.size()!=*s||!finite(t))){return Err("invalid v12 native query active coordinates".into())}
    let mut audit=MigrationAudit{previous_geometry:prior,current_geometry:12,steps:optimizer.steps,dormant_parameters:dormant.iter().map(|n|(*n).into()).collect(),archived_dormant_moments:vec![],reset_changed_moments:vec![],retained_moments:optimizer.moments.keys().cloned().collect()};
    if prior==12{return Ok((audit,vec![]))}
    let w=params.get("observation_action.weight").ok_or("missing observation control matrix")?;
    let b=params.get("observation_action.bias").ok_or("missing observation control bias")?;
    if w.size()!=[12,19]||b.size()!=[12]||!finite(w)||!finite(b){return Err("invalid observation row units".into())}
    let norms=(w.to_kind(Kind::Double).square().sum_dim_intlist(&[1i64][..],false,Kind::Double)+b.to_kind(Kind::Double).square()).sqrt();
    let divisor=norms.clamp_min(1.);
    let scales=Vec::<f64>::try_from(&divisor.to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?;
    if scales.iter().any(|x|!x.is_finite()||*x<1.){return Err("invalid finite observation control conversion".into())}
    let nw=(w/&divisor.to_kind(w.kind()).reshape([12,1])).detach().set_requires_grad(w.requires_grad());
    let nb=(b/&divisor.to_kind(b.kind())).detach().set_requires_grad(b.requires_grad());
    params.insert("observation_action.weight".into(),nw);params.insert("observation_action.bias".into(),nb);
    audit.reset_changed_moments=optimizer.moments.keys().cloned().collect();optimizer.moments.clear();audit.retained_moments.clear();
    optimizer.native_geometry_version=12;
    Ok((audit,scales))
}
pub const QUERY_V13_SHAPES:[(&str,&[i64]);11]=[
 ("query_K",&[3,32,1312]),("query_A",&[1312,1312]),("query_C",&[1312,1312]),
 ("query_B",&[1312,90]),("query_D",&[1312,90]),("query_a",&[1312]),
 ("query_V1",&[40,2715]),("query_V2",&[40,2715]),("query_V3",&[10,2715]),("query_w",&[3,2715]),("query_k",&[3,32]),
];
/// Explicit embedding of c_old=[h48,q90,h_next48,1] into the enlarged chart.
pub fn v13_old_context_indices()->Vec<i64>{(0..187).map(|i|if i<48{i}else if i<138{1312+i-48}else if i<186{1402+i-138}else{2714}).collect()}
/// Small deterministic nonsemantic extension of inherited coefficients.
/// Mix using two independent integer index cycles, so repeated source blocks
/// do not force new coordinates to be identical. RMS scaling is only an
/// initialization unit; no runtime normalization, frozen direction or limit.
fn expanded_query(old:&Tensor,name:&str,shape:&[i64])->R<Tensor>{
    let n:i64=shape.iter().product();let fan=*shape.last().unwrap() as f64;
    let flat=old.detach().flatten(0,-1);let old_n=flat.numel() as i64;
    if old_n==0||!finite(&flat){return Err("nonfinite query expansion source".into())}
    let idx=Tensor::arange(n,(Kind::Int64,old.device()));
    let perm=(&idx*104729+idx.floor_divide_scalar(97)*8191+17).remainder(old_n);
    let phase=((&idx*65537+idx.floor_divide_scalar(101)*4051+13).remainder(1048573)).to_kind(Kind::Double);
    let source=flat.index_select(0,&perm).to_kind(Kind::Double);
    let seed=source*(phase*(2.*std::f64::consts::PI/1048573.)).cos();
    let rms=seed.square().mean(Kind::Double).sqrt().double_value(&[]);
    if !rms.is_finite()||rms<=0.{return Err(format!("no inherited nonzero expansion for {name}"))}
    let new=(seed*(0.01/(rms*fan.sqrt()))).to_kind(old.kind()).reshape(shape);
    no_grad(||{
        match name{
            "query_K"=>{new.narrow(2,0,48).copy_(old);},
            "query_A"|"query_C"=>{new.narrow(0,0,48).narrow(1,0,48).copy_(old);},
            "query_B"|"query_D"|"query_a"=>{new.narrow(0,0,48).copy_(old);},
            _=>{let indices=Tensor::from_slice(&v13_old_context_indices()).to_device(old.device());let mut v=new.shallow_clone();let _=v.index_copy_(1,&indices,old);}
        }
    });
    Ok(new.detach().set_requires_grad(true))
}
/// v12->v13: exact embedding of old learned coefficients, not proof of
/// dynamic equivalence. The old checkpoint stays available. Whole mixed
/// trajectory moments lose coordinate meaning and reset; global step stays.
pub fn migrate_native_v13(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{
    let prior=optimizer.native_geometry_version;
    if !(12..=13).contains(&prior)||optimizer.coordinate_system!=NATIVE_COORDINATE_SYSTEM||!live_native(params){return Err("v13 requires explicit calibrated query field".into())}
    let dormant:Vec<_>=DORMANT_PARAMETERS.iter().chain(V11_RETIRED.iter()).copied().collect();
    if dormant.iter().any(|n|params.get(*n).is_none_or(|t|t.requires_grad()))||optimizer.moments.keys().any(|n|dormant.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str())){return Err("v13 retired field must stay frozen".into())}
    let expected:&[(&str,&[i64])]=if prior==13{&QUERY_V13_SHAPES}else{&QUERY_PARAMETER_SHAPES};
    for(n,s)in expected {if params.get(*n).is_none_or(|t|t.size()!=*s||!t.requires_grad()||!finite(t)){return Err(format!("invalid v13 source parameter {n}"))}}
    let mut audit=MigrationAudit{previous_geometry:prior,current_geometry:13,steps:optimizer.steps,dormant_parameters:dormant.iter().map(|n|(*n).into()).collect(),archived_dormant_moments:vec![],reset_changed_moments:vec![],retained_moments:optimizer.moments.keys().cloned().collect()};
    if prior==13{return Ok(audit)}
    let mut generated=Vec::new();for(n,s)in QUERY_V13_SHAPES{let x=if n=="query_k"{if params.contains_key(n){return Err("partially migrated query direction bias".into())}Tensor::zeros(s,(params["query_K"].kind(),params["query_K"].device())).set_requires_grad(true)}else{expanded_query(&params[n],n,s)?};generated.push((n.to_string(),x));}
    for(n,x)in generated{params.insert(n,x);}
    audit.reset_changed_moments=optimizer.moments.keys().cloned().collect();optimizer.moments.clear();audit.retained_moments.clear();optimizer.native_geometry_version=13;
    Ok(audit)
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
/// pre-action baseline. Otherwise use the mathematically unbiased zero baseline:
/// b=0, with possibly high variance and no claim of actual improvement. Actual risk and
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
        }else{let i=indices[0];result[i]=Some(trials[i].actual_loss-trials[i].past_baseline.map_or(0.,|b|b.value));}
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
/// Numerator and fixed actual sample weight, never an already-normalized
/// microscopic batch mean. The denominator's unit belongs to its group:
/// actual physical pairs/observations or independent complete trajectories.
pub struct PooledLossGroup{pub name:String,pub numerator:Tensor,pub denominator:f64}
pub fn pool_loss_groups(batches:&[Vec<PooledLossGroup>])->R<Vec<LossGroup>>{
 let mut pool:BTreeMap<String,(Vec<Tensor>,f64)>=BTreeMap::new();
 for batch in batches{for g in batch{if g.name.is_empty()||!g.denominator.is_finite()||g.denominator<=0.||g.numerator.numel()!=1||!finite(&g.numerator){return Err("invalid actual pooled numerator/denominator".into());}let x=pool.entry(g.name.clone()).or_insert_with(||(vec![],0.));x.0.push(g.numerator.shallow_clone().reshape([]));x.1+=g.denominator;}}
 if pool.is_empty(){return Err("no actual weighted evidence".into());}
 pool.into_iter().map(|(name,(items,denominator))|{if !denominator.is_finite(){return Err("invalid total actual sample weight".into())}let kind=items[0].kind();Ok(LossGroup{name,loss:Tensor::stack(&items,0).sum(kind)/denominator})}).collect()
}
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
/// Square root of a positive block metric using the *previous* accepted
/// second moment and axis covariances. No momentum is treated as a metric.
/// All blocks are self-adjoint, strictly positive; the axis factors act on
/// distinct tensor axes and commute. Unknown blocks use identity.
fn metric_root(name:&str,x:&Tensor,axes:usize,opt:&OptimizerState)->R<Tensor>{
 let Some(m)=opt.moments.get(name)else{return Ok(x.shallow_clone())};
 if m.t==0||!(m.m.size()==x.size()||(x.dim()==m.m.dim()+1&&x.size()[1..]==m.m.size()))||m.covariance.len()!=axes{return Err(format!("invalid previous metric {name}"))}
 let v=&m.v/(1.-opt.beta2.powf(m.t as f64));let mut out=x*(v.clamp_min(0.).sqrt()+1e-8).pow_tensor_scalar(-0.5);
 if axes>0{for(k,axis)in (x.dim()-axes..x.dim()).enumerate(){let c=&m.covariance[k];let scale=c.diagonal(0,-2,-1).mean(c.kind()).clamp_min(1e-20);let reg=c/scale+Tensor::eye(c.size()[0],(c.kind(),c.device()))*0.1;let(e,q)=reg.linalg_eigh("L");let root=(&q*e.clamp_min(0.1).pow_tensor_scalar(-0.25/(axes as f64))).matmul(&q.transpose(0,1));out=out.movedim_int(axis as i64,-1).matmul(&root).movedim_int(-1,axis as i64);}}
 if !finite(&out){return Err("nonfinite positive metric transformation".into())}Ok(out)
}
fn chart_metric_root(chart:&EffectiveChart,x:&Tensor,opt:&OptimizerState)->R<Tensor>{
 let batched=x.dim()==2;let axis=if batched{1}else{0};let mut off=0;let mut pieces=vec![];
 for(name,size)in chart.names.iter().zip(&chart.sizes){
  let mut shape=chart.base[name].size();if batched{shape.insert(0,x.size()[0]);}
  let g=x.narrow(axis,off,*size as i64).reshape(&shape);off+=*size as i64;
  let d=if name=="code"&&chart.effective.is_some(){let(d,o,_,_)=chart.effective.as_ref().unwrap();let col=if batched{2}else{1};Tensor::cat(&[metric_root("readout_W",&g.narrow(col,0,*d),0,opt)?,metric_root("input_O",&g.narrow(col,*d,*o),0,opt)?],col)}else{metric_root(name,&g,tensor_axes(name),opt)?};
  // The coordinate count, not the number of existing tensor axes, defines this block. In particular a scalar parameter is [B] before repacking, and must become [B,1].
  pieces.push(if batched{d.reshape([x.size()[0],*size as i64])}else{d.reshape([*size as i64])});
 }
 Ok(Tensor::cat(&pieces,axis))
}
fn metric_common_direction(chart:&EffectiveChart,rows:&Tensor,opt:&OptimizerState)->R<Tensor>{
 let transformed=chart_metric_root(chart,rows,opt)?;
 let(q,_)=common_direction(&transformed)?;let mapped=chart_metric_root(chart,&q,opt)?;
 // Original covectors must agree after mapping, in finite precision.
 if rows.matmul(&mapped).max().double_value(&[])>1e-8{return Ok(common_direction(rows)?.0)}Ok(mapped)
}
/// Exact small active-set simplex minimum in normalized actual covectors.
/// A zero active direction means conflict or missing identifiable credit.
pub fn common_direction(rows:&Tensor)->R<(Tensor,Vec<f64>)>{
    if rows.dim()!=2 || rows.size()[0]==0 || rows.size()[1]==0 || !finite(rows){return Err("invalid actual covectors".into());}
    let norms_tensor=rows.norm_scalaropt_dim(2.,[1i64],false).to_kind(Kind::Double).to_device(tch::Device::Cpu);let all_norms=Vec::<f64>::try_from(&norms_tensor).map_err(|e|e.to_string())?;
    let active:Vec<i64>=all_norms.iter().enumerate().filter(|(_,n)|**n>1e-12).map(|(i,_)|i as i64).collect();
    if active.is_empty(){return Ok((Tensor::zeros_like(&rows.get(0)),all_norms))}
    if active.len()>64{return Err("too many independent objective groups for finite common-direction verification".into());}
    let u=Tensor::stack(&active.iter().map(|i|rows.get(*i)/all_norms[*i as usize]).collect::<Vec<_>>(),0);
    let gram=u.matmul(&u.transpose(0,1)).to_kind(Kind::Double);let k=active.len();
    if k>12 {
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
    // All subset solves remain on the model device. Batch equal-size faces
    // into one small solve, then bring back only finite objective scalars for
    // selecting the mathematically identical active set. Never materialize
    // millions of coordinates for losing faces.
    let mut best:Option<(f64,usize,Vec<i64>,Tensor)>=None;
    for m in 1..=k {
        let faces:Vec<(usize,Vec<i64>)>=(1..1usize<<k).filter(|mask|mask.count_ones() as usize==m).map(|mask|(mask,(0..k).filter(|i|mask&(1<<i)!=0).map(|i|i as i64).collect())).collect();
        let n=faces.len() as i64;let mm=m as i64;
        let indices:Vec<i64>=faces.iter().flat_map(|(_,ix)|ix.iter().flat_map(move |i|ix.iter().map(move |j|i*k as i64+j))).collect();
        let ids=Tensor::from_slice(&indices).to_device(gram.device());
        let g=gram.flatten(0,-1).index_select(0,&ids).reshape([n,mm,mm]);
        let a=&g+Tensor::eye(mm,(Kind::Double,gram.device()))*1e-12;
        let ones=Tensor::ones([n,mm,1],(Kind::Double,gram.device()));
        let w=Tensor::linalg_solve(&a,&ones,true).squeeze_dim(-1);
        let w=&w/w.sum_dim_intlist(&[1i64][..],true,Kind::Double);
        let valid=w.isfinite().all_dim(1,false).logical_and(&w.min_dim(1,false).0.ge(-1e-8));
        let w=w.clamp_min(0.);let w=&w/w.sum_dim_intlist(&[1i64][..],true,Kind::Double);
        let vals=w.unsqueeze(1).bmm(&g).bmm(&w.unsqueeze(2)).reshape([n]);
        let scores=vals.where_self(&valid,&Tensor::full_like(&vals,f64::INFINITY)).to_device(tch::Device::Cpu);
        let scores=Vec::<f64>::try_from(&scores).map_err(|e|e.to_string())?;
        for (i,v) in scores.into_iter().enumerate(){if !v.is_finite(){continue}let(mask,ix)=&faces[i];if best.as_ref().is_none_or(|b|v<b.0||(v==b.0&&*mask<b.1)){best=Some((v,*mask,ix.clone(),w.get(i as i64)));}}
    }
    let Some((_,_,ix,w))=best else{return Err("no finite common simplex direction".into())};
    let ti=Tensor::from_slice(&ix).to_device(u.device());let d=w.to_kind(u.kind()).unsqueeze(0).matmul(&u.index_select(0,&ti)).squeeze_dim(0);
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
pub fn verified_step<F>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],replay:F)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>> {
    verified_step_with_real_guard(params,optimizer,groups,replay,None)
}
/// Optional actual-risk guard. Its callback is responsible for genuine
/// matched external outcomes and fixed reference/tolerance, not proxy losses.
/// When supplied, the guard decides admissibility after finite local replay;
/// a worsening proxy alone is not a hard protection on established capability.
/// An independent frozen external evaluation is still necessary to claim
/// capability improvement; a callback used for candidate selection is training.
pub fn verified_step_with_real_guard<F>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],mut replay:F,mut real_guard:Option<&mut dyn FnMut(&BTreeMap<String,Tensor>)->R<bool>>)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>> {
    if groups.is_empty() || groups.iter().any(|g|g.loss.numel()!=1||!finite(&g.loss)){return Err("no valid scalar real outcome groups".into());} if optimizer.steps==u64::MAX || !optimizer.beta1.is_finite() || !optimizer.beta2.is_finite() || !(0.0..1.0).contains(&optimizer.beta1) || !(0.0..1.0).contains(&optimizer.beta2) {return Err("invalid optimizer state before transaction".into());}
    let names:BTreeSet<_>=groups.iter().map(|g|g.name.clone()).collect();if names.len()!=groups.len(){return Err("duplicate actual objective names".into());}
    if (11..=13).contains(&optimizer.native_geometry_version){if V11_RETIRED.iter().any(|n|params.get(*n).is_none_or(|t|t.requires_grad()))||optimizer.moments.keys().any(|n|V11_RETIRED.contains(&n.as_str()))||(if optimizer.native_geometry_version==13{&QUERY_V13_SHAPES[..]}else{&QUERY_PARAMETER_SHAPES[..]}).iter().any(|(n,s)|params.get(*n).is_none_or(|t|!t.requires_grad()||t.size()!=*s)){return Err("invalid active native query optimizer coordinates".into());}} if live_native(params) && (!(9..=NATIVE_GEOMETRY_VERSION).contains(&optimizer.native_geometry_version) || optimizer.coordinate_system!=NATIVE_COORDINATE_SYSTEM || DORMANT_PARAMETERS.iter().any(|k|params.get(*k).map(|t|t.requires_grad()).unwrap_or(true)) || optimizer.moments.keys().any(|n|DORMANT_PARAMETERS.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str()))) {return Err("live native optimization requires explicit versioned native migration".into());} let chart=EffectiveChart::new(params)?;
    let mut report=UpdateReport::rejected("no strict common improvement");report.objective_names=groups.iter().map(|g|g.name.clone()).collect();report.objective_values=groups.iter().map(|g|g.loss.reshape([]).double_value(&[])).collect();
    let run=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->R<Option<BTreeMap<String,Moment>>>{
        let rows=Tensor::stack(&groups.iter().enumerate().map(|(i,g)|chart.row(params,&g.loss,i+1<groups.len())).collect::<R<Vec<_>>>()?,0);
        let (euclidean,norms)=common_direction(&rows)?;report.gradient_norms=norms;let common=if optimizer.moments.is_empty(){euclidean}else{metric_common_direction(&chart,&rows,optimizer).unwrap_or(euclidean)};
        if norm(&common)<1e-8{return Ok(None);}
        let raw=-&common;let mut moments=clone_moments(&optimizer.moments);let mut off=0;let mut pieces=vec![];
        for (name,size) in chart.names.iter().zip(&chart.sizes){let g=raw.narrow(0,off,*size as i64).reshape(chart.base[name].size());off+=*size as i64;
            let d=if name=="code" && chart.effective.is_some(){let (d,o,_,_)=chart.effective.as_ref().unwrap();Tensor::cat(&[direction("readout_W",&g.narrow(1,0,*d),0,optimizer.beta1,optimizer.beta2,optimizer.steps,&mut moments)?,direction("input_O",&g.narrow(1,*d,*o),0,optimizer.beta1,optimizer.beta2,optimizer.steps,&mut moments)?],1)}else{direction(name,&g,tensor_axes(name),optimizer.beta1,optimizer.beta2,optimizer.steps,&mut moments)?};pieces.push(d.flatten(0,-1));}
        // The common direction already includes the square-root metric transformation. Momentum can determine scalar length only; never rotate the mapped common direction.
        let adaptive_norm=norm(&Tensor::cat(&pieces,0));let common_norm=norm(&common);
        let change=&common/common_norm*(optimizer.lr*adaptive_norm);
        if !finite(&change) || !optimizer.lr.is_finite() || optimizer.lr<=0.{return Err("invalid actual update".into());}
        let bad=|slopes:&Tensor|->bool {(0..groups.len()).any(|i|report.gradient_norms[i]>1e-12 && slopes.double_value(&[i as i64])>1e-10)};
        
        if bad(&rows.matmul(&change)){report.reason="moment/preconditioner conflict with actual common descent".into();return Ok(None);}
        report.verified_before=evaluate(&mut replay,params,&names)?;
        for scale in [1.,0.5,0.25,0.125,0.0625,0.03125,0.015625]{
            chart.write(params,&change,scale)?;set_candidate_version(&chart,params)?;
            let current=match evaluate(&mut replay,params,&names){Ok(v)=>v,Err(e)=>{report.reason=e;chart.restore(params)?;continue;}};
            let good=if let Some(guard)=real_guard.as_deref_mut(){no_grad(||guard(params))?}else{current.iter().zip(&report.verified_before).all(|(a,b)|a.value<=b.value+1e-8) && current.iter().zip(&report.verified_before).any(|(a,b)|a.value<b.value-1e-8)};
            if good {report.accepted=true;report.actual_scale=scale;report.verified_after=current;report.reason=if real_guard.is_some(){"finite candidate plus supplied actual-risk admissibility passed; independent capability evaluation still required"}else{"finite same-event objective replay passed; real capability improvement requires new actual tasks"}.into();report.accepted_update_norm=norm(&(&change*scale));let slopes=rows.matmul(&(&change*scale));report.slopes=(0..groups.len()).map(|i|slopes.double_value(&[i as i64])).collect();report.codec_version=codec_version(params);return Ok(Some(moments));}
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
    let mut terms=vec![];let mut seen=BTreeSet::new();for r in receipts{if !seen.insert(r.decision_id){return Err("duplicate actual decision credit".into());}let c=credits.iter().find(|c|c.decision_id==r.decision_id).ok_or("missing original selected action log-density")?;terms.push(causal_score_loss(c,r,*baselines.get(&r.decision_id).unwrap_or(&0.))?);}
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
    migrate_native_v9(&mut p,&mut opt).unwrap();let g=LossGroup{name:"real".into(),loss:p["rec.weight"].square()};let report=verified_step(&mut p,&mut opt,&[g],|m|Ok(vec![VerifiedLoss{name:"real".into(),value:m["rec.weight"].square().double_value(&[])}])).unwrap();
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
 #[test]fn unrelated_or_singleton_trials_use_actual_zero_or_past_baseline(){
    assert_eq!(policy_advantages(&[trial(1,1,1.,None),trial(2,2,0.,None)]).unwrap(),vec![Some(1.),Some(0.)]);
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





#[cfg(test)]mod unified1251_tests{
 use super::*;
 #[test]fn exact_pool_unequal_microbatches(){let x=Tensor::from(2f64).set_requires_grad(true);let a=vec![PooledLossGroup{name:"pair".into(),numerator:x.square(),denominator:1.}];let b=vec![PooledLossGroup{name:"pair".into(),numerator:(&x-1.).square()*3.,denominator:3.}];let g=pool_loss_groups(&[a,b]).unwrap();assert_eq!(g[0].loss.double_value(&[]),1.75);let d=Tensor::run_backward(&[&g[0].loss],&[&x],false,false).remove(0);assert_eq!(d.double_value(&[]),2.5);}
 #[test]fn metric_transform_before_common_preserves_counterexample(){let mut p=BTreeMap::new();p.insert("x".into(),Tensor::zeros([2],(Kind::Double,tch::Device::Cpu)).set_requires_grad(true));let mut moments=BTreeMap::new();moments.insert("x".into(),Moment{m:Tensor::zeros([2],(Kind::Double,tch::Device::Cpu)),v:Tensor::from_slice(&[0.0625f64,1.])*0.02,covariance:vec![],t:1});let o=OptimizerState{steps:1,lr:0.01,beta1:0.9,beta2:0.98,coordinate_system:"test".into(),native_geometry_version:9,moments};let chart=EffectiveChart::new(&p).unwrap();let rows=Tensor::from_slice(&[1f64,0.,-0.6,0.8]).reshape([2,2]);let euclidean=common_direction(&rows).unwrap().0;let wrong=&euclidean*Tensor::from_slice(&[4f64,1.]);assert!(rows.matmul(&wrong).max().double_value(&[])>0.);let actual=metric_common_direction(&chart,&rows,&o).unwrap();assert!(rows.matmul(&actual).max().double_value(&[])<0.);}
 #[test]fn singleton_unbiased_and_equal_actual_matched_zero(){let t=PolicyTrial{trial_id:1,condition_id:1,first_decision_seq:5,outcome_seq:8,actual_loss:1.,past_baseline:None};assert_eq!(policy_advantages(&[t]).unwrap(),vec![Some(1.)]);let t2=PolicyTrial{trial_id:2,first_decision_seq:10,outcome_seq:12,..t};assert_eq!(policy_advantages(&[t,t2]).unwrap(),vec![Some(0.),Some(0.)]);}
 #[test]fn zero_gradient_local_guard_is_still_evaluated(){let mut p=BTreeMap::new();p.insert("x".into(),Tensor::from(0f64).set_requires_grad(true));let mut o=OptimizerState{steps:0,lr:0.1,beta1:0.9,beta2:0.98,coordinate_system:"test".into(),native_geometry_version:9,moments:BTreeMap::new()};let g=vec![LossGroup{name:"proxy".into(),loss:(&p["x"]-1.).square()},LossGroup{name:"at_zero_grad".into(),loss:p["x"].square()}];let r=verified_step(&mut p,&mut o,&g,|p|Ok(vec![VerifiedLoss{name:"proxy".into(),value:(&p["x"]-1.).square().double_value(&[])},VerifiedLoss{name:"at_zero_grad".into(),value:p["x"].square().double_value(&[])}])).unwrap();assert!(!r.accepted);assert_eq!(p["x"].double_value(&[]),0.);}
}

#[cfg(test)]
mod actual_v9_217_migration {
    use super::*;
    #[test]
    fn retained_actual_217_values_and_moments(){
        let path=std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("private/native30_course_09i");
        let manifest=std::fs::read(path.join("manifest.json")).unwrap();let payload=std::fs::read(path.join("tensors.bin")).unwrap();
        let mut cp=crate::checkpoint::load_checkpoint(&path,tch::Device::Cpu).unwrap();assert_eq!(cp.optimizer.steps,217);
        let old=clone_moments(&cp.optimizer.moments);let parameters=clone_map(&cp.parameters);let working=cp.runtime.as_ref().unwrap().working.copy();let persistent=cp.runtime.as_ref().unwrap().persistent.copy();
        let a=migrate_native_v9(&mut cp.parameters,&mut cp.optimizer).unwrap();assert_eq!(a.previous_geometry,8);assert_eq!(a.current_geometry,9);assert_eq!(cp.optimizer.steps,217);
        for (n,t) in &cp.parameters{assert!(t.equal(&parameters[n]));}for(n,m)in &cp.optimizer.moments{let o=&old[n];assert_eq!(m.t,o.t);assert!(m.m.equal(&o.m)&&m.v.equal(&o.v));for(a,b)in m.covariance.iter().zip(&o.covariance){assert!(a.equal(b));}}
        assert!(working.equal(&cp.runtime.as_ref().unwrap().working)&&persistent.equal(&cp.runtime.as_ref().unwrap().persistent));
        assert_eq!(std::fs::read(path.join("manifest.json")).unwrap(),manifest);assert_eq!(std::fs::read(path.join("tensors.bin")).unwrap(),payload);
        println!("actual 217 v9: {} unchanged parameter tensors, {} retained old effective blocks, {} role-changed reset, dual H unchanged",cp.parameters.len(),a.retained_moments.len(),a.reset_changed_moments.len());
    }
}

#[cfg(test)]
mod query_v11_migration_tests{
    use super::*;
    #[test]
    fn actual_09j_query_migration_no_old_value_change_or_step_reset(){
        let path=std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("private/native31_course_09j");
        if !path.exists(){return;}
        let manifest=std::fs::read(path.join("manifest.json")).unwrap();let payload=std::fs::read(path.join("tensors.bin")).unwrap();
        let mut cp=crate::checkpoint::load_checkpoint(&path,tch::Device::Cpu).unwrap();
        let old=clone_map(&cp.parameters);let old_count=cp.optimizer.moments.len();let step=cp.optimizer.steps;
        let audit=migrate_native_v11(&mut cp.parameters,&mut cp.optimizer).unwrap();
        assert_eq!(audit.current_geometry,11);assert_eq!(step,219);assert_eq!(cp.optimizer.steps,step);
        assert_eq!(audit.reset_changed_moments.len(),old_count);assert!(cp.optimizer.moments.is_empty());assert_eq!(cp.parameters.len(),old.len()+10);
        for (n,x) in old {assert!(cp.parameters[&n].equal(&x));}
        for n in V11_RETIRED {assert!(!cp.parameters[n].requires_grad())}
        for(n,sh)in QUERY_PARAMETER_SHAPES {let x=&cp.parameters[n];assert_eq!(x.size(),sh);assert!(x.requires_grad()&&finite(x));let rms=x.to_kind(Kind::Double).square().mean(Kind::Double).sqrt().double_value(&[]);assert!((rms-0.25/(*sh.last().unwrap() as f64).sqrt()).abs()<1e-6);}
        let first=clone_map(&cp.parameters);let again=migrate_native_v11(&mut cp.parameters,&mut cp.optimizer).unwrap();assert!(again.reset_changed_moments.is_empty());
        for(n,x)in first{assert!(cp.parameters[&n].equal(&x));}
        assert_eq!(std::fs::read(path.join("manifest.json")).unwrap(),manifest);assert_eq!(std::fs::read(path.join("tensors.bin")).unwrap(),payload);
        println!("actual 09j geometry11: {} unchanged old values, 10 inherited query values, {} historical moments reset, steps {}",cp.parameters.len()-10,old_count,step);
    }
}
#[cfg(test)]
mod query_v12_migration_tests{
    use super::*;
    #[test]
    fn actual_09l_observation_joint_units_no_unrelated_change(){
        let path=std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("private/native33_v11_09l");
        if !path.exists(){return;}
        let manifest=std::fs::read(path.join("manifest.json")).unwrap();let payload=std::fs::read(path.join("tensors.bin")).unwrap();
        let mut cp=crate::checkpoint::load_checkpoint(&path,tch::Device::Cpu).unwrap();
        let old=clone_map(&cp.parameters);let old_count=cp.optimizer.moments.len();let step=cp.optimizer.steps;
        let (audit,scales)=migrate_native_v12(&mut cp.parameters,&mut cp.optimizer).unwrap();
        assert_eq!(audit.current_geometry,12);assert_eq!(step,218);assert_eq!(cp.optimizer.steps,step);
        assert_eq!(audit.reset_changed_moments.len(),old_count);assert!(cp.optimizer.moments.is_empty());assert_eq!(cp.parameters.len(),old.len());assert_eq!(scales.len(),12);
        for (n,x) in &old {if n!="observation_action.weight"&&n!="observation_action.bias"{assert!(cp.parameters[n].equal(x));}}
        let w=&cp.parameters["observation_action.weight"];let b=&cp.parameters["observation_action.bias"];
        let d=Tensor::from_slice(&scales).to_kind(w.kind());
        assert!((w*&d.reshape([12,1])-&old["observation_action.weight"]).abs().max().double_value(&[])<2e-6);
        assert!((b*&d-&old["observation_action.bias"]).abs().max().double_value(&[])<2e-6);
        let norms=(w.to_kind(Kind::Double).square().sum_dim_intlist(&[1i64][..],false,Kind::Double)+b.to_kind(Kind::Double).square()).sqrt();
        assert!(norms.max().double_value(&[])<=1.000001);
        let first=clone_map(&cp.parameters);let (_,scales2)=migrate_native_v12(&mut cp.parameters,&mut cp.optimizer).unwrap();assert!(scales2.is_empty());
        for(n,x)in first{assert!(cp.parameters[&n].equal(&x));}
        assert_eq!(std::fs::read(path.join("manifest.json")).unwrap(),manifest);assert_eq!(std::fs::read(path.join("tensors.bin")).unwrap(),payload);
        println!("actual 09l geometry12: observation positive row divisors {:?}, {} historical moments reset, steps {}",scales,old_count,step);
    }
}
#[cfg(test)]
mod query_v13_migration_tests{
    use super::*;
    #[test]
    fn actual_v12_expansion_old_coordinates_and_nonzero_new_trainable(){
        let path=std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("private/native34_v12_info_1m_218");
        if !path.exists(){return;}
        let manifest=std::fs::read(path.join("manifest.json")).unwrap();let payload=std::fs::read(path.join("tensors.bin")).unwrap();
        let mut cp=crate::checkpoint::load_checkpoint(&path,tch::Device::Cpu).unwrap();
        let old=clone_map(&cp.parameters);let step=cp.optimizer.steps;let moment_count=cp.optimizer.moments.len();
        let old_count=cp.parameters.values().filter(|x|x.requires_grad()).map(Tensor::numel).sum::<usize>();
        let audit=migrate_native_v13(&mut cp.parameters,&mut cp.optimizer).unwrap();
        assert_eq!(step,218);assert_eq!(audit.current_geometry,13);assert_eq!(cp.optimizer.steps,step);assert_eq!(audit.reset_changed_moments.len(),moment_count);
        for (name,x) in &old {if !name.starts_with("query_"){assert!(cp.parameters[name].equal(x));}}
        let idx=Tensor::from_slice(&v13_old_context_indices());
        for(n,sh)in QUERY_V13_SHAPES{
            let x=&cp.parameters[n];assert_eq!(x.size(),sh);assert!(x.requires_grad()&&finite(x));
            if n=="query_k"{assert_eq!(x.abs().max().double_value(&[]),0.);continue;}
            let mut mask=Tensor::zeros_like(x);
            let embedded=match n{
                "query_K"=>{let _=mask.narrow(2,0,48).fill_(1.);x.narrow(2,0,48)},
                "query_A"|"query_C"=>{let _=mask.narrow(0,0,48).narrow(1,0,48).fill_(1.);x.narrow(0,0,48).narrow(1,0,48)},
                "query_B"|"query_D"|"query_a"=>{let _=mask.narrow(0,0,48).fill_(1.);x.narrow(0,0,48)},
                _=>{let _=mask.index_fill_(1,&idx,1.);x.index_select(1,&idx)}
            };
            assert!(embedded.equal(&old[n]),"{n} old coordinate changed");
            let new=x.masked_select(&mask.eq(0.));assert!(new.numel()>0&&new.std(false).double_value(&[])>0.);assert!(new.abs().max().double_value(&[])>0.);
        }
        let new_count=cp.parameters.values().filter(|x|x.requires_grad()).map(Tensor::numel).sum::<usize>();
        let expected_add:usize=QUERY_V13_SHAPES.iter().zip(QUERY_PARAMETER_SHAPES).map(|((_,a),(_,b))|(a.iter().product::<i64>()-b.iter().product::<i64>()) as usize).sum::<usize>()+96;
        assert_eq!(new_count-old_count,expected_add);
        let again=migrate_native_v13(&mut cp.parameters,&mut cp.optimizer).unwrap();assert!(again.reset_changed_moments.is_empty());
        assert_eq!(std::fs::read(path.join("manifest.json")).unwrap(),manifest);assert_eq!(std::fs::read(path.join("tensors.bin")).unwrap(),payload);
        println!("actual v13 query expansion: old trainable {}, new trainable {}, added {}, step {}",old_count,new_count,expected_add,step);
    }
}
#[cfg(test)]
mod batched_optimizer_math_tests{
 use super::*;
 #[test] fn cuda_actual_v13_metric_scalar_block_after_observation(){
    assert!(crate::device::cuda_available().unwrap(),"actual CUDA required");
    let dev=tch::Device::Cuda(0);
    let path=std::path::Path::new("private/native36_v13_parallel_09n");
    let mut cp=crate::checkpoint::load_checkpoint(path,dev).unwrap();
    assert_eq!(cp.optimizer.steps,226);assert_eq!(cp.optimizer.native_geometry_version,13);
    let state=cp.runtime.take().unwrap();
    let mut s=crate::runtime::Session::new(crate::field::Model::new_at(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength,13).unwrap(),state.working,Some(state.persistent)).unwrap();
    let source=s.publish_available(&crate::physical::RawSource::text("actual measured CUDA scalar-coordinate regression"),0.,None).unwrap();
    let n=s.available()[0].pairs;
    let mut c=s.model.observation_control(s.working(),n,0.,0.,false).unwrap();
    c.mode=0;c.center=n/2;c.radius=2;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=s.working().sum(s.working().kind())*0.;
    let id=s.start_observation(source,c,0.,false).unwrap();s.complete_observation(id,0.03,false).unwrap();
    let groups=s.actual_objectives(&[]).unwrap();assert!(groups.len()>=2);
    let chart=EffectiveChart::new(&s.model.parameters).unwrap();
    let scalars=chart.names.iter().filter(|k|chart.base[*k].dim()==0).cloned().collect::<Vec<_>>();assert!(!scalars.is_empty());
    let rows=Tensor::stack(&groups.iter().enumerate().map(|(i,g)|chart.row(&s.model.parameters,&g.loss,i+1<groups.len()).unwrap()).collect::<Vec<_>>(),0);
    let batch=chart_metric_root(&chart,&rows,&cp.optimizer).unwrap();
    let serial=Tensor::stack(&(0..rows.size()[0]).map(|i|chart_metric_root(&chart,&rows.get(i),&cp.optimizer).unwrap()).collect::<Vec<_>>(),0);
    let rel=(&batch-&serial).abs().max().double_value(&[])/(1.+serial.abs().max().double_value(&[]));assert!(rel<1e-5,"actual scalar block relative error {rel}");
    let d=metric_common_direction(&chart,&rows,&cp.optimizer).unwrap();assert!(finite(&d));
    let slopes=rows.matmul(&d);println!("actual 226 CUDA, {} objective groups, scalar blocks {:?}, shape {:?}, relative error {}, max slope {}",groups.len(),scalars,batch.size(),rel,slopes.max().double_value(&[]));
 }
 #[test] fn batched_metric_and_gpu_small_faces_keep_common_descent(){
    let dev=if tch::Cuda::is_available(){tch::Device::Cuda(0)}else{tch::Device::Cpu};
    let mut p=BTreeMap::new();p.insert("tensor_brain_read".into(),Tensor::zeros([2,2,2],(Kind::Double,dev)).set_requires_grad(true));
    let mut ms=BTreeMap::new();let cov=Tensor::from_slice(&[2.,0.2,0.2,1.]).to_device(dev).reshape([2,2]);
    ms.insert("tensor_brain_read".into(),Moment{m:Tensor::zeros([2,2,2],(Kind::Double,dev)),v:Tensor::from(0.5f64).to_device(dev),covariance:vec![cov.shallow_clone(),cov.shallow_clone(),cov],t:1});
    let opt=OptimizerState{steps:1,lr:0.01,beta1:0.9,beta2:0.98,coordinate_system:"test".into(),native_geometry_version:9,moments:ms};let chart=EffectiveChart::new(&p).unwrap();
    let rows=Tensor::from_slice(&[1.,0.2,0.3,0.4,0.2,0.1,0.1,0.2, -0.1,0.7,0.6,0.1,0.1,0.2,0.3,0.4, 0.2,-0.1,0.8,0.2,0.3,0.5,0.4,0.2]).to_device(dev).reshape([3,8]);
    let batch=chart_metric_root(&chart,&rows,&opt).unwrap();
    let serial=Tensor::stack(&(0..3).map(|i|chart_metric_root(&chart,&rows.get(i),&opt).unwrap()).collect::<Vec<_>>(),0);
    assert!((&batch-&serial).abs().max().double_value(&[])<1e-12);
    let dir=metric_common_direction(&chart,&rows,&opt).unwrap();
    assert!(rows.matmul(&dir).max().double_value(&[])<0.);
 }
}