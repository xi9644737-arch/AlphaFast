//! One causally-scored, transactional optimizer for the shared native field.
//! Historical covariance coordinates are preserved; no token target, future
//! target before its event, or fabricated inactive branch enters this path.
use std::collections::{BTreeMap, BTreeSet};
use crate::checkpoint::{AcceptedCovectorTrust, AcceptedEffectiveRankTrust, FiniteDirectionHint, Moment, OptimizerState};
use tch::{no_grad, Kind, Tensor};

type R<T> = Result<T, String>;
const CHART: [&str;4] = ["code","rec.weight","sensor.weight","visual_residual"];
const VERSION: &str = "physical_codec.version_counter";
pub const NATIVE_GEOMETRY_VERSION:u64=21;
pub const NATIVE_COORDINATE_SYSTEM:&str="native_relation_event_direct_v2";
pub const NATIVE_COVECTOR_SYSTEM:&str="native_relation_event_covector_v3";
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
/// v14 is a new forward semantics on the same active tensor chart.
/// Historical accepted moments are a warm start, not an exact conjugacy
/// of the old and new dynamics. No tensor, optimizer moment, or step is
/// rewritten. Only the version tag changes after the entire contract passes.
pub fn migrate_native_v14(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{migrate_warm_geometry(params,optimizer,14)}
/// Explicit, conditional v15 orthogonal read candidate; same tensor chart,
/// preserved warm moments, but no dynamical conjugacy or default promotion.
pub fn migrate_native_v15(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{migrate_warm_geometry(params,optimizer,15)}
fn migrate_warm_geometry(params:&BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,target:u64)->R<MigrationAudit>{
    let prior=optimizer.native_geometry_version;
    let covector=(16..=21).contains(&target)&&(prior==target||(target==20&&prior==19)||(target==21&&prior==20))&&optimizer.coordinate_system==NATIVE_COVECTOR_SYSTEM;
    if !(target-1..=target).contains(&prior)||(!covector&&optimizer.coordinate_system!=NATIVE_COORDINATE_SYSTEM)||!live_native(params)||params.len()!=(if target>=19{83}else if target>=18{80}else{79}){return Err(format!("v{target} requires complete adjacent active geometry"))}
    let dormant:Vec<_>=DORMANT_PARAMETERS.iter().chain(V11_RETIRED.iter()).copied().collect();
    if dormant.iter().any(|n|params.get(*n).is_none_or(|t|t.requires_grad()))||optimizer.moments.keys().any(|n|dormant.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str())){return Err(format!("v{target} retired field must remain frozen"))}
    let template=params.get("query_A").ok_or("missing wide query relation")?;
    if target>=19{v19_eye_shapes(params)?;}
    for(n,sh)in QUERY_V13_SHAPES{if params.get(n).is_none_or(|t|t.size()!=sh||!t.requires_grad()||t.kind()!=template.kind()||t.device()!=template.device()||!finite(t)){return Err(format!("invalid v{target} inherited active coordinate {n}"))}}
    if !optimizer.lr.is_finite()||optimizer.lr<=0.||!optimizer.beta1.is_finite()||!optimizer.beta2.is_finite()||!(0. ..1.).contains(&optimizer.beta1)||!(0. ..1.).contains(&optimizer.beta2){return Err("invalid inherited warm optimizer hyperparameters".into())}
    for(name,m)in &optimizer.moments{
        let base=if covector{name.strip_suffix("#native_h").or_else(||name.strip_suffix("#physical_receipt")).unwrap_or(name)}else{name};
        let p=params.get(base).ok_or_else(||format!("missing v{target} warm coordinate {name}"))?;
        let mut shape=p.size();if covector{if let Some((axis,old,new,suffix))=native_split(base,&shape){if name!=base&&name!=&format!("{base}{suffix}"){return Err(format!("invalid v{target} split moment {name}"))}shape[axis]=if name==base{old}else{new-old};}else if name!=base{return Err(format!("invalid v{target} split moment {name}"))}}
        let axes=tensor_axes(base);
        let same=|x:&Tensor|x.kind()==p.kind()&&x.device()==p.device()&&finite(x);
        if !p.requires_grad()||!same(&m.m)||m.m.size()!=shape||!same(&m.v)||(axes==0&&m.v.size()!=shape)||(axes>0&&m.v.numel()!=1)||m.v.lt(0.).any().int64_value(&[])!=0||m.t==0||m.t>optimizer.steps||m.covariance.len()!=axes||axes>p.dim(){return Err(format!("invalid v{target} warm moment {name}"))}
        for(k,c)in m.covariance.iter().enumerate(){let dim=p.size()[p.dim()-axes+k];if !same(c)||c.size()!=[dim,dim]{return Err(format!("invalid v{target} warm covariance {name}/{k}"))}}
    }
    optimizer.native_geometry_version=target;
    Ok(MigrationAudit{previous_geometry:prior,current_geometry:target,steps:optimizer.steps,dormant_parameters:dormant.iter().map(|n|(*n).into()).collect(),archived_dormant_moments:vec![],reset_changed_moments:vec![],retained_moments:optimizer.moments.keys().cloned().collect()})
}
/// Existing read maps expand their actual state-input axis only, never the
/// trailing 2x2x2 tensor axes. No added parameter names or semantic modules.
pub const V16_READ_EXPANSION:[(&str,usize,&[i64],&[i64]);6]=[
 ("tensor_feedback",1,&[16,480,2,2,2],&[16,644,2,2,2]),
 ("brain_motor",1,&[96,360,2,2,2],&[96,524,2,2,2]),
 ("tensor_world_intent",2,&[6,2,360,2,2,2],&[6,2,524,2,2,2]),
 ("tensor_expression_effect",1,&[2,360,2,2,2],&[2,524,2,2,2]),
 ("brain_risk",1,&[1,360,2,2,2],&[1,524,2,2,2]),
 ("future_readout.weight",1,&[48,360],&[48,524]),
];
/// Existing native read splits plus v17 physical-receipt-only input. This
/// helper is shape-aware so historical v16 reproduction never gains a new
/// eye domain. Return (true axis, old width, new width, fresh moment suffix).
fn native_split(name:&str,shape:&[i64])->Option<(usize,i64,i64,&'static str)>{
 if name=="tensor_eye_input"&&shape==[120,144,2,2,2]{return Some((1,48,144,"#physical_receipt"))}
 V16_READ_EXPANSION.iter().find(|(n,_,_,_)|*n==name).map(|(_,axis,old,new)|(*axis,old[*axis],new[*axis],"#native_h"))
}
fn v17_eye_shape(params:&BTreeMap<String,Tensor>,expanded:bool)->R<()>{
 let width=if expanded{144}else{48};let x=params.get("tensor_eye_input").ok_or("missing actual eye input map")?;
 if x.size()!=[120,width,2,2,2]||!x.requires_grad(){return Err("invalid native v17 eye physical receipt coordinate".into())}Ok(())
}
fn v16_read_shapes(params:&BTreeMap<String,Tensor>,expanded:bool)->R<()> {
 for (n,_,old,new) in V16_READ_EXPANSION{let expected=if expanded{new}else{old};if params.get(n).is_none_or(|p|p.size()!=expected||!p.requires_grad()){return Err(format!("invalid v16 read input shape {n}"))}}
 Ok(())
}
fn append_zero_axis(x:&Tensor,axis:usize,new_width:i64)->Tensor{
 let mut shape=x.size();shape[axis]=new_width-shape[axis];
 Tensor::cat(&[x.detach(),Tensor::zeros(&shape,(x.kind(),x.device()))],axis as i64)
}
/// v14 -> v16, explicitly skips the rejected v15 orthogonal candidate.
/// All allocations and validation occur in temporary maps; on any failure
/// the input parameter values, moments and geometry remain untouched.
/// Appended first/diagonal moments are zero, shared scalar/tensor-mode
/// moments and per-block clock are retained as a warm start. The shared
/// clock is not an exact bias-correction age for the new coordinates.
pub fn migrate_native_v16(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{
 let prior=optimizer.native_geometry_version;if !matches!(prior,14|16){return Err("v16 requires actual v14 parent or explicit v16 continuation; v15 rejected".into())}
 v16_read_shapes(params,prior==16)?;v17_eye_shape(params,false)?;
 if V16_READ_EXPANSION.iter().any(|(n,_,_,_)|!finite(&params[*n])){return Err("nonfinite inherited read map".into())}
 if prior==16{return migrate_warm_geometry(params,optimizer,16)}
 let mut staged:BTreeMap<String,Tensor>=params.iter().map(|(n,p)|(n.clone(),p.shallow_clone())).collect();
 let mut staged_opt=OptimizerState{trust:optimizer.trust,effective_rank_trust:optimizer.effective_rank_trust,line_trust:optimizer.line_trust,moment_risk_revision:optimizer.moment_risk_revision,steps:optimizer.steps,lr:optimizer.lr,beta1:optimizer.beta1,beta2:optimizer.beta2,coordinate_system:optimizer.coordinate_system.clone(),native_geometry_version:prior,moments:optimizer.moments.iter().map(|(n,m)|(n.clone(),Moment{m:m.m.shallow_clone(),v:m.v.shallow_clone(),covariance:m.covariance.iter().map(Tensor::shallow_clone).collect(),t:m.t})).collect()};
 let _=migrate_warm_geometry(&staged,&mut staged_opt,14)?;
 for(n,axis,_,new) in V16_READ_EXPANSION {
   let width=new[axis];let p=&staged[n];
   let grown=append_zero_axis(p,axis,width).set_requires_grad(p.requires_grad());
   staged.insert(n.into(),grown);
   if let Some(m)=staged_opt.moments.get_mut(n){
      m.m=append_zero_axis(&m.m,axis,width);
      if tensor_axes(n)==0{m.v=append_zero_axis(&m.v,axis,width);}
      // Scalar v and last-three 2x2 mode covariances retain exact values.
   }
 }
 v16_read_shapes(&staged,true)?;
 staged_opt.native_geometry_version=16;
 let mut audit=migrate_warm_geometry(&staged,&mut staged_opt,16)?;audit.previous_geometry=prior;
 // Commit only after every expanded coordinate and historical moment passes.
 *params=staged;*optimizer=staged_opt;Ok(audit)
}

/// One actual v16 -> v17 expansion, no new operator or parameter name.
/// Original 48 input coordinates and raw covector moment remain exact,
/// fresh 96 physical receipt coordinates start zero and acquire their own
/// actual moment age only on a nonzero real gradient. Direct-v2 historical
/// prior stays explicit and is zero-extended for the legacy prior slicer.
pub fn migrate_native_v17(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{
 let prior=optimizer.native_geometry_version;if !matches!(prior,16|17){return Err("v17 requires actual v16 parent or explicit v17 continuation".into())}
 v16_read_shapes(params,true)?;v17_eye_shape(params,prior==17)?;
 if !finite(&params["tensor_eye_input"]){return Err("nonfinite actual eye input inheritance".into())}
 if prior==17{return migrate_warm_geometry(params,optimizer,17)}
 let mut staged:BTreeMap<String,Tensor>=params.iter().map(|(n,p)|(n.clone(),p.shallow_clone())).collect();
 let mut staged_opt=OptimizerState{trust:optimizer.trust,effective_rank_trust:optimizer.effective_rank_trust,line_trust:optimizer.line_trust,moment_risk_revision:optimizer.moment_risk_revision,steps:optimizer.steps,lr:optimizer.lr,beta1:optimizer.beta1,beta2:optimizer.beta2,coordinate_system:optimizer.coordinate_system.clone(),native_geometry_version:prior,moments:optimizer.moments.iter().map(|(n,m)|(n.clone(),Moment{m:m.m.shallow_clone(),v:m.v.shallow_clone(),covariance:m.covariance.iter().map(Tensor::shallow_clone).collect(),t:m.t})).collect()};
 let _=migrate_warm_geometry(&staged,&mut staged_opt,16)?;
 let x=&staged["tensor_eye_input"];let grown=append_zero_axis(x,1,144).set_requires_grad(true);staged.insert("tensor_eye_input".into(),grown);
 if staged_opt.coordinate_system==NATIVE_COORDINATE_SYSTEM{if let Some(m)=staged_opt.moments.get_mut("tensor_eye_input"){m.m=append_zero_axis(&m.m,1,144);}}
 // No new t=0 moment is invented. Existing covector_v3 old48 block exact.
 v17_eye_shape(&staged,true)?;staged_opt.native_geometry_version=17;
 let mut audit=migrate_warm_geometry(&staged,&mut staged_opt,17)?;audit.previous_geometry=prior;
 *params=staged;*optimizer=staged_opt;Ok(audit)
}
/// V18 is an interface coordinate migration, not a new native brain.
/// Preserve the actual previous effective physical scale exactly as a
/// frozen gauge origin. At ζ=0 the same actual raw draw is bit-identical.
pub fn migrate_native_v18(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{
 let prior=optimizer.native_geometry_version;
 if !matches!(prior,17|18){return Err("v18 requires actual closed v17 parent or v18 continuation".into())}
 v16_read_shapes(params,true)?;v17_eye_shape(params,true)?;
 if prior==18{
   let a=params.get("motor_scale_anchor").ok_or("missing actual physical noise origin")?;
   if !a.size().is_empty()||a.requires_grad()||a.kind()!=params["motor_logscale"].kind()||a.device()!=params["motor_logscale"].device()||!finite(a)||a.double_value(&[])<=0.{return Err("invalid frozen physical noise origin".into())}
   return migrate_warm_geometry(params,optimizer,18)
 }
 let _=migrate_native_v17(params,optimizer)?;
 let old=&params["motor_logscale"];
 let anchor=(old.softplus()+1e-4).detach();let z=Tensor::zeros_like(old).set_requires_grad(true);
 if !finite(&anchor)||anchor.double_value(&[])<=0.||!anchor.equal(&(&anchor.to_kind(Kind::Double)*z.to_kind(Kind::Double).exp()).to_kind(old.kind())){return Err("actual previous physical scale cannot be represented exactly in new log coordinate".into())}
 params.insert("motor_scale_anchor".into(),anchor);params.insert("motor_logscale".into(),z);
 optimizer.native_geometry_version=18;
 let mut result=migrate_warm_geometry(params,optimizer,18)?;result.previous_geometry=prior;
 Ok(result)
}

const V19_EYE_COORDINATES:[(&str,&[i64]);3]=[
    ("tensor_eye_command",&[120,54,2,2,2]),
    ("observation_phase_dispersion.weight",&[2,19]),
    ("observation_phase_dispersion.bias",&[2]),
];
fn v19_eye_shapes(params:&BTreeMap<String,Tensor>)->R<()>{
    let template=params.get("observation_action.weight").ok_or("missing old observation action")?;
    for (name,shape) in V19_EYE_COORDINATES{
        if params.get(name).is_none_or(|p|p.size()!=shape||!p.requires_grad()||p.kind()!=template.kind()
            ||p.device()!=template.device()||!finite(p)){return Err(format!("invalid V19 native eye coordinate {name}"));}
    }
    Ok(())
}
/// One native action-map row factorization, no new semantic head. The
/// inactive raw rows 5/8 are replaced by new zero row coordinates in the
/// V19 physical command. The old map and all old moments stay untouched;
/// new coordinates receive their own t only from actual gradients.
pub fn migrate_native_v19(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{
    let prior=optimizer.native_geometry_version;
    if !matches!(prior,18|19){return Err("v19 requires actual closed v18 parent or v19 continuation".into())}
    if prior==19{return migrate_warm_geometry(params,optimizer,19)}
    let mut staged:BTreeMap<String,Tensor>=params.iter().map(|(n,p)|(n.clone(),p.shallow_clone())).collect();
    let mut staged_opt=OptimizerState{trust:optimizer.trust,effective_rank_trust:optimizer.effective_rank_trust,line_trust:optimizer.line_trust,moment_risk_revision:optimizer.moment_risk_revision,
        steps:optimizer.steps,lr:optimizer.lr,beta1:optimizer.beta1,beta2:optimizer.beta2,coordinate_system:optimizer.coordinate_system.clone(),
        native_geometry_version:prior,moments:optimizer.moments.iter().map(|(n,m)|(n.clone(),Moment{
            m:m.m.shallow_clone(),v:m.v.shallow_clone(),covariance:m.covariance.iter().map(Tensor::shallow_clone).collect(),t:m.t})).collect()};
    let _=migrate_native_v18(&mut staged,&mut staged_opt)?;
    for name in ["observation_action.weight","observation_action.bias"]{
        if let Some(m)=staged_opt.moments.get(name){
            for x in [&m.m,&m.v]{
                if [5,8].iter().any(|&row|x.select(0,row).ne(0.).any().int64_value(&[])!=0){
                    return Err("inactive historical phase rows have nonzero prior moments; no unapproved reset".into())
                }
            }
        }
    }
    let kind=staged["observation_action.weight"].kind();let device=staged["observation_action.weight"].device();
    for (name,shape) in V19_EYE_COORDINATES{
        if staged.contains_key(name){return Err("partial V19 migration".into())}
        staged.insert(name.into(),Tensor::zeros(shape,(kind,device)).set_requires_grad(true));
    }
    v19_eye_shapes(&staged)?;
    staged_opt.native_geometry_version=19;
    let mut audit=migrate_warm_geometry(&staged,&mut staged_opt,19)?;audit.previous_geometry=prior;
    *params=staged;*optimizer=staged_opt;Ok(audit)
}
/// V20 keeps the exact native storage and changes only the actual receipt
/// transport law. Historical covectors are retained verbatim as prior;
/// current revision12 calibrates from actual g only on accepted learning.
pub fn migrate_native_v20(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{
    if !matches!(optimizer.native_geometry_version,19|20){return Err("v20 requires actual closed v19 parent or v20 continuation".into())}
    migrate_warm_geometry(params,optimizer,20)
}
pub fn migrate_native_v21(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState)->R<MigrationAudit>{if !matches!(optimizer.native_geometry_version,20|21){return Err("v21 requires actual closed v20 parent or v21 continuation".into())}migrate_warm_geometry(params,optimizer,21)}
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
// Actual task credit may carry an unconditional CV numerator on a tile with no scored trials.
// Its global support remains strictly positive; the internal CV-only group uses predeclared K.
fn valid_local_support(name:&str,d:f64)->bool{d.is_finite()&&(d>0.||(d==0.&&matches!(name,"actual_task_credit"|"actual_task_credit_cv")))}
pub fn pool_loss_groups(batches:&[Vec<PooledLossGroup>])->R<Vec<LossGroup>>{
 let mut pool:BTreeMap<String,(Vec<Tensor>,f64)>=BTreeMap::new();
 for batch in batches{for g in batch{if g.name.is_empty()||!valid_local_support(&g.name,g.denominator)||g.numerator.numel()!=1||!finite(&g.numerator){return Err("invalid actual pooled numerator/denominator".into());}let x=pool.entry(g.name.clone()).or_insert_with(||(vec![],0.));x.0.push(g.numerator.to_kind(Kind::Double).reshape([]));x.1+=g.denominator;}}
 if pool.is_empty(){return Err("no actual weighted evidence".into());}
 pool.into_iter().map(|(name,(items,denominator))|{if !denominator.is_finite()||denominator<=0.{return Err("invalid total actual sample weight".into())}Ok(LossGroup{name,loss:Tensor::stack(&items,0).sum(Kind::Double)/denominator})}).collect()
}
/// Composite score, not an independent-likelihood factorization. Each group
/// already uses actual pooled support. Average within each evidence family,
/// then across present families. Native dimensionless scores use unit 1;
/// squared physical [-1,1] coordinate residuals use full squared span 4.
fn evidence_family(n:&str)->(usize,f64){match n{
 "actual_prior_measurement"|"actual_condition_measurement"|"actual_future_physical_feedback"=>(0,4.),
 "actual_action_risk"|"actual_world_prediction"=>(0,1.),
 "actual_demonstrated_physical_drive"|"actual_acquired_teacher_physical_drive"=>(1,4.),
 "actual_verified_complete_expression"|"actual_verified_expression_log_surprisal"|"actual_certified_physical_log_surprisal"|"actual_preproposal_certified_physical_log_surprisal"|"actual_signed_wire_correction"|"actual_certified_physical_likelihood"|"actual_sampled_port_distance"|"actual_certified_sampled_target_disc"|"actual_preproposal_certified_intent_mass"|"actual_port_preserve_legal"|"actual_relative_expression"=>(1,1.),
 "actual_verified_complete_boundary"|"actual_demonstrated_boundary"|"actual_acquired_teacher_boundary"|"actual_preproposal_boundary"|"actual_port_preserve_boundary"=>(2,1.),
 "actual_observation_expression_credit"|"actual_information_credit"|"actual_verified_demonstrator_decision"|"actual_terminal_paired_preference"|"actual_task_credit"|"actual_observation_service_credit"=>(3,1.),
 "actual_observation_acquisition_credit"=>(3,2.),
 _=>(0,1.)
}}
/// v10 combines these former same-responsibility certificate losses into
/// one raw conditional whole-response NLL. Historical names are retained
/// solely to make old frozen objective descriptions auditable.
const RETIRED_CERTIFICATE_GROUPS:[&str;7]=[
    "actual_verified_complete_expression","actual_verified_expression_log_surprisal",
    "actual_certified_physical_likelihood","actual_certified_physical_log_surprisal",
    "actual_preproposal_certified_physical_log_surprisal",
    "actual_verified_complete_boundary","actual_preproposal_boundary",
];
const UNIFIED_CERTIFICATE_GROUP:&str="actual_preproposal_certified_intent_mass";
#[derive(Clone,Debug)]
pub struct JointEvidencePlan{pub weights:BTreeMap<String,f64>}
impl JointEvidencePlan{
 pub fn new(names:impl IntoIterator<Item=String>)->R<Self>{
  let mut counts=[0usize;4];let mut units=BTreeMap::new();
  for name in names{let(f,u)=evidence_family(&name);let internal_cv=name=="actual_task_credit_cv";if units.insert(name,(f,u)).is_some(){return Err("duplicate joint evidence group".into())}if !internal_cv{counts[f]+=1;}}
  if units.contains_key("actual_verified_demonstrator_decision")&&units.contains_key("actual_terminal_paired_preference"){
      return Err("historical terminal surrogate and factual paired preference are mutually exclusive".into())
  }

  // Revision 8 uses actual consumed device capacity time, replacing the
  // historical artificial precision-dependent cost on this same support.
  if units.contains_key("actual_observation_acquisition_credit")&&units.contains_key("actual_observation_service_credit"){
      return Err("historical acquisition cost and actual device service credit are mutually exclusive".into())
  }

  // One certified physical source may offer its interval NLL and the
  // conservative physical failure union bound U on the same support.
  // With U present, NLL is measured before/after but supplies no second
  // gradient or veto. Without U, retain the available original NLL slot.
  // This is a chosen composite score, not an independent likelihood.
  let alternatives=[
    ("actual_verified_complete_expression","actual_verified_expression_log_surprisal"),
    ("actual_certified_physical_likelihood","actual_certified_physical_log_surprisal"),
    ("actual_preproposal_certified_intent_mass","actual_preproposal_certified_physical_log_surprisal")
  ];
  let monitor:BTreeSet<&str>=alternatives.iter().filter_map(|(n,u)|if units.contains_key(*n)&&units.contains_key(*u){Some(*n)}else{None}).collect();
  let unified=units.contains_key(UNIFIED_CERTIFICATE_GROUP)
      &&RETIRED_CERTIFICATE_GROUPS.iter().all(|n|!units.contains_key(*n));

  for n in &monitor{let(f,_)=units[*n];counts[f]-=1;}
  // One actual unified raw NLL carries the fixed old reserved responsibility
  // budget: three expression certificate slots plus two echo boundary
  // slots. These are bookkeeping weights, not invented observations,
  // repeated labels or separate losses. The new expression already
  // counted one slot above, so reserve two additional expression slots.
  if unified{counts[1]+=2;counts[2]+=2;}
  // Internal CV normalization leaves all original evidence weights unchanged.
  let families=counts.iter().filter(|&&n|n>0).count() as f64;if families==0.{return Err("no joint evidence".into())}
  Ok(Self{weights:units.into_iter().map(|(n,(f,u))|{let w=if n=="actual_task_credit_cv"{0.05}
      else if unified&&n==UNIFIED_CERTIFICATE_GROUP{3./(families*counts[1] as f64)+2./(families*counts[2] as f64)}
      else if monitor.contains(n.as_str()){0.}else{1./(families*counts[f] as f64*u)};(n,w)}).collect()})
 }
 pub fn score(&self,groups:&[LossGroup])->R<Tensor>{
  if groups.len()!=self.weights.len(){return Err("incomplete actual joint evidence".into())}
  let mut terms=Vec::new();for g in groups{let w=*self.weights.get(&g.name).ok_or("unknown actual joint evidence")?;if w!=0.{terms.push(g.loss.to_kind(Kind::Double)*w);}}if terms.is_empty(){return Err("no active joint evidence".into())}
  Ok(Tensor::stack(&terms,0).sum(Kind::Double))
 }
 pub fn signed_score(&self,groups:&[LossGroup])->R<Option<Tensor>>{
  let mut terms=Vec::new();for g in groups{if signed_group(&g.name){let w=*self.weights.get(&g.name).ok_or("unknown actual signed group")?;if w!=0.&&g.loss.requires_grad(){terms.push(g.loss.to_kind(Kind::Double)*w);}}}
  Ok(if terms.is_empty(){None}else{Some(Tensor::stack(&terms,0).sum(Kind::Double))})
 }
 pub fn signed_tile_score(&self,tile:&[PooledLossGroup],global:&BTreeMap<String,f64>)->R<Option<Tensor>>{
  let mut terms=Vec::new();for g in tile{if !signed_group(&g.name){continue}let w=*self.weights.get(&g.name).ok_or("unknown actual signed tile")?;let d=*global.get(&g.name).ok_or("missing actual signed support")?;
   if !d.is_finite()||d<=0.||!valid_local_support(&g.name,g.denominator)||g.denominator>d{return Err("invalid actual signed tile support".into())}
   if w!=0.&&g.numerator.requires_grad(){terms.push(g.numerator.to_kind(Kind::Double)*(w/d));}
  }Ok(if terms.is_empty(){None}else{Some(Tensor::stack(&terms,0).sum(Kind::Double))})
 }
 pub fn value(&self,groups:&[VerifiedLoss])->R<f64>{
  if groups.len()!=self.weights.len(){return Err("incomplete joint finite candidate".into())}
  let s=groups.iter().map(|g|self.weights.get(&g.name).map(|w|w*g.value).ok_or("unknown candidate joint evidence".to_string())).collect::<R<Vec<_>>>()?.iter().sum::<f64>();
  if !s.is_finite(){return Err("nonfinite joint score".into())}Ok(s)
 }
 /// Exact microbatch contribution with fixed global support denominator.
 pub fn tile_score(&self,tile:&[PooledLossGroup],global:&BTreeMap<String,f64>)->R<Tensor>{
  if tile.is_empty(){return Err("empty actual evidence tile".into())}
  let mut terms=Vec::new();for g in tile{let w=*self.weights.get(&g.name).ok_or("unknown tile evidence")?;let d=*global.get(&g.name).ok_or("missing global evidence support")?;if !d.is_finite()||d<=0.||!valid_local_support(&g.name,g.denominator)||g.denominator>d{return Err("invalid global tile denominator".into())}if w!=0.{terms.push(g.numerator.to_kind(Kind::Double)*(w/d));}}
  if terms.is_empty(){return Ok(Tensor::zeros_like(&tile[0].numerator).to_kind(Kind::Double).detach())}Ok(Tensor::stack(&terms,0).sum(Kind::Double))
 }
}
fn hard_actual_certificate(name:&str)->bool {matches!(name,"actual_port_preserve_legal"|"actual_port_preserve_boundary")}
#[derive(Clone,Debug)]
pub struct VerifiedLoss { pub name:String,pub value:f64 }
#[derive(Default,Clone,Debug)]
pub struct VjpReport {pub requested_width:usize,pub batched_calls:usize,pub serial_calls:usize,pub fallback:Option<String>}
#[cfg(undefined_batched_vjp)]
extern "C" {fn undefined_batched_vjp(losses:*const *const std::ffi::c_void,nloss:i64,inputs:*const *const std::ffi::c_void,ninput:i64,out:*mut *mut std::ffi::c_void,error:*mut std::ffi::c_char,error_cap:usize)->i32;}
#[cfg(undefined_batched_vjp)]
fn native_batched_vjp(losses:&[&Tensor],inputs:&[&Tensor])->R<Vec<Tensor>>{
    let lp=losses.iter().map(|t|t.as_ptr().cast::<std::ffi::c_void>()).collect::<Vec<_>>();
    let ip=inputs.iter().map(|t|t.as_ptr().cast::<std::ffi::c_void>()).collect::<Vec<_>>();
    let mut outputs=vec![std::ptr::null_mut::<std::ffi::c_void>();inputs.len()];let mut error=vec![0u8;4096];
    let status=unsafe{undefined_batched_vjp(lp.as_ptr(),lp.len() as i64,ip.as_ptr(),ip.len() as i64,outputs.as_mut_ptr(),error.as_mut_ptr().cast(),error.len())};
    if status!=0{return Err(String::from_utf8_lossy(&error[..error.iter().position(|&v|v==0).unwrap_or(error.len())]).into_owned())}
    if outputs.iter().any(|p|p.is_null()){return Err("native VJP returned missing gradient allocation".into())}
    Ok(outputs.into_iter().map(|p|unsafe{Tensor::from_ptr(p.cast())}).collect())
}
#[cfg(not(undefined_batched_vjp))]
fn native_batched_vjp(_: &[&Tensor],_: &[&Tensor])->R<Vec<Tensor>>{Err("native batched tensor backend not built".into())}
#[derive(Clone,Debug,serde::Serialize)]
pub struct RelativeDiagnostics {
    pub spp:f64,
    pub stt:f64,
    pub spt:f64,
    pub gain:Option<f64>,
    pub correlation:Option<f64>,
    pub distinguishable_groups:usize,
    pub source_coordinate_support:usize,
}
#[derive(Clone,Debug,serde::Serialize)]
pub struct CovectorDomain{pub accepted_slope:f64,pub gradient_norm:f64,pub proposed_norm:f64,pub accepted_norm:f64,pub effective_age:u64,pub legacy_prior:bool}
#[derive(Clone,Debug,serde::Serialize)]
pub struct CovectorTrial{pub port_before:Option<f64>,pub port_after:Option<f64>,pub accelerated_eta:bool,pub rejection_reason:Option<String>,pub direction:String,pub scale:f64,pub actual_delta_norm:f64,pub actual_slope:f64,pub real_score:Option<f64>,pub accepted:bool,pub next_scale:Option<f64>}
#[derive(Clone,Debug,serde::Serialize)]
pub struct CovectorTrustStart{pub previous_step:u64,pub previous_delta_norm:f64,pub actual_previous_curvature:f64,pub current_direction_norm:f64,pub current_direction_slope:f64,pub suggested_scale:f64}
/// Sufficient statistics of the actual U support only, already pooled with
/// each existing joint coefficient and actual global denominator. x includes
/// the original raw motor bias coordinate; no target or source is invented.
pub struct MotorCurvatureBatch{pub inputs:Tensor,pub feature_indices:Tensor,pub motor_rows:Tensor,pub weights:Tensor,pub raw_mean:Tensor,pub lo:Tensor,pub hi:Tensor,pub risk_weights:Tensor,pub base_risk:Tensor,pub grad_mu:Tensor,pub grad_eta:Tensor}
/// Exact weighted same-history signed component covector, and the total
/// absolute actual coefficient mass (not a second learning objective).
pub struct SignedMetricEvidence{pub gradient:Tensor,pub coefficient_mass:f64,pub vjp:VjpReport,pub parts:Vec<(Tensor,f64)>}
#[derive(Clone,Debug,serde::Serialize)]
pub struct SignedCurvatureReport{pub metric_revision:u64,pub part_masses:Vec<f64>,pub part_norms:Vec<f64>,pub part_slopes_before:Vec<f64>,pub part_slopes_after:Vec<f64>,pub accepted_part_slopes:Option<Vec<f64>>,pub directional_metric_before:f64,pub directional_metric_after:f64,pub applied:bool,pub reason:String,pub coefficient_mass:f64,pub signed_gradient_norm:f64,pub joint_gradient_norm:f64,pub local_phi_curvature_bound:f64,pub metric_energy:f64,pub signed_slope_before:f64,pub signed_slope_after:f64,pub dense_slope_before:f64,pub dense_slope_after:f64,pub total_slope_before:f64,pub total_slope_after:f64,pub before_norm:f64,pub after_norm:f64,pub accepted_signed_slope:Option<f64>,pub accepted_dense_slope:Option<f64>}
fn signed_group(name:&str)->bool{matches!(name,"actual_information_credit"|"actual_observation_expression_credit"|"actual_observation_acquisition_credit"|"actual_observation_service_credit"|"actual_task_credit")}
fn signed_phi_curvature()->f64{2./(3.*3f64.sqrt())}
fn precise_dot(a:&Tensor,b:&Tensor)->f64{
 a.to_kind(Kind::Double).dot(&b.to_kind(Kind::Double)).double_value(&[])
}
fn signed_direction_metric(e:Option<&SignedMetricEvidence>,d:&Tensor)->f64{
 let Some(e)=e else{return 0.};if e.gradient.size()!=d.size()||!e.coefficient_mass.is_finite()||e.coefficient_mass<=0.{return 0.}
 let l=signed_phi_curvature();
 if !e.parts.is_empty(){
   let mut q=0.;for(s,w)in &e.parts{if s.size()!=d.size()||!w.is_finite()||*w<=0.{return 0.}let v=precise_dot(s,d);q+=l*v*v/w;}return if q.is_finite()&&q>=0.{q}else{0.}
 }
 let s=precise_dot(&e.gradient,d);let q=l*s*s/e.coefficient_mass;if q.is_finite()&&q>=0.{q}else{0.}
}
/// Detached, actual risk episode rows, with weighted joint support and actual replay logits.
pub struct RiskConditionEvidence{pub features:Tensor,pub logits:Tensor,pub targets:Tensor,pub factors:Tensor,pub paired:usize,pub common_sq:f64,pub diff_sq:f64,pub context_ids:Vec<usize>,pub pair_first:Vec<i64>,pub episode_weights:Vec<f64>,pub fixed_opportunities:usize}
#[derive(Clone,Debug,serde::Serialize)]
pub struct RiskHoldoutReport{
 pub completed:bool,pub reason:String,pub prior_metric_source:String,pub historical_step:u64,pub diagnostic_fixed_opportunities:usize,pub diagnostic_weight_sum:Option<f64>,pub diagnostic_scale:String,pub rows:usize,pub contexts:usize,pub paired:usize,pub nonzero_pair_targets:usize,pub max_rows_per_context:usize,
 pub baseline_unweighted_bce:Option<f64>,pub heldout_unweighted_bce:Option<f64>,pub baseline_pair_rmse:Option<f64>,pub heldout_pair_rmse:Option<f64>,pub pair_target_rms:Option<f64>,pub baseline_pair_prediction_rms:Option<f64>,pub heldout_pair_prediction_rms:Option<f64>,pub baseline_pair_correlation:Option<f64>,pub heldout_pair_correlation:Option<f64>,pub baseline_pair_sign_accuracy:Option<f64>,pub heldout_pair_sign_accuracy:Option<f64>,
 pub gram_relative_asymmetry:Option<f64>,pub global_solve_relative_residual:Option<f64>,pub block_solve_max_relative_residual:Option<f64>,pub wall_seconds:f64,pub estimated_extra_tensor_peak_bytes:u64,
 pub allocator_allocated_before:Option<u64>,pub allocator_allocated_after:Option<u64>,pub allocator_global_peak_before:Option<u64>,pub allocator_global_peak_after:Option<u64>,pub allocator_peak_in_diagnostic:Option<u64>,pub allocator_sampled_peak_lower_bound:Option<u64>
}
impl RiskHoldoutReport{fn new(e:&RiskConditionEvidence,opt:&OptimizerState)->Self{let n=e.features.size().first().copied().unwrap_or(0).max(0) as usize;
 Self{completed:false,reason:"fixed-H grouped linear working-response holdout, not actual task generalization".into(),prior_metric_source:"unavailable".into(),historical_step:opt.steps,diagnostic_fixed_opportunities:e.fixed_opportunities,diagnostic_weight_sum:None,diagnostic_scale:"predeclared protocol unit-risk scale: episode branch mass / fixed opportunities; not joint objective weight".into(),rows:n,contexts:0,paired:e.paired,nonzero_pair_targets:0,max_rows_per_context:0,baseline_unweighted_bce:None,heldout_unweighted_bce:None,baseline_pair_rmse:None,heldout_pair_rmse:None,pair_target_rms:None,baseline_pair_prediction_rms:None,heldout_pair_prediction_rms:None,baseline_pair_correlation:None,heldout_pair_correlation:None,baseline_pair_sign_accuracy:None,heldout_pair_sign_accuracy:None,gram_relative_asymmetry:None,global_solve_relative_residual:None,block_solve_max_relative_residual:None,wall_seconds:0.,estimated_extra_tensor_peak_bytes:8u64.saturating_mul(5*(n as u64)*4193+6*(n as u64).saturating_mul(n as u64)),allocator_allocated_before:None,allocator_allocated_after:None,allocator_global_peak_before:None,allocator_global_peak_after:None,allocator_peak_in_diagnostic:None,allocator_sampled_peak_lower_bound:None}}
}
#[derive(Clone,Debug,serde::Serialize)]
pub struct RiskConditionalReport{
 pub applied:bool,pub reason:String,pub metric_revision:u64,pub support:usize,pub paired:usize,pub positive_curvature_rows:usize,pub curvature_rank_upper_bound:usize,pub feature_common_sq:f64,pub feature_diff_sq:f64,pub diff_common_ratio:Option<f64>,pub factor_sum:f64,pub logit_reconstruction_error:f64,pub gradient_norm:f64,pub gram_asymmetry:f64,pub solve_residual:f64,pub condition_diagonal_ratio:f64,pub slope_before:f64,pub slope_after:f64,pub curvature_before:f64,pub curvature_after:f64,pub accepted_slope:Option<f64>,pub accepted_curvature:Option<f64>,pub fixed_h_before:f64,pub fixed_h_after:Option<f64>,pub full_replay_before:Option<f64>,pub full_replay_after:Option<f64>
}
impl RiskConditionalReport{fn unavailable(reason:String,e:&RiskConditionEvidence)->Self{Self{applied:false,reason,metric_revision:2,support:e.features.size().first().copied().unwrap_or(0).max(0) as usize,paired:e.paired,positive_curvature_rows:0,curvature_rank_upper_bound:0,feature_common_sq:if e.common_sq.is_finite(){e.common_sq}else{0.},feature_diff_sq:if e.diff_sq.is_finite(){e.diff_sq}else{0.},diff_common_ratio:None,factor_sum:0.,logit_reconstruction_error:0.,gradient_norm:0.,gram_asymmetry:0.,solve_residual:0.,condition_diagonal_ratio:0.,slope_before:0.,slope_after:0.,curvature_before:0.,curvature_after:0.,accepted_slope:None,accepted_curvature:None,fixed_h_before:0.,fixed_h_after:None,full_replay_before:None,full_replay_after:None}}}
pub struct MotorConditionEvidence{pub raw_nll_batches:Vec<crate::motor_nll_credit::NllCurvatureBatch>,pub eta_gradient:f64,pub eta_metric:f64,pub legacy_physical_u_monitor:f64,pub curvature_batches:Vec<MotorCurvatureBatch>,pub mass:Tensor,pub weighted_x:Tensor,pub weighted_e:Tensor,pub weighted_xe:Tensor,pub weighted_x2:Tensor,pub weighted_grid:Tensor,pub weighted_grid2:Tensor,pub distinct:Vec<usize>,pub raw_reconstruction_error:f64}
#[derive(Clone,Debug,serde::Serialize)]
pub struct MotorCurvatureReport{
 pub raw_nll_metric:Option<crate::motor_nll_credit::MotorNllMetricReport>,pub applied:bool,pub reason:String,pub supported_raw_rows:usize,pub distinct_source_row_support:usize,pub raw_reconstruction_error:f64,pub evidence_mass:f64,
 pub common_feature_energy:f64,pub centered_feature_energy:f64,pub centered_grid_energy:f64,pub common_gradient_norm:f64,pub centered_gradient_norm:f64,pub conditional_gradient_norm:f64,pub unified_motor_gradient_norm:f64,
 pub mean_curvature_metric_max:f64,pub old_common_slope:f64,pub revised_common_slope:f64,pub old_centered_slope:f64,pub revised_centered_slope:f64,pub selected_centered_slope:f64,
}
impl MotorCurvatureReport{
 fn unavailable(reason:String,error:f64)->Self{Self{raw_nll_metric:None,applied:false,reason,supported_raw_rows:0,distinct_source_row_support:0,raw_reconstruction_error:if error.is_finite(){error}else{0.},evidence_mass:0.,common_feature_energy:0.,centered_feature_energy:0.,centered_grid_energy:0.,common_gradient_norm:0.,centered_gradient_norm:0.,conditional_gradient_norm:0.,unified_motor_gradient_norm:0.,mean_curvature_metric_max:0.,old_common_slope:0.,revised_common_slope:0.,old_centered_slope:0.,revised_centered_slope:0.,selected_centered_slope:0.}}
}
/// A single shared joint candidate whose existing motor and noise blocks
/// use actual certified directional curvature, not identical Euclidean
/// scaling across millions of unrelated coordinates.
#[derive(Clone,Debug,serde::Serialize)]
pub struct PhysicalNaturalReport{
 pub applied:bool,pub attempted:bool,pub accepted:bool,pub fell_back:bool,pub accelerated_eta_attempted:bool,pub accelerated_eta_accepted:bool,pub accelerated_eta_fallback:bool,pub reason:String,
 pub eta_before:f64,pub sigma_before:f64,pub eta_after:Option<f64>,pub sigma_after:Option<f64>,
 pub eta_gradient:f64,pub conditional_metric_mass:f64,pub conditional_eta_gradient:f64,pub conditional_eta_metric:f64,pub legacy_physical_u_monitor:f64,
 pub old_eta_direction:f64,pub natural_eta_direction:f64,
 pub motor_curvature:f64,pub motor_common_curvature:f64,pub motor_centered_curvature:f64,
 pub motor_base_slope:f64,pub motor_natural_scale:f64,pub motor_natural_slope:f64,
 pub rest_scale:f64,pub rest_base_slope:f64,pub combined_slope:f64,pub accepted_motor_slope:Option<f64>,pub accepted_eta_slope:Option<f64>,pub accepted_ideal_centered_slope:Option<f64>,
}
#[derive(Clone,Debug,serde::Serialize)]
pub struct PhysicalTwoPlaneReport{
 pub applied:bool,pub attempted:bool,pub accepted:bool,pub fell_back:bool,pub reason:String,
 pub supported_rows:usize,pub selected_rows:usize,pub evidence_support:usize,
 pub old_quadratic:f64,pub new_quadratic:f64,pub old_centered_delta:f64,pub new_centered_delta:f64,
 pub old_motor_norm:f64,pub new_motor_norm:f64,pub old_motor_slope:f64,pub new_motor_slope:f64,
 pub accepted_motor_slope:Option<f64>,pub accepted_actual_scale:Option<f64>,
}
#[derive(Clone,Debug)]
pub struct UpdateReport { pub candidate_early_rejections:Vec<CandidateLowerBound>,pub risk_holdout:Option<RiskHoldoutReport>,pub risk_conditional:Option<RiskConditionalReport>,pub signed_curvature:Option<SignedCurvatureReport>,pub finite_direction_proposals:Vec<FiniteDirectionProposal>,pub finite_direction_hints:[Option<FiniteDirectionHint>;5],pub bounded_score_reference:bool,pub physical_two_plane:Option<PhysicalTwoPlaneReport>,pub physical_natural_fallback:Option<String>,pub physical_natural:Option<PhysicalNaturalReport>,pub motor_curvature:Option<MotorCurvatureReport>,pub covector_trust_start:Option<CovectorTrustStart>,pub candidate_trials:Vec<CovectorTrial>, pub covector_domains:BTreeMap<String,CovectorDomain>, pub relative_before:Option<RelativeDiagnostics>,pub relative_after:Option<RelativeDiagnostics>,pub learning_mode:String,pub gradient_names:Vec<String>,pub joint_weights:BTreeMap<String,f64>,pub joint_score_before:Option<f64>,pub joint_score_after:Option<f64>,pub accepted:bool,pub actual_scale:f64,pub reason:String,pub gradient_norms:Vec<f64>,pub slopes:Vec<f64>,pub verified_before:Vec<VerifiedLoss>,pub verified_after:Vec<VerifiedLoss>,pub codec_version:Option<i64>,pub objective_names:Vec<String>,pub objective_values:Vec<f64>,pub accepted_update_norm:f64, pub initial_replay_seconds:f64,pub backward_seconds:f64,pub replay_graph_mode:String,pub replay_graph_fallback:Option<String>,pub replay_graph_attempt_seconds:f64,pub replay_graph_peak_allocated_bytes:Option<u64>,pub replay_graph_peak_reserved_bytes:Option<u64>,pub replay_graph_budget_bytes:Option<u64>,pub metric_seconds:f64,pub baseline_seconds:f64,pub candidate_seconds:f64,pub candidate_replays:usize,pub pruned_proposals:usize,pub pruned_origin_seeds:usize,pub vjp:VjpReport,pub candidate_full_replays:usize,pub candidate_screen_calls:usize,pub candidate_screen_rejects:usize,pub candidate_screen_errors:usize,pub candidate_screen_seconds:f64 }
impl UpdateReport {
    fn rejected(reason:&str)->Self {Self{candidate_early_rejections:vec![],risk_holdout:None,risk_conditional:None,signed_curvature:None,finite_direction_proposals:vec![],finite_direction_hints:[None;5],bounded_score_reference:false,physical_two_plane:None,physical_natural_fallback:None,physical_natural:None,motor_curvature:None,covector_trust_start:None,candidate_trials:vec![],covector_domains:BTreeMap::new(),relative_before:None,relative_after:None,learning_mode:"exact".into(),gradient_names:vec![],joint_weights:BTreeMap::new(),joint_score_before:None,joint_score_after:None,accepted:false,actual_scale:0.,reason:reason.into(),gradient_norms:vec![],slopes:vec![],verified_before:vec![],verified_after:vec![],codec_version:None,objective_names:vec![],objective_values:vec![],accepted_update_norm:0.,initial_replay_seconds:0.,backward_seconds:0.,replay_graph_mode:"legacy".into(),replay_graph_fallback:None,replay_graph_attempt_seconds:0.,replay_graph_peak_allocated_bytes:None,replay_graph_peak_reserved_bytes:None,replay_graph_budget_bytes:None,metric_seconds:0.,baseline_seconds:0.,candidate_seconds:0.,candidate_replays:0,pruned_proposals:0,pruned_origin_seeds:0,vjp:VjpReport::default(),candidate_full_replays:0,candidate_screen_calls:0,candidate_screen_rejects:0,candidate_screen_errors:0,candidate_screen_seconds:0.}}
}
fn finite(t:&Tensor)->bool {t.defined() && t.isfinite().all().int64_value(&[])!=0}
fn norm(t:&Tensor)->f64 {t.norm().double_value(&[])}
#[cfg(test)]
pub(crate) fn audit_actual_vjp(params:&BTreeMap<String,Tensor>,groups:&[LossGroup],width:usize)->R<(f64,f64,f64,VjpReport)>{
    let chart=EffectiveChart::new(params)?;
    tch::Cuda::synchronize(0);let start=std::time::Instant::now();
    let old=Tensor::stack(&groups.iter().map(|g|chart.row(params,&g.loss,true)).collect::<R<Vec<_>>>()?,0);
    tch::Cuda::synchronize(0);let serial=start.elapsed().as_secs_f64();
    let start=std::time::Instant::now();let(new,report)=chart.rows(params,groups,width)?;
    tch::Cuda::synchronize(0);let batched=start.elapsed().as_secs_f64();
    let error=(&new-&old).abs().amax([1],false)/(old.abs().amax([1],false)+1.);
    let diff=scalar_tensor_max(&error)?;
    Ok((serial,batched,diff,report))
}
#[cfg(test)]
fn scalar_tensor_max(t:&Tensor)->R<f64>{let x=t.max().double_value(&[]);if x.is_finite(){Ok(x)}else{Err("nonfinite actual VJP audit error".into())}}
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
        if self.effective.is_none(){
            if calculated.is_empty(){return Ok(Tensor::zeros([self.sizes.iter().sum::<usize>() as i64],(self.base[&self.names[0]].kind(),self.base[&self.names[0]].device())))}
            let actual:BTreeMap<_,_>=grad_names.iter().zip(calculated.iter()).map(|(n,g)|((*n).as_str(),g)).collect();
            let row=Tensor::cat(&self.names.iter().zip(&self.sizes).map(|(n,size)|actual.get(n.as_str()).filter(|g|g.defined()).map(|g|g.detach().flatten(0,-1)).unwrap_or_else(||Tensor::zeros([*size as i64],(self.base[n].kind(),self.base[n].device())))).collect::<Vec<_>>(),0);
            if !finite(&row){return Err("nonfinite real effective covector".into())}return Ok(row)
        }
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
    /// All objective covectors, with a batched unit basis across the actual
    /// same graph when the backend supports it. Chunking controls memory;
    /// no scalar objective is dropped or replaced by a weighted sum.
    fn rows(&self,params:&BTreeMap<String,Tensor>,groups:&[LossGroup],width:usize)->R<(Tensor,VjpReport)>{
        if groups.is_empty(){return Err("no actual objective rows".into())}
        let mut stats=VjpReport{requested_width:width,..Default::default()};
        let gpu=matches!(groups[0].loss.device(),tch::Device::Cuda(_));
        if !gpu||width<=1||self.effective.is_some()||!cfg!(undefined_batched_vjp){
            stats.serial_calls=groups.iter().filter(|g|g.loss.requires_grad()).count();
            return Ok((Tensor::stack(&groups.iter().enumerate().map(|(i,g)|self.row(params,&g.loss,i+1<groups.len())).collect::<R<Vec<_>>>()?,0),stats))
        }
        let grad_names:Vec<_>=self.names.iter().filter(|n|params[*n].requires_grad()).collect();let inputs=grad_names.iter().map(|n|&params[*n]).collect::<Vec<_>>();
        let active=groups.iter().enumerate().filter_map(|(i,g)|g.loss.requires_grad().then_some(i)).collect::<Vec<_>>();
        let features=self.sizes.iter().sum::<usize>() as i64;let device=self.base[&self.names[0]].device();let kind=self.base[&self.names[0]].kind();
        let mut rows=Tensor::zeros([groups.len() as i64,features],(kind,device));
        let mut offset=0usize;let mut effective_width=width;
        while offset<active.len(){
            let n=effective_width.min(active.len()-offset);let ids=&active[offset..offset+n];
            if n>1{
                let losses=ids.iter().map(|&i|&groups[i].loss).collect::<Vec<_>>();
                match native_batched_vjp(&losses,&inputs){
                    Ok(calculated)=>{
                        let actual:BTreeMap<_,_>=grad_names.iter().zip(calculated.iter()).map(|(n,g)|((*n).as_str(),g)).collect();
                        let block=Tensor::cat(&self.names.iter().zip(&self.sizes).map(|(key,size)|{
                            actual.get(key.as_str()).filter(|g|g.defined()).map(|g|g.detach().reshape([n as i64,*size as i64])).unwrap_or_else(||Tensor::zeros([n as i64,*size as i64],(self.base[key].kind(),self.base[key].device())))
                        }).collect::<Vec<_>>(),1);
                        if !finite(&block){return Err("nonfinite actual batched effective covector".into())}
                        let ri=Tensor::from_slice(&ids.iter().map(|&i|i as i64).collect::<Vec<_>>()).to_device(device);
                        let _=rows.index_copy_(0,&ri,&block);stats.batched_calls+=1;offset+=n;continue;
                    }
                    Err(e)=>{
                        // The bridge always retains the original graph, so an
                        // unsupported batching rule or allocation can fall back
                        // to the original exact rows on the very same evidence.
                        stats.fallback=Some(e.chars().take(800).collect());effective_width=1;continue;
                    }
                }
            }
            let i=ids[0];let row=self.row(params,&groups[i].loss,true)?;
            let _=rows.get(i as i64).f_copy_(&row).map_err(|e|e.to_string())?;stats.serial_calls+=1;offset+=1;
        }
        if !finite(&rows){return Err("nonfinite actual effective Jacobian".into())}
        Ok((rows,stats))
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
    match name {"tensor_feedback"|"tensor_eye_input"|"tensor_eye_command"|"tensor_eye_feedback"|"tensor_eye_output"|"tensor_brain_read"|"tensor_expression_effect"|"tensor_world_intent"|"brain_motor"|"brain_risk"=>3,"tensor_target"=>1,"tensor_phase"=>2,_=>0}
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
 metric_root_moment(name,x,axes,m,opt.beta2)
}
fn metric_root_moment(name:&str,x:&Tensor,axes:usize,m:&Moment,beta2:f64)->R<Tensor>{
 if m.t==0||!(m.m.size()==x.size()||(x.dim()==m.m.dim()+1&&x.size()[1..]==m.m.size()))||m.covariance.len()!=axes{return Err(format!("invalid previous metric {name}"))}
 let v=&m.v/(1.-beta2.powf(m.t as f64));let mut out=x*(v.clamp_min(0.).sqrt()+1e-8).pow_tensor_scalar(-0.5);
 if axes>0{for(k,axis)in (x.dim()-axes..x.dim()).enumerate(){let c=&m.covariance[k];let scale=c.diagonal(0,-2,-1).mean(c.kind()).clamp_min(1e-20);let reg=c/scale+Tensor::eye(c.size()[0],(c.kind(),c.device()))*0.1;let(e,q)=reg.linalg_eigh("L");let root=(&q*e.clamp_min(0.1).pow_tensor_scalar(-0.25/(axes as f64))).matmul(&q.transpose(0,1));out=out.movedim_int(axis as i64,-1).matmul(&root).movedim_int(-1,axis as i64);}}
 if !finite(&out){return Err("nonfinite positive metric transformation".into())}Ok(out)
}
/// Actual raw covector coordinate chart. The six widened read maps are not
/// additional parameters: prefix and native h slices are disjoint optimizer
/// domains on a single coefficient tensor, with independent bias ages.
fn slice_moment(m:&Moment,axis:i64,from:i64,len:i64,axes:usize)->Moment{
 Moment{m:m.m.narrow(axis,from,len).detach(),v:if axes==0{m.v.narrow(axis,from,len).detach()}else{m.v.shallow_clone()},covariance:m.covariance.iter().map(Tensor::shallow_clone).collect(),t:m.t}
}
/// The legacy moment held a preconditioned normalized update direction, not
/// a sample of dL. Its shape is useful as a prior, but its magnitude and age
/// cannot be carried as observations of the new covector. Calibrate to the
/// current actual gradient RMS on overlapping nonzero historical support,
/// preserve relative second/axis moments, and give it one prior-equivalent
/// age. Newly exposed coordinates have no prior. No current overlap means
/// no unit conversion and hence no invented prior.
fn calibrated_prior(m:&Moment,g:&Tensor,axes:usize,b1:f64,b2:f64)->R<Option<Moment>>{
 if m.t==0||m.m.size()!=g.size()||m.covariance.len()!=axes||!finite(&m.v)||!finite(&m.m){return Err("invalid historical direction prior".into())}
 let a=1.-b1.powf(m.t as f64);let b=1.-b2.powf(m.t as f64);let vh=&m.v/b;
 let (current,old)=if axes==0{let mask=vh.gt(0.).to_kind(g.kind());((g.square()*&mask).sum(g.kind()).double_value(&[]),(&vh*&mask).sum(vh.kind()).double_value(&[]))}else{(g.square().mean(g.kind()).double_value(&[]),vh.double_value(&[]))};
 if current<=0.||old<=0.||!current.is_finite()||!old.is_finite(){return Ok(None)}
 let s2=current/old;let s=s2.sqrt();
 let out=Moment{m:(&m.m/a*s*(1.-b1)).detach(),v:(&vh*s2*(1.-b2)).detach(),covariance:m.covariance.iter().map(|c|(c/b*s2*(1.-b2)).detach()).collect(),t:1};
 if !finite(&out.m)||!finite(&out.v)||out.covariance.iter().any(|c|!finite(c)){return Err("historical covector unit conversion overflow".into())}Ok(Some(out))
}
/// Same one measured joint objective and complete finite replay acceptance.
/// Update the moment with the actual unpreconditioned differential first;
/// use its positive metric (current information is not a future observation)
/// for the descent. Zero-variance first observations can no longer give
/// P=1e8 to a nonzero coordinate: v_t >= (1-beta2) g_t^2. The moment clock
/// counts nonzero identifiable block differentials, not global course steps.
/// The exact base positive preconditioner already used for the actual
/// unpreconditioned joint covector, applied to another measured covector.
/// No moment is updated by this auxiliary application.
fn native_metric_current(chart:&EffectiveChart,s:&Tensor,moments:&BTreeMap<String,Moment>,opt:&OptimizerState)->R<Vec<Tensor>>{
 let batch=s.dim()==2;let dim=if batch{1}else{0};let mut off=0;let mut out=Vec::new();
 for(name,size)in chart.names.iter().zip(&chart.sizes){
  let original=chart.base[name].size();let mut shape=original.clone();if batch{shape.insert(0,s.size()[0]);}
  let v=s.narrow(dim,off,*size as i64).reshape(&shape);off+=*size as i64;let axes=tensor_axes(name);
  let apply=|key:&str,x:&Tensor|->R<Tensor>{if let Some(p)=moments.get(key){metric_root_moment(key,&metric_root_moment(key,x,axes,p,opt.beta2)?,axes,p,opt.beta2)}else{Ok(x.shallow_clone())}};
  let p=if let Some((axis,old,new,suffix))=native_split(name,&original){let ax=axis as i64+dim;Tensor::cat(&[apply(name,&v.narrow(ax,0,old))?,apply(&format!("{name}{suffix}"),&v.narrow(ax,old,new-old))?],ax)}else{apply(name,&v)?};
  out.push(if batch{p.reshape([s.size()[0],*size as i64])}else{p.reshape([*size as i64])});
 }Ok(out)
}
struct MotorMetricCorrection{wi:usize,bi:usize,d:i64,u:Tensor,pu:Tensor,denom:Tensor}
impl MotorMetricCorrection{
 fn apply(&self,mapped:&mut[Tensor]){
  let batch=mapped[self.wi].dim()==2;let k=if batch{mapped[self.wi].size()[0]}else{1};
  let p=Tensor::cat(&[mapped[self.wi].reshape([k,96,self.d]),mapped[self.bi].reshape([k,96,1])],2);
  let dot=(&self.u*&p).sum_dim_intlist(&[2i64][..],true,p.kind());let q=&p-&self.pu*dot/&self.denom;
  mapped[self.wi]=if batch{q.narrow(2,0,self.d).reshape([k,-1])}else{q.narrow(2,0,self.d).reshape([-1])};
  mapped[self.bi]=if batch{q.narrow(2,self.d,1).reshape([k,-1])}else{q.narrow(2,self.d,1).reshape([-1])};
 }
}
/// Conditional risk block P'=P-PB^T(I+BPB^T)^{-1}BP, with exact
/// actual weighted Bernoulli curvature B=diag(sqrt(a*p*(1-p)))X. The
/// native raw moment map is applied only in its existing risk coordinates,
/// no full-model Jacobian or new objective.
struct RiskMetricCorrection{wi:usize,bi:usize,solve:RiskMetricSolve,system:Tensor,chol:Tensor}
enum RiskMetricSolve{Dual{b:Tensor,q:Tensor},Primal{root:RiskMomentRoot}}
/// Symmetric R with P=R², exactly the same scalar/axis factors as the
/// original native metric_root_moment, promoted to f64 for the primal solve.
struct RiskRootDomain{scale:Tensor,axes:Vec<Tensor>,inverse_axes:Vec<Tensor>}
struct RiskMomentRoot{old:RiskRootDomain,h:RiskRootDomain,bias:RiskRootDomain}
impl RiskRootDomain{
 fn new(name:&str,axes:usize,moments:&BTreeMap<String,Moment>,opt:&OptimizerState,template:&Tensor)->R<Self>{
  let Some(m)=moments.get(name)else{return Ok(Self{scale:Tensor::ones([],(Kind::Double,template.device())),axes:vec![],inverse_axes:vec![]})};
  if m.t==0||m.covariance.len()!=axes||m.v.numel()!=1{return Err(format!("invalid native risk root {name}"))}
  // Compute factors in the original chart dtype and then promote, so
  // the feature-space formula does not change its existing moment law.
  let v=&m.v/(1.-opt.beta2.powf(m.t as f64));let scale=(v.clamp_min(0.).sqrt()+1e-8).pow_tensor_scalar(-0.5).to_kind(Kind::Double);
  let mut factors=vec![];let mut inverse_axes=vec![];
  for c in &m.covariance{let scale=c.diagonal(0,-2,-1).mean(c.kind()).clamp_min(1e-20);let reg=c/scale+Tensor::eye(c.size()[0],(c.kind(),c.device()))*0.1;let(e,q)=reg.linalg_eigh("L");let root=(&q*e.clamp_min(0.1).pow_tensor_scalar(-0.25/(axes as f64))).matmul(&q.transpose(0,1)).to_kind(Kind::Double);
   // Numerical symmetry is explicit; each original 2x2 root is SPD.
   let root=(&root+root.transpose(0,1))*0.5;let inv=root.f_inverse().map_err(|e|e.to_string())?;if !finite(&root)||!finite(&inv){return Err("invalid native risk axis factor".into())}factors.push(root);inverse_axes.push(inv);
  }
  if !finite(&scale)||scale.le(0.).any().int64_value(&[])!=0{return Err("invalid native risk root scale".into())}
  Ok(Self{scale,axes:factors,inverse_axes})
 }
 fn apply(&self,x:&Tensor,inverse:bool)->Tensor{let mut out=if inverse{x/&self.scale}else{x*&self.scale};let factors=if inverse{&self.inverse_axes}else{&self.axes};for(k,axis)in (x.dim()-factors.len()..x.dim()).enumerate(){out=out.movedim_int(axis as i64,-1).matmul(&factors[k]).movedim_int(-1,axis as i64);}out}
}
impl RiskMomentRoot{
 fn new(chart:&EffectiveChart,moments:&BTreeMap<String,Moment>,opt:&OptimizerState)->R<Self>{let t=&chart.base["brain_risk"];Ok(Self{old:RiskRootDomain::new("brain_risk",3,moments,opt,t)?,h:RiskRootDomain::new("brain_risk#native_h",3,moments,opt,t)?,bias:RiskRootDomain::new("brain_risk_bias",0,moments,opt,t)?})}
 fn apply(&self,x:&Tensor,inverse:bool)->Tensor{let n=x.size()[0];let w=x.narrow(1,0,4192).reshape([n,1,524,2,2,2]);let b=x.narrow(1,4192,1);Tensor::cat(&[Tensor::cat(&[self.old.apply(&w.narrow(2,0,360),inverse),self.h.apply(&w.narrow(2,360,164),inverse)],2).reshape([n,4192]),self.bias.apply(&b,inverse)],1)}
}
fn risk_indices(chart:&EffectiveChart)->R<(usize,usize)>{
 let wi=chart.names.iter().position(|n|n=="brain_risk").ok_or("missing native risk tensor chart")?;let bi=chart.names.iter().position(|n|n=="brain_risk_bias").ok_or("missing native risk bias chart")?;
 if chart.base["brain_risk"].size()!=[1,524,2,2,2]||chart.sizes[bi]!=1{return Err("invalid native conditional risk coordinate shape".into())}
 Ok((wi,bi))
}
fn risk_metric_map(x:&Tensor,chart:&EffectiveChart,moments:&BTreeMap<String,Moment>,opt:&OptimizerState)->R<Tensor>{
 let n=x.size()[0];let kind=chart.base["brain_risk"].kind();
 let w=x.narrow(1,0,4192).to_kind(kind).reshape([n,1,524,2,2,2]);let bias=x.narrow(1,4192,1).to_kind(kind).reshape([n]);
 let apply=|key:&str,z:&Tensor,axes:usize|->R<Tensor>{if let Some(m)=moments.get(key){metric_root_moment(key,&metric_root_moment(key,z,axes,m,opt.beta2)?,axes,m,opt.beta2)}else{Ok(z.shallow_clone())}};
 let first=apply("brain_risk",&w.narrow(2,0,360),3)?;let h=apply("brain_risk#native_h",&w.narrow(2,360,164),3)?;
 Ok(Tensor::cat(&[Tensor::cat(&[first,h],2).reshape([n,4192]),apply("brain_risk_bias",&bias,0)?.reshape([n,1])],1).to_kind(Kind::Double))
}
impl RiskMetricCorrection{
 fn block(&self,mapped:&[Tensor])->Tensor{let n=if mapped[self.wi].dim()==2{mapped[self.wi].size()[0]}else{1};Tensor::cat(&[mapped[self.wi].reshape([n,4192]),mapped[self.bi].reshape([n,1])],1)}
 fn apply(&self,mapped:&mut[Tensor])->R<f64>{
  let batch=mapped[self.wi].dim()==2;let n=if batch{mapped[self.wi].size()[0]}else{1};let raw=self.block(mapped);let z=raw.to_kind(Kind::Double);
  let (rhs,v,sol)=match &self.solve{
   RiskMetricSolve::Dual{b,q}=>{let rhs=b.matmul(&z.transpose(0,1));let c=rhs.f_cholesky_solve(&self.chol,false).map_err(|e|e.to_string())?;let v=&z-c.transpose(0,1).matmul(q);(rhs,v,c)},
   RiskMetricSolve::Primal{root}=>{let rhs=root.apply(&z,true).transpose(0,1).contiguous();let c=rhs.f_cholesky_solve(&self.chol,false).map_err(|e|e.to_string())?;let v=root.apply(&c.transpose(0,1).contiguous(),false);(rhs,v,c)},
  };
  let residual=norm(&(&self.system.matmul(&sol)-&rhs))/norm(&rhs).max(1e-20);
  if !finite(&sol)||!residual.is_finite()||residual>1e-6{return Err("conditional risk positive solve residual exceeded".into())}
  let v=v.to_kind(raw.kind());if !finite(&v){return Err("nonfinite conditional risk metric direction".into())}
  mapped[self.wi]=if batch{v.narrow(1,0,4192).reshape([n,-1])}else{v.narrow(1,0,4192).reshape([-1])};
  mapped[self.bi]=if batch{v.narrow(1,4192,1)}else{v.narrow(1,4192,1).reshape([-1])};
  Ok(residual)
 }
}
fn risk_vectors(chart:&EffectiveChart,d:&Tensor)->R<Tensor>{
 let(wi,bi)=risk_indices(chart)?;let off=|i:usize|chart.sizes[..i].iter().sum::<usize>() as i64;
 Ok(Tensor::cat(&[d.narrow(0,off(wi),4192),d.narrow(0,off(bi),1)],0).to_kind(Kind::Double))
}
/// One entirely diagnostic grouped leave-context-out calculation at the
/// original parameter values and historical risk metric. No same-window
/// differential, updated moment, heldout coefficient or result enters P.
/// This tests a fixed-H linear IRLS working response, not real new behavior.
fn risk_holdout_once(chart:&EffectiveChart,opt:&OptimizerState,e:&RiskConditionEvidence)->Option<RiskHoldoutReport>{
 use std::sync::atomic::{AtomicBool,Ordering};static RAN:AtomicBool=AtomicBool::new(false);
 let n=e.features.size().first().copied().unwrap_or(0);
 if std::env::var("UNDEFINED_RISK_HOLDOUT_DIAGNOSTIC").ok().as_deref()!=Some("1")||n<128||RAN.swap(true,Ordering::SeqCst){return None}
 let mut report=RiskHoldoutReport::new(e,opt);let dev=e.features.device();let start=std::time::Instant::now();let mem0=crate::device::cuda_allocator_memory(dev,0);
 report.allocator_allocated_before=mem0.map(|m|m.allocated);report.allocator_global_peak_before=mem0.map(|m|m.peak_allocated);
 let sample_mem=|r:&mut RiskHoldoutReport|{if let Some(m)=crate::device::cuda_allocator_memory(dev,0){r.allocator_sampled_peak_lower_bound=Some(r.allocator_sampled_peak_lower_bound.unwrap_or(0).max(m.allocated));}};
 let result=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||tch::no_grad(||->R<()>{
  risk_indices(chart)?;
  if dev!=chart.base["brain_risk"].device()||n>3072||e.features.size()!=[n,4193]||e.context_ids.len()!=n as usize||e.episode_weights.len()!=n as usize||e.fixed_opportunities==0||e.paired!=e.pair_first.len()||[&e.logits,&e.targets].iter().any(|v|v.numel()!=n as usize||v.device()!=dev||!finite(v))||!finite(&e.features){return Err("invalid actual context holdout extent".into())}
  let mut groups:BTreeMap<usize,Vec<i64>>=BTreeMap::new();
  for(i,c)in e.context_ids.iter().enumerate(){groups.entry(*c).or_default().push(i as i64);}
  report.contexts=groups.len();report.max_rows_per_context=groups.values().map(Vec::len).max().unwrap_or(0);
  if groups.len()<2||report.max_rows_per_context>3{return Err("actual context holdout requires groups of 1..3 rows".into())}
  let mut seen=BTreeSet::new();
  if e.pair_first.iter().any(|&i|i<0||i+1>=n||e.context_ids[i as usize]!=e.context_ids[i as usize+1]||!seen.insert(i)||!seen.insert(i+1)){return Err("invalid actual paired context alignment".into())}
  // A conservative planning bound, not a measured peak. Do not reset the
  // allocator's real graph peak; reserve available/unused cache headroom.
  if let Some(m)=mem0{let headroom=m.free.saturating_add(m.reserved.saturating_sub(m.allocated));if report.estimated_extra_tensor_peak_bytes>headroom.saturating_sub(64*1024*1024){return Err("insufficient independent diagnostic memory headroom".into())}}
  // The actual joint group weight and its realized denominator can depend
  // on this window's outcome support. Never use that scale in heldout.
  // Each factual episode contributes unit mass split .5 only for its
  // structural paired rows, divided by the predeclared protocol count.
  if e.episode_weights.iter().enumerate().any(|(i,&w)|!w.is_finite()||w!=(if seen.contains(&(i as i64)){0.5}else{1.})){return Err("invalid actual diagnostic episode branch masses".into())}
  let r=e.logits.to_kind(Kind::Double).reshape([-1]);let y=e.targets.to_kind(Kind::Double).reshape([-1]);let a=Tensor::from_slice(&e.episode_weights).to_device(dev)/(e.fixed_opportunities as f64);let p=r.sigmoid();
  report.diagnostic_weight_sum=Some(a.sum(Kind::Double).double_value(&[]));
  let v=&p*(Tensor::ones_like(&p)-&p);
  if y.min().double_value(&[])<0.||y.max().double_value(&[])>1.||a.min().double_value(&[])<=0.||v.min().double_value(&[])<=0.{return Err("zero/invalid actual conditional Bernoulli working weight".into())}
  let av=(&a*&v).sqrt();let z=(&a/&v).sqrt()*(&y-&p);
  let b=e.features.to_kind(Kind::Double)*av.unsqueeze(1);
  // Select the prior only from original optimizer metadata, never current
  // targets or gradient. An incompatible/missing historical block means
  // an explicitly reported full identity metric for this diagnostic.
  let compatible=opt.coordinate_system==NATIVE_COVECTOR_SYSTEM&&opt.moment_risk_revision==native_objective_revision(opt.native_geometry_version)&&
     [("brain_risk",vec![1,360,2,2,2],3usize),("brain_risk#native_h",vec![1,164,2,2,2],3),("brain_risk_bias",vec![],0)].iter().all(|(name,shape,axes)|opt.moments.get(*name).is_some_and(|m|m.t>0&&m.m.size()==*shape&&m.covariance.len()==*axes&&finite(&m.v)&&m.covariance.iter().all(finite)));
  let q=if compatible{report.prior_metric_source="historical pre-window revision-matched risk moments".into();risk_metric_map(&b,chart,&opt.moments,opt)?}else{report.prior_metric_source="identity: historical revision/coordinate block incompatible or missing".into();b.shallow_clone()};
  let gram=b.matmul(&q.transpose(0,1));sample_mem(&mut report);drop(q);drop(b);
  let asym=(&gram-gram.transpose(0,1)).abs().max().double_value(&[])/gram.abs().max().double_value(&[]).max(1e-20);report.gram_relative_asymmetry=Some(asym);
  if !asym.is_finite()||asym>1e-4{return Err("actual historical risk Gram lost symmetry".into())}
  let sys=(&gram+gram.transpose(0,1))*0.5+Tensor::eye(n,(Kind::Double,dev));drop(gram);
  let(chol,info)=sys.f_linalg_cholesky_ex(false,false).map_err(|e|e.to_string())?;sample_mem(&mut report);
  if !finite(&chol)||info.abs().max().int64_value(&[])!=0{return Err("historical risk holdout global system is not positive".into())}
  let alpha=z.unsqueeze(1).f_cholesky_solve(&chol,false).map_err(|e|e.to_string())?;
  let residual=norm(&(sys.matmul(&alpha)-z.unsqueeze(1)))/norm(&z).max(1e-20);report.global_solve_relative_residual=Some(residual);drop(sys);
  if !residual.is_finite()||residual>1e-6{return Err("historical risk holdout global solve residual".into())}
  // Exactly one triangular solve LZ=I; A^{-1}_{II}=Z[:,I]^T Z[:,I].
  // Grouped inverse blocks are batched by actual context row count; chunk
  // groups only to bound temporary gather memory, without any row omission.
  let zi=chol.f_linalg_solve_triangular(&Tensor::eye(n,(Kind::Double,dev)),false,true,false).map_err(|e|e.to_string())?;sample_mem(&mut report);drop(chol);
  if !finite(&zi)||!finite(&alpha){return Err("invalid historical risk holdout factorization".into())}
  let mut errors=Tensor::zeros([n],(Kind::Double,dev));let mut max_res:f64=0.;
  for k in 1..=3usize{
    let rows=groups.values().filter(|ids|ids.len()==k).collect::<Vec<_>>();
    for chunk in rows.chunks(128){let c=chunk.len() as i64;let ix=Tensor::from_slice(&chunk.iter().flat_map(|ids|ids.iter().copied()).collect::<Vec<_>>()).to_device(dev);
      let columns=zi.index_select(1,&ix).reshape([n,c,k as i64]).permute([1,0,2]);
      let block=columns.transpose(1,2).bmm(&columns);sample_mem(&mut report);let rhs=alpha.index_select(0,&ix).reshape([c,k as i64,1]);
      let (bc,bi)=block.f_linalg_cholesky_ex(false,false).map_err(|e|e.to_string())?;
      if bi.abs().max().int64_value(&[])!=0||!finite(&bc){return Err("nonpositive grouped heldout actual context block".into())}
      let sol=rhs.f_cholesky_solve(&bc,false).map_err(|e|e.to_string())?;
      let rel=((&block.bmm(&sol)-&rhs).square().sum_dim_intlist(&[1i64,2][..],false,Kind::Double).sqrt()/(rhs.square().sum_dim_intlist(&[1i64,2][..],false,Kind::Double).sqrt().clamp_min(1e-20))).max().double_value(&[]);
      if !finite(&sol)||!rel.is_finite()||rel>1e-6{return Err("grouped heldout actual context solve residual".into())}max_res=max_res.max(rel);
      errors=errors.index_copy(0,&ix,&sol.reshape([-1]));
    }
  }
  report.block_solve_max_relative_residual=Some(max_res);
  let held=&r+(&z-errors)/av;
  if !finite(&held){return Err("nonfinite heldout actual context prediction".into())}
  let bce=|l:&Tensor|(((-l).softplus()*&y)+l.softplus()*(Tensor::ones_like(&y)-&y)).mean(Kind::Double).double_value(&[]);
  report.baseline_unweighted_bce=Some(bce(&r));report.heldout_unweighted_bce=Some(bce(&held));
  if e.paired>0{
    // Actual replay collector orders factual acted first, retained natural next.
    let ix=Tensor::from_slice(&e.pair_first).to_device(dev);let nx=&ix+1;let t=y.index_select(0,&nx)-y.index_select(0,&ix);
    let pred_delta=|u:&Tensor|{let q=u.sigmoid();q.index_select(0,&nx)-q.index_select(0,&ix)};
    let pb=pred_delta(&r);let ph=pred_delta(&held);
    let rms=|q:&Tensor|q.square().mean(Kind::Double).sqrt().double_value(&[]);
    let corr=|q:&Tensor|->Option<f64>{let x=q-q.mean(Kind::Double);let y=&t-t.mean(Kind::Double);let den=norm(&x)*norm(&y);if den>0.{let c=precise_dot(&x,&y)/den;if c.is_finite(){Some(c)}else{None}}else{None}};
    let nz=t.ne(0.);let count=nz.sum(Kind::Int64).int64_value(&[]) as usize;
    let sign=|q:&Tensor|->Option<f64>{if count>0{Some(q.sign().eq_tensor(&t.sign()).logical_and(&nz).sum(Kind::Int64).int64_value(&[]) as f64/count as f64)}else{None}};
    report.nonzero_pair_targets=count;report.pair_target_rms=Some(rms(&t));report.baseline_pair_prediction_rms=Some(rms(&pb));report.heldout_pair_prediction_rms=Some(rms(&ph));report.baseline_pair_rmse=Some(rms(&(&pb-&t)));report.heldout_pair_rmse=Some(rms(&(&ph-&t)));report.baseline_pair_correlation=corr(&pb);report.heldout_pair_correlation=corr(&ph);report.baseline_pair_sign_accuracy=sign(&pb);report.heldout_pair_sign_accuracy=sign(&ph);
  }
  report.completed=true;Ok(())
 })));
 report.wall_seconds=start.elapsed().as_secs_f64();
 let mem1=crate::device::cuda_allocator_memory(dev,0);report.allocator_allocated_after=mem1.map(|m|m.allocated);report.allocator_global_peak_after=mem1.map(|m|m.peak_allocated);
 // A new global peak is attributable to this interval; otherwise telemetry
 // cannot isolate its peak without resetting the caller's prior statistic.
 if let (Some(a),Some(b))=(mem0,mem1){if b.peak_allocated>a.peak_allocated{report.allocator_peak_in_diagnostic=Some(b.peak_allocated);}}
 match result{Ok(Ok(()))=>{},Ok(Err(e))=>{report.reason=format!("independent holdout diagnostic unavailable: {e}");},Err(_)=>{report.reason="independent holdout backend panic; actual learning proceeds unchanged".into();}}
 Some(report)
}
const RISK_FEATURE_DIM:i64=4193;
const RISK_STREAM_ROWS:i64=256;
fn risk_conditional_stats(e:&RiskConditionEvidence,d:&Tensor)->(f64,f64,f64){
 let n=e.features.size()[0];let dev=d.device();let(mut slope,mut curv,mut score)=(0.,0.,0.);
 for start in (0..n).step_by(RISK_STREAM_ROWS as usize){let k=(n-start).min(RISK_STREAM_ROWS);let x=e.features.narrow(0,start,k).to_device(dev).to_kind(Kind::Double);let y=e.targets.reshape([-1]).narrow(0,start,k).to_device(dev).to_kind(Kind::Double);let a=e.factors.reshape([-1]).narrow(0,start,k).to_device(dev).to_kind(Kind::Double);let r=e.logits.reshape([-1]).narrow(0,start,k).to_device(dev).to_kind(Kind::Double);let p=r.sigmoid();
  let dr=x.matmul(&d.reshape([-1,1])).reshape([-1]);slope+=(&a*(&p-&y)*&dr).sum(Kind::Double).double_value(&[]);
  curv+=(&a*&p*(Tensor::ones_like(&p)-&p)*dr.square()).sum(Kind::Double).double_value(&[]);let z=&r+dr;score+=(&a*((-&z).softplus()*&y+z.softplus()*(Tensor::ones_like(&y)-&y))).sum(Kind::Double).double_value(&[]);
 }(slope,curv,score)
}
fn native_risk_curvature(chart:&EffectiveChart,g:&Tensor,mapped:&mut[Tensor],moments:&BTreeMap<String,Moment>,opt:&OptimizerState,e:&RiskConditionEvidence,out:&mut Option<RiskMetricCorrection>)->R<RiskConditionalReport>{
 let(wi,bi)=risk_indices(chart)?;let mut report=RiskConditionalReport::unavailable("conditional risk not applied".into(),e);let n=e.features.size().first().copied().unwrap_or(0);
 if n<=0||e.features.size()!=[n,RISK_FEATURE_DIM]||[&e.logits,&e.targets,&e.factors].iter().any(|v|v.numel()!=n as usize||v.device()!=e.features.device()||!finite(v))||!finite(&e.features)||!e.common_sq.is_finite()||e.common_sq<0.||!e.diff_sq.is_finite()||e.diff_sq<0.||e.paired*2>n as usize{return Err("invalid actual risk conditional support".into())}
 let dev=g.device();let w=Tensor::cat(&[chart.base["brain_risk"].reshape([-1]),chart.base["brain_risk_bias"].reshape([-1])],0).to_kind(Kind::Double);
 report.diff_common_ratio=(e.common_sq>0.).then_some(e.diff_sq/e.common_sq).filter(|v|v.is_finite());
 // Exact dimension-limited choice: the primal system never exceeds D²,
 // while the existing dual is retained for fewer true rows. No row dropped.
 let primal=n>RISK_FEATURE_DIM;let root=if primal{Some(RiskMomentRoot::new(chart,moments,opt)?)}else{None};
 let mut gram=if primal{Some(Tensor::zeros([RISK_FEATURE_DIM,RISK_FEATURE_DIM],(Kind::Double,dev)))}else{None};let mut dual_rows=vec![];
 let mut gr=Tensor::zeros([RISK_FEATURE_DIM],(Kind::Double,dev));let mut max_logit:f64=0.;
 for start in (0..n).step_by(RISK_STREAM_ROWS as usize){let k=(n-start).min(RISK_STREAM_ROWS);let x=e.features.narrow(0,start,k).to_device(dev).to_kind(Kind::Double);let y=e.targets.reshape([-1]).narrow(0,start,k).to_device(dev).to_kind(Kind::Double);let a=e.factors.reshape([-1]).narrow(0,start,k).to_device(dev).to_kind(Kind::Double);let r=e.logits.reshape([-1]).narrow(0,start,k).to_device(dev).to_kind(Kind::Double);
  if y.min().double_value(&[])<0.||y.max().double_value(&[])>1.||a.min().double_value(&[])<0.||(&x.select(1,4192)-1.).abs().max().double_value(&[])>1e-8{return Err("invalid actual risk target/factor or bias coordinate".into())}
  report.factor_sum+=a.sum(Kind::Double).double_value(&[]);max_logit=max_logit.max(r.abs().max().double_value(&[]));
  report.logit_reconstruction_error=report.logit_reconstruction_error.max((x.matmul(&w.unsqueeze(1)).reshape([-1])-&r).abs().max().double_value(&[]));
  let p=r.sigmoid();gr+=x.transpose(0,1).matmul(&(&a*(&p-&y)).unsqueeze(1)).reshape([-1]);report.fixed_h_before+=(&a*((-&r).softplus()*&y+r.softplus()*(Tensor::ones_like(&y)-&y))).sum(Kind::Double).double_value(&[]);
  let h=&a*&p*(Tensor::ones_like(&p)-&p);report.positive_curvature_rows+=h.gt(0.).sum(Kind::Int64).int64_value(&[]) as usize;let b=&x*h.clamp_min(0.).sqrt().unsqueeze(1);
  if let Some(root)=root.as_ref(){let br=root.apply(&b,false);let acc=gram.as_mut().expect("primal gram");*acc+=br.transpose(0,1).matmul(&br);}else{dual_rows.push(b);}
 }
 if report.factor_sum<=0.{return Err("empty risk curvature support".into())}
 if !report.logit_reconstruction_error.is_finite()||report.logit_reconstruction_error>1e-3*(1.+max_logit){return Err("actual risk conditional logits do not match native readout".into())}
 report.gradient_norm=norm(&gr);report.curvature_rank_upper_bound=report.positive_curvature_rows.min(RISK_FEATURE_DIM as usize);if report.positive_curvature_rows==0{return Err("zero actual risk curvature rank".into())}
 let (solve,gram,dim)=if let Some(root)=root{(RiskMetricSolve::Primal{root},gram.expect("primal gram"),RISK_FEATURE_DIM)}else{let b=Tensor::cat(&dual_rows,0);drop(dual_rows);let q=risk_metric_map(&b,chart,moments,opt)?;let gram=b.matmul(&q.transpose(0,1));(RiskMetricSolve::Dual{b,q},gram,n)};
 report.gram_asymmetry=(&gram-gram.transpose(0,1)).abs().max().double_value(&[])/gram.abs().max().double_value(&[]).max(1e-20);
 if !finite(&gram)||!report.gram_asymmetry.is_finite()||report.gram_asymmetry>1e-4{return Err("conditional actual risk metric lost symmetry".into())}
 let system=(&gram+gram.transpose(0,1))*0.5+Tensor::eye(dim,(Kind::Double,dev));drop(gram);let(chol,info)=system.f_linalg_cholesky_ex(false,false).map_err(|e|e.to_string())?;
 if !finite(&chol)||info.abs().max().int64_value(&[])!=0{return Err("conditional actual risk system is not positive".into())}
 let diag=chol.diagonal(0,-2,-1).abs();report.condition_diagonal_ratio=diag.max().double_value(&[])/diag.min().double_value(&[]).max(1e-30);
 if !report.condition_diagonal_ratio.is_finite()||report.condition_diagonal_ratio>1e8{return Err("ill-conditioned actual risk system".into())}
 let correction=RiskMetricCorrection{wi,bi,solve,system,chol};
 let prev_w=mapped[wi].shallow_clone();let prev_b=mapped[bi].shallow_clone();let old=-correction.block(mapped).reshape([-1]).to_kind(Kind::Double);
 report.solve_residual=correction.apply(mapped)?;
 let new=-correction.block(mapped).reshape([-1]).to_kind(Kind::Double);
 let gblock=risk_vectors(chart,g)?;if precise_dot(&gblock,&new)>1e-9*norm(&gblock)*norm(&new).max(1e-20){mapped[wi]=prev_w;mapped[bi]=prev_b;return Err("conditional risk block lost strict positive metric".into())}
 let(s0,h0,_)=risk_conditional_stats(e,&old);let(s1,h1,_)=risk_conditional_stats(e,&new);if [s0,h0,s1,h1].iter().any(|v|!v.is_finite()){mapped[wi]=prev_w;mapped[bi]=prev_b;return Err("nonfinite actual risk direction diagnostics".into())}
 report.slope_before=s0;report.slope_after=s1;report.curvature_before=h0;report.curvature_after=h1;
 report.applied=true;report.metric_revision=3;report.reason=if primal{"actual paired/factual risk curvature: exact streamed feature-space whitened primal, same positive block and joint covector".into()}else{"actual paired/factual risk curvature: exact row-space dual, same positive block and joint covector".into()};*out=Some(correction);Ok(report)
}
/// P'=(P^{-1}+L sum_b s_b s_b^T/W_b)^{-1}; each partition
/// uses the same actual weighted score evidence. Weighted Cauchy implies
/// sum_b s_b s_b^T/W_b >= ss^T/W. No change to the true joint g or norm scale.
fn signed_metric_correction(chart:&EffectiveChart,g:&Tensor,cov:&Tensor,moments:&BTreeMap<String,Moment>,opt:&OptimizerState,motor:Option<&MotorMetricCorrection>,risk:Option<&RiskMetricCorrection>,e:&SignedMetricEvidence,scale:f64)->R<(Tensor,SignedCurvatureReport)>{
 let s=&e.gradient;let w=e.coefficient_mass;let l=signed_phi_curvature();
 if s.size()!=g.size()||!finite(s)||!w.is_finite()||w<=0.{return Err("unverified actual signed metric support".into())}
 let parts:Vec<(&Tensor,f64)>=if e.parts.is_empty(){vec![(s,w)]}else{e.parts.iter().map(|(x,m)|(x,*m)).collect()};
 if parts.len()>3||parts.iter().any(|(x,m)|x.size()!=g.size()||!finite(x)||!m.is_finite()||*m<=0.){return Err("invalid actual signed partition support".into())}
 let mass=parts.iter().map(|(_,m)|*m).sum::<f64>();let ss=Tensor::stack(&parts.iter().map(|(x,_)|x.shallow_clone()).collect::<Vec<_>>(),0);
 let sum=ss.sum_dim_intlist(&[0i64][..],false,ss.kind());let aggregate_error=norm(&(&sum-s));
 if (mass-w).abs()>1e-8*w.abs().max(1.)||aggregate_error>1e-4*(norm(s)+ss.norm().double_value(&[])).max(1e-20){return Err("actual signed partition does not reproduce aggregate support".into())}
 let mut q=native_metric_current(chart,&ss,moments,opt)?;if let Some(m)=motor{m.apply(&mut q)}if let Some(r)=risk{r.apply(&mut q)?;}let q=Tensor::cat(&q,1);
 let sd=ss.to_kind(Kind::Double);let qd=q.to_kind(Kind::Double);
 let gram=sd.matmul(&qd.transpose(0,1));let symmetric=(&gram+gram.transpose(0,1))*0.5;
 let mass_diag=Tensor::from_slice(&parts.iter().map(|(_,m)|m/l).collect::<Vec<_>>()).to_device(g.device()).diagflat(0);
 let system=&symmetric+mass_diag;
 let before=-cov*scale;let dense=g-s;
 let dot=|x:&Tensor,d:&Tensor|precise_dot(x,d);
 let norms=parts.iter().map(|(x,_)|norm(x)).collect::<Vec<_>>();let pbefore=parts.iter().map(|(x,_)|dot(x,&before)).collect::<Vec<_>>();
 let mut r=SignedCurvatureReport{metric_revision:if risk.is_some(){3}else{2},part_masses:parts.iter().map(|(_,m)|*m).collect(),part_norms:norms,part_slopes_before:pbefore.clone(),part_slopes_after:pbefore,accepted_part_slopes:None,directional_metric_before:signed_direction_metric(Some(e),&before),directional_metric_after:signed_direction_metric(Some(e),&before),applied:false,reason:"no healthy signed finite density projection".into(),coefficient_mass:w,signed_gradient_norm:norm(s),joint_gradient_norm:norm(g),local_phi_curvature_bound:l,metric_energy:symmetric.diagonal(0,-2,-1).sum(Kind::Double).double_value(&[]),signed_slope_before:dot(s,&before),signed_slope_after:dot(s,&before),dense_slope_before:dot(&dense,&before),dense_slope_after:dot(&dense,&before),total_slope_before:dot(g,&before),total_slope_after:dot(g,&before),before_norm:norm(&before),after_norm:norm(&before),accepted_signed_slope:None,accepted_dense_slope:None};
 if !finite(&system)||!finite(&q){return Ok((cov.shallow_clone(),r))}
 let asym=(&gram-gram.transpose(0,1)).abs().max().double_value(&[]);
 if asym>1e-4*gram.abs().max().double_value(&[]).max(1e-20){return Ok((cov.shallow_clone(),r))}
 let (eig,_)=system.linalg_eigh("L");if !finite(&eig)||eig.min().double_value(&[])<=0.{return Ok((cov.shallow_clone(),r))}
 let rhs=sd.matmul(&cov.to_kind(Kind::Double).unsqueeze(1));
 let coeff=Tensor::linalg_solve(&system,&rhs,true);
 let correction=coeff.transpose(0,1).matmul(&qd).reshape([-1]).to_kind(cov.kind());
 let revised=cov-correction;let after=-&revised*scale;
 if !finite(&revised)||dot(g,&after)>=0.{return Ok((cov.shallow_clone(),r))}
 r.applied=true;r.reason="actual partitioned signed density work positive low-rank metric; same true joint descent, no renormalization".into();
 r.signed_slope_after=dot(s,&after);r.dense_slope_after=dot(&dense,&after);r.total_slope_after=dot(g,&after);r.after_norm=norm(&after);
 r.part_slopes_after=parts.iter().map(|(x,_)|dot(x,&after)).collect();r.directional_metric_after=signed_direction_metric(Some(e),&after);
 Ok((revised,r))
}
/// Current metric4: observe actual signed work without applying any fixed
/// worst-global-phi curvature. At the frozen density reference phi''(0)=0;
/// the same-history finite trial already evaluates the complete nonlinear J.
/// The legacy L-weighted directional number is reported only as an unapplied
/// historical diagnostic, never used to rotate or scale the proposal.
fn signed_work_diagnostics(g:&Tensor,cov:&Tensor,e:&SignedMetricEvidence,scale:f64)->R<SignedCurvatureReport>{
 let s=&e.gradient;let w=e.coefficient_mass;
 if s.size()!=g.size()||!finite(s)||!w.is_finite()||w<=0.{return Err("unverified actual signed diagnostic support".into())}
 let parts:Vec<(&Tensor,f64)>=if e.parts.is_empty(){vec![(s,w)]}else{e.parts.iter().map(|(x,m)|(x,*m)).collect()};
 if parts.len()>3||parts.iter().any(|(x,m)|x.size()!=g.size()||!finite(x)||!m.is_finite()||*m<=0.){return Err("invalid actual signed partition support".into())}
 let mass=parts.iter().map(|(_,m)|*m).sum::<f64>();let ss=Tensor::stack(&parts.iter().map(|(x,_)|x.shallow_clone()).collect::<Vec<_>>(),0);
 let sum=ss.sum_dim_intlist(&[0i64][..],false,ss.kind());let aggregate_error=norm(&(&sum-s));
 if (mass-w).abs()>1e-8*w.abs().max(1.)||aggregate_error>1e-4*(norm(s)+ss.norm().double_value(&[])).max(1e-20){return Err("actual signed partition does not reproduce aggregate support".into())}
 let d=-cov*scale;let dense=g-s;let slopes=parts.iter().map(|(x,_)|precise_dot(x,&d)).collect::<Vec<_>>();
 let ds=precise_dot(s,&d);let dd=precise_dot(&dense,&d);let dg=precise_dot(g,&d);
 let legacy_q=signed_direction_metric(Some(e),&d);
 Ok(SignedCurvatureReport{metric_revision:4,part_masses:parts.iter().map(|(_,m)|*m).collect(),part_norms:parts.iter().map(|(x,_)|norm(x)).collect(),part_slopes_before:slopes.clone(),part_slopes_after:slopes,accepted_part_slopes:None,directional_metric_before:legacy_q,directional_metric_after:legacy_q,applied:false,reason:"raw SPD and factual risk metric only; signed work recorded, legacy global bound diagnostic NOT applied or used for initial scale".into(),coefficient_mass:w,signed_gradient_norm:norm(s),joint_gradient_norm:norm(g),local_phi_curvature_bound:signed_phi_curvature(),metric_energy:0.,signed_slope_before:ds,signed_slope_after:ds,dense_slope_before:dd,dense_slope_after:dd,total_slope_before:dg,total_slope_after:dg,before_norm:norm(&d),after_norm:norm(&d),accepted_signed_slope:None,accepted_dense_slope:None})
}
/// These coordinates enter only the likelihood of factual, sampled
/// observation/thought choices. Replay injects the already completed
/// measurement, duration, and self-eye command receipt; it does not
/// differentiate a new observation decision into the risk forecast.
//// brain_duration is deliberately absent: intent/forecast scratch time
/// depends on it differentiably (field forecast and CV intervention path).
fn risk6_policy_only(name:&str)->bool{
    matches!(name,"observation_action.weight"|"observation_action.bias"|
        "observation_phase_dispersion.weight"|"observation_phase_dispersion.bias"|
        "gaze_center.weight"|"gaze_center.bias"|"gaze_brain_mix"|
        "observation_phase_step.weight"|"observation_phase_step.bias"|
        "brain_continue.weight"|"brain_continue.bias")
}
fn native_covector_change(chart:&EffectiveChart,row:&Tensor,opt:&OptimizerState,evidence:Option<&MotorConditionEvidence>,signed:Option<&SignedMetricEvidence>,risk_evidence:Option<&RiskConditionEvidence>)->R<(Tensor,BTreeMap<String,Moment>,BTreeMap<String,CovectorDomain>,Option<MotorCurvatureReport>,Option<SignedCurvatureReport>,Option<RiskConditionalReport>)>{
 let legacy=opt.coordinate_system==NATIVE_COORDINATE_SYSTEM;
 if !legacy&&opt.coordinate_system!=NATIVE_COVECTOR_SYSTEM{return Err("unknown native covector chart".into())}
 let revised_risk=opt.native_geometry_version>=18&&opt.moment_risk_revision!=native_objective_revision(opt.native_geometry_version);
 // Revisions 5→6→7 change differentiable risk/terminal replay, not the
 // pure policy-coordinate history. Preserve those covectors and clocks;
 // other domains are separately calibrated against the current actual g.
 // Revision 7→8 changes source cost metadata and geometry policy credit:
 // all old shared covectors are shape priors only, never preserved history.
 // Revision 10→11 changes the actual resource-credit units again: prior
 // covectors are calibrated against current real g, not relabeled as new evidence.
 // Revision 11→12 replaces covered projection residuals with actual external
 // matched-ACK residuals, so the same calibration rule applies to new true g.
 let preserve_policy=revised_risk&&!legacy&&opt.native_geometry_version==19&&CURRENT_V18_RISK_REVISION==7&&matches!(opt.moment_risk_revision,5|6);
 let mut moments=if legacy||revised_risk{BTreeMap::new()}else{clone_moments(&opt.moments)};
 if preserve_policy{
    for (name,old) in &opt.moments{
        if risk6_policy_only(name){
            moments.insert(name.clone(),Moment{m:old.m.detach_copy(),v:old.v.detach_copy(),
                covariance:old.covariance.iter().map(Tensor::detach_copy).collect(),t:old.t});
        }
    }
 }
 let mut off=0;let mut mapped=Vec::new();let mut momentum=Vec::new();let mut stats=BTreeMap::new();
 for (name,size) in chart.names.iter().zip(&chart.sizes){
   let g=row.narrow(0,off,*size as i64).reshape(chart.base[name].size());off+=*size as i64;
   let axes=tensor_axes(name);
   let expansion=native_split(name,&g.size());
   let parts=if let Some((axis,old,new,suffix))=expansion{vec![(name.clone(),g.narrow(axis as i64,0,old),Some((axis as i64,0,old)),false),(format!("{name}{suffix}"),g.narrow(axis as i64,old,new-old),Some((axis as i64,old,new-old)),true)]}else{vec![(name.clone(),g,None,false)]};
   let mut domain_d=Vec::new();let mut domain_m=Vec::new();
   for (key,cov,slice,fresh) in parts{
      let gn=norm(&cov);let mut prior=false;
      if gn>0.&&((legacy&&!fresh)||(revised_risk&&!(preserve_policy&&risk6_policy_only(&key)))){
        let previous=if legacy{if fresh{None}else{opt.moments.get(name)}}else{opt.moments.get(&key)};
        if let Some(old)=previous{let sub=if legacy{if let Some((axis,from,len))=slice{slice_moment(old,axis,from,len,axes)}else{Moment{m:old.m.shallow_clone(),v:old.v.shallow_clone(),covariance:old.covariance.iter().map(Tensor::shallow_clone).collect(),t:old.t}}}else{Moment{m:old.m.shallow_clone(),v:old.v.shallow_clone(),covariance:old.covariance.iter().map(Tensor::shallow_clone).collect(),t:old.t}};
           if let Some(p)=calibrated_prior(&sub,&cov,axes,opt.beta1,opt.beta2)?{moments.insert(key.clone(),p);prior=true;}}
      }
      let (d,m)=if gn>0.{let m=direction(&key,&cov,axes,opt.beta1,opt.beta2,opt.steps,&mut moments)?;let p=&moments[&key];let d=metric_root_moment(&key,&metric_root_moment(&key,&cov,axes,p,opt.beta2)?,axes,p,opt.beta2)?;(d,m)}else{(Tensor::zeros_like(&cov),Tensor::zeros_like(&cov))};
      stats.insert(key.clone(),CovectorDomain{accepted_slope:0.,gradient_norm:gn,proposed_norm:norm(&d),accepted_norm:0.,effective_age:moments.get(&key).map(|m|m.t).unwrap_or(0),legacy_prior:prior});domain_d.push(d);domain_m.push(m);
   }
   let (d,m)=if let Some((axis,_,_,_))=expansion{(Tensor::cat(&domain_d,axis as i64),Tensor::cat(&domain_m,axis as i64))}else{(domain_d.remove(0),domain_m.remove(0))};mapped.push(d.flatten(0,-1));momentum.push(m.flatten(0,-1));
 }
 let adaptive=norm(&Tensor::cat(&momentum,0));let mut motor_correction=None;let curvature=if let Some(ev)=evidence{match if !ev.raw_nll_batches.is_empty(){native_motor_raw_nll_curvature(chart,row,&mut mapped,&moments,opt,ev)}else{native_motor_curvature(chart,row,&mut mapped,&moments,opt,adaptive,ev,&mut motor_correction)}{Ok(r)=>r,Err(reason)=>Some(MotorCurvatureReport::unavailable(format!("optional actual curvature unavailable: {reason}; original metric retained"),ev.raw_reconstruction_error))}}else{None};
 let mut risk_correction=None;let mut risk_report=risk_evidence.map(|ev|match native_risk_curvature(chart,row,&mut mapped,&moments,opt,ev,&mut risk_correction){Ok(r)=>r,Err(reason)=>RiskConditionalReport::unavailable(format!("optional actual risk metric unavailable: {reason}; original metric retained"),ev)});
 let mut cov=Tensor::cat(&mapped,0);let n=norm(&cov);
 if n<=0.||adaptive<=0.||!n.is_finite()||!adaptive.is_finite(){return Err("no valid actual covector descent".into())}
 let s=opt.lr*adaptive/n;for d in stats.values_mut(){d.proposed_norm*=s;}
 // Recompute the affected domain proposals after the positive mean-curvature
 // correction; all other domains preserve the same current metric direction.
 if curvature.as_ref().is_some_and(|r|r.applied){let i=chart.names.iter().position(|n|n=="brain_motor").ok_or("missing native motor chart")?;let b=chart.names.iter().position(|n|n=="brain_motor_bias").ok_or("missing native motor bias")?;let x=mapped[i].reshape(chart.base["brain_motor"].size());stats.get_mut("brain_motor").unwrap().proposed_norm=norm(&x.narrow(1,0,360))*s;stats.get_mut("brain_motor#native_h").unwrap().proposed_norm=norm(&x.narrow(1,360,164))*s;stats.get_mut("brain_motor_bias").unwrap().proposed_norm=norm(&mapped[b])*s;}
 let mut signed_report=None;if let Some(e)=signed{
   if opt.native_geometry_version>=20&&CURRENT_V18_RISK_REVISION>=12{
     signed_report=signed_work_diagnostics(row,&cov,e,s).ok();
   }else if let Ok((revised,proof))=signed_metric_correction(chart,row,&cov,&moments,opt,motor_correction.as_ref(),risk_correction.as_ref(),e,s){cov=revised;signed_report=Some(proof);}
 }
 let change=-cov*s;if !finite(&change)||row.dot(&change).double_value(&[])>=0.{return Err("native actual covector metric lost strict descent".into())}
 if let (Some(r),Some(ev))=(risk_report.as_mut(),risk_evidence){if r.applied{r.slope_before*=s;r.curvature_before*=s*s;let(s1,h1,_)=risk_conditional_stats(ev,&risk_vectors(chart,&change)?);r.slope_after=s1;r.curvature_after=h1;}}
 refresh_proposed_domains(chart,&change,&mut stats);
 Ok((change,moments,stats,curvature,signed_report,risk_report))
}
/// Current actual covector metric acting on the *same* original physical
/// coefficient rows (including existing bias). Even when a domain had no
/// actual gradient this time, identity is its well-defined unknown metric.
fn motor_metric_apply(weights:&Tensor,bias:&Tensor,moments:&BTreeMap<String,Moment>,opt:&OptimizerState)->R<(Tensor,Tensor)>{
 let apply=|n:&str,x:&Tensor,a:usize|->R<Tensor>{if let Some(m)=moments.get(n){metric_root_moment(n,&metric_root_moment(n,x,a,m,opt.beta2)?,a,m,opt.beta2)}else{Ok(x.shallow_clone())}};
 let old=apply("brain_motor",&weights.narrow(1,0,360),3)?;let h=apply("brain_motor#native_h",&weights.narrow(1,360,164),3)?;Ok((Tensor::cat(&[old,h],1),apply("brain_motor_bias",bias,0)?))
}
/// Exact positive, fixed-actual-H curvature of the original raw singleton NLL.
fn native_motor_raw_nll_curvature(chart:&EffectiveChart,row:&Tensor,mapped:&mut [Tensor],moments:&BTreeMap<String,Moment>,opt:&OptimizerState,e:&MotorConditionEvidence)->R<Option<MotorCurvatureReport>>{
 let wi=chart.names.iter().position(|n|n=="brain_motor").ok_or("missing native motor coordinates")?;let bi=chart.names.iter().position(|n|n=="brain_motor_bias").ok_or("missing native motor bias")?;
 let shape=chart.base["brain_motor"].size();let d=(chart.base["brain_motor"].numel()/96) as i64;let at=|i:usize|chart.sizes[..i].iter().sum::<usize>() as i64;
 let wg=row.narrow(0,at(wi),chart.sizes[wi] as i64).reshape([96,d]);let bg=row.narrow(0,at(bi),chart.sizes[bi] as i64).reshape([96,1]);let g=Tensor::cat(&[wg,bg],1);
 let pg=Tensor::cat(&[mapped[wi].reshape([96,d]),mapped[bi].reshape([96,1])],1);
 let mut report=MotorCurvatureReport::unavailable("actual fixed-H original joint singleton NLL curvature pending".into(),e.raw_reconstruction_error);report.unified_motor_gradient_norm=norm(&g);
 let apply=|x:&Tensor|->R<Tensor>{let(w,b)=motor_metric_apply(&x.narrow(1,0,d).reshape(&shape),&x.narrow(1,d,1).reshape([96]),moments,opt)?;Ok(Tensor::cat(&[w.reshape([96,d]),b.reshape([96,1])],1))};
 // This is a solver resource/accuracy contract, not a learned coordinate or a loss weight.
 let full=crate::motor_nll_credit::motor_nll_woodbury(&e.raw_nll_batches,&g,&pg,&apply,24,1e-3);let solution=match full{Ok(v)=>Ok(v),Err(reason)=>{eprintln!("full actual raw NLL conditional metric unresolved: {reason}; trying actual PSD common lower bound");crate::motor_nll_credit::motor_nll_common_lower_bound(&e.raw_nll_batches,&g,&pg,&apply)}};match solution{
  Ok((revised,metric))=>{mapped[wi]=revised.narrow(1,0,d).reshape([-1]);mapped[bi]=revised.narrow(1,d,1).reshape([-1]);report.applied=true;report.supported_raw_rows=metric.active_motor_rows;report.distinct_source_row_support=metric.actual_factors;report.raw_nll_metric=Some(metric);report.reason="actual raw NLL fixed-H singleton conditional PSD metric on the same complete original covector; no extra loss".into();},
  Err(reason)=>{report.reason=format!("raw NLL conditional metric unavailable: {reason}; original metric retained");}
 }Ok(Some(report))
}
/// Positive fixed-H conditional mean metric of actual certified log-surprisal.
/// For each real raw output row, U's conditional Hessian is
/// 2 S xbar xbar^T + 2 sum_i a_i (x_i-xbar)(x_i-xbar)^T.
/// Add only the rank-one common contribution to the SPD prior inverse
/// metric. This is a positive local curvature model, not an extra loss or
/// subtraction from the true covector. The same whole nonlinear objective
/// is still fully replayed before accepting. If the measured centered
/// conditional direction does not improve, leave the original v3 metric.
fn native_motor_curvature(chart:&EffectiveChart,row:&Tensor,mapped:&mut [Tensor],moments:&BTreeMap<String,Moment>,opt:&OptimizerState,adaptive:f64,e:&MotorConditionEvidence,correction_out:&mut Option<MotorMetricCorrection>)->R<Option<MotorCurvatureReport>>{
 let wi=chart.names.iter().position(|n|n=="brain_motor").ok_or("missing native motor curvature chart")?;let bi=chart.names.iter().position(|n|n=="brain_motor_bias").ok_or("missing native motor bias chart")?;
 let shape=chart.base["brain_motor"].size();let d=(chart.base["brain_motor"].numel()/96) as i64;let kind=row.kind();let dev=row.device();
 let mut report=MotorCurvatureReport::unavailable("insufficient actual independently distinguishable motor conditioning".into(),e.raw_reconstruction_error);
 if !e.raw_reconstruction_error.is_finite()||e.raw_reconstruction_error>5e-4||e.distinct.len()!=96||[&e.mass,&e.weighted_e,&e.weighted_x2,&e.weighted_grid,&e.weighted_grid2].iter().any(|x|x.size()!=[96]||x.device()!=dev||!finite(x))||[&e.weighted_x,&e.weighted_xe].iter().any(|x|x.size()!=[96,d+1]||x.device()!=dev||!finite(x))||e.mass.lt(0.).any().int64_value(&[])!=0{report.reason="unverified actual conditional evidence coordinates; original metric retained".into();return Ok(Some(report))}
 let m=e.mass.to_kind(Kind::Double);let sx=e.weighted_x.to_kind(Kind::Double);let se=e.weighted_e.to_kind(Kind::Double);let sxe=e.weighted_xe.to_kind(Kind::Double);let sxx=e.weighted_x2.to_kind(Kind::Double);let sg=e.weighted_grid.to_kind(Kind::Double);let sgg=e.weighted_grid2.to_kind(Kind::Double);
 let ok=m.gt(0.);let safe=m.where_self(&ok,&Tensor::ones_like(&m));let mean_x=&sx/safe.unsqueeze(1);let common_x=(&sx*&mean_x).sum_dim_intlist(&[1i64][..],false,Kind::Double);let center_x=&sxx-&common_x;let center_grid=&sgg-&sg.square()/&safe;
 // f64 pooled subtraction can lose only relative rounding precision. A
 // nonzero genuine source variance, not a mere repeated observation, is
 // required to claim a distinguishable center direction.
 let distinct=Tensor::from_slice(&e.distinct.iter().map(|&n|n as i64).collect::<Vec<_>>()).to_device(dev);
 let valid=ok.logical_and(&distinct.ge(2)).logical_and(&center_x.gt_tensor(&((sxx.abs()+common_x.abs())*(128.*f64::EPSILON)))).logical_and(&center_grid.gt_tensor(&((sgg.abs()+(&sg.square()/&safe).abs())*(128.*f64::EPSILON))));
 let mask=valid.to_kind(Kind::Double);let mask2=mask.unsqueeze(1);let common=&sx*((&se*2.)/&safe).unsqueeze(1)*&mask2;let conditional=&sxe*2.*&mask2;let center=&conditional-&common;
 report.supported_raw_rows=mask.sum(Kind::Double).double_value(&[]) as usize;report.distinct_source_row_support=(distinct.to_kind(Kind::Double)*&mask).sum(Kind::Double).double_value(&[]) as usize;
 report.evidence_mass=(&m*&mask).sum(Kind::Double).double_value(&[]);report.common_feature_energy=(&common_x*&mask).sum(Kind::Double).double_value(&[]);report.centered_feature_energy=(&center_x*&mask).sum(Kind::Double).double_value(&[]);report.centered_grid_energy=(&center_grid*&mask).sum(Kind::Double).double_value(&[]);report.common_gradient_norm=norm(&common);report.centered_gradient_norm=norm(&center);report.conditional_gradient_norm=norm(&conditional);
 let at=|i:usize|chart.sizes[..i].iter().sum::<usize>() as i64;let wg=row.narrow(0,at(wi),chart.sizes[wi] as i64).reshape([96,d]);let bg=row.narrow(0,at(bi),chart.sizes[bi] as i64).reshape([96,1]);let full_g=Tensor::cat(&[wg,bg],1);report.unified_motor_gradient_norm=norm(&full_g);
 if report.supported_raw_rows==0||report.centered_gradient_norm<=0.{return Ok(Some(report))}
 let u=(&mean_x*(&m*2.).sqrt().unsqueeze(1)*&mask2).to_kind(kind);let (uw,ub)=motor_metric_apply(&u.narrow(1,0,d).reshape(&shape),&u.narrow(1,d,1).reshape([96]),moments,opt)?;let pu=Tensor::cat(&[uw.reshape([96,d]),ub.reshape([96,1])],1);let pg=Tensor::cat(&[mapped[wi].reshape([96,d]),mapped[bi].reshape([96,1])],1);
 let dot=|a:&Tensor,b:&Tensor|(a*b).sum_dim_intlist(&[1i64][..],true,kind);let metric=dot(&u,&pu);let denom=&metric+1.;if !finite(&denom)||metric.min().double_value(&[])< -1e-5{report.reason="invalid actual evidence positive metric; original metric retained".into();return Ok(Some(report));}
 report.mean_curvature_metric_max=metric.max().double_value(&[]);let correction=&pu*dot(&u,&pg)/&denom;let revised=&pg-correction;
 let n0=norm(&Tensor::cat(mapped,0));let old_motor_n=norm(&pg);let new_motor_n=norm(&revised);let n1=(n0*n0-old_motor_n*old_motor_n+new_motor_n*new_motor_n).max(0.).sqrt();if n0<=0.||n1<=0.||!n1.is_finite()||!finite(&revised){report.reason="invalid local evidence-conditioned direction; original metric retained".into();return Ok(Some(report));}
 let old_step=-pg.to_kind(Kind::Double)*(opt.lr*adaptive/n0);let revised_step=-revised.to_kind(Kind::Double)*(opt.lr*adaptive/n1);let slope=|g:&Tensor,step:&Tensor|(g*step).sum(Kind::Double).double_value(&[]);
 report.old_common_slope=slope(&common,&old_step);report.revised_common_slope=slope(&common,&revised_step);report.old_centered_slope=slope(&center,&old_step);report.revised_centered_slope=slope(&center,&revised_step);report.selected_centered_slope=report.old_centered_slope;
 // Strictly select the preconditioner only when the current *real* centered
 // conditional differential benefits. No new weighted objective or hard
 // global constraint: the actual shared joint covector and real candidate
 // validation still decide the parameter transaction.
 if report.revised_centered_slope.is_finite()&&report.revised_centered_slope<0.&&report.revised_centered_slope<report.old_centered_slope{
   mapped[wi]=revised.narrow(1,0,d).reshape([-1]);mapped[bi]=revised.narrow(1,d,1).reshape([-1]);*correction_out=Some(MotorMetricCorrection{wi,bi,d,u:u.detach(),pu:pu.detach(),denom:denom.detach()});report.applied=true;report.selected_centered_slope=report.revised_centered_slope;report.reason="actual fixed-H common curvature positive metric improves this true centered conditional differential".into();
 }else{report.reason="actual centered conditional differential does not support the additional curvature; original metric retained".into();}Ok(Some(report))
}
fn raw_noise_scale(eta:f64)->(f64,f64){
 let sigma=eta.max(0.)+(-eta.abs()).exp().ln_1p()+1e-4;
 let derivative=if eta>=0.{1./(1.+(-eta).exp())}else{let x=eta.exp();x/(1.+x)};
 (sigma,derivative)
}
/// Positive conditional curvature metric on actual fixed-H certification support.
/// Inputs are stored once per distinct intent/slot, not expanded per observed
/// component. Each real raw output observation gathers its corresponding
/// feature row and motor row. The same weight includes global pooling.
fn physical_directional_curvature(e:&MotorConditionEvidence,dw:&Tensor,db:&Tensor)->R<(f64,f64,f64,f64)>{
 let d=dw.size()[1];let dev=dw.device();let mut means=Tensor::zeros([96],(Kind::Double,dev));let mut mass=Tensor::zeros_like(&means);let mut sq=Tensor::zeros_like(&means);
 let coeff=Tensor::cat(&[dw.to_kind(Kind::Double),db.reshape([96,1]).to_kind(Kind::Double)],1);
 if e.curvature_batches.is_empty(){return Err("no actual compact curvature evidence".into())}
 // Bound only temporary concatenation memory (64 MiB f64 feature tiles),
 // not real evidence. Every compact row is still evaluated once. Fuse
 // many small collector batches into a frontier; local index validity is
 // checked before using global offsets, in one device reduction per tile.
 let mut start=0usize;
 while start<e.curvature_batches.len(){
   let mut end=start;let mut elements=0usize;
   while end<e.curvature_batches.len(){let n=e.curvature_batches[end].inputs.numel();if end>start&&elements.saturating_add(n)>8_388_608{break}elements=elements.saturating_add(n);end+=1;}
   let mut inputs=Vec::new();let mut feature=Vec::new();let mut rows=Vec::new();let mut weights=Vec::new();let mut checks=Vec::new();let mut off=0i64;
   for b in &e.curvature_batches[start..end]{
     if b.inputs.dim()!=2||b.inputs.size()[1]!=d+1||b.inputs.device()!=dev||b.feature_indices.device()!=dev||b.motor_rows.device()!=dev||b.weights.device()!=dev||b.feature_indices.kind()!=Kind::Int64||b.motor_rows.kind()!=Kind::Int64||b.feature_indices.dim()!=1||b.motor_rows.size()!=b.feature_indices.size()||b.weights.size()!=b.feature_indices.size(){return Err("invalid actual compact curvature batch".into())}
     if b.weights.numel()==0{continue}
     checks.push(b.feature_indices.ge(0).logical_and(&b.feature_indices.lt(b.inputs.size()[0])).logical_and(&b.motor_rows.ge(0)).logical_and(&b.motor_rows.lt(96)).logical_and(&b.weights.ge(0.)).logical_and(&b.weights.isfinite()).all());
     inputs.push(b.inputs.to_kind(Kind::Double));feature.push(&b.feature_indices+off);rows.push(b.motor_rows.shallow_clone());weights.push(b.weights.to_kind(Kind::Double));off+=b.inputs.size()[0];
   }
   start=end;if inputs.is_empty(){continue}
   let x=if inputs.len()==1{inputs.remove(0)}else{Tensor::cat(&inputs,0)};
   checks.push(x.isfinite().all());
   if Tensor::stack(&checks,0).all().int64_value(&[])==0{return Err("actual curvature support outside original motor chart/nonfinite".into())}
   let ix=Tensor::cat(&feature,0)*96+Tensor::cat(&rows,0);let r=Tensor::cat(&rows,0);let w=Tensor::cat(&weights,0);
   let raw=x.matmul(&coeff.transpose(0,1)).flatten(0,-1);let y=raw.index_select(0,&ix);
   mass=mass.index_add(0,&r,&w);means=means.index_add(0,&r,&(&w*&y));sq=sq.index_add(0,&r,&(&w*y.square()));
 }
 let c=mass.sum(Kind::Double).double_value(&[]);let expected=e.mass.to_kind(Kind::Double).sum(Kind::Double).double_value(&[]);
 if !c.is_finite()||c<=0.||!expected.is_finite()||(c-expected).abs()>1e-5*expected.abs().max(1.){return Err("compact actual curvature support differs from pooled positive metric denominator".into())}
 let safe=mass.where_self(&mass.gt(0.),&Tensor::ones_like(&mass));
 let total=2.*sq.sum(Kind::Double).double_value(&[]);let common=2.*(means.square()/safe).sum(Kind::Double).double_value(&[]);
 if !total.is_finite()||!common.is_finite()||total<0.||common>total+1e-9*total.abs().max(1.){return Err("invalid common/center directional curvature".into())}
 Ok((c,total,common,(total-common).max(0.)))
}
/// Existing shared v3 direction with independent exact local U model units
/// for motor and eta. No extra target, gradient, parameter or optimizer step.
fn physical_natural_change(chart:&EffectiveChart,g:&Tensor,base:&Tensor,_opt:&OptimizerState,e:&MotorConditionEvidence)->R<(Tensor,PhysicalNaturalReport,Option<CovectorTrustStart>)>{
 let at=|name:&str|->R<(usize,i64,i64)>{let i=chart.names.iter().position(|n|n==name).ok_or_else(||format!("missing actual natural coordinate {name}"))?;Ok((i,chart.sizes[..i].iter().sum::<usize>() as i64,chart.sizes[i] as i64))};
 let (wi,wo,wn)=at("brain_motor")?;let(_,bo,bn)=at("brain_motor_bias")?;let(_,eo,en)=at("motor_logscale")?;
 if bn!=96||en!=1||wn%96!=0{return Err("invalid actual natural motor extent".into())}
 let dw=base.narrow(0,wo,wn).reshape([96,wn/96]);let db=base.narrow(0,bo,bn);
 let motor_slope=g.narrow(0,wo,wn).dot(&base.narrow(0,wo,wn)).double_value(&[])+g.narrow(0,bo,bn).dot(&db).double_value(&[]);
 let (mass,curv,common,center)=physical_directional_curvature(e,&dw,&db)?;
 if !motor_slope.is_finite()||motor_slope>=0.||!curv.is_finite()||curv<=0.{return Err("no healthy actual motor conditional descent".into())}
 let beta=-motor_slope/curv;
 let eta=chart.base["motor_logscale"].double_value(&[]);let sigma=risk_scale_at(chart,eta).double_value(&[]);let ge=g.narrow(0,eo,1).double_value(&[0]);
 let old_eta=base.narrow(0,eo,1).double_value(&[0]);let ugradient=e.eta_gradient;let h=e.eta_metric;
 if !beta.is_finite()||beta<=0.||!h.is_finite()||h<=0.||!ge.is_finite(){return Err("no healthy actual noise conditional curvature".into())}
 let de=finite_conditional_eta_step(chart,e,eta,ge,h,old_eta)?;
 let rest=base.detach_copy();let _=rest.narrow(0,wo,wn).fill_(0.);let _=rest.narrow(0,bo,bn).fill_(0.);let _=rest.narrow(0,eo,1).fill_(0.);
 let rest_slope=g.dot(&rest).double_value(&[]);if !rest_slope.is_finite()||rest_slope>0.{return Err("actual rest direction is not descent".into())}
 // Previous actual accepted overall curvature is only a warm estimate via
 // the existing trust predictor; evaluate the current rest direction alone.
 let trust=None;
 let rest_scale=1.;
 let proposal=&rest*rest_scale;
 proposal.narrow(0,wo,wn).copy_(&(dw.flatten(0,-1)*beta));
 proposal.narrow(0,bo,bn).copy_(&(&db*beta));
 let _=proposal.narrow(0,eo,1).fill_(de);
 let slope=g.dot(&proposal).double_value(&[]);
 if !finite(&proposal)||!slope.is_finite()||slope>=0.||!((ge*de).is_finite()){return Err("actual combined natural direction is not finite descent".into())}
 let report=PhysicalNaturalReport{applied:true,attempted:true,accepted:false,fell_back:false,accelerated_eta_attempted:false,accelerated_eta_accepted:false,accelerated_eta_fallback:false,reason:"single joint actual certificate risk positive conditional metric; actual full finite replay still required".into(),eta_before:eta,sigma_before:sigma,eta_after:None,sigma_after:None,eta_gradient:ge,conditional_metric_mass:mass,conditional_eta_gradient:ugradient,conditional_eta_metric:h,legacy_physical_u_monitor:e.legacy_physical_u_monitor,old_eta_direction:old_eta,natural_eta_direction:de,motor_curvature:curv,motor_common_curvature:common,motor_centered_curvature:center,motor_base_slope:motor_slope,motor_natural_scale:beta,motor_natural_slope:motor_slope*beta,rest_scale,rest_base_slope:rest_slope,combined_slope:slope,accepted_motor_slope:None,accepted_eta_slope:None,accepted_ideal_centered_slope:None};
 let _=wi;Ok((proposal,report,trust))
}
/// Two exact directional conditional U curvature planes in the same
/// native motor coefficients. P is the already updated raw covariance
/// metric, not a new learned module. Unhealthy rows keep aggregate natural
/// direction. All actual finite candidate constraints still apply.
fn physical_two_plane_change(chart:&EffectiveChart,g:&Tensor,aggregate:&Tensor,moments:&BTreeMap<String,Moment>,opt:&OptimizerState,e:&MotorConditionEvidence)->R<Option<(Tensor,PhysicalTwoPlaneReport)>>{
 let at=|n:&str|->R<(usize,i64,i64)>{let i=chart.names.iter().position(|k|k==n).ok_or("missing two-plane coordinate")?;Ok((i,chart.sizes[..i].iter().sum::<usize>() as i64,chart.sizes[i] as i64))};
 let(wi,wo,wn)=at("brain_motor")?;let(_,bo,bn)=at("brain_motor_bias")?;if bn!=96||wn%96!=0{return Err("invalid two-plane chart".into())}
 let shape=chart.base[&chart.names[wi]].size();let d=wn/96;let kind=g.kind();let dev=g.device();
 let gw=g.narrow(0,wo,wn).reshape(&shape);let gb=g.narrow(0,bo,bn);
 let full=Tensor::cat(&[gw.reshape([96,d]),gb.reshape([96,1])],1).to_kind(Kind::Double);
 let old=Tensor::cat(&[aggregate.narrow(0,wo,wn).reshape([96,d]),aggregate.narrow(0,bo,bn).reshape([96,1])],1).to_kind(Kind::Double);
 let mass=e.mass.to_kind(Kind::Double);let sx=e.weighted_x.to_kind(Kind::Double);let se=e.weighted_e.to_kind(Kind::Double);let xe=e.weighted_xe.to_kind(Kind::Double);
 if mass.size()!=[96]||sx.size()!=[96,d+1]||xe.size()!=[96,d+1]||se.size()!=[96]||e.distinct.len()!=96||e.curvature_batches.is_empty(){return Ok(None)}
 let safe=mass.where_self(&mass.gt(0.),&Tensor::ones_like(&mass));let mean=&sx/safe.unsqueeze(1);
 let (pwg,pbg)=motor_metric_apply(&gw,&gb,moments,opt)?;
 let (pwm,pbm)=motor_metric_apply(&mean.narrow(1,0,d).to_kind(kind).reshape(&shape),&mean.narrow(1,d,1).to_kind(kind).reshape([96]),moments,opt)?;
 let pg=Tensor::cat(&[pwg.reshape([96,d]),pbg.reshape([96,1])],1).to_kind(Kind::Double);
 let u=Tensor::cat(&[pwm.reshape([96,d]),pbm.reshape([96,1])],1).to_kind(Kind::Double);
 let dot=|a:&Tensor,b:&Tensor|(a*b).sum_dim_intlist(&[1i64][..],false,Kind::Double);
 let mp=dot(&mean,&u);let denom=mp.where_self(&mp.gt(0.),&Tensor::ones_like(&mp));
 let par=-&u*(dot(&mean,&pg)/denom).unsqueeze(1);let cen=-&pg-&par;
 let np=dot(&par,&par).sqrt();let nc=dot(&cen,&cen).sqrt();
 let p=&par/np.clamp_min(1e-30).unsqueeze(1);let c=&cen/nc.clamp_min(1e-30).unsqueeze(1);
 let gp=dot(&full,&p);let gc=dot(&full,&c);
 let coeff=Tensor::cat(&[p.shallow_clone(),c.shallow_clone()],0);let mut hpp=Tensor::zeros([96],(Kind::Double,dev));let mut hpc=Tensor::zeros_like(&hpp);let mut hcc=Tensor::zeros_like(&hpp);let mut support=Tensor::zeros_like(&hpp);
 // Bounded compact frontiers: evaluate both planes in one f64 GEMM per
 // tile, gather only actual physical rows. No dense per-certificate x.
 let mut start=0usize;
 while start<e.curvature_batches.len(){
  let mut end=start;let mut elements=0usize;while end<e.curvature_batches.len(){let n=e.curvature_batches[end].inputs.numel();if end>start&&elements.saturating_add(n)>8_388_608{break}elements=elements.saturating_add(n);end+=1;}
  let mut xs=Vec::new();let mut ids=Vec::new();let mut rows=Vec::new();let mut weights=Vec::new();let mut valid=Vec::new();let mut off=0i64;
  for b in &e.curvature_batches[start..end]{
   if b.inputs.dim()!=2||b.inputs.size()[1]!=d+1||b.inputs.device()!=dev||b.feature_indices.device()!=dev||b.motor_rows.device()!=dev||b.weights.device()!=dev||b.feature_indices.kind()!=Kind::Int64||b.motor_rows.kind()!=Kind::Int64||b.feature_indices.dim()!=1||b.motor_rows.size()!=b.feature_indices.size()||b.weights.size()!=b.feature_indices.size(){return Err("invalid two-plane true compact support".into())}
   if b.weights.numel()==0{continue}
   valid.push(b.feature_indices.ge(0).logical_and(&b.feature_indices.lt(b.inputs.size()[0])).logical_and(&b.motor_rows.ge(0)).logical_and(&b.motor_rows.lt(96)).logical_and(&b.weights.ge(0.)).logical_and(&b.weights.isfinite()).all());
   xs.push(b.inputs.to_kind(Kind::Double));ids.push(&b.feature_indices+off);rows.push(b.motor_rows.shallow_clone());weights.push(b.weights.to_kind(Kind::Double));off+=b.inputs.size()[0];
  }
  start=end;if xs.is_empty(){continue}
  let x=if xs.len()==1{xs.remove(0)}else{Tensor::cat(&xs,0)};valid.push(x.isfinite().all());if Tensor::stack(&valid,0).all().int64_value(&[])==0{return Err("invalid two-plane actual coordinates".into())}
  let r=Tensor::cat(&rows,0);let w=Tensor::cat(&weights,0);let ix=Tensor::cat(&ids,0)*192+&r;
  let scores=x.matmul(&coeff.transpose(0,1)).flatten(0,-1);let y=scores.index_select(0,&ix);let z=scores.index_select(0,&(&ix+96));
  hpp=hpp.index_add(0,&r,&(&w*y.square()*2.));hpc=hpc.index_add(0,&r,&(&w*&y*&z*2.));hcc=hcc.index_add(0,&r,&(&w*z.square()*2.));support=support.index_add(0,&r,&w);
 }
 let support_error=(&support-&mass).abs().max().double_value(&[]);if !support_error.is_finite()||support_error>1e-5*mass.abs().max().double_value(&[]).max(1.){return Err("two-plane support does not match true certificate positive metric mass".into())}
 // Actual centered log-surprisal differential and its positive local metric, not rho or a new loss.
 let center_g=(&xe-&sx*(&se/&safe).unsqueeze(1))*2.;let egp=dot(&center_g,&p);let egc=dot(&center_g,&c);
 let xp=dot(&mean,&p);let xc=dot(&mean,&c);
 let cpp=&hpp-&mass*xp.square()*2.;let cpc=&hpc-&mass*&xp*&xc*2.;let ccc=&hcc-&mass*xc.square()*2.;
 let determinant=&hpp*&hcc-hpc.square();let hprod=&hpp*&hcc;
 let sd=determinant.where_self(&determinant.gt(0.),&Tensor::ones_like(&determinant));
 let ap=(-&gp*&hcc+&gc*&hpc)/&sd;let ac=(-&gc*&hpp+&gp*&hpc)/&sd;
 // Recover coefficients of the actual aggregate row in the same two
 // Euclidean-normalized plane directions, verifying numerical span.
 let pc=dot(&p,&c);let oldp=dot(&old,&p);let oldc=dot(&old,&c);let gram=Tensor::ones_like(&pc)-pc.square();let sg=gram.where_self(&gram.gt(1e-10),&Tensor::ones_like(&gram));
 let op=(&oldp-&pc*&oldc)/&sg;let oc=(&oldc-&pc*&oldp)/&sg;
 let reconstructed=&p*op.unsqueeze(1)+&c*oc.unsqueeze(1);let err=dot(&(&reconstructed-&old),&(&reconstructed-&old)).sqrt();let oldnorm=dot(&old,&old).sqrt();
 let proposed=&p*ap.unsqueeze(1)+&c*ac.unsqueeze(1);
 let q=|a:&Tensor,b:&Tensor,lp:&Tensor,lc:&Tensor,hp:&Tensor,hx:&Tensor,hc:&Tensor|a*lp+b*lc+(a.square()*hp+a*b*hx*2.+b.square()*hc)*0.5;
 let qold=q(&op,&oc,&gp,&gc,&hpp,&hpc,&hcc);let qnew=q(&ap,&ac,&gp,&gc,&hpp,&hpc,&hcc);
 let eold=q(&op,&oc,&egp,&egc,&cpp,&cpc,&ccc);let enew=q(&ap,&ac,&egp,&egc,&cpp,&cpc,&ccc);
 let descent=dot(&full,&proposed);
 let distinct=Tensor::from_slice(&e.distinct.iter().map(|&n|n as i64).collect::<Vec<_>>()).to_device(dev);
 let healthy=mass.gt(0.).logical_and(&distinct.ge(2)).logical_and(&mp.gt(0.)).logical_and(&np.gt(0.)).logical_and(&nc.gt(0.)).logical_and(&gp.lt(0.)).logical_and(&gc.lt(0.)).logical_and(&hpp.gt(0.)).logical_and(&hcc.gt(0.)).logical_and(&cpp.ge_tensor(&(-(&hpp.abs()+1e-20)*1e-10))).logical_and(&ccc.ge_tensor(&(-(&hcc.abs()+1e-20)*1e-10))).logical_and(&determinant.gt_tensor(&(&hprod*1e-8))).logical_and(&gram.gt(1e-10)).logical_and(&err.le_tensor(&((&oldnorm+1e-20)*1e-4))).logical_and(&qold.isfinite()).logical_and(&qnew.isfinite()).logical_and(&eold.isfinite()).logical_and(&enew.isfinite()).logical_and(&descent.lt(0.));
 let selected=healthy.logical_and(&qnew.lt_tensor(&(&qold-1e-12))).logical_and(&enew.le_tensor(&(&eold+1e-12))).logical_and(&proposed.isfinite().all_dim(1,false));
 let count=selected.to_kind(Kind::Int64).sum(Kind::Int64).int64_value(&[]) as usize;
 let newrow=proposed.where_self(&selected.unsqueeze(1),&old);let newdir=aggregate.detach_copy();newdir.narrow(0,wo,wn).copy_(&newrow.narrow(1,0,d).to_kind(kind).reshape([wn]));newdir.narrow(0,bo,bn).copy_(&newrow.narrow(1,d,1).to_kind(kind).reshape([bn]));
 if !finite(&newdir)||g.dot(&newdir).double_value(&[])>=0.{return Ok(None)}
 let sumsel=|a:&Tensor|a.masked_select(&selected).sum(Kind::Double).double_value(&[]);
 let report=PhysicalTwoPlaneReport{applied:count>0,attempted:count>0,accepted:false,fell_back:false,reason:if count>0{"true fixed-H positive two-plane risk metric improves joint local model and preserves centered differential".into()}else{"no row meets true healthy two-plane local model/center criteria; aggregate natural retained".into()},supported_rows:healthy.to_kind(Kind::Int64).sum(Kind::Int64).int64_value(&[]) as usize,selected_rows:count,evidence_support:distinct.masked_select(&selected).sum(Kind::Int64).int64_value(&[]) as usize,old_quadratic:sumsel(&qold),new_quadratic:sumsel(&qnew),old_centered_delta:sumsel(&eold),new_centered_delta:sumsel(&enew),old_motor_norm:norm(&old),new_motor_norm:norm(&newrow),old_motor_slope:dot(&full,&old).sum(Kind::Double).double_value(&[]),new_motor_slope:dot(&full,&newrow).sum(Kind::Double).double_value(&[]),accepted_motor_slope:None,accepted_actual_scale:None};
 Ok(Some((newdir,report)))
}
fn refresh_proposed_domains(chart:&EffectiveChart,d:&Tensor,stats:&mut BTreeMap<String,CovectorDomain>){
 let mut off=0;for(name,size)in chart.names.iter().zip(&chart.sizes){let x=d.narrow(0,off,*size as i64).reshape(chart.base[name].size());off+=*size as i64;
 if let Some((axis,old,new,suffix))=native_split(name,&chart.base[name].size()){
  if let Some(s)=stats.get_mut(name){s.proposed_norm=norm(&x.narrow(axis as i64,0,old));}
  if let Some(s)=stats.get_mut(&format!("{name}{suffix}")){s.proposed_norm=norm(&x.narrow(axis as i64,old,new-old));}
 }else if let Some(s)=stats.get_mut(name){s.proposed_norm=norm(&x);}
 }
}
/// Candidate coordinates really stored in the shared parameter tensors, not
/// the ideal real-arithmetic proposal. Large inherited coefficients may round
/// away a tiny change. Report actual accepted domain norms in one transfer.
fn record_actual_covector_change(chart:&EffectiveChart,params:&BTreeMap<String,Tensor>,row:&Tensor,stats:&mut BTreeMap<String,CovectorDomain>)->R<f64>{
 let mut names=Vec::new();let mut norms=Vec::new();let mut off=0;
 for (name,size) in chart.names.iter().zip(&chart.sizes){let d=(&params[name]-&chart.base[name]).detach();let g=row.narrow(0,off,*size as i64).reshape(d.size());off+=*size as i64;
   let score=|s:&Tensor,c:&Tensor|Tensor::stack(&[s.norm(),(s*c).sum(s.kind())],0);
   if let Some((axis,old,new,suffix))=native_split(name,&chart.base[name].size()){
     names.push(name.clone());norms.push(score(&d.narrow(axis as i64,0,old),&g.narrow(axis as i64,0,old)));
     names.push(format!("{name}{suffix}"));norms.push(score(&d.narrow(axis as i64,old,new-old),&g.narrow(axis as i64,old,new-old)));
   }else{names.push(name.clone());norms.push(score(&d,&g));}}
 let values=Vec::<f64>::try_from(Tensor::stack(&norms,0).flatten(0,-1).to_device(tch::Device::Cpu).to_kind(Kind::Double)).map_err(|e|e.to_string())?;
 if values.iter().any(|v|!v.is_finite()){return Err("nonfinite stored candidate domain movement".into())}
 for (i,k) in names.iter().enumerate(){let d=stats.get_mut(k).ok_or("missing actual covector domain")?;d.accepted_norm=values[2*i];d.accepted_slope=values[2*i+1];}
 Ok(values.iter().step_by(2).map(|v|v*v).sum::<f64>().sqrt())
}
/// Only an actual accepted previous finite parameter displacement supplies
/// a local function-space curvature hint. Current H/tasks and direction may
/// differ, so the quadratic proposal is *never* an acceptance certificate.
/// It replaces repeated blind full-scale candidates by a falsifiable first
/// proposal along the same actual raw covector descent.
fn native_trust_start(trust:Option<AcceptedCovectorTrust>,row:&Tensor,change:&Tensor)->Option<CovectorTrustStart>{
 let t=trust?;if !t.bounded_score_reference{return None}let k=2.*(t.after-t.before-t.slope)/(t.delta_norm*t.delta_norm);let n=norm(change);let s=row.dot(change).double_value(&[]);
 if !k.is_finite()||k<=0.||!n.is_finite()||n<=0.||!s.is_finite()||s>=0.{return None}
 let a=(-s/(k*n*n)).min(1.);let predicted=-(a*s+0.5*k*a*a*n*n);
 if !a.is_finite()||a<=0.||!predicted.is_finite()||predicted<=1e-8{return None}
 Some(CovectorTrustStart{previous_step:t.step,previous_delta_norm:t.delta_norm,actual_previous_curvature:k,current_direction_norm:n,current_direction_slope:s,suggested_scale:a})
}
/// Five algebraically different directions; no learned policy or action menu.
fn finite_direction_family(name:&str)->usize{match name{"two_plane"=>0,"two_plane_original_eta"=>1,"natural"=>2,"natural_original_eta"=>3,_=>4}}
fn finite_direction_slices(chart:&EffectiveChart)->R<[(i64,i64);3]>{
 let at=|n:&str|->R<(i64,i64)>{let i=chart.names.iter().position(|k|k==n).ok_or("missing actual finite trust coordinate")?;Ok((chart.sizes[..i].iter().sum::<usize>() as i64,chart.sizes[i] as i64))};
 Ok([at("brain_motor")?,at("brain_motor_bias")?,at("motor_logscale")?])
}
/// Measure actual block work on disjoint stored coordinates in f64. In
/// particular the remainder is NOT inferred by subtracting differently
/// reduced floating total/motor/noise contractions.
fn finite_domain_work(g:&Tensor,d:&Tensor,ix:&[(i64,i64);3])->[f64;3]{
 let dot=|off:i64,n:i64|precise_dot(&g.narrow(0,off,n),&d.narrow(0,off,n));
 let a=dot(ix[0].0,ix[0].1)+dot(ix[1].0,ix[1].1);
 let b=dot(ix[2].0,ix[2].1);
 let mut ranges=*ix;ranges.sort_by_key(|r|r.0);
 let mut start=0;let mut rest=0.;
 for (off,n) in ranges{if start<off{rest+=dot(start,off-start);}start=off+n;}
 if start<g.numel() as i64{rest+=dot(start,g.numel() as i64-start);}
 [a.abs(),b.abs(),rest.abs()]
}
fn finite_support(e:Option<&MotorConditionEvidence>)->usize{e.map_or(0,|x|x.distinct.iter().copied().sum())}
/// Exact conditional physical U quadratic in the motor coefficients, exact
/// finite eta remainder, or its local second differential. No derivative
/// of the evolving brain or other true objectives is claimed here.
fn risk_scale_at(chart:&EffectiveChart,eta:f64)->Tensor{
 let t=&chart.base["motor_logscale"];
 let v=Tensor::from(eta).to_device(t.device()).to_kind(t.kind());if let Some(a)=chart.base.get("motor_scale_anchor"){(a.to_kind(Kind::Double)*v.to_kind(Kind::Double).exp()).to_kind(t.kind()).to_kind(Kind::Double)}else{(v.softplus()+1e-4).to_kind(Kind::Double)}
}
/// Current actual conditional physical positive metric only. This is not
/// the Hessian of the full evolving brain or a finite guarantee.
fn finite_fixed_risk(chart:&EffectiveChart,d:&Tensor,ix:&[(i64,i64);3],e:Option<&MotorConditionEvidence>)->Option<f64>{
 let e=e?;let w=d.narrow(0,ix[0].0,ix[0].1).reshape([96,ix[0].1/96]);let b=d.narrow(0,ix[1].0,ix[1].1);let de=d.narrow(0,ix[2].0,1).double_value(&[0]);
 let (_,h,_,_)=physical_directional_curvature(e,&w,&b).ok()?;let q=h+e.eta_metric*de*de;
 (q.is_finite()&&q>=0.).then_some(q)
}
/// Exact finite scalar η remainder at the existing actual fixed physical
/// state. Other parts of the shared objective retain only their first-order
/// actual g in this proposal, so the final nonlinear replay is indispensable.
fn finite_conditional_eta_remainder(chart:&EffectiveChart,e:&MotorConditionEvidence,eta:f64,de:f64)->Option<f64>{
 if e.curvature_batches.is_empty(){return None}
 let cat=|f:fn(&MotorCurvatureBatch)->&Tensor|Tensor::cat(&e.curvature_batches.iter().map(|b|f(b).shallow_clone()).collect::<Vec<_>>(),0);
 let mu=cat(|b|&b.raw_mean);let lo=cat(|b|&b.lo);let hi=cat(|b|&b.hi);
 let scale=risk_scale_at(chart,eta+de);if !finite(&scale)||scale.double_value(&[])<=0.{return None}let(_,new)=crate::field::interval_log_surprisal(&mu,&lo,&hi,&scale);
 let r=((new-cat(|b|&b.base_risk)-cat(|b|&b.grad_eta)*de)*cat(|b|&b.risk_weights)).sum(Kind::Double).double_value(&[]);
 r.is_finite().then_some(r)
}
fn finite_conditional_eta_step(chart:&EffectiveChart,e:&MotorConditionEvidence,eta:f64,ge:f64,h:f64,old:f64)->R<f64>{
 if ge==0.{return Ok(0.)}let mut de=-ge/h;
 // Near the numerical scale floor a local eta quadratic alone may invent
 // a huge step. Use the same actual interval conditional probability, not
 // a fixed eta limit or an artificial noise target.
 for _ in 0..2{
  if !de.is_finite()||!(eta+de).is_finite()||ge*de>=0.{break}
  if let Some(r)=finite_conditional_eta_remainder(chart,e,eta,de){
   let s=ge*de;let value=s+r;
   if value.is_finite()&&value<0.{return Ok(de)}
   if r>0.{let t=-s/(2.*r);if t.is_finite()&&t>0.&&t<1.{de*=t;continue}}
  }break
 }
 if old.is_finite()&&ge*old<=0.{Ok(old)}else{Err("no finite actual conditional-noise descent proposal".into())}
}
#[derive(Clone,Debug,serde::Serialize)]
pub struct FiniteDirectionProposal{pub family:usize,pub support:usize,pub history_step:Option<u64>,pub similarity:f64,pub support_ratio:f64,pub reliability:f64,pub work:[f64;3],pub slope:f64,pub estimated_fixed_positive_metric:Option<f64>,pub signed_positive_metric:f64,pub historical_curvature:Option<f64>,pub historical_rest_curvature:Option<f64>,pub rest_scale:f64,pub initial_scale:f64}
/// Propose the same true current joint direction, with only its current
/// positive conditional metric used for the first scalar trial only in
/// historical revisions. Current metric4 starts at scalar one, without a
/// signed global-bound brake or historical direction factor.
/// Aggregate cross-window work magnitudes cannot certify the same direction
/// or Hessian, nor can a whole finite residual identify a subblock curvature.
/// Historical records remain archival evidence, never a proposal factor.
fn finite_direction_proposal(chart:&EffectiveChart,g:&Tensor,change:&Tensor,_base:&Tensor,hint:Option<FiniteDirectionHint>,_step:u64,e:Option<&MotorConditionEvidence>,signed:Option<&SignedMetricEvidence>,family:usize,_natural:bool,metric_revision:u64)->R<(Tensor,FiniteDirectionProposal)>{
 let ix=finite_direction_slices(chart)?;let support=finite_support(e);let d=change.detach_copy();
 let slope=precise_dot(g,&d);let work=finite_domain_work(g,&d,&ix);
 let fixed=finite_fixed_risk(chart,&d,&ix,e);
 let signed_q=if metric_revision>=4{0.}else{signed_direction_metric(signed,&d)};
 let power=-slope;let estimate=fixed.unwrap_or(0.)+signed_q;
 let scale=if metric_revision<4&&estimate.is_finite()&&estimate>0.&&power.is_finite()&&power>0.{(power/estimate).min(1.)}else{1.};
 if !finite(&d)||!slope.is_finite()||slope>=0.||!scale.is_finite()||scale<=0.{return Err("invalid finite current same-direction descent proposal".into())}
 Ok((d,FiniteDirectionProposal{family,support,history_step:hint.map(|h|h.step),similarity:0.,support_ratio:0.,reliability:0.,work,slope,estimated_fixed_positive_metric:fixed,signed_positive_metric:signed_q,historical_curvature:None,historical_rest_curvature:None,rest_scale:1.,initial_scale:scale}))
}
/// Archival measurement of the whole actual finite displacement's remainder.
/// There is no identified rest-only experiment; do not divide unexplained
/// residual by tiny rest work. Never reuse this scalar for another direction.
fn observed_finite_hint(chart:&EffectiveChart,g:&Tensor,delta:&Tensor,e:Option<&MotorConditionEvidence>,family:usize,step:u64,risk_revision:u64,metric_revision:u64,scale:f64,slope:f64,before:f64,after:f64,accepted:bool)->Option<FiniteDirectionHint>{
 let support=finite_support(e);if support==0||!slope.is_finite()||slope>=0.||!before.is_finite()||!after.is_finite()||!scale.is_finite()||scale<=0.{return None}
 let ix=finite_direction_slices(chart).ok()?;let work=finite_domain_work(g,delta,&ix);let power=-slope;let remainder=2.*(after-before-slope);let k=remainder/(power*power);
 if !k.is_finite()||work.iter().any(|x|!x.is_finite()){return None}
 Some(FiniteDirectionHint{step,family:family as u8,risk_revision,metric_revision,positive_work:power,curvature_per_work2:k,rest_curvature_per_work2:None,domain_work:work,support,scale,accepted})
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
/// A strict conservative lower bound on a fixed actual full-window
/// candidate objective. No observed full score or curvature is implied.
/// None = joint objective; Some = a globally necessary hard certificate.
#[derive(Clone,Debug,serde::Serialize)]
pub struct CandidateLowerBound{pub objective:Option<String>,pub lower_bound:f64,pub processed_rows:usize,pub total_rows:usize,pub reason:String}
pub enum CandidateReplayOutcome{Complete(Vec<VerifiedLoss>),ProvenReject(CandidateLowerBound)}
fn evaluate_typed<F>(replay:&mut F,params:&BTreeMap<String,Tensor>,names:&BTreeSet<String>)->R<CandidateReplayOutcome> where F:FnMut(&BTreeMap<String,Tensor>)->R<CandidateReplayOutcome>{
 match no_grad(||replay(params))?{
  CandidateReplayOutcome::Complete(mut values)=>{values.sort_by(|a,b|a.name.cmp(&b.name));let got:BTreeSet<_>=values.iter().map(|x|x.name.clone()).collect();
   if got!=*names||values.len()!=names.len()||values.iter().any(|x|!x.value.is_finite()){return Err("finite verification must measure the same actual objective groups, with no missing-as-zero labels".into())}Ok(CandidateReplayOutcome::Complete(values))},
  CandidateReplayOutcome::ProvenReject(proof)=>Ok(CandidateReplayOutcome::ProvenReject(proof))
 }
}
fn evaluate<F>(replay:&mut F,params:&BTreeMap<String,Tensor>,names:&BTreeSet<String>)->R<Vec<VerifiedLoss>> where F:FnMut(&BTreeMap<String,Tensor>)->R<CandidateReplayOutcome>{
 match evaluate_typed(replay,params,names)?{CandidateReplayOutcome::Complete(values)=>Ok(values),CandidateReplayOutcome::ProvenReject(_)=>Err("baseline must be a complete actual objective replay".into())}
}
fn validate_candidate_lower_bound(proof:&CandidateLowerBound,old:Option<f64>,before:&[VerifiedLoss])->R<()>{
 if !proof.lower_bound.is_finite()||proof.processed_rows==0||proof.processed_rows>=proof.total_rows||proof.reason.is_empty(){return Err("invalid partial candidate bound receipt".into())}
 let impossible=if let Some(name)=proof.objective.as_ref(){
   hard_actual_certificate(name)&&before.iter().find(|v|v.name==*name).is_some_and(|v|proof.lower_bound>v.value+1e-8)
 }else{old.is_some_and(|v|proof.lower_bound>v)};
 if !impossible{return Err("partial candidate bound does not prove global rejection".into())}Ok(())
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
pub fn verified_step_with_real_guard<F>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],mut replay:F,real_guard:Option<&mut dyn FnMut(&BTreeMap<String,Tensor>)->R<bool>>)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>>{
    verified_step_impl(params,optimizer,groups,|p|replay(p).map(CandidateReplayOutcome::Complete),real_guard,false,None,None,None,None,None)
}
/// Only the runtime's exact same-event replay contract may reuse the already
/// calculated old objective scalars. Other callers still evaluate baseline.
/// Candidate finite replay and all acceptance conditions remain unchanged.
pub fn verified_step_same_replay<F>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],mut replay:F)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>>{
    verified_step_impl(params,optimizer,groups,|p|replay(p).map(CandidateReplayOutcome::Complete),None,true,None,None,None,None,None)
}
/// Exact early rejection of a candidate by an independently replayed
/// necessary objective. Screen is armed only after a full candidate actually
/// violated that objective, and never accepts a candidate without full replay.
pub fn verified_step_same_replay_screen<F,S>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],mut replay:F,mut screen:S)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>>,S:FnMut(&BTreeMap<String,Tensor>,f64)->R<bool>{
    verified_step_impl(params,optimizer,groups,|p|replay(p).map(CandidateReplayOutcome::Complete),None,true,Some(&mut screen),None,None,None,None)
}
/// One coordinate sum of true globally weighted tile gradients; parameters
/// must remain fixed for every tile. No retained tile graph or fabricated rows.
pub const CURRENT_V18_RISK_REVISION:u64=14; // actual external matched-ACK wire feedback, raw NLL and intrinsic resource credit retained
fn native_objective_revision(geometry:u64)->u64{match geometry{21=>CURRENT_V18_RISK_REVISION,20=>13,19=>11,18=>5,_=>1}}
pub struct JointGradientAccumulator{chart:EffectiveChart,sum:Option<Tensor>,signed_sum:Option<Tensor>,signed_parts:BTreeMap<usize,Tensor>,vjp:VjpReport,factor:Option<crate::factor_credit::FactorEvidence>}
impl JointGradientAccumulator{
 pub fn new(params:&BTreeMap<String,Tensor>)->R<Self>{Ok(Self{chart:EffectiveChart::new(params)?,sum:None,signed_sum:None,signed_parts:BTreeMap::new(),vjp:VjpReport::default(),factor:None})}
 pub fn add_tile(&mut self,params:&BTreeMap<String,Tensor>,score:&Tensor)->R<()>{
  let g=self.chart.row(params,score,false)?;
  self.sum=Some(if let Some(old)=self.sum.take(){old+g}else{g});Ok(())
 }
 /// Two covectors of the same actual shared graph. The second is only a
 /// positive metric probe; the actual update always uses the first whole J.
 pub fn add_tile_with_signed(&mut self,params:&BTreeMap<String,Tensor>,score:&Tensor,signed:Option<&Tensor>)->R<()>{
  if let Some(s)=signed.filter(|x|x.requires_grad()){
   let gs=[LossGroup{name:"actual_joint_evidence".into(),loss:score.shallow_clone()},LossGroup{name:"actual_signed_metric_probe".into(),loss:s.shallow_clone()}];
   let (rows,v)=self.chart.rows(params,&gs,2)?;let g=rows.get(0);let sg=rows.get(1);
   self.sum=Some(if let Some(old)=self.sum.take(){old+g}else{g});self.signed_sum=Some(if let Some(old)=self.signed_sum.take(){old+sg}else{sg});
   self.vjp.requested_width=self.vjp.requested_width.max(v.requested_width);self.vjp.batched_calls+=v.batched_calls;self.vjp.serial_calls+=v.serial_calls;if self.vjp.fallback.is_none(){self.vjp.fallback=v.fallback;}
   Ok(())
  }else{self.vjp.requested_width=self.vjp.requested_width.max(1);self.vjp.serial_calls+=usize::from(score.requires_grad());self.add_tile(params,score)}
 }
 /// Independent numeric oracle for the same graph: explicitly separate
 /// scalar VJPs so the production batched backend is itself checked.
 pub(crate) fn add_oracle_with_signed(&mut self,params:&BTreeMap<String,Tensor>,score:&Tensor,signed:Option<&Tensor>)->R<()>{
  if let Some(s)=signed.filter(|x|x.requires_grad()){
   let g=self.chart.row(params,score,true)?;let sg=self.chart.row(params,s,false)?;
   self.sum=Some(if let Some(old)=self.sum.take(){old+g}else{g});self.signed_sum=Some(if let Some(old)=self.signed_sum.take(){old+sg}else{sg});
   self.vjp.requested_width=1;self.vjp.serial_calls+=2;Ok(())
  }else{self.add_tile(params,score)}
 }
 /// All signed partitions and the unchanged J on the same actual graph.
 /// Each tile contributes exactly once to every supplied unique index.
 pub fn add_tile_with_signed_parts(&mut self,params:&BTreeMap<String,Tensor>,score:&Tensor,parts:&[(usize,Tensor)])->R<()>{
  self.add_signed_parts_impl(params,score,parts,false)
 }
 /// Independent scalar VJPs on exactly the production forward graph.
 /// Keep every graph edge for the subsequently exercised batched backend;
 /// used only in one disposable CUDA verification, never actual training.
 pub(crate) fn add_retained_oracle_with_signed_parts(&mut self,params:&BTreeMap<String,Tensor>,score:&Tensor,parts:&[(usize,Tensor)])->R<()>{
  let mut ids=BTreeSet::new();if parts.iter().any(|(i,t)|*i>=3||!ids.insert(*i)||t.numel()!=1||!finite(t)){return Err("invalid actual retained signed oracle".into())};
  let g=self.chart.row(params,score,true)?;self.sum=Some(g);
  for (i,t) in parts{self.signed_parts.insert(*i,self.chart.row(params,t,true)?);}
  self.vjp.requested_width=1;self.vjp.serial_calls=1+parts.len();Ok(())
 }
 pub fn add_oracle_with_signed_parts(&mut self,params:&BTreeMap<String,Tensor>,score:&Tensor,parts:&[(usize,Tensor)])->R<()>{
  self.add_signed_parts_impl(params,score,parts,true)
 }
 fn add_signed_parts_impl(&mut self,params:&BTreeMap<String,Tensor>,score:&Tensor,parts:&[(usize,Tensor)],oracle:bool)->R<()>{
  let mut ids=BTreeSet::new();if parts.iter().any(|(i,t)|*i>=3||!ids.insert(*i)||t.numel()!=1||!finite(t)){return Err("invalid signed actual partition tile".into())}
  let mut gs=vec![LossGroup{name:"actual_joint_evidence".into(),loss:score.shallow_clone()}];
  gs.extend(parts.iter().map(|(i,t)|LossGroup{name:format!("actual_signed_partition_{i}"),loss:t.shallow_clone()}));
  let width=if oracle{1}else{std::env::var("UNDEFINED_VJP_WIDTH").ok().and_then(|s|s.parse::<usize>().ok()).unwrap_or(2).clamp(1,8)};
  let(rows,v)=self.chart.rows(params,&gs,width)?;let g=rows.get(0);
  self.sum=Some(if let Some(old)=self.sum.take(){old+g}else{g});
  for (j,(i,_)) in parts.iter().enumerate(){let sg=rows.get(j as i64+1);let next=if let Some(old)=self.signed_parts.remove(i){old+sg}else{sg};self.signed_parts.insert(*i,next);}
  self.vjp.requested_width=self.vjp.requested_width.max(v.requested_width);self.vjp.batched_calls+=v.batched_calls;self.vjp.serial_calls+=v.serial_calls;if self.vjp.fallback.is_none(){self.vjp.fallback=v.fallback;}Ok(())
 }
 /// One actual whole-score VJP with the native bilinear preactivations as
 /// additional inputs. No extra forward and no retained graph across tiles.
 pub fn add_tile_with_signed_and_factor(&mut self,params:&BTreeMap<String,Tensor>,score:&Tensor,parts:&[(usize,Tensor)],capture:crate::factor_credit::FactorCapture,plan:&crate::factor_credit::FactorPlan)->R<()>{
  if self.chart.effective.is_some(){return Err("native factor VJP requires native parameter coordinates".into())}
  let mut ids=BTreeSet::new();if parts.iter().any(|(i,t)|*i>=3||!ids.insert(*i)||t.numel()!=1||!finite(t)){return Err("invalid signed actual factor partition tile".into())}
  let names:Vec<_>=self.chart.names.iter().filter(|n|params[*n].requires_grad()).collect();
  let mut inputs=names.iter().map(|n|&params[*n]).collect::<Vec<_>>();let count=inputs.len();
  inputs.extend(capture.inputs());
  let (mut calculated,rows_signed,batched)=if score.requires_grad()&&!parts.is_empty()&&parts.iter().all(|(_,s)|s.requires_grad())&&matches!(score.device(),tch::Device::Cuda(_))&&cfg!(undefined_batched_vjp){
      let mut losses=vec![score];losses.extend(parts.iter().map(|(_,s)|s));let n=losses.len() as i64;
      match native_batched_vjp(&losses,&inputs){
       Ok(v)=>{
        let rs=(1..n).map(|i|v.iter().take(count).map(|g|if g.defined(){g.get(i)}else{Tensor::new()}).collect::<Vec<_>>()).collect::<Vec<_>>();
        (v.into_iter().map(|g|if g.defined(){g.get(0)}else{Tensor::new()}).collect(),rs,true)
       }
       Err(e)=>{if self.vjp.fallback.is_none(){self.vjp.fallback=Some(e.chars().take(800).collect());}let v=Tensor::f_run_backward(&[score],&inputs,true,false).map_err(|e|e.to_string())?;(v,Vec::new(),false)}
      }
  }else{let v=if score.requires_grad(){Tensor::f_run_backward(&[score],&inputs,!parts.is_empty(),false).map_err(|e|e.to_string())?}else{(0..inputs.len()).map(|_|Tensor::new()).collect()};(v,Vec::new(),false)};
  let site_grad=calculated.split_off(count);let factor=capture.finish(site_grad,plan)?;
  if let Some(old)=self.factor.as_mut(){old.append(factor)?;}else{self.factor=Some(factor);}
  let flatten=|v:Vec<Tensor>|->Tensor{
   let actual:BTreeMap<_,_>=names.iter().zip(v.iter()).map(|(n,g)|((*n).as_str(),g)).collect();
   Tensor::cat(&self.chart.names.iter().zip(&self.chart.sizes).map(|(n,size)|actual.get(n.as_str()).filter(|g|g.defined()).map(|g|g.detach().flatten(0,-1)).unwrap_or_else(||Tensor::zeros([*size as i64],(self.chart.base[n].kind(),self.chart.base[n].device())))).collect::<Vec<_>>(),0)
  };
  let g=flatten(calculated);if !finite(&g){return Err("nonfinite native joint factor covector".into())}
  self.sum=Some(if let Some(old)=self.sum.take(){old+g}else{g});
  if batched{
   self.vjp.batched_calls+=1;self.vjp.requested_width=self.vjp.requested_width.max(1+parts.len());
   for((i,_),gs) in parts.iter().zip(rows_signed){let sg=flatten(gs);let next=if let Some(old)=self.signed_parts.remove(i){old+sg}else{sg};self.signed_parts.insert(*i,next);}
  }else{
   self.vjp.serial_calls+=usize::from(score.requires_grad());self.vjp.requested_width=self.vjp.requested_width.max(1);
   for(j,(i,t)) in parts.iter().enumerate(){let sg=self.chart.row(params,t,j+1<parts.len())?;self.vjp.serial_calls+=usize::from(t.requires_grad());let next=if let Some(old)=self.signed_parts.remove(i){old+sg}else{sg};self.signed_parts.insert(*i,next);}
  }
  Ok(())
 }
 pub fn finish_with_factor_evidence(self)->R<(Tensor,Vec<(usize,Tensor)>,VjpReport,crate::factor_credit::FactorEvidence)>{
  Ok((self.sum.ok_or("no actual joint tiles accumulated")?,self.signed_parts.into_iter().collect(),self.vjp,self.factor.ok_or("no actual native factor evidence")?))
 }
 pub fn finish_with_signed_parts(self)->R<(Tensor,Vec<(usize,Tensor)>,VjpReport)>{Ok((self.sum.ok_or("no actual joint tiles accumulated")?,self.signed_parts.into_iter().collect(),self.vjp))}
 pub fn finish_with_signed(self)->R<(Tensor,Option<Tensor>,VjpReport)>{Ok((self.sum.ok_or("no actual joint tiles accumulated")?,self.signed_sum,self.vjp))}
 pub fn finish(self)->R<Tensor>{self.sum.ok_or("no actual joint tiles accumulated".into())}
}
pub fn verified_step_joint_precomputed_screen<F,S>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],gradient:Tensor,mut replay:F,mut screen:S)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>>,S:FnMut(&BTreeMap<String,Tensor>,f64)->R<bool>{
 verified_step_impl(params,optimizer,groups,|p|replay(p).map(CandidateReplayOutcome::Complete),None,true,Some(&mut screen),Some(gradient),None,None,None)
}
pub fn verified_step_joint_precomputed_evidence_screen<F,S>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],gradient:Tensor,evidence:Option<MotorConditionEvidence>,signed:Option<SignedMetricEvidence>,risk:Option<RiskConditionEvidence>,mut replay:F,mut screen:S)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>>,S:FnMut(&BTreeMap<String,Tensor>,f64)->R<bool>{
 verified_step_joint_precomputed_evidence_screen_bounded(params,optimizer,groups,gradient,evidence,signed,risk,|p|replay(p).map(CandidateReplayOutcome::Complete),screen)
}

pub fn verified_step_joint_precomputed_evidence_screen_bounded<F,S>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],gradient:Tensor,evidence:Option<MotorConditionEvidence>,signed:Option<SignedMetricEvidence>,risk:Option<RiskConditionEvidence>,replay:F,mut screen:S)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<CandidateReplayOutcome>,S:FnMut(&BTreeMap<String,Tensor>,f64)->R<bool>{
 verified_step_impl(params,optimizer,groups,replay,None,true,Some(&mut screen),Some(gradient),evidence,signed,risk)
}

/// Finite native effective-rank repair. Same shared J and same actual event
/// guards, with one mixed proposal before the ordinary line. The rank chart
/// is nonsmooth at zero, so do not pretend its finite work is raw θ slope.
pub fn verified_step_joint_precomputed_factor_screen<F,S>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],gradient:Tensor,evidence:Option<MotorConditionEvidence>,signed:Option<SignedMetricEvidence>,risk:Option<RiskConditionEvidence>,factor:crate::factor_credit::FactorEvidence,mut replay:F,mut screen:S)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>>,S:FnMut(&BTreeMap<String,Tensor>,f64)->R<bool>{
 verified_step_joint_precomputed_factor_screen_bounded(params,optimizer,groups,gradient,evidence,signed,risk,factor,|p|replay(p).map(CandidateReplayOutcome::Complete),screen)
}
pub fn verified_step_joint_precomputed_factor_screen_bounded<F,S>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],gradient:Tensor,evidence:Option<MotorConditionEvidence>,signed:Option<SignedMetricEvidence>,risk:Option<RiskConditionEvidence>,factor:crate::factor_credit::FactorEvidence,mut replay:F,mut screen:S)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<CandidateReplayOutcome>,S:FnMut(&BTreeMap<String,Tensor>,f64)->R<bool>{
 let base=EffectiveChart::new(params)?;
 if !finite(&gradient)||gradient.dim()!=1||gradient.numel()!=base.sizes.iter().sum::<usize>(){return Err("invalid actual factor/ordinary joint covector".into())}
 let plan=JointEvidencePlan::new(groups.iter().map(|g|g.name.clone()))?;
 let mut before=groups.iter().map(|g|VerifiedLoss{name:g.name.clone(),value:g.loss.double_value(&[])}).collect::<Vec<_>>();before.sort_by(|a,b|a.name.cmp(&b.name));let names=before.iter().map(|g|g.name.clone()).collect::<BTreeSet<_>>();let old=plan.value(&before)?;
 // First establish the ordinary actual accepted finite scale; only one final endpoint is committed.
 let mut r=verified_step_impl(params,optimizer,groups,&mut replay,None,true,Some(&mut screen),Some(gradient.shallow_clone()),evidence,signed,risk)?;
 let ordinary_accepted=r.accepted;let ordinary_score=r.joint_score_after.unwrap_or(old);let accepted_scale=if ordinary_accepted{r.actual_scale}else{1.};
 let accepted_chart=EffectiveChart::new(params)?;let begin=std::time::Instant::now();
 let proposal=match factor.propose(&base.base,optimizer.lr*accepted_scale){Ok(v)=>v,Err(e)=>{eprintln!("optional actual rank candidate unavailable: {e}");return Ok(r)}};
 if proposal.changed==0||!proposal.work.is_finite()||proposal.work>=0.{return Ok(r)}
 let trial=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->R<(CandidateReplayOutcome,f64,f64,f64)>{
   proposal.apply(params)?;set_candidate_version(&base,params)?;
   let mut pieces=Vec::new();for n in &base.names{let raw=(&params[n]-&base.base[n]).detach().reshape([-1]);let ordinary=if n=="query_C"||n=="query_D"{let mut a=raw.reshape(base.base[n].size());let _=a.index_fill_(0,&proposal.ix,0.);a.reshape([-1])}else{raw};pieces.push(ordinary);}
   let combined=precise_dot(&gradient,&Tensor::cat(&pieces,0))+proposal.work;let delta=Tensor::cat(&base.names.iter().map(|n|(&params[n]-&base.base[n]).detach().reshape([-1])).collect::<Vec<_>>(),0);let raw_slope=precise_dot(&gradient,&delta);let dn=norm(&delta);
   if !combined.is_finite()||combined>=0.||!dn.is_finite()||dn<=0.{return Err("actual effective-rank correction lacks negative joint work".into())}
   Ok((evaluate_typed(&mut replay,params,&names)?,combined,raw_slope,dn))
 }));
 r.candidate_seconds+=begin.elapsed().as_secs_f64();
 match trial{
   Ok(Ok((CandidateReplayOutcome::Complete(values),combined,raw_slope,dn)))=>{
    r.candidate_replays+=1;r.candidate_full_replays+=1;let new=match plan.value(&values){Ok(v)=>v,Err(e)=>{accepted_chart.restore(params)?;return Err(e)}};
    let hard=values.iter().zip(&before).all(|(a,b)|!hard_actual_certificate(&a.name)||a.value<=b.value+1e-8);let good=hard&&new<ordinary_score-1e-8;
    r.candidate_trials.push(CovectorTrial{port_before:before.iter().find(|v|v.name=="actual_sampled_port_distance").map(|v|v.value),port_after:values.iter().find(|v|v.name=="actual_sampled_port_distance").map(|v|v.value),accelerated_eta:false,rejection_reason:(!good).then_some("same full actual joint risk or certificate did not improve the already verified ordinary candidate".into()),direction:"native_effective_rank_at_actual_scale".into(),scale:accepted_scale,actual_delta_norm:dn,actual_slope:raw_slope,real_score:Some(new),accepted:good,next_scale:None});
    if good{
      if !ordinary_accepted{let rev=native_objective_revision(optimizer.native_geometry_version);if let Ok((_,m,stats,curvature,signed_report,risk_report))=native_covector_change(&base,&gradient,optimizer,None,None,None){optimizer.moments=m;r.covector_domains=stats;r.motor_curvature=curvature;r.signed_curvature=signed_report;r.risk_conditional=risk_report;}else if optimizer.moment_risk_revision!=rev{optimizer.moments.clear();}optimizer.steps=optimizer.steps.checked_add(1).ok_or("optimizer step overflow")?;optimizer.coordinate_system=NATIVE_COVECTOR_SYSTEM.into();optimizer.moment_risk_revision=rev;}
      optimizer.moments.remove("query_C");optimizer.moments.remove("query_D");
      if !r.covector_domains.is_empty(){if let Err(e)=record_actual_covector_change(&base,params,&gradient,&mut r.covector_domains){accepted_chart.restore(params)?;return Err(e)}for k in ["query_C","query_D"]{if let Some(x)=r.covector_domains.get_mut(k){x.effective_age=0;}}}
      if ordinary_accepted{for t in r.candidate_trials.iter_mut().rev().skip(1){if t.accepted{t.accepted=false;t.rejection_reason=Some("valid ordinary endpoint superseded by strictly improved actual effective-rank endpoint".into());break}}}
      r.accepted=true;r.actual_scale=accepted_scale;r.learning_mode="joint".into();r.gradient_names=vec!["actual_joint_evidence".into()];r.objective_names=groups.iter().map(|g|g.name.clone()).collect();r.objective_values=groups.iter().map(|g|g.loss.double_value(&[])).collect();r.joint_weights=plan.weights;r.joint_score_before=Some(old);r.joint_score_after=Some(new);r.verified_before=before;r.verified_after=values;r.gradient_norms=vec![norm(&gradient)];r.slopes=vec![raw_slope];r.accepted_update_norm=dn;r.codec_version=codec_version(params);r.bounded_score_reference=true;r.finite_direction_hints=[None;5];r.reason=format!("actual joint effective-rank endpoint at real ordinary scale {accepted_scale}; {} rows, effective work {:.12e}; mixed work {:.12e}",proposal.changed,proposal.work,combined);
      optimizer.line_trust=[None;5];optimizer.trust=None;optimizer.effective_rank_trust=Some(AcceptedEffectiveRankTrust{step:optimizer.steps,before:old,after:new,raw_slope,effective_work:proposal.work,combined_work:combined,delta_norm:dn,changed_rows:proposal.changed,hard_actual_guards_verified:hard,bounded_score_reference:true});
      if let Some(q)=r.risk_conditional.as_mut(){q.full_replay_after=r.verified_after.iter().find(|v|v.name=="actual_action_risk").map(|v|v.value);}return Ok(r)
    }
   },
   Ok(Ok((CandidateReplayOutcome::ProvenReject(proof),_,raw_slope,dn)))=>{if let Err(e)=validate_candidate_lower_bound(&proof,Some(old),&before){accepted_chart.restore(params)?;return Err(e)}r.candidate_replays+=1;r.candidate_trials.push(CovectorTrial{port_before:before.iter().find(|v|v.name=="actual_sampled_port_distance").map(|v|v.value),port_after:None,accelerated_eta:false,rejection_reason:Some(proof.reason.clone()),direction:"native_effective_rank_at_actual_scale".into(),scale:accepted_scale,actual_delta_norm:dn,actual_slope:raw_slope,real_score:None,accepted:false,next_scale:None});r.candidate_early_rejections.push(proof);},
   Ok(Err(e))=>{eprintln!("optional actual finite rank correction rejected: {e}");},
   Err(_)=>{eprintln!("optional actual finite rank correction backend failed; retain verified ordinary endpoint");}
 }
 accepted_chart.restore(params)?;Ok(r)
}
fn verified_step_impl<F>(params:&mut BTreeMap<String,Tensor>,optimizer:&mut OptimizerState,groups:&[LossGroup],mut replay:F,mut real_guard:Option<&mut dyn FnMut(&BTreeMap<String,Tensor>)->R<bool>>,reuse_exact_baseline:bool,mut screen:Option<&mut dyn FnMut(&BTreeMap<String,Tensor>,f64)->R<bool>>,precomputed:Option<Tensor>,motor_evidence:Option<MotorConditionEvidence>,signed_evidence:Option<SignedMetricEvidence>,risk_evidence:Option<RiskConditionEvidence>)->R<UpdateReport>
where F:FnMut(&BTreeMap<String,Tensor>)->R<CandidateReplayOutcome> {
    if groups.is_empty() || groups.iter().any(|g|g.loss.numel()!=1||!finite(&g.loss)){return Err("no valid scalar real outcome groups".into());} if optimizer.steps==u64::MAX || !optimizer.beta1.is_finite() || !optimizer.beta2.is_finite() || !(0.0..1.0).contains(&optimizer.beta1) || !(0.0..1.0).contains(&optimizer.beta2) {return Err("invalid optimizer state before transaction".into());}
    let names:BTreeSet<_>=groups.iter().map(|g|g.name.clone()).collect();if names.len()!=groups.len(){return Err("duplicate actual objective names".into());}
    if optimizer.native_geometry_version>=19&&names.contains("actual_verified_demonstrator_decision"){
        return Err("historical scratch terminal surrogate is not an active V19 revision7 objective".into())
    }
    if optimizer.native_geometry_version<19&&names.contains("actual_terminal_paired_preference"){
        return Err("paired terminal preference requires its actual V19 protocol".into())
    }
    if optimizer.native_geometry_version>=19&&CURRENT_V18_RISK_REVISION>=10
        &&RETIRED_CERTIFICATE_GROUPS.iter().any(|n|names.contains(*n)){
        return Err("revision10 requires sole raw whole-response certificate NLL, never retired ψ/mass/boundary groups".into())
    }


    if (16..=21).contains(&optimizer.native_geometry_version){v16_read_shapes(params,true)?;v17_eye_shape(params,optimizer.native_geometry_version>=17)?;if optimizer.native_geometry_version>=19{v19_eye_shapes(params)?;}} if (11..=21).contains(&optimizer.native_geometry_version){if V11_RETIRED.iter().any(|n|params.get(*n).is_none_or(|t|t.requires_grad()))||optimizer.moments.keys().any(|n|V11_RETIRED.contains(&n.as_str()))||(if optimizer.native_geometry_version>=13{&QUERY_V13_SHAPES[..]}else{&QUERY_PARAMETER_SHAPES[..]}).iter().any(|(n,s)|params.get(*n).is_none_or(|t|!t.requires_grad()||t.size()!=*s)){return Err("invalid active native query optimizer coordinates".into());}} if live_native(params) && (!(9..=NATIVE_GEOMETRY_VERSION).contains(&optimizer.native_geometry_version) || (optimizer.coordinate_system!=NATIVE_COORDINATE_SYSTEM && !((16..=21).contains(&optimizer.native_geometry_version)&&optimizer.coordinate_system==NATIVE_COVECTOR_SYSTEM)) || DORMANT_PARAMETERS.iter().any(|k|params.get(*k).map(|t|t.requires_grad()).unwrap_or(true)) || optimizer.moments.keys().any(|n|DORMANT_PARAMETERS.contains(&n.as_str())||LEGACY_SPLIT_MOMENTS.contains(&n.as_str()))) {return Err("live native optimization requires explicit versioned native migration".into());} let chart=EffectiveChart::new(params)?;
    let objective_revision=native_objective_revision(optimizer.native_geometry_version);let mut report=UpdateReport::rejected("no strict common improvement");report.finite_direction_hints=optimizer.line_trust.map(|h|h.filter(|v|v.risk_revision==objective_revision&&v.metric_revision==if objective_revision>=14{5}else if objective_revision>=12{4}else{2}));report.objective_names=groups.iter().map(|g|g.name.clone()).collect();report.objective_values=groups.iter().map(|g|g.loss.reshape([]).double_value(&[])).collect();
    // The former per-coordinate ψ motor metric, two-plane proposal and
    // finite η remainder are not derivatives of raw joint NLL. Exclude
    // them entirely on revision10; old archived objective code is kept
    // only for the corresponding historical semantics. One current raw
    // covector and its SPD metric determine the finite same-direction line.
    let motor_evidence=if objective_revision>=10{motor_evidence.filter(|e|!e.raw_nll_batches.is_empty())}else{motor_evidence};
    let mode=if precomputed.is_some(){"joint".into()}else{std::env::var("UNDEFINED_LEARNING_MODE").unwrap_or_else(|_|if live_native(params){"joint".into()}else{"exact".into()})};
    if !matches!(mode.as_str(),"joint"|"exact"){return Err("unknown UNDEFINED_LEARNING_MODE".into())}
    report.learning_mode=mode.clone(); let covector_chart=live_native(params)&&(16..=21).contains(&optimizer.native_geometry_version);report.bounded_score_reference=covector_chart&&reuse_exact_baseline; if covector_chart&&mode!="joint"{return Err("current native covector optimizer requires its single real joint objective".into())}
    let plan=if mode=="joint"{Some(JointEvidencePlan::new(report.objective_names.iter().cloned())?)}else{None};
    let joint_groups=if let Some(p)=&plan{report.joint_weights=p.weights.clone();vec![LossGroup{name:"actual_joint_evidence".into(),loss:p.score(groups)?}]}else{vec![]};
    let direction_groups=if plan.is_some(){&joint_groups[..]}else{groups};report.gradient_names=direction_groups.iter().map(|g|g.name.clone()).collect();
    let run=std::panic::catch_unwind(std::panic::AssertUnwindSafe(||->R<Option<BTreeMap<String,Moment>>>{
        let t=std::time::Instant::now();let width=std::env::var("UNDEFINED_VJP_WIDTH").ok().and_then(|s|s.parse::<usize>().ok()).unwrap_or(2).clamp(1,8);let(rows,vjp)=if let Some(g)=precomputed.as_ref(){if g.dim()!=1||g.numel()!=chart.sizes.iter().sum::<usize>()||!finite(g){return Err("invalid actual precomputed joint covector".into())}(g.unsqueeze(0),signed_evidence.as_ref().map_or_else(VjpReport::default,|s|s.vjp.clone()))}else{chart.rows(params,direction_groups,width)?};report.vjp=vjp;report.backward_seconds=t.elapsed().as_secs_f64();let metric_start=std::time::Instant::now();
        let norms_tensor=rows.norm_scalaropt_dim(2.,[1i64],false).to_kind(Kind::Double).to_device(tch::Device::Cpu);
        report.gradient_norms=Vec::<f64>::try_from(&norms_tensor).map_err(|e|e.to_string())?;
        // Unknown-target device legality is auxiliary: it may contribute
        // to a compatible joint descent, but cannot veto actual content.
        let primary=direction_groups.iter().enumerate().filter(|(_,g)|g.name!="actual_sampled_port_distance").map(|(i,_)|i as i64).collect::<Vec<_>>();
        let has_primary=primary.iter().any(|&i|report.gradient_norms[i as usize]>1e-12);
        let primary_rows=if has_primary{rows.index_select(0,&Tensor::from_slice(&primary).to_device(rows.device()))}else{rows.shallow_clone()};
        let direction_for=|g:&Tensor|->R<Tensor>{if optimizer.moments.is_empty(){Ok(common_direction(g)?.0)}else{match metric_common_direction(&chart,g,optimizer){Ok(d)=>Ok(d),Err(_)=>Ok(common_direction(g)?.0)}}};
        if covector_chart{if let Some(e)=risk_evidence.as_ref(){report.risk_holdout=risk_holdout_once(&chart,optimizer,e);}}
        let (change,moments)=if covector_chart{if report.gradient_norms[0]<=1e-12{return Ok(None)}let (change,moments,stats,curvature,signed,risk)=native_covector_change(&chart,&rows.get(0),optimizer,motor_evidence.as_ref(),signed_evidence.as_ref(),risk_evidence.as_ref())?;report.covector_domains=stats;report.motor_curvature=curvature;report.signed_curvature=signed;report.risk_conditional=risk;(change,moments)}else{
        let primary_dir=direction_for(&primary_rows)?;
        let common=if has_primary&&primary.len()!=direction_groups.len()&&rows.matmul(&primary_dir).max().double_value(&[])<=1e-10{let joint=direction_for(&rows)?;if norm(&joint)>1e-8{joint}else{primary_dir}}else{primary_dir};
        if norm(&common)<1e-8{report.metric_seconds=metric_start.elapsed().as_secs_f64();return Ok(None);}
        let raw=-&common;let mut moments=clone_moments(&optimizer.moments);let mut off=0;let mut pieces=vec![];
        for (name,size) in chart.names.iter().zip(&chart.sizes){let g=raw.narrow(0,off,*size as i64).reshape(chart.base[name].size());off+=*size as i64;
            let d=if name=="code" && chart.effective.is_some(){let (d,o,_,_)=chart.effective.as_ref().unwrap();Tensor::cat(&[direction("readout_W",&g.narrow(1,0,*d),0,optimizer.beta1,optimizer.beta2,optimizer.steps,&mut moments)?,direction("input_O",&g.narrow(1,*d,*o),0,optimizer.beta1,optimizer.beta2,optimizer.steps,&mut moments)?],1)}else{direction(name,&g,tensor_axes(name),optimizer.beta1,optimizer.beta2,optimizer.steps,&mut moments)?};pieces.push(d.flatten(0,-1));}
        // The common direction already includes the square-root metric transformation. Momentum can determine scalar length only; never rotate the mapped common direction.
        let adaptive_norm=norm(&Tensor::cat(&pieces,0));let common_norm=norm(&common);
        let change=&common/common_norm*(optimizer.lr*adaptive_norm);
        (change,moments)};
        let metric_revision=if objective_revision>=12{4}else if report.risk_conditional.as_ref().is_some_and(|r|r.applied){3}else{2};
        report.finite_direction_hints=optimizer.line_trust.map(|h|h.filter(|v|v.risk_revision==objective_revision&&v.metric_revision==metric_revision).map(|mut v|{v.rest_curvature_per_work2=None;v}));
        let mut natural_rest_trust=None;let original_change=change.shallow_clone();
        let mut change=if covector_chart{if let Some(ev)=motor_evidence.as_ref().filter(|e|e.raw_nll_batches.is_empty()){match physical_natural_change(&chart,&rows.get(0),&change,optimizer,ev){Ok((d,r,t))=>{refresh_proposed_domains(&chart,&d,&mut report.covector_domains);report.physical_natural=Some(r);natural_rest_trust=t;d},Err(reason)=>{report.physical_natural_fallback=Some(reason);change}}}else{change}}else{change};
        let aggregate_natural=change.shallow_clone();
        if report.physical_natural.is_some(){if let Some(ev)=motor_evidence.as_ref(){if let Ok(Some((d,r)))=physical_two_plane_change(&chart,&rows.get(0),&change,&moments,optimizer,ev){refresh_proposed_domains(&chart,&d,&mut report.covector_domains);report.physical_two_plane=Some(r);change=d;}}}
        if !finite(&change) || !optimizer.lr.is_finite() || optimizer.lr<=0.{return Err("invalid actual update".into());}
        let bad=|slopes:&Tensor|->bool {(0..direction_groups.len()).any(|i|(!has_primary||direction_groups[i].name!="actual_sampled_port_distance") && report.gradient_norms[i]>1e-12 && slopes.double_value(&[i as i64])>1e-10)};
        
        if bad(&rows.matmul(&change)){report.reason="moment/preconditioner conflict with actual common descent".into();report.metric_seconds=metric_start.elapsed().as_secs_f64();return Ok(None);}
        report.metric_seconds=metric_start.elapsed().as_secs_f64();let baseline_start=std::time::Instant::now();
        report.verified_before=if reuse_exact_baseline{let mut v=report.objective_names.iter().zip(&report.objective_values).map(|(name,&value)|VerifiedLoss{name:name.clone(),value}).collect::<Vec<_>>();v.sort_by(|a,b|a.name.cmp(&b.name));v}else{evaluate(&mut replay,params,&names)?};
        report.baseline_seconds=baseline_start.elapsed().as_secs_f64();if let Some(p)=&plan{report.joint_score_before=Some(p.value(&report.verified_before)?);}
        if let Some(r)=report.risk_conditional.as_mut(){r.full_replay_before=report.verified_before.iter().find(|v|v.name=="actual_action_risk").map(|v|v.value);}
        let legal_baseline=report.verified_before.iter().find(|v|v.name=="actual_port_preserve_legal").map(|v|v.value);
        let mut screen_armed=false;
        let mut natural_applied=report.physical_natural.is_some();let mut next_scale=1.;report.covector_trust_start=natural_rest_trust;let mut last_family=None;
        // Resource cap: at most two natural trials; actual centered residual
        // deterioration triggers immediate original v3+rank-one fallback. Keep seven total.
        // Every candidate is evaluated on the same actual evidence; no
        // accepted parameter/moment update or real action occurs on fallback.
        let mut natural_center_failed=false;let mut port_retry=false;let mut preserve_structure_retry=false;let mut original_eta_mode=false;let port_baseline=report.verified_before.iter().find(|v|v.name=="actual_sampled_port_distance").map(|v|v.value);let mut structured_active=report.physical_two_plane.as_ref().is_some_and(|r|r.applied);
        for trial_index in 0..7{
            if trial_index==1&&structured_active&&!preserve_structure_retry{
                chart.restore(params)?;change=aggregate_natural.shallow_clone();structured_active=false;natural_center_failed=false;screen_armed=false;next_scale=1.;
                refresh_proposed_domains(&chart,&change,&mut report.covector_domains);
                if let Some(r)=report.physical_two_plane.as_mut(){r.applied=false;r.fell_back=true;r.reason="structured complete candidate rejected; aggregate natural candidate restored".into();}
            }
            if (trial_index>=2||natural_center_failed)&&natural_applied{
                chart.restore(params)?;change=original_change.shallow_clone();natural_applied=false;screen_armed=false;port_retry=false;preserve_structure_retry=false;if structured_active{structured_active=false;if let Some(r)=report.physical_two_plane.as_mut(){r.applied=false;r.fell_back=true;r.reason="structured original-eta retry rejected; original v3 restored".into();}}
                refresh_proposed_domains(&chart,&change,&mut report.covector_domains);
                next_scale=1.;report.covector_trust_start=None;
                if report.physical_natural_fallback.is_none(){report.physical_natural_fallback=Some("two natural candidates did not pass actual full finite acceptance; original v3 direction restored in same seven-trial cap".into());}
                if let Some(n)=report.physical_natural.as_mut(){n.applied=false;n.fell_back=true;n.reason="natural proposals rejected; original v3 direction used for remaining actual checks".into();}
            }
            if port_retry&&natural_applied{
                let eta_i=chart.names.iter().position(|n|n=="motor_logscale").ok_or("missing original eta direction")?;let eta_offset=chart.sizes[..eta_i].iter().sum::<usize>() as i64;
                change=change.detach_copy();change.narrow(0,eta_offset,1).copy_(&original_change.narrow(0,eta_offset,1));
                refresh_proposed_domains(&chart,&change,&mut report.covector_domains);
                if !finite(&change)||rows.get(0).dot(&change).double_value(&[])>=0.{return Err("original eta fallback is not finite joint descent".into())}
                original_eta_mode=true;port_retry=false;next_scale=1.;screen_armed=false;
                if let Some(n)=report.physical_natural.as_mut(){n.accelerated_eta_fallback=true;}
            }
            if !natural_applied{original_eta_mode=false;}
            let accelerated_eta=natural_applied&&!original_eta_mode;
            if accelerated_eta{if let Some(n)=report.physical_natural.as_mut(){n.accelerated_eta_attempted=true;}}
            let trial_direction=if structured_active{if original_eta_mode{"two_plane_original_eta"}else{"two_plane"}}else if natural_applied{if original_eta_mode{"natural_original_eta"}else{"natural"}}else{"v3"};
            let family=finite_direction_family(trial_direction);
            if covector_chart&&last_family!=Some(family){
                if let Ok((d,proposal))=finite_direction_proposal(&chart,&rows.get(0),&change,&original_change,report.finite_direction_hints[family],optimizer.steps,motor_evidence.as_ref(),signed_evidence.as_ref(),family,natural_applied,metric_revision){
                    change=d;next_scale=proposal.initial_scale;
                    if natural_applied{if let Some(n)=report.physical_natural.as_mut(){n.rest_scale=proposal.rest_scale;n.combined_slope=proposal.slope;}}
                    refresh_proposed_domains(&chart,&change,&mut report.covector_domains);report.finite_direction_proposals.push(proposal);
                }
                last_family=Some(family);
            }
            let scale=next_scale;next_scale=scale*0.5;
            chart.write(params,&change,scale)?;set_candidate_version(&chart,params)?; let actual_delta=if covector_chart{Some(Tensor::cat(&chart.names.iter().map(|n|(&params[n]-&chart.base[n]).detach().flatten(0,-1)).collect::<Vec<_>>(),0))}else{None};let actual_slope=actual_delta.as_ref().map(|d|precise_dot(&rows.get(0),d));let actual_norm=actual_delta.as_ref().map(norm);
                        report.candidate_replays+=1;
            if screen_armed{if let (Some(base),Some(check))=(legal_baseline,screen.as_deref_mut()){
                let start=std::time::Instant::now();let passed=no_grad(||check(params,base));let seconds=start.elapsed().as_secs_f64();report.candidate_screen_calls+=1;report.candidate_screen_seconds+=seconds;report.candidate_seconds+=seconds;
                match passed{Ok(false)=>{report.candidate_screen_rejects+=1;report.reason="same actual port legality prefix rejected candidate".into();if covector_chart{report.candidate_trials.push(CovectorTrial{port_before:port_baseline,port_after:None,accelerated_eta,rejection_reason:Some(report.reason.clone()),direction:trial_direction.into(),scale,actual_delta_norm:actual_norm.unwrap(),actual_slope:actual_slope.unwrap(),real_score:None,accepted:false,next_scale:Some(next_scale)});}chart.restore(params)?;continue;},Err(_)=>{report.candidate_screen_errors+=1;screen_armed=false;},Ok(true)=>{}}
            }}
            let trial_start=std::time::Instant::now();let trial=evaluate_typed(&mut replay,params,&names);report.candidate_seconds+=trial_start.elapsed().as_secs_f64();let current=match trial{
                Ok(CandidateReplayOutcome::Complete(v))=>{report.candidate_full_replays+=1;v},
                Ok(CandidateReplayOutcome::ProvenReject(proof))=>{
                    validate_candidate_lower_bound(&proof,report.joint_score_before,&report.verified_before)?;
                    report.reason=proof.reason.clone();report.candidate_early_rejections.push(proof);
                    // The preceding code already set next_scale=scale*.5.
                    // A partial lower bound is not a measured full score,
                    // actual curvature, center or port comparison.
                    if covector_chart{report.candidate_trials.push(CovectorTrial{port_before:port_baseline,port_after:None,accelerated_eta,rejection_reason:Some(report.reason.clone()),direction:trial_direction.into(),scale,actual_delta_norm:actual_norm.unwrap(),actual_slope:actual_slope.unwrap(),real_score:None,accepted:false,next_scale:Some(next_scale)});}
                    chart.restore(params)?;continue;
                }
                Err(e)=>{if covector_chart{report.candidate_trials.push(CovectorTrial{port_before:port_baseline,port_after:None,accelerated_eta,rejection_reason:Some(e.clone()),direction:trial_direction.into(),scale,actual_delta_norm:actual_norm.unwrap(),actual_slope:actual_slope.unwrap(),real_score:None,accepted:false,next_scale:Some(next_scale)});}report.reason=e;chart.restore(params)?;continue;}};
            if let Some(base)=legal_baseline{if current.iter().any(|v|v.name=="actual_port_preserve_legal"&&v.value>base+1e-8){screen_armed=true;}}let good=if let Some(p)=&plan{let score=p.value(&current)?;let hard=current.iter().zip(&report.verified_before).all(|(a,b)|!hard_actual_certificate(&a.name)||a.value<=b.value+1e-8);let admissible=if let Some(guard)=real_guard.as_deref_mut(){no_grad(||guard(params))?}else{true};if hard&&admissible&&score<report.joint_score_before.unwrap()-1e-8{report.joint_score_after=Some(score);true}else{false}}else if let Some(guard)=real_guard.as_deref_mut(){no_grad(||guard(params))?}else{current.iter().zip(&report.verified_before).all(|(a,b)|(has_primary&&a.name=="actual_sampled_port_distance")||a.value<=b.value+1e-8) && current.iter().zip(&report.verified_before).any(|(a,b)|(!has_primary||a.name!="actual_sampled_port_distance")&&a.value<b.value-1e-8)};
            let center_ok=!natural_applied||current.iter().zip(&report.verified_before).all(|(a,b)|a.name!="actual_relative_expression"||a.value<=b.value+1e-8);if !center_ok{natural_center_failed=true;if !structured_active{report.physical_natural_fallback=Some("natural candidate worsened actual same-history centered relative expression residual; immediate original v3 fallback".into());}}let port_after=current.iter().find(|v|v.name=="actual_sampled_port_distance").map(|v|v.value);
            let port_ok=!accelerated_eta||port_baseline.zip(port_after).is_none_or(|(a,b)|b<=a+1e-8);
            if !port_ok{port_retry=true;report.physical_natural_fallback=Some("accelerated eta candidate worsened actual same-history sampled port distance; original eta retry or v3 fallback".into());preserve_structure_retry=structured_active&&center_ok&&good&&actual_slope.is_none_or(|s|s<0.);if let Some(n)=report.physical_natural.as_mut(){n.accelerated_eta_fallback=true;} }
            let good=good&&center_ok&&port_ok&&actual_slope.is_none_or(|s|s<0.);if !good{report.joint_score_after=None;}if covector_chart{let score=plan.as_ref().unwrap().value(&current)?;let slope=actual_slope.unwrap();if !good&&slope<0.{
                let curvature=2.*(score-report.joint_score_before.unwrap()-slope);let ratio=-slope/curvature;
                if structured_active&&center_ok&&port_ok&&ratio.is_finite()&&ratio>0.&&ratio<1.&&curvature>0.{
                    // Same structured direction, one retry only at the
                    // smaller scale predicted by this actual declined score.
                    preserve_structure_retry=true;next_scale=scale*ratio;
                }else if score>=report.joint_score_before.unwrap()&&ratio.is_finite()&&ratio>0.&&ratio<0.5{next_scale=scale*ratio;}
            }if let Some(delta)=actual_delta.as_ref(){if let Some(hint)=observed_finite_hint(&chart,&rows.get(0),delta,motor_evidence.as_ref(),family,optimizer.steps,objective_revision,metric_revision,scale,slope,report.joint_score_before.unwrap(),score,good){report.finite_direction_hints[family]=Some(hint);}}report.candidate_trials.push(CovectorTrial{port_before:port_baseline,port_after,accelerated_eta,rejection_reason:if good{None}else if !center_ok&&!port_ok{Some("same-history centered expression residual and actual sampled port distance worsened".into())}else if !center_ok{Some("same-history centered relative expression residual worsened".into())}else if !port_ok{Some("accelerated eta candidate worsened same-history actual sampled port distance; retry original eta".into())}else{Some("actual joint score, hard certificate or stored slope rejected".into())},direction:trial_direction.into(),scale,actual_delta_norm:actual_norm.unwrap(),actual_slope:slope,real_score:Some(score),accepted:good,next_scale:(!good).then_some(next_scale)});} if good {report.accepted=true;report.actual_scale=scale;report.verified_after=current;report.reason=if plan.is_some(){"finite joint evidence and actual certified constraints passed; not individual-loss or capability guarantee"}else if real_guard.is_some(){"finite candidate plus supplied actual-risk admissibility passed; independent capability evaluation still required"}else{"finite same-event objective replay passed; real capability improvement requires new actual tasks"}.into();report.accepted_update_norm=if covector_chart{record_actual_covector_change(&chart,params,&rows.get(0),&mut report.covector_domains)?}else{norm(&(&change*scale))};if let Some(delta)=actual_delta.as_ref(){if let (Some(sr),Some(ev))=(report.signed_curvature.as_mut(),signed_evidence.as_ref()){sr.accepted_signed_slope=Some(precise_dot(&ev.gradient,delta));sr.accepted_part_slopes=Some(if ev.parts.is_empty(){vec![precise_dot(&ev.gradient,delta)]}else{ev.parts.iter().map(|(s,_)|precise_dot(s,delta)).collect()});sr.accepted_dense_slope=Some((&rows.get(0)-&ev.gradient).dot(delta).double_value(&[]));}}if let (Some(r),Some(ev),Some(delta))=(report.risk_conditional.as_mut(),risk_evidence.as_ref(),actual_delta.as_ref()){if r.applied{let (s,h,j)=risk_conditional_stats(ev,&risk_vectors(&chart,delta)?);if s.is_finite()&&h.is_finite()&&j.is_finite(){r.accepted_slope=Some(s);r.accepted_curvature=Some(h);r.fixed_h_after=Some(j);}}r.full_replay_after=report.verified_after.iter().find(|v|v.name=="actual_action_risk").map(|v|v.value);}
        let slopes=rows.matmul(&actual_delta.unwrap_or_else(||&change*scale));report.slopes=(0..direction_groups.len()).map(|i|slopes.double_value(&[i as i64])).collect();if let Some(n)=report.physical_natural.as_mut(){n.accepted=natural_applied;n.accelerated_eta_accepted=accelerated_eta;let eta=params["motor_logscale"].double_value(&[]);n.eta_after=Some(eta);n.sigma_after=Some(risk_scale_at(&chart,eta).double_value(&[]));let slope=|key:&str|report.covector_domains.get(key).map_or(0.,|s|s.accepted_slope);n.accepted_motor_slope=Some(slope("brain_motor")+slope("brain_motor#native_h")+slope("brain_motor_bias"));n.accepted_eta_slope=Some(slope("motor_logscale"));n.accepted_ideal_centered_slope=if structured_active{None}else{report.motor_curvature.as_ref().map(|c|c.selected_centered_slope*scale*if natural_applied{n.motor_natural_scale}else{1.})};}if let Some(r)=report.physical_two_plane.as_mut(){r.accepted=structured_active;if structured_active{let slope=|key:&str|report.covector_domains.get(key).map_or(0.,|s|s.accepted_slope);r.accepted_motor_slope=Some(slope("brain_motor")+slope("brain_motor#native_h")+slope("brain_motor_bias"));r.accepted_actual_scale=Some(scale);}}report.codec_version=codec_version(params);return Ok(Some(moments));}
        }Ok(None)
    }));
    match run {Ok(Ok(Some(moments)))=>{optimizer.steps=optimizer.steps.checked_add(1).ok_or("optimizer step overflow")?;optimizer.moments=moments;if covector_chart{optimizer.line_trust=report.finite_direction_hints;if optimizer.native_geometry_version>=18{optimizer.moment_risk_revision=objective_revision;}optimizer.coordinate_system=NATIVE_COVECTOR_SYSTEM.into();optimizer.effective_rank_trust=None;optimizer.trust=Some(AcceptedCovectorTrust{step:optimizer.steps,before:report.joint_score_before.unwrap(),after:report.joint_score_after.unwrap(),slope:report.slopes[0],delta_norm:report.accepted_update_norm,bounded_score_reference:report.bounded_score_reference});}Ok(report)},Ok(Ok(None))=>{chart.restore(params)?;if covector_chart{optimizer.line_trust=report.finite_direction_hints;}Ok(report)},Ok(Err(e))=>{chart.restore(params)?;Err(e)},Err(_)=>{chart.restore(params)?;Err("tensor backend panic; complete parameter/codec rollback".into())}}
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
    fn optimizer()->OptimizerState{OptimizerState{trust:None,effective_rank_trust:None,line_trust:[None;5],moment_risk_revision:0,steps:0,lr:0.03,beta1:0.9,beta2:0.98,coordinate_system:"multimode_effective_gradient_v1".into(),native_geometry_version:6,moments:BTreeMap::new()}}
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
    (p,OptimizerState{trust:None,effective_rank_trust:None,line_trust:[None;5],moment_risk_revision:0,steps:189,lr:0.03,beta1:0.9,beta2:0.98,coordinate_system:"multimode_effective_gradient_v1".into(),native_geometry_version:6,moments})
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
 #[test]fn task_cv_internal_weight_preserves_external_evidence_weights(){
  let names=["actual_prior_measurement","actual_task_credit","actual_observation_acquisition_credit"];
  let a=JointEvidencePlan::new(names.iter().map(|n|n.to_string())).unwrap();
  let b=JointEvidencePlan::new(names.iter().map(|n|n.to_string()).chain(std::iter::once("actual_task_credit_cv".into()))).unwrap();
  for (n,w) in a.weights {assert_eq!(b.weights[&n],w);}
  assert_eq!(b.weights["actual_task_credit_cv"],0.05);
  assert!(valid_local_support("actual_task_credit_cv",0.));
  assert!(!signed_group("actual_task_credit_cv"));
 }
 #[test]fn actual_sensor_service_replaces_historical_precision_cost_slot(){
  let common=["actual_prior_measurement","actual_task_credit"];
  let old=JointEvidencePlan::new(common.iter().map(|n|n.to_string()).chain(std::iter::once("actual_observation_acquisition_credit".into()))).unwrap();
  let new=JointEvidencePlan::new(common.iter().map(|n|n.to_string()).chain(std::iter::once("actual_observation_service_credit".into()))).unwrap();
  for key in common{assert_eq!(old.weights[key],new.weights[key]);}
  assert_eq!(old.weights["actual_observation_acquisition_credit"]*2.,new.weights["actual_observation_service_credit"]);
  assert!(signed_group("actual_observation_service_credit"));
  assert!(JointEvidencePlan::new(["actual_observation_acquisition_credit".into(),"actual_observation_service_credit".into()]).is_err());
  let cv=JointEvidencePlan::new(common.iter().map(|n|n.to_string()).chain(["actual_observation_service_credit".into(),"actual_task_credit_cv".into()])).unwrap();
  for (n,w) in new.weights{assert_eq!(cv.weights[&n],w);}
  assert_eq!(cv.weights["actual_task_credit_cv"],0.05);
 }
 #[test]fn task_cv_unscored_tile_numerator_is_not_a_trial(){
  let x=Tensor::from(2f64).set_requires_grad(true);
  let task=|numerator:Tensor,denominator:f64|vec![PooledLossGroup{name:"actual_task_credit".into(),numerator,denominator}];
  let a=task(&x*3.,0.);let b=task(x.square(),2.);
  let global=BTreeMap::from([("actual_task_credit".into(),2.)]);
  let plan=JointEvidencePlan::new(["actual_task_credit".into()]).unwrap();
  let g=pool_loss_groups(&[task(&x*3.,0.),task(x.square(),2.)]).unwrap();
  let expected=5.;assert_eq!(plan.score(&g).unwrap().double_value(&[]),expected);
  let t=plan.tile_score(&a,&global).unwrap()+plan.tile_score(&b,&global).unwrap();
  let signed=plan.signed_tile_score(&a,&global).unwrap().unwrap()+plan.signed_tile_score(&b,&global).unwrap().unwrap();
  assert_eq!(t.double_value(&[]),expected);assert_eq!(signed.double_value(&[]),expected);
  assert_eq!(Tensor::run_backward(&[&signed],&[&x],false,false).remove(0).double_value(&[]),3.5);
  assert!(pool_loss_groups(&[task(&x*3.,0.)]).is_err());
  assert!(pool_loss_groups(&[task(&x*3.,-1.)]).is_err());
  assert!(pool_loss_groups(&[vec![PooledLossGroup{name:"actual_prior_measurement".into(),numerator:&x*3.,denominator:0.}]]).is_err());
  assert!(plan.tile_score(&a,&BTreeMap::from([("actual_task_credit".into(),0.)])).is_err());
 }
 #[test]fn metric_transform_before_common_preserves_counterexample(){let mut p=BTreeMap::new();p.insert("x".into(),Tensor::zeros([2],(Kind::Double,tch::Device::Cpu)).set_requires_grad(true));let mut moments=BTreeMap::new();moments.insert("x".into(),Moment{m:Tensor::zeros([2],(Kind::Double,tch::Device::Cpu)),v:Tensor::from_slice(&[0.0625f64,1.])*0.02,covariance:vec![],t:1});let o=OptimizerState{trust:None,effective_rank_trust:None,line_trust:[None;5],moment_risk_revision:0,steps:1,lr:0.01,beta1:0.9,beta2:0.98,coordinate_system:"test".into(),native_geometry_version:9,moments};let chart=EffectiveChart::new(&p).unwrap();let rows=Tensor::from_slice(&[1f64,0.,-0.6,0.8]).reshape([2,2]);let euclidean=common_direction(&rows).unwrap().0;let wrong=&euclidean*Tensor::from_slice(&[4f64,1.]);assert!(rows.matmul(&wrong).max().double_value(&[])>0.);let actual=metric_common_direction(&chart,&rows,&o).unwrap();assert!(rows.matmul(&actual).max().double_value(&[])<0.);}
 #[test]fn singleton_unbiased_and_equal_actual_matched_zero(){let t=PolicyTrial{trial_id:1,condition_id:1,first_decision_seq:5,outcome_seq:8,actual_loss:1.,past_baseline:None};assert_eq!(policy_advantages(&[t]).unwrap(),vec![Some(1.)]);let t2=PolicyTrial{trial_id:2,first_decision_seq:10,outcome_seq:12,..t};assert_eq!(policy_advantages(&[t,t2]).unwrap(),vec![Some(0.),Some(0.)]);}
 #[test]fn zero_gradient_local_guard_is_still_evaluated(){let mut p=BTreeMap::new();p.insert("x".into(),Tensor::from(0f64).set_requires_grad(true));let mut o=OptimizerState{trust:None,effective_rank_trust:None,line_trust:[None;5],moment_risk_revision:0,steps:0,lr:0.1,beta1:0.9,beta2:0.98,coordinate_system:"test".into(),native_geometry_version:9,moments:BTreeMap::new()};let g=vec![LossGroup{name:"proxy".into(),loss:(&p["x"]-1.).square()},LossGroup{name:"at_zero_grad".into(),loss:p["x"].square()}];let r=verified_step(&mut p,&mut o,&g,|p|Ok(vec![VerifiedLoss{name:"proxy".into(),value:(&p["x"]-1.).square().double_value(&[])},VerifiedLoss{name:"at_zero_grad".into(),value:p["x"].square().double_value(&[])}])).unwrap();assert!(!r.accepted);assert_eq!(p["x"].double_value(&[]),0.);}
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
    let opt=OptimizerState{trust:None,effective_rank_trust:None,line_trust:[None;5],moment_risk_revision:0,steps:1,lr:0.01,beta1:0.9,beta2:0.98,coordinate_system:"test".into(),native_geometry_version:9,moments:ms};let chart=EffectiveChart::new(&p).unwrap();
    let rows=Tensor::from_slice(&[1.,0.2,0.3,0.4,0.2,0.1,0.1,0.2, -0.1,0.7,0.6,0.1,0.1,0.2,0.3,0.4, 0.2,-0.1,0.8,0.2,0.3,0.5,0.4,0.2]).to_device(dev).reshape([3,8]);
    let batch=chart_metric_root(&chart,&rows,&opt).unwrap();
    let serial=Tensor::stack(&(0..3).map(|i|chart_metric_root(&chart,&rows.get(i),&opt).unwrap()).collect::<Vec<_>>(),0);
    assert!((&batch-&serial).abs().max().double_value(&[])<1e-12);
    let dir=metric_common_direction(&chart,&rows,&opt).unwrap();
    assert!(rows.matmul(&dir).max().double_value(&[])<0.);
 }
}
#[cfg(test)]
mod joint_score_tests{
 use super::*;
 #[test]
 fn unified_certificate_keeps_fixed_reserved_family_budget(){
    let names=["actual_prior_measurement","actual_sampled_port_distance","actual_port_preserve_boundary",
        "actual_task_credit",UNIFIED_CERTIFICATE_GROUP];
    let p=JointEvidencePlan::new(names.into_iter().map(str::to_owned)).unwrap();
    let w=|n:&str|p.weights[n];
    assert!((w(UNIFIED_CERTIFICATE_GROUP)-(3./16.+2./12.)).abs()<1e-12);
    assert!((w("actual_sampled_port_distance")-1./16.).abs()<1e-12);
    assert!((w("actual_port_preserve_boundary")-1./12.).abs()<1e-12);
    assert!((w("actual_task_credit")-0.25).abs()<1e-12);
 }
 #[test]
 fn pooled_fixed_denominator_tile_gradients_match_joint(){
  let mut p=BTreeMap::new();p.insert("x".into(),Tensor::from(2f64).set_requires_grad(true));
  let plan=JointEvidencePlan::new(["actual_prior_measurement".into(),"actual_task_credit".into()]).unwrap();
  let den=BTreeMap::from([("actual_prior_measurement".into(),4.),("actual_task_credit".into(),2.)]);
  let tile=|i:i64|vec![PooledLossGroup{name:"actual_prior_measurement".into(),numerator:(&p["x"]-i as f64).square()*(if i==0{1.}else{3.}),denominator:if i==0{1.}else{3.}},PooledLossGroup{name:"actual_task_credit".into(),numerator:&p["x"]*0.,denominator:1.}];
  let full=pool_loss_groups(&[tile(0),tile(1)]).unwrap();let score=plan.score(&full).unwrap();
  let expected=Tensor::run_backward(&[score],&[&p["x"]],false,false).remove(0).double_value(&[]);
  let mut acc=JointGradientAccumulator::new(&p).unwrap();
  for i in 0..2{let s=plan.tile_score(&tile(i),&den).unwrap();acc.add_tile(&p,&s).unwrap();}
  assert!((acc.finish().unwrap().double_value(&[0])-expected).abs()<1e-12);
 }
 #[test]
 fn joint_candidate_allows_auxiliary_change_but_not_certified_loss(){
  let build=||{let mut p=BTreeMap::new();p.insert("x".into(),Tensor::from(0f64).set_requires_grad(true));let o=OptimizerState{trust:None,effective_rank_trust:None,line_trust:[None;5],moment_risk_revision:0,steps:0,lr:0.1,beta1:0.9,beta2:0.98,coordinate_system:"test".into(),native_geometry_version:9,moments:BTreeMap::new()};(p,o)};
  for hard in [false,true]{
   let (mut p,mut o)=build();
   let secondary=if hard{"actual_port_preserve_legal"}else{"actual_condition_measurement"};
   let groups=vec![LossGroup{name:"actual_demonstrated_physical_drive".into(),loss:(&p["x"]-2.).square()},LossGroup{name:secondary.into(),loss:p["x"].square()}];
   let plan=JointEvidencePlan::new(groups.iter().map(|g|g.name.clone())).unwrap();let mut acc=JointGradientAccumulator::new(&p).unwrap();acc.add_tile(&p,&plan.score(&groups).unwrap()).unwrap();
   let report=verified_step_joint_precomputed_screen(&mut p,&mut o,&groups,acc.finish().unwrap(),|p|Ok(vec![VerifiedLoss{name:"actual_demonstrated_physical_drive".into(),value:(&p["x"]-2.).square().double_value(&[])},VerifiedLoss{name:secondary.into(),value:p["x"].square().double_value(&[])}]),|_,_|Ok(true)).unwrap();
   assert_eq!(report.accepted,!hard);assert_eq!(report.gradient_names,["actual_joint_evidence"]);
  }
 }
}
#[cfg(test)]
mod full_expression_evidence_tests {
 use super::*;
 #[test]
 fn complete_certificate_scores_share_one_family_slot(){
  let p=JointEvidencePlan::new(["actual_verified_complete_expression".into(),"actual_verified_expression_log_surprisal".into(),"actual_certified_physical_likelihood".into(),"actual_observation_expression_credit".into()]).unwrap();
  let w=&p.weights;
  assert_eq!(w["actual_verified_complete_expression"],0.);
  assert_eq!(w["actual_verified_expression_log_surprisal"],0.25);
  assert_eq!(w["actual_certified_physical_likelihood"],0.25);
  assert_eq!(w["actual_observation_expression_credit"],0.5);
  let single=JointEvidencePlan::new(["actual_verified_complete_expression".into(),"actual_certified_physical_likelihood".into(),"actual_observation_expression_credit".into()]).unwrap();
  assert_eq!(single.weights["actual_verified_complete_expression"],0.25);
 }
}
#[cfg(test)]
mod union_bound_evidence_tests {
 use super::*;
 #[test]
 fn matching_bound_is_only_gradient_and_likelihood_stays_reportable(){
  let names=["actual_certified_physical_likelihood","actual_certified_physical_log_surprisal","actual_preproposal_certified_intent_mass"];
  let x=Tensor::from(2f64).set_requires_grad(true);
  let groups=vec![LossGroup{name:names[0].into(),loss:-&x*10.},LossGroup{name:names[1].into(),loss:x.square()},LossGroup{name:names[2].into(),loss:x.square()}];
  let plan=JointEvidencePlan::new(names.into_iter().map(String::from)).unwrap();
  assert_eq!(plan.weights[names[0]],0.);assert_eq!(plan.weights[names[1]],0.5);assert_eq!(plan.weights[names[2]],0.5);
  let d=Tensor::run_backward(&[plan.score(&groups).unwrap()],&[x],false,false).remove(0);
  assert_eq!(d.double_value(&[]),4.);
 }
}

#[cfg(test)]
mod physical_natural_math_tests{
 use super::*;
 #[test]
 fn actual_compact_directional_curvature_and_noise_hessian(){
  let z=Tensor::zeros([96],(Kind::Double,tch::Device::Cpu));
  let m=z.copy();let _=m.get(0).fill_(2.);
  let e=MotorConditionEvidence{raw_nll_batches:Vec::new(),eta_gradient:0.,eta_metric:1.,legacy_physical_u_monitor:0.,curvature_batches:vec![MotorCurvatureBatch{inputs:Tensor::from_slice(&[1f64,1.,3.,1.]).reshape([2,2]),feature_indices:Tensor::from_slice(&[0i64,1]),motor_rows:Tensor::from_slice(&[0i64,0]),weights:Tensor::ones([2],(Kind::Double,tch::Device::Cpu)),raw_mean:Tensor::zeros([2],(Kind::Double,tch::Device::Cpu)),lo:Tensor::full([2],-1.,(Kind::Double,tch::Device::Cpu)),hi:Tensor::ones([2],(Kind::Double,tch::Device::Cpu)),risk_weights:Tensor::ones([2],(Kind::Double,tch::Device::Cpu)),base_risk:Tensor::zeros([2],(Kind::Double,tch::Device::Cpu)),grad_mu:Tensor::zeros([2],(Kind::Double,tch::Device::Cpu)),grad_eta:Tensor::zeros([2],(Kind::Double,tch::Device::Cpu))}],mass:m,weighted_x:Tensor::zeros([96,2],(Kind::Double,tch::Device::Cpu)),weighted_e:z.copy(),weighted_xe:Tensor::zeros([96,2],(Kind::Double,tch::Device::Cpu)),weighted_x2:z.copy(),weighted_grid:z.copy(),weighted_grid2:z.copy(),distinct:vec![0;96],raw_reconstruction_error:0.};
  let dw=Tensor::zeros([96,1],(Kind::Double,tch::Device::Cpu));let _=dw.get(0).fill_(1.);
  let (c,h,mean,center)=physical_directional_curvature(&e,&dw,&z).unwrap();
  assert_eq!((c,h,mean,center),(2.,20.,16.,4.));
  let eta=-1.4826599;let(s,p)=raw_noise_scale(eta);let analytic=2.*c*(p*p+s*p*(1.-p));
  let f=|z:f64|c*raw_noise_scale(z).0.powi(2);let eps=1e-4;let fd=(f(eta+eps)-2.*f(eta)+f(eta-eps))/(eps*eps);
  assert!((analytic-fd).abs()<1e-6);
 }
}