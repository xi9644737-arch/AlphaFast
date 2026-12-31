//! One event clock, one native relationship field, one physical port. The runtime
//! does not own a language model or a second trainable world state.
use std::collections::{BTreeMap, BTreeSet};
use tch::{Kind, Tensor};
use crate::field::{Control, Drive, Forecast, Intent, Model};
use crate::physical::{Measurement, PhysicalBlock, PhysicalCodec, PhysicalPacket, RawSource, SourceFormat, Utf8Port};
use crate::learn::{DecisionCredit, OutcomeReceipt, LossGroup, VerifiedLoss, UpdateReport, verified_step, causal_score_loss};
use crate::checkpoint::{OptimizerState,RuntimeState,RuntimeClocks,SentState};
use serde::{Serialize,Deserialize};
use sha2::{Digest,Sha256};

pub type Id = u64;
pub type R<T> = Result<T, String>;
const DEVICE_PAIRS: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Clocks {
    /// Monotone actual environment/device timestamp; no lookahead.
    pub external: f64,
    /// Completed native internal computation, independent of wire positions.
    pub internal: f64,
    /// Actual sensor integration, independent of internal computation.
    pub eye: f64,
    /// Acknowledged output pair count and accumulated actual transmission time.
    pub output_pairs: u64,
    pub output_time: f64,
}
impl Default for Clocks {
    fn default() -> Self { Self { external:0., internal:0., eye:0., output_pairs:0, output_time:0. } }
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum EventKind {
    SessionBegin,
    Available { source:Id, pairs:usize, cause:Option<Id> },
    SourceRetired { source:Id },
    DemonstrationAvailable { source:Id, action:Id, original_source:Id, aligned_for_learning:bool },
    ObserveRequested { decision:Id, source:Id, center:usize, radius:usize, precision:f64, duration:f64 },
    Measured { decision:Id, source:Id, pairs:Vec<usize>, cost:f64, duration:f64, persisted:bool, phase:Vec<f64>, received_norm:f64, samples:usize, precision:f64, terminal_boundary:Option<u64> },
    Think { decision:Id, duration:f64, persisted:bool },
    IntentComputed { duration:f64 },
    Wait { decision:Id, source:Option<Id> },
    Proposed { action:Id, nbits:usize, pairs:usize, ended:bool, natural_risk:f64, action_risk:f64 },
    NoIntervention { action:Id },
    BehaviorDensity { decision:Id, logp:f64 },
    ObservationChoice { source:Id, mode:usize, age:f64, relation:f64, center:usize, radius:usize, precision:f64, duration:f64, sampled:bool, raw_latents:Vec<f64> },
    AutonomousTerminal { action:Id, decision:Id },
    Revision { discarded:Id },
    Committed { action:Id, nbits:usize, pairs:usize, version:u64 },
    OutputPolled { ticket:Id, action:Id, pairs:usize },
    Sent { ticket:Id, action:Id, offset:usize, pairs:usize, duration:f64, complete:bool },
    Persisted { decision:Id, action:Id, write:bool },
    PortResult { action:Id, valid:bool, stream_end:bool },
    PortClosed { valid:bool },
    Interrupted { action:Option<Id>, reason:String },
    Outcome { action:Id, loss:f64 },
    TaskResolved { final_action:Id, actual_ids:Vec<Id> },
    Learning { accepted:bool, epoch:u64 },
    Fault { context:String, reason:String },
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Event { pub seq:u64, pub clock:Clocks, pub epoch:u64, pub kind:EventKind }

/// No packet/values exposed through this metadata. The model sees source extent,
/// previous actual coverage and cost, never the not-yet-acquired waveform.
#[derive(Debug, Clone)]
pub struct Available { pub id:Id, pub pairs:usize, pub arrival:f64, pub cause:Option<Id>, pub covered:usize, pub cost:f64, pub age:f64, pub relation:f64 }
struct Source { packet:PhysicalPacket, arrival:f64, cause:Option<Id>, forecast_cause:Option<Id>, demonstration:Option<Id>, visited:BTreeSet<usize>, cost:f64, raw:Option<RawSource>, pair_offset:u64, epoch:u64 }
struct Looking { id:Id, source:Id, control:Control, start:f64, ready:f64, prediction:Tensor, prediction_seq:u64, prediction_epoch:u64, originating_forecast:Option<(Id,u64,Tensor)> }
struct Proposed { action:Id, block:PhysicalBlock, codec:PhysicalCodec, ended:bool }
struct Committed { proposal:Proposed, acknowledged:usize, actual_fragments:Vec<Tensor> }
struct Flight { ticket:Id, action:Id, offset:usize, count:usize, issued:f64 }

/// The only value that an output device receives. Returning this object is not
/// execution; only acknowledging an actual prefix makes it irreversible.
pub struct Emission { pub ticket:Id, pub action:Id, pub pair_offset:u64, pub block_offset:usize, pub carrier:Tensor, pub version:u64 }
/// Actual sent waveform snapshot; accessors always return detached copies.
struct Sent { action:Id, offset:u64, version:u64, carrier:Tensor }
pub struct SentView { pub action:Id, pub offset:u64, pub version:u64, pub carrier:Tensor }
pub struct PortDelivery { pub action:Id, pub accepted:usize, pub complete:bool, pub text:String, pub valid:Option<bool>, pub stream_end:bool, pub state_fault:Option<String> }

/// Forecasts are registered at proposal time, before physical output or future
/// external feedback. Scratch natural/acted states are never the actual state.
pub struct Prediction {
    pub action:Id, pub seq:u64, pub epoch:u64,
    pub world:Tensor, pub goal:Tensor, pub participant:Tensor,
    pub natural_risk:Tensor, pub action_risk:Tensor, pub external:Tensor, pub selected_external:Tensor, pub intervenes:bool, pub forecast_state:Tensor, pub motor_intent:Tensor, pub drive_slots:usize, pub drive_pair_offset:u64,
}
struct Actual { first_seq:u64, last_seq:u64, credit_end:usize, nonintervention:bool, complete:bool, ended:bool, interrupted:bool }
pub struct ActualOutcome { pub action:Id, pub event_seq:u64, pub loss:f64, pub credit_receipts:Vec<OutcomeReceipt>, pub prediction_receipt:OutcomeReceipt, pub epoch:u64, pub baseline:Option<f64>, pub observed:Option<Tensor>, pub matched_complete_prediction:bool }
/// The physical target really acquired is preserved with the prediction made
/// at request time and the actual resulting message/field prediction. Nothing
/// in this struct can stand in for an unobserved part of the source.
pub struct ObservationTrace {
    pub decision:Id, pub source:Id, pub prediction_seq:u64, pub measured_seq:u64, pub epoch:u64, pub prediction_epoch:u64,
    pub predicted:Tensor, pub actual:Tensor, pub valid:Tensor, pub received:Tensor, pub post_prediction:Tensor, pub originating_forecast:Option<(Id,u64,Tensor)>,
}

/// Fixed actual historical trajectory. Physical controls retain the raw sampled
/// latents, physical measurement targets retain actual selected signals, and
/// every persistent choice is replayed as it really happened.
struct ObservationPolicy { source:Id, available:Vec<Available>, control:Control, source_sampled:bool }
enum WorkPolicy { Explicit, NativeThought{sampled:bool}, Observation(ObservationPolicy) }
enum ReplayOp {
    EpochBoundary{working:Tensor,persistent:Tensor},
    Terminal{decision:Id,sampled:bool,done:bool},
    SensorRequest{decision:Id,policy:Option<ObservationPolicy>,control:Control,source_len:usize,pair_offset:u64,cause:Option<Id>},
    SensorComplete{epoch:u64,decision:Id,write_id:Id,measurement:Measurement,source_len:usize,control:Control,pair_offset:u64,write:bool,sampled:bool,presentation:Option<Presentation>,demonstration:Option<Id>},
    Think{decision:Id,duration:f64,origin:WorkPolicy,write:bool,sampled:bool},
    ObservationWait{decision:Id,policy:ObservationPolicy},
    ThoughtWait{decision:Id,duration:f64,sampled:bool},
    Intent{decision:Id,duration:f64,write:bool,sampled:bool},
    Proposal{action:Id,drive:Drive,elapsed:f64,intervenes:bool,sampled:bool},
    ActualOutput{decision:Id,frame:Tensor,elapsed:f64,write:bool,sampled:bool},
}
struct Presentation { raw:RawSource,pair_offset:u64,center:usize,radius:usize,precision:f64 }
struct ReplayPrediction { risk:Tensor, external:Tensor, forecast_state:Tensor, motor_intent:Tensor, drive_slots:usize, drive_pair_offset:u64 }
struct ReplayMeasure { epoch:u64, decision:Id, predicted:Option<Tensor>, actual:Tensor, valid:Tensor, post_prediction:Tensor, originating_forecast:Option<Tensor>, demo_projection:Option<Tensor>, boundary_loss:Option<Tensor>, quantization_bound:f64 }
pub struct FixedReplay { pub working:Tensor,pub persistent:Tensor, credits:BTreeMap<Id,Tensor>, sampled:BTreeSet<Id>, predictions:BTreeMap<Id,ReplayPrediction>, measurements:Vec<ReplayMeasure> }
fn snapshot_measurement(m:&Measurement)->Measurement {Measurement{mean:snapshot(&m.mean),ordered_moment:snapshot(&m.ordered_moment),position:snapshot(&m.position),region:m.region.clone(),channel_valid:snapshot(&m.channel_valid),sample_cost:m.sample_cost,duration:m.duration,quantization_bound:m.quantization_bound,phase:m.phase.as_ref().map(snapshot),samples:m.samples,precision:m.precision,terminal_boundary:m.terminal_boundary}}
fn physical_error(pred:&Tensor,actual:&Tensor,mask:&Tensor)->R<Tensor>{
    if pred.size()!=actual.size()||mask.size()!=actual.size()||mask.any().int64_value(&[])==0{return Err("no real matching physical measurement coordinates".into());}
    let m=mask.to_kind(pred.kind());Ok(((pred-actual.detach()).square()*&m).sum(pred.kind())/m.sum(pred.kind()))
}
fn mean_losses(xs:Vec<Tensor>)->Option<Tensor>{if xs.is_empty(){None}else{let kind=xs[0].kind();Some(Tensor::stack(&xs,0).mean(kind))}}
pub struct Session {
    pub model:Model,
    working:Tensor, persistent:Tensor,
    pub clocks:Clocks,
    sources:BTreeMap<Id,Source>,
    looking:Option<Looking>,
    proposal:Option<Proposed>, committed:Option<Committed>, flight:Option<Flight>,
    sent:Vec<Sent>, port:Utf8Port,
    actuals:BTreeMap<Id,Actual>,
    predictions:BTreeMap<Id,Prediction>,
    credits:Vec<DecisionCredit>,
    /// Epoch index of each credit. Old graphs remain audit metadata only; after
    /// a real optimizer update new losses must be built from fresh causal replay.
    credit_epoch:Vec<u64>,
    outcomes:Vec<ActualOutcome>,
    measurements:Vec<ObservationTrace>,
    learned_outcomes:BTreeSet<usize>,
    events:Vec<Event>,
    next_id:Id, epoch:u64, next_input_pair:u64,
    event_base:u64, history_sha256:String, closed_actual_ids:BTreeSet<Id>, port_open:bool,
    terminal:Option<Id>,trial_start:Option<(u64,Option<f64>)>,
    replay_initial_working:Tensor, replay_initial_persistent:Tensor, replay_ops:Vec<ReplayOp>,
}

fn scalar(t:&Tensor)->R<f64> {
    if t.numel()!=1 { return Err("expected scalar physical control".into()); }
    let v=t.double_value(&[]);
    if !v.is_finite() { return Err("nonfinite control scalar".into()); }
    Ok(v)
}
fn snapshot(t:&Tensor)->Tensor { t.detach().copy() }
fn state_ok(t:&Tensor)->bool { t.size()==[1,480,2,2,2] && t.isfinite().all().int64_value(&[])!=0 }
fn finite_time(t:f64)->bool { t.is_finite() && t>=0. }
fn physical_len(nbits:usize,m:usize)->R<usize> {
    if m==0 { return Err("invalid physical grouping".into()); }
    let d=m.checked_mul(2).ok_or("physical grouping overflow")?;
    Ok(nbits.checked_add(d-1).ok_or("physical bit extent overflow")?/d)
}

fn replay_policy(model:&Model,h:&Tensor,p:&ObservationPolicy)->R<Tensor>{
    let selected=p.available.iter().find(|x|x.id==p.source).ok_or("actual source metadata missing")?;
    let n=selected.pairs;let mut lp=model.observation_logp_at_context(h,n,selected.covered as f64/n as f64,selected.cost,selected.age,selected.relation,&p.control)?;
    if p.source_sampled {
        let mut ids=Vec::new();let mut logits=Vec::new();
        for v in &p.available {
            if v.pairs==0{continue;} let c=model.observation_control_at(h,v.pairs,v.covered as f64/v.pairs as f64,v.cost,v.age,v.relation,false)?;
            let raw=c.mode_logits.flatten(0,-1);ids.push(v.id);logits.push(raw.get(0)-raw.get(2));
        }
        let i=ids.iter().position(|x|*x==p.source).ok_or("actual sampled source missing")?;
        lp=lp+Tensor::stack(&logits,0).log_softmax(0,Kind::Float).get(i as i64);
    }Ok(lp)
}
fn zero_lp(h:&Tensor)->Tensor{h.sum(h.kind())*0.}
/// Query the prior physical intention's direct continuous motor field at only
/// the later actually observed demonstration coordinates. The demonstration
/// is not a next-character label; the actual quantization interval is respected
/// without pretending that a hard device round has a smooth derivative.
fn acquired_query_slots(p:&ReplayPrediction,m:&Measurement,pair_offset:u64)->Option<usize>{
    if p.drive_pair_offset!=pair_offset{return None;}
    let last=*m.region.iter().max()?;
    let pairs=(pair_offset as usize%DEVICE_PAIRS).checked_add(last)?.checked_add(1)?;
    let slots=pairs.checked_add(DEVICE_PAIRS-1)?/DEVICE_PAIRS;
    let slots=slots.max(p.drive_slots);
    if slots>4096{None}else{Some(slots)}
}
fn project_demonstration(model:&Model,p:&ReplayPrediction,m:&Measurement,control:&Control,source_len:usize,pair_offset:u64)->R<Option<Tensor>>{
    // Query the same brain motor field at actual acquired teacher coordinates.
    // This does not enlarge the former actual drive or its policy likelihood.
    let Some(slots)=acquired_query_slots(p,m,pair_offset)else{return Ok(None)};
    let first=2*(pair_offset as usize%DEVICE_PAIRS);let capacity=slots*48-first;
    let z=model.motor_signal(&p.motor_intent,slots,pair_offset as usize/DEVICE_PAIRS)?.squeeze_dim(0);
    let predicted=z.narrow(1,48,48).flatten(0,-1).narrow(0,first as i64,capacity as i64).tanh();
    let n=(source_len*2).min(capacity);
    let active=predicted.narrow(0,0,n as i64);
    // Any padded pairs are outside the genuinely measured region by the check
    // above. Their values cannot affect the actual selected measurement.
    let pad=Tensor::zeros([(source_len*2-n) as i64],(active.kind(),active.device()));
    let carrier=Tensor::cat(&[active,pad],0).reshape([source_len as i64,2]);
    let codec=model.codec()?;
    let packet=PhysicalPacket::new(PhysicalBlock::new(carrier,SourceFormat::Bits,source_len*2*codec.m,pair_offset,codec.version)?)?;
    let reading=packet.acquire(control.center,control.radius,0.,m.phase.as_ref(),m.duration)?;
    Ok(Some(reading.mean))
}
fn replay_history(model:&Model,initial:&Tensor,persistent_initial:&Tensor,ops:&[ReplayOp],represent_actual_sources:bool)->R<FixedReplay>{
    let mut working=initial.shallow_clone();let mut persistent=persistent_initial.shallow_clone();
    let mut credits=BTreeMap::new();let mut sampled_ids=BTreeSet::new();let mut predictions:BTreeMap<Id,ReplayPrediction>=BTreeMap::new();let mut measures=Vec::new();let mut sensor_prior=BTreeMap::new();
    let mut last_intent:Option<(Tensor,Intent)>=None;
    for op in ops {
        match op {
            ReplayOp::EpochBoundary{working:w,persistent:p}=>{working=w.shallow_clone();persistent=p.shallow_clone();last_intent=None;}
            ReplayOp::Terminal{decision,sampled,done}=>{credits.insert(*decision,if *sampled{model.terminal_logp_at(&working,*done)}else{zero_lp(&working)});if *sampled{sampled_ids.insert(*decision);}}
            ReplayOp::SensorRequest{decision,policy,control,source_len,pair_offset,cause}=>{
                let prior=model.predict_measurement(&working,control,*source_len,*pair_offset)?;
                let earlier=if let Some(id)=cause {if let Some(pred)=predictions.get(id){Some(model.predict_measurement(&pred.forecast_state,control,*source_len,*pair_offset)?)}else{None}}else{None};
                sensor_prior.insert(*decision,(prior,earlier));let lp=match policy{Some(p)=>{if p.source_sampled||p.control.latent.is_some(){sampled_ids.insert(*decision);}replay_policy(model,&working,p)?},None=>zero_lp(&working)};credits.insert(*decision,lp);
            }
            ReplayOp::SensorComplete{epoch,decision,write_id,measurement,source_len,control,pair_offset,write,sampled,presentation,demonstration}=>{
                // Historical fixed replay uses the exact actual measurement.
                // Representation verification may re-present the same actually
                // available raw source through the candidate physical codec,
                // with the same recorded region/phase/time. No unselected read.
                let represented;
                let m=if represent_actual_sources {
                    if let Some(p)=presentation {
                        let packet=PhysicalPacket::new(model.codec()?.encode(&p.raw,p.pair_offset)?)?;
                        if packet.pair_count()!=*source_len{return Err("candidate physical extent changed actual recorded control".into());}
                        represented=packet.acquire(p.center,p.radius,p.precision,measurement.phase.as_ref(),measurement.duration)?;
                        &represented
                    }else{measurement}
                }else{measurement};
                let update=model.observation_replay(&working,&persistent,m,*source_len,*write)?;
                working=update.working;persistent=update.persistent;
                let lp=if *sampled{model.commit_logp_at(&working,&update.message,*write)}else{zero_lp(&working)};
                credits.insert(*write_id,lp);if *sampled{sampled_ids.insert(*write_id);}
                let (prior,earlier)=sensor_prior.remove(decision).map(|(p,e)|(Some(p),e)).unwrap_or((None,None));
                let demo_projection=if let Some(action)=demonstration {if let Some(p)=predictions.get(action){project_demonstration(model,p,m,control,*source_len,*pair_offset)?}else{None}}else{None};
                let boundary_loss=if let (Some(action),Some(edge))=(demonstration,measurement.terminal_boundary) {
                    if let Some(p)=predictions.get(action) {
                        let k=edge.nbits/8;
                        let m=model.codec()?.m;
                        let slots=acquired_query_slots(p,measurement,*pair_offset).unwrap_or(0);
                        let cap=slots.saturating_mul(48).saturating_sub(2*(p.drive_pair_offset as usize%DEVICE_PAIRS));
                        let mut observed=Vec::new();
                        if slots>0&&edge.nbits%8==0&&p.drive_pair_offset==*pair_offset {
                            for i in 1..=k.min(cap*m/8) {
                                let pair=(8*i+2*m-1)/(2*m)-1;
                                if 2*(pair+1)<=cap&&measurement.region.contains(&pair){observed.push((i,i<k));}
                            }
                        }
                        if observed.is_empty(){None}else{Some(model.demonstrated_boundary_loss(&p.motor_intent,slots,*pair_offset as usize,&observed)?)}
                    }else{None}
                }else{None};
                measures.push(ReplayMeasure{epoch:*epoch,decision:*decision,predicted:prior,actual:m.mean.detach(),valid:m.channel_valid.any_dim(1,false),post_prediction:model.predict_measurement(&working,control,*source_len,*pair_offset)?,originating_forecast:earlier,demo_projection,boundary_loss,quantization_bound:m.quantization_bound});
            }
            ReplayOp::Think{decision,duration,origin,write,sampled}=>{
                let lp=match origin {WorkPolicy::Explicit=>zero_lp(&working),WorkPolicy::NativeThought{sampled:true}=>model.thought_logp_at(&working,true,*duration),WorkPolicy::NativeThought{sampled:false}=>zero_lp(&working),WorkPolicy::Observation(p)=>replay_policy(model,&working,p)?};
                let next=model.think(&working,*duration)?;let msg=Tensor::zeros([1,48],(next.kind(),next.device()));
                let lp=lp+if *sampled{model.commit_logp_at(&next,&msg,*write)}else{zero_lp(&next)};
                persistent=model.commit_replay(&next,&persistent,*write);working=next;credits.insert(*decision,lp);
                if *sampled||matches!(origin,WorkPolicy::NativeThought{sampled:true})||matches!(origin,WorkPolicy::Observation(p) if p.source_sampled||p.control.latent.is_some()){sampled_ids.insert(*decision);}
            }
            ReplayOp::ObservationWait{decision,policy}=>{credits.insert(*decision,replay_policy(model,&working,policy)?);if policy.source_sampled||policy.control.latent.is_some(){sampled_ids.insert(*decision);}}
            ReplayOp::ThoughtWait{decision,duration,sampled}=>{credits.insert(*decision,if *sampled{model.thought_logp_at(&working,false,*duration)}else{zero_lp(&working)});if *sampled{sampled_ids.insert(*decision);}}
            ReplayOp::Intent{decision,duration,write,sampled}=>{
                let before=working.shallow_clone();let intent=model.intent_at(&working,*duration)?;
                let msg=Tensor::zeros([1,48],(working.kind(),working.device()));working=intent.state.shallow_clone();
                credits.insert(*decision,if *sampled{model.commit_logp_at(&working,&msg,*write)}else{zero_lp(&working)});if *sampled{sampled_ids.insert(*decision);}
                persistent=model.commit_replay(&working,&persistent,*write);last_intent=Some((before,intent));
            }
            ReplayOp::Proposal{action,drive,elapsed,intervenes,sampled}=>{
                let (before,intent)=last_intent.take().ok_or("actual proposal missing actual prelinguistic calculation")?;
                let f=model.forecast_action(&before,&intent,drive,*elapsed)?;
                let score=(&f.natural_risk-&f.action_risk).reshape([]);
                let lp=if *sampled{model.drive_logp_at(&intent.state,drive,drive.slots)?+if *intervenes{score.log_sigmoid()}else{(-&score).log_sigmoid()}}else{zero_lp(&working)};
                credits.insert(*action,lp);if *sampled{sampled_ids.insert(*action);}
                let risk=if *intervenes{f.action_risk}else{f.natural_risk};let external=if *intervenes{f.external_prediction}else{intent.world};
                let forecast_state=if *intervenes{f.acted}else{f.natural};
                predictions.insert(*action,ReplayPrediction{risk,external,forecast_state,motor_intent:intent.state,drive_slots:drive.slots,drive_pair_offset:drive.pair_offset as u64});
            }
            ReplayOp::ActualOutput{decision,frame,elapsed,write,sampled}=>{
                let next=model.actuate(&working,frame,*elapsed)?;
                credits.insert(*decision,if *sampled{model.commit_logp_at(&next,frame,*write)}else{zero_lp(&next)});if *sampled{sampled_ids.insert(*decision);}
                persistent=model.commit_replay(&next,&persistent,*write);working=next;
            }
        }
        if !state_ok(&working)||!state_ok(&persistent){return Err("actual history replay left valid native field".into());}
    }
    Ok(FixedReplay{working,persistent,credits,sampled:sampled_ids,predictions,measurements:measures})
}
fn loss_groups(replay:&FixedReplay,outcomes:&[&ActualOutcome],actual_credits:&[DecisionCredit],measured:&[ObservationTrace],epoch:u64)->R<Vec<LossGroup>>{
    let mut before=Vec::new();let mut after=Vec::new();let mut info=Vec::new();let mut risks=Vec::new();let mut external=Vec::new();let mut policy=Vec::new();let mut future_physical=Vec::new();let mut demonstration=Vec::new();let mut boundary=Vec::new();
    // These are actually acquired physical channels only, and the prior
    // comparison is frozen at the real request occurrence. It is not a full
    // external answer nor a fabricated observation of unread content.
    for m in replay.measurements.iter().filter(|m|m.epoch==epoch) {
        let post=physical_error(&m.post_prediction,&m.actual,&m.valid)?;
        if let Some(pred)=m.predicted.as_ref(){
            let pre=physical_error(pred,&m.actual,&m.valid)?;
            if replay.sampled.contains(&m.decision) {
                if let (Some(lp),Some(history))=(replay.credits.get(&m.decision),measured.iter().find(|x|x.decision==m.decision&&x.epoch==epoch&&x.prediction_epoch==epoch)){
                    // The actual information reward is a fixed received fact
                    // for this policy sample, not a tunable candidate baseline.
                    let measured_pre=physical_error(&history.predicted,&history.actual,&history.valid)?;
                    let measured_post=physical_error(&history.post_prediction,&history.actual,&history.valid)?;
                    let real_gain=(measured_pre-measured_post).detach().double_value(&[]);
                    info.push(lp*(-real_gain));
                }
            }
            before.push(pre);
        }
        if let Some(origin)=m.originating_forecast.as_ref(){future_physical.push(physical_error(origin,&m.actual,&m.valid)?);}
        if let Some(loss)=m.boundary_loss.as_ref(){boundary.push(loss.shallow_clone());}
        if let Some(pred)=m.demo_projection.as_ref(){
            let mask=m.valid.to_kind(pred.kind());let err=((pred-&m.actual).abs()-m.quantization_bound).clamp_min(0.).square();
            demonstration.push((err*&mask).sum(pred.kind())/mask.sum(pred.kind()));
        }
        after.push(post);
    }
    for o in outcomes {
        if let Some(p)=replay.predictions.get(&o.action){
            if o.matched_complete_prediction {
                if (0. ..=1.).contains(&o.loss){risks.push((&p.risk-o.loss).square().mean(p.risk.kind()));}
                if let Some(target)=o.observed.as_ref(){
                    if target.size()!=p.external.size(){return Err("actual result coordinate does not match prior external prediction".into());}
                    external.push((&p.external-target.to_device(p.external.device()).to_kind(p.external.kind())).square().mean(p.external.kind()));
                }
            }
        }
        let mut trial_policy=Vec::new();
        for receipt in &o.credit_receipts {
            if let Some(lp)=replay.credits.get(&receipt.decision_id).filter(|_|replay.sampled.contains(&receipt.decision_id)){
                let original=actual_credits.iter().find(|c|c.decision_id==receipt.decision_id).ok_or("actual control credit missing")?;
                let credit=DecisionCredit{decision_id:original.decision_id,event_seq:original.event_seq,log_prob:lp.shallow_clone()};
                if let Some(b)=o.baseline.filter(|b|o.epoch==epoch&&(o.loss-b).abs()>1e-12){trial_policy.push(causal_score_loss(&credit,receipt,b)?);}
            }
        }
        if !trial_policy.is_empty(){policy.push(Tensor::stack(&trial_policy,0).sum(Kind::Float));}
    }
    let mut groups=Vec::new();
    for (name,terms) in [("actual_prior_measurement",before),("actual_condition_measurement",after),("actual_information_credit",info),("actual_action_risk",risks),("actual_world_prediction",external),("actual_future_physical_feedback",future_physical),("actual_demonstrated_physical_drive",demonstration),("actual_demonstrated_boundary",boundary),("actual_task_credit",policy)] {
        if let Some(loss)=mean_losses(terms){groups.push(LossGroup{name:name.into(),loss});}
    }
    if groups.is_empty(){return Err("no matching real current-epoch prediction/decision/measurement objectives".into());}
    Ok(groups)
}
impl Session {
    pub fn new(model:Model,working:Tensor,persistent:Option<Tensor>)->R<Self> {
        let persistent=persistent.unwrap_or_else(||working.shallow_clone());
        if !state_ok(&working)||!state_ok(&persistent)||working.device()!=persistent.device()||working.kind()!=persistent.kind(){return Err("invalid native relationship session state".into());}
        let replay_initial_working=snapshot(&working);let replay_initial_persistent=snapshot(&persistent);
        let mut s=Self{model,working,persistent,clocks:Clocks::default(),sources:BTreeMap::new(),looking:None,proposal:None,committed:None,flight:None,sent:Vec::new(),port:Utf8Port::new(),actuals:BTreeMap::new(),predictions:BTreeMap::new(),credits:Vec::new(),credit_epoch:Vec::new(),outcomes:Vec::new(),measurements:Vec::new(),learned_outcomes:BTreeSet::new(),events:Vec::new(),next_id:1,epoch:0,next_input_pair:0,event_base:0,history_sha256:format!("{:x}",Sha256::digest([])),closed_actual_ids:BTreeSet::new(),port_open:false,terminal:None,trial_start:None,replay_initial_working,replay_initial_persistent,replay_ops:Vec::new()};
        s.record(EventKind::SessionBegin); Ok(s)
    }
    fn id(&mut self)->R<Id> { let id=self.next_id;self.next_id=self.next_id.checked_add(1).ok_or("runtime id exhausted")?;Ok(id) }
    fn record(&mut self,kind:EventKind)->u64 { let seq=self.event_base+self.events.len() as u64;let event=Event{seq,clock:self.clocks,epoch:self.epoch,kind};let mut digest=Sha256::new();digest.update(self.history_sha256.as_bytes());digest.update(serde_json::to_vec(&event).expect("finite event metadata"));self.history_sha256=format!("{:x}",digest.finalize());self.events.push(event);seq }
    fn time(&mut self,t:f64)->R<()> {
        if !finite_time(t)||t<self.clocks.external {return Err("external event must be monotone actual time".into());}
        self.clocks.external=t;Ok(())
    }
    fn credit(&mut self,id:Id,seq:u64,logp:Tensor) { let value=logp.detach().double_value(&[]);if value.is_finite(){self.record(EventKind::BehaviorDensity{decision:id,logp:value});}else{self.record(EventKind::Fault{context:"actual behavior density".into(),reason:"nonfinite log probability".into()});}self.credits.push(DecisionCredit{decision_id:id,event_seq:seq,log_prob:logp});self.credit_epoch.push(self.epoch); }
    pub fn working(&self)->&Tensor { &self.working }
    pub fn persistent(&self)->&Tensor { &self.persistent }
    pub fn events(&self)->&[Event] { &self.events }
    pub fn predictions(&self)->&BTreeMap<Id,Prediction> { &self.predictions }
    pub fn outcomes(&self)->&[ActualOutcome] {&self.outcomes}
    pub fn measurements(&self)->&[ObservationTrace] {&self.measurements}
    pub fn current_credits(&self)->impl Iterator<Item=&DecisionCredit> { self.credits.iter().zip(&self.credit_epoch).filter_map(move |(c,&e)|if e==self.epoch{Some(c)}else{None}) }
    pub fn epoch(&self)->u64 { self.epoch }
    pub fn available(&self)->Vec<Available> { self.sources.iter().map(|(&id,s)|Available{id,pairs:s.packet.pair_count(),arrival:s.arrival,cause:s.cause,covered:s.visited.len(),cost:s.cost,age:(self.clocks.external-s.arrival).max(0.),relation:if s.cause.is_some(){1.}else{0.}}).collect() }
    /// The external task opportunity starts with the next actual event. Its
    /// baseline is fixed before any of its sampled choices. Old feedback
    /// remains physically available; this does not reset H or eye state.
    pub fn begin_task(&mut self,time:f64)->R<()> {
        self.time(time)?;
        if self.terminal.is_some()||self.wire_open()||self.proposal.is_some(){return Err("previous actual task not yet closed".into());}
        let baseline=if self.outcomes.is_empty(){None}else{Some(self.outcomes.iter().map(|o|o.loss).sum::<f64>()/self.outcomes.len() as f64)};
        self.trial_start=Some((self.event_base+self.events.len() as u64,baseline));Ok(())
    }
    pub fn terminal_action(&self)->Option<Id>{self.terminal}
    pub fn pending_action(&self)->Option<Id> { self.proposal.as_ref().map(|p|p.action) }
    pub fn committed_action(&self)->Option<Id> { self.committed.as_ref().map(|p|p.proposal.action) }
    pub fn look_pending(&self)->Option<Id> { self.looking.as_ref().map(|p|p.id) }
    pub fn sent(&self)->Vec<SentView> { self.sent.iter().map(|x|SentView{action:x.action,offset:x.offset,version:x.version,carrier:snapshot(&x.carrier)}).collect() }

    /// External data is made physically available, without updating H. A new
    /// source can arrive during sensing, thought, or an outstanding emission.
    pub fn publish_available(&mut self,source:&RawSource,time:f64,cause:Option<Id>)->R<Id> {
        if let Some(a)=cause { if !self.actuals.contains_key(&a)&&!self.closed_actual_ids.contains(&a) {return Err("feedback must refer to an actual sent action or actual abstention".into());} }
        self.time(time)?;
        let codec=self.model.codec()?;
        let pair_offset=self.next_input_pair;let block=codec.encode(source,pair_offset)?;
        let pairs=block.pair_count();
        let packet=PhysicalPacket::new_ended(block)?;
        self.next_input_pair=self.next_input_pair.checked_add(pairs as u64).ok_or("input position overflow")?;
        let id=self.id()?;
        // A full predicted block is valid for a later real complete-block
        // response, not for feedback caused by only its partially sent prefix.
        let forecast_cause=cause.filter(|id|self.actuals.get(id).is_some_and(|a|a.complete&&!a.interrupted));
        self.sources.insert(id,Source{packet,arrival:time,cause,forecast_cause,demonstration:None,visited:BTreeSet::new(),cost:0.,raw:Some(source.clone()),pair_offset,epoch:self.epoch});
        let seq=self.record(EventKind::Available{source:id,pairs,cause});
        if cause.is_none()&&self.trial_start.is_none(){self.trial_start=Some((seq,if self.outcomes.is_empty(){None}else{Some(self.outcomes.iter().map(|o|o.loss).sum::<f64>()/self.outcomes.len() as f64)}));}
        Ok(id)
    }
    /// For a real external physical device already using the declared codec,
    /// the source is the immutable received physical block, not decoded text.
    pub fn publish_physical(&mut self,block:PhysicalBlock,time:f64,cause:Option<Id>)->R<Id> {
        if let Some(a)=cause {if !self.actuals.contains_key(&a)&&!self.closed_actual_ids.contains(&a){return Err("feedback action has not happened".into());}}
        self.time(time)?;let pairs=block.pair_count();let pair_offset=block.pair_offset;
        let packet=PhysicalPacket::new(block)?;let id=self.id()?;
        let forecast_cause=cause.filter(|id|self.actuals.get(id).is_some_and(|a|a.complete&&!a.interrupted));
        self.sources.insert(id,Source{packet,arrival:time,cause,forecast_cause,demonstration:None,visited:BTreeSet::new(),cost:0.,raw:None,pair_offset,epoch:self.epoch});
        let seq=self.record(EventKind::Available{source:id,pairs,cause});
        if cause.is_none()&&self.trial_start.is_none(){self.trial_start=Some((seq,if self.outcomes.is_empty(){None}else{Some(self.outcomes.iter().map(|o|o.loss).sum::<f64>()/self.outcomes.len() as f64)}));}
        Ok(id)
    }
    pub fn arrive_feedback(&mut self,action:Id,source:&RawSource,time:f64)->R<Id> { self.publish_available(source,time,Some(action)) }
    /// A genuine externally supplied example after an independent attempt and
    /// its real reported outcome. It is simply a real available physical source.
    /// Direct carrier teaching is enabled only when the original task source
    /// was actually acquired before that action; still requires later actual
    /// selected demonstration measurements. No hidden expected text enters H.
    pub fn publish_demonstration(&mut self,action:Id,original_source:Id,example:&RawSource,time:f64)->R<Id>{
        if !self.actuals.contains_key(&action)||!self.outcomes.iter().any(|x|x.action==action){return Err("demonstration requires independent actual attempt and real outcome first".into());}
        let pred=self.predictions.get(&action).ok_or("missing actual prior physical intent")?;
        let eligible=self.measurements.iter().any(|m|m.source==original_source&&m.measured_seq<pred.seq&&m.valid.any().int64_value(&[])!=0);
        let pair_offset=pred.drive_pair_offset;
        self.time(time)?;let codec=self.model.codec()?;
        // This actual teacher physical device presents the example aligned to
        // the actual preceding output coordinate space. It uses exactly the
        // same reversible transform and same sensor, not a semantic label.
        let block=codec.encode(example,pair_offset)?;let pairs=block.pair_count();
        let packet=PhysicalPacket::new_ended(block)?;let id=self.id()?;
        self.sources.insert(id,Source{packet,arrival:time,cause:Some(action),forecast_cause:None,demonstration:if eligible{Some(action)}else{None},visited:BTreeSet::new(),cost:0.,raw:Some(example.clone()),pair_offset,epoch:self.epoch});
        self.record(EventKind::Available{source:id,pairs,cause:Some(action)});
        self.record(EventKind::DemonstrationAvailable{source:id,action,original_source,aligned_for_learning:eligible});Ok(id)
    }
    /// The real environment can withdraw a source only when it is no longer
    /// available. The model is not secretly allowed to recover retired data.
    pub fn retire_source(&mut self,source:Id,time:f64)->R<()> {
        self.time(time)?;if self.looking.as_ref().is_some_and(|l|l.source==source){return Err("cannot withdraw a sensor request without explicit cancellation".into());}
        self.sources.remove(&source).ok_or("source is not physically available")?;self.record(EventKind::SourceRetired{source});Ok(())
    }

    /// Learned source selection based only on public physical availability.
    /// Deterministic scoring evaluates current LOOK vs wait; stochastic training
    /// samples the actual source choice and records the actual log conditional.
    fn select_source(&self,sample:bool)->R<Option<(Id,Tensor)>> {
        let mut ids=Vec::new();let mut scores=Vec::new();
        for (&id,s) in &self.sources {
            let len=s.packet.pair_count();if len==0 {continue;}
            let control=self.model.observation_control_at(&self.working,len,s.visited.len() as f64/len as f64,s.cost,(self.clocks.external-s.arrival).max(0.),if s.cause.is_some(){1.}else{0.},false)?;
            let mode=control.mode_logits.flatten(0,-1);
            if mode.numel()<3{return Err("native observation mode shape".into());}
            ids.push(id);scores.push(mode.get(0)-mode.get(2));
        }
        if ids.is_empty(){return Ok(None);}
        let logits=Tensor::stack(&scores,0);
        let (i,lp)=if sample {
            let dist=logits.log_softmax(0,Kind::Float);let i=dist.exp().multinomial(1,false).int64_value(&[0]) as usize;
            (i,dist.get(i as i64))
        }else{(logits.argmax(0,false).int64_value(&[]) as usize,logits.get(0)*0.)};
        Ok(Some((ids[i],lp)))
    }

    /// One real autonomous observation decision. This operation does not block
    /// until all observations finish or force expression to wait. Mode 1 means
    /// independent internal work; mode 2 means defer acquisition for now, not
    /// end the conversation or forbid another future observation.
    pub fn choose_observation(&mut self,time:f64,sample:bool)->R<Option<Id>> {self.choose_observation_budget(time,sample,f64::INFINITY)}
    fn choose_observation_budget(&mut self,time:f64,sample:bool,work_budget:f64)->R<Option<Id>> {
        self.time(time)?;
        if self.looking.is_some() {return Err("sensor is busy; thought/output remain independently available".into());}
        let Some((source,source_logp))=self.select_source(sample)? else {return Ok(None)};
        let available=self.available();
        let s=&self.sources[&source];let len=s.packet.pair_count();
        let mut control=self.model.observation_control_at(&self.working,len,s.visited.len() as f64/len as f64,s.cost,(self.clocks.external-s.arrival).max(0.),if s.cause.is_some(){1.}else{0.},sample)?;
        control.logp=&control.logp+source_logp;
        let metadata=available.iter().find(|x|x.id==source).ok_or("actual selected source disappeared")?;
        let mut raw_latents=Vec::new();
        if let Some(l)=&control.latent {
            for t in [&l.extent,&l.resolution,&l.span,&l.phase] {
                raw_latents.extend(Vec::<f64>::try_from(t.detach().to_device(tch::Device::Cpu).to_kind(Kind::Double).flatten(0,-1)).map_err(|e|e.to_string())?);
            }
        }
        self.record(EventKind::ObservationChoice{source,mode:control.mode,age:metadata.age,relation:metadata.relation,center:control.center,radius:control.radius,precision:control.precision,duration:control.duration,sampled:sample,raw_latents});
        let policy=ObservationPolicy{source,available,control:control.snapshot(),source_sampled:sample};
        match control.mode {
            0=>self.start_observation_inner(source,control,time,Some(policy)).map(Some),
            1=>{if control.duration>work_budget {self.record(EventKind::Interrupted{action:None,reason:"chosen internal work exceeds actual resource".into()});Ok(None)}else{self.think_inner(control.duration,control.logp,time,sample,WorkPolicy::Observation(policy)).map(Some)}},
            2=>{let id=self.id()?;let seq=self.record(EventKind::Wait{decision:id,source:Some(source)});self.credit(id,seq,control.logp);self.replay_ops.push(ReplayOp::ObservationWait{decision:id,policy});Ok(None)},
            _=>Err("unknown actual observation mode".into()),
        }
    }
    /// Only for a device's actual chosen physical control (also used by
    /// autonomous choose_observation). Starts a timed physical request, not a
    /// fabricated measurement. No source value is accessed until completion.
    pub fn start_observation(&mut self,source:Id,control:Control,time:f64,_sample:bool)->R<Id> {
        // Explicit physical mechanism fixture; if the caller supplied a real
        // sampled Control, retain the genuine latent density and metadata.
        let policy=if control.latent.is_some(){Some(ObservationPolicy{source,available:self.available(),control:control.snapshot(),source_sampled:false})}else{None};
        self.start_observation_inner(source,control,time,policy)
    }
    fn start_observation_inner(&mut self,source:Id,control:Control,time:f64,policy:Option<ObservationPolicy>)->R<Id> {
        self.time(time)?;
        if self.looking.is_some(){return Err("one physical sensor request already outstanding".into());}
        let s=self.sources.get(&source).ok_or("source not available yet")?;
        let source_len=s.packet.pair_count();let pair_offset=s.pair_offset;let cause=s.forecast_cause;
        if s.arrival>time||control.mode!=0||control.center>=s.packet.pair_count()||!control.duration.is_finite()||control.duration<=0.||!finite_time(control.precision){return Err("invalid actual sensor operation".into());}
        let ready=time+control.duration;if !ready.is_finite(){return Err("sensor time overflow".into());}
        let id=self.id()?;
        let seq=self.record(EventKind::ObserveRequested{decision:id,source,center:control.center,radius:control.radius,precision:control.precision,duration:control.duration});
        let prediction=self.model.predict_measurement(&self.working,&control,source_len,pair_offset)?;
        // The forecast state was computed before the actual originating
        // action. At the later selected measurement we merely query that
        // prior causal forecast on the *actually selected* physical geometry.
        // If its parameter epoch is obsolete, retain archival evidence but do
        // not fabricate a current-epoch prior prediction by reinterpreting it.
        let originating_forecast=if let Some(id)=cause {
            if let Some(p)=self.predictions.get(&id){Some((id,p.seq,self.model.predict_measurement(&p.forecast_state,&control,source_len,pair_offset)?))}else{None}
        }else{None};
        self.credit(id,seq,control.logp.shallow_clone());self.replay_ops.push(ReplayOp::SensorRequest{decision:id,policy,control:control.snapshot(),source_len,pair_offset,cause});
        self.looking=Some(Looking{id,source,control,start:time,ready,prediction,prediction_seq:seq,prediction_epoch:self.epoch,originating_forecast});Ok(id)
    }
    pub fn complete_observation(&mut self,decision:Id,time:f64,sample:bool)->R<Measurement> {
        self.time(time)?;
        let l=self.looking.as_ref().ok_or("no physical observation outstanding")?;
        if l.id!=decision||time<l.ready{return Err("observation completion is not actually due".into());}
        let l=self.looking.take().unwrap();
        let src=self.sources.get_mut(&l.source).ok_or("actual source removed")?;
        let measurement=src.packet.acquire(l.control.center,l.control.radius,l.control.precision,Some(&l.control.phase),l.control.duration)?;
        for p in &measurement.region {src.visited.insert(*p);}src.cost+=measurement.sample_cost;
        self.clocks.eye+=l.control.duration;
        let len=src.packet.pair_count();let pair_offset=src.pair_offset;let demonstration=src.demonstration;
        let presentation=if src.epoch==self.epoch{src.raw.as_ref().map(|raw|Presentation{raw:raw.clone(),pair_offset:src.pair_offset,center:l.control.center,radius:l.control.radius,precision:l.control.precision})}else{None};
        match self.model.observation(&self.working,&self.persistent,&measurement,len,sample){
            Ok(up)=>{
                if !state_ok(&up.working)||!state_ok(&up.persistent){self.record(EventKind::Fault{context:"measurement".into(),reason:"invalid resulting relation state".into()});return Err("measurement update produced invalid state".into());}
                self.working=up.working;self.persistent=up.persistent;
                let seq=self.record(EventKind::Measured{decision,source:l.source,pairs:measurement.region.clone(),cost:measurement.sample_cost,duration:l.control.duration,persisted:up.write,phase:Vec::<f64>::try_from(l.control.phase.detach().to_device(tch::Device::Cpu).to_kind(Kind::Double).flatten(0,-1)).map_err(|e|e.to_string())?,received_norm:up.message.square().sum(Kind::Float).sqrt().double_value(&[]),samples:measurement.samples,precision:measurement.precision,terminal_boundary:measurement.terminal_boundary.map(|x|x.end_pair)});
                // The durable choice was made after the actual measurement and
                // uses its own decision occurrence. It never gates temporary F.
                let write_id=self.id()?;self.credit(write_id,seq,up.logp);self.replay_ops.push(ReplayOp::SensorComplete{epoch:self.epoch,decision,write_id,measurement:snapshot_measurement(&measurement),source_len:len,control:l.control.snapshot(),pair_offset,write:up.write,sampled:sample,presentation,demonstration});
                let post_prediction=self.model.predict_measurement(&self.working,&l.control,len,pair_offset)?;
                let valid=measurement.channel_valid.any_dim(1,false);
                self.measurements.push(ObservationTrace{decision,source:l.source,prediction_seq:l.prediction_seq,measured_seq:seq,epoch:self.epoch,prediction_epoch:l.prediction_epoch,predicted:l.prediction,actual:measurement.mean.detach(),valid,received:up.message,post_prediction,originating_forecast:l.originating_forecast});
            }
            Err(reason)=>{self.record(EventKind::Measured{decision,source:l.source,pairs:measurement.region.clone(),cost:measurement.sample_cost,duration:l.control.duration,persisted:false,phase:vec![],received_norm:0.,samples:measurement.samples,precision:measurement.precision,terminal_boundary:measurement.terminal_boundary.map(|x|x.end_pair)});self.record(EventKind::Fault{context:"actual measurement update".into(),reason:reason.clone()});return Err(reason)}
        }
        Ok(measurement)
    }
    pub fn look_ready_at(&self)->Option<f64> {self.looking.as_ref().map(|l|l.ready)}
    pub fn cancel_observation(&mut self,time:f64,reason:impl Into<String>)->R<()> {self.time(time)?;let l=self.looking.take().ok_or("no physical observation pending")?;self.clocks.eye+=(time-l.start).min(l.control.duration);self.record(EventKind::Interrupted{action:None,reason:reason.into()});Ok(())}

    /// Independent actual native internal work. A caller schedules resources;
    /// the model chooses this duration through thought_control in normal use.
    pub fn think_chosen(&mut self,duration:f64,logp:Tensor,time:f64,sample:bool)->R<Id> {self.think_inner(duration,logp,time,sample,WorkPolicy::Explicit)}
    fn think_inner(&mut self,duration:f64,logp:Tensor,time:f64,sample:bool,origin:WorkPolicy)->R<Id> {
        self.time(time)?;if !finite_time(duration)||duration<=0.{return Err("internal work duration must be positive and finite".into());}
        let id=self.id()?;
        let next=self.model.think(&self.working,duration)?;
        if !state_ok(&next){return Err("native internal calculation produced invalid field".into());}
        let msg=Tensor::zeros([1,48],(next.kind(),next.device()));
        let (persistent,write,write_lp)=self.model.commit(&next,&self.persistent,&msg,sample);
        if !state_ok(&persistent){return Err("invalid native persistent field".into());}
        self.working=next;self.persistent=persistent;self.clocks.internal+=duration;
        let seq=self.record(EventKind::Think{decision:id,duration,persisted:write});self.credit(id,seq,logp+write_lp);self.replay_ops.push(ReplayOp::Think{decision:id,duration,origin,write,sampled:sample});Ok(id)
    }
    pub fn choose_thought(&mut self,time:f64,sample:bool)->R<Option<Id>> {self.choose_thought_budget(time,sample,f64::INFINITY)}
    fn choose_thought_budget(&mut self,time:f64,sample:bool,budget:f64)->R<Option<Id>> {
        self.time(time)?;let (go,duration,lp)=self.model.thought_control(&self.working,sample);
        if go {
            if duration>budget||duration<=0. {self.record(EventKind::Interrupted{action:None,reason:"internal work resource unavailable".into()});return Ok(None);}
            self.think_inner(duration,lp,time,sample,WorkPolicy::NativeThought{sampled:sample}).map(Some)
        }else{let id=self.id()?;let seq=self.record(EventKind::Wait{decision:id,source:None});self.credit(id,seq,lp);self.replay_ops.push(ReplayOp::ThoughtWait{decision:id,duration,sampled:sample});Ok(None)}
    }

    fn future_pair_offset(&self)->R<u64>{
        let left=self.committed.as_ref().map_or(0,|c|c.proposal.block.pair_count()-c.acknowledged);
        self.clocks.output_pairs.checked_add(left as u64).ok_or_else(||"physical output offset overflow".into())
    }
    fn remember_prediction(&mut self,action:Id,seq:u64,intent:Intent,forecast:Forecast,intervenes:bool,drive:&Drive){
        let selected_external=if intervenes{forecast.external_prediction.shallow_clone()}else{intent.world.shallow_clone()};
        let forecast_state=if intervenes{forecast.acted}else{forecast.natural};
        self.predictions.insert(action,Prediction{action,seq,epoch:self.epoch,world:intent.world,goal:intent.goal,participant:intent.participant,natural_risk:forecast.natural_risk,action_risk:forecast.action_risk,external:forecast.external_prediction,selected_external,intervenes,forecast_state,motor_intent:intent.state,drive_slots:drive.slots,drive_pair_offset:drive.pair_offset as u64});
    }
    /// The brain forms its own physical drive and compares the future risk of
    /// acting and not acting. No decoding occurs to choose a waveform. This may
    /// run while the already committed block is still being transmitted, and
    /// while the sensor is busy. Any old *uncommitted* proposal is replaceable.
    pub fn stage_expression(&mut self,time:f64,slots:usize,forecast_elapsed:f64,sample:bool)->R<Option<Id>> {
        self.time(time)?;
        if slots==0||!finite_time(forecast_elapsed){return Err("invalid physical proposal budget".into());}
        let pair_offset=self.future_pair_offset()?;
        let before=self.working.shallow_clone();
        let intent=self.model.intent(&before)?;
        if !state_ok(&intent.state)||!finite_time(intent.duration){return Err("invalid real prelinguistic native computation".into());}
        // This is the actual formation of a physical intention, not the
        // scratch future after an action. Account for its independent work.
        self.working=intent.state.shallow_clone();self.clocks.internal+=intent.duration;
        let zero=Tensor::zeros([1,48],(self.working.kind(),self.working.device()));
        let (persist,write,lp)=self.model.commit(&self.working,&self.persistent,&zero,sample);
        if !state_ok(&persist){return Err("invalid prelinguistic durable state".into());}
        self.persistent=persist;
        let seq=self.record(EventKind::IntentComputed{duration:intent.duration});let intent_id=self.id()?;self.credit(intent_id,seq,lp);self.replay_ops.push(ReplayOp::Intent{decision:intent_id,duration:intent.duration,write,sampled:sample});
        let drive=self.model.drive(&intent.state,slots,pair_offset as usize,sample)?;
        let forecast=self.model.forecast_action(&before,&intent,&drive,forecast_elapsed)?;
        let a=scalar(&forecast.natural_risk.reshape([]))?;let b=scalar(&forecast.action_risk.reshape([]))?;
        let score=(&forecast.natural_risk-&forecast.action_risk).reshape([]);
        let wanted=if sample {Tensor::rand([],(Kind::Float,score.device())).double_value(&[])<score.sigmoid().double_value(&[])}else{a>b};
        let logp=if sample {if wanted{score.log_sigmoid()}else{(-&score).log_sigmoid()}}else{&score*0.};
        let action=self.id()?;let codec=self.model.codec()?;
        let pairs=drive.length/2;
        let m=codec.m;
        if drive.length%2!=0||pairs!=physical_len(drive.nbits,m)?||drive.wave.numel()<drive.length {return Err("brain drive violated physical extent".into());}
        let seq=self.record(EventKind::Proposed{action,nbits:drive.nbits,pairs,ended:drive.ended,natural_risk:a,action_risk:b});
        self.remember_prediction(action,seq,intent,forecast,wanted&&pairs>0,&drive);self.replay_ops.push(ReplayOp::Proposal{action,drive:drive.snapshot(),elapsed:forecast_elapsed,intervenes:wanted&&pairs>0,sampled:sample});
        // The complete latent proposal and its action/abstention choice are
        // sampled on this actual path. A replaced proposal has no own receipt.
        self.credit(action,seq,&drive.logp+logp);
        if let Some(old)=self.proposal.take(){self.record(EventKind::Revision{discarded:old.action});}
        if !wanted||pairs==0 {
            let done=self.record(EventKind::NoIntervention{action});self.actuals.insert(action,Actual{first_seq:done,last_seq:done,credit_end:self.credits.len(),nonintervention:true,complete:true,ended:false,interrupted:false});
            // Silence is a real local no-act decision, not terminal or port closure.
            return Ok(None);
        }
        let block=PhysicalBlock::new(drive.wave.flatten(0,-1).narrow(0,0,drive.length as i64).reshape([pairs as i64,2]),SourceFormat::Utf8,drive.nbits,pair_offset,codec.version)?;
        // Snapshot only at physical commitment, not during forecast. The
        // proposed graph itself is retained for actual policy learning.
        self.proposal=Some(Proposed{action,block,codec:codec.snapshot(),ended:drive.ended});Ok(Some(action))
    }
    pub fn discard_proposal(&mut self,time:f64)->R<()> {self.time(time)?;let p=self.proposal.take().ok_or("no uncommitted proposal")?;self.record(EventKind::Revision{discarded:p.action});Ok(())}
    pub fn commit_next(&mut self,time:f64)->R<Id> {
        self.time(time)?;if self.committed.is_some(){return Err("one immutable physical commitment block already queued".into());}
        let mut p=self.proposal.take().ok_or("no current physical proposal")?;
        if p.block.pair_offset!=self.clocks.output_pairs {return Err("pending physical offset changed; brain must revise proposal".into());}
        p.block=p.block.snapshot();let action=p.action;
        self.record(EventKind::Committed{action,nbits:p.block.nbits,pairs:p.block.pair_count(),version:p.block.version});
        self.committed=Some(Committed{proposal:p,acknowledged:0,actual_fragments:Vec::new()});Ok(action)
    }
    pub fn poll_output(&mut self,max_pairs:usize,time:f64)->R<Option<Emission>> {
        self.time(time)?;
        if self.flight.is_some(){return Err("an output/device acknowledgement is already outstanding".into());}
        let Some(c)=self.committed.as_ref() else {return Ok(None)};
        if max_pairs==0 {return Ok(None);}
        let pair_at=c.proposal.block.pair_offset+c.acknowledged as u64;
        let count=max_pairs.min(DEVICE_PAIRS-pair_at as usize%DEVICE_PAIRS).min(c.proposal.block.pair_count()-c.acknowledged);
        if count==0{return Err("invalid empty committed wire extent".into());}
        let action=c.proposal.action;let offset=c.acknowledged;let pair_offset=c.proposal.block.pair_offset+offset as u64;let version=c.proposal.block.version;
        let carrier=snapshot(&c.proposal.block.carrier.narrow(0,offset as i64,count as i64));
        let ticket=self.id()?;self.flight=Some(Flight{ticket,action,offset,count,issued:time});self.record(EventKind::OutputPolled{ticket,action,pairs:count});
        Ok(Some(Emission{ticket,action,pair_offset,block_offset:offset,carrier,version}))
    }
    /// Only the actual device ACK advances output and actual native action.
    /// The previously predicted scratch state is not copied into H. A complete
    /// independently reversible block is decoded only after all of its actual
    /// pairs were acknowledged. Failure to decode never invents replacement text.
    pub fn ack_output(&mut self,ticket:Id,accepted:usize,time:f64,sample:bool)->R<PortDelivery> {
        // Protocol ACK means the device confirms the exact dispatched prefix.
        // If the device measures a different actual carrier, use the measured
        // ACK instead, down below. Neither path invents unsent waveform data.
        self.ack_impl(ticket,accepted,None,time,sample)
    }
    pub fn ack_measured_output(&mut self,ticket:Id,carrier:&Tensor,time:f64,sample:bool)->R<PortDelivery> {
        let shape=carrier.size();if shape.len()!=2||shape[1]!=2||carrier.isfinite().all().int64_value(&[])==0{return Err("invalid actual measured output waveform".into());}
        self.ack_impl(ticket,shape[0] as usize,Some(carrier),time,sample)
    }
    fn ack_impl(&mut self,ticket:Id,accepted:usize,measured:Option<&Tensor>,time:f64,sample:bool)->R<PortDelivery> {
        self.time(time)?;
        let flight=self.flight.as_ref().ok_or("no output acknowledgement pending")?;
        if flight.ticket!=ticket||accepted>flight.count{return Err("unexpected or excessive actual acknowledgement".into());}
        let flight=self.flight.take().unwrap();let elapsed=time-flight.issued;
        let c=self.committed.as_mut().ok_or("missing committed physical block")?;
        if c.proposal.action!=flight.action||c.acknowledged!=flight.offset{return Err("device acknowledgement order mismatch".into());}
        let action=flight.action;
        if accepted==0 {return Ok(PortDelivery{action,accepted,complete:false,text:String::new(),valid:None,stream_end:false,state_fault:None});}
        let actual=match measured{Some(t)=>snapshot(t).to_device(c.proposal.block.carrier.device()).to_kind(c.proposal.block.carrier.kind()),None=>snapshot(&c.proposal.block.carrier.narrow(0,flight.offset as i64,accepted as i64))};
        c.actual_fragments.push(snapshot(&actual));
        let offset=c.proposal.block.pair_offset+flight.offset as u64;let version=c.proposal.block.version;
        c.acknowledged+=accepted;let complete=c.acknowledged==c.proposal.block.pair_count();
        self.sent.push(Sent{action,offset,version,carrier:snapshot(&actual)});
        self.clocks.output_pairs=self.clocks.output_pairs.checked_add(accepted as u64).ok_or("actual output clock overflow")?;self.clocks.output_time+=elapsed;
        let seq=self.record(EventKind::Sent{ticket,action,offset:flight.offset,pairs:accepted,duration:elapsed,complete});
        let credit_end=self.credits.len();
        let record=self.actuals.entry(action).or_insert(Actual{first_seq:seq,last_seq:seq,credit_end,nonintervention:false,complete:false,ended:false,interrupted:false});record.last_seq=seq;record.credit_end=credit_end;
        // The actual ACK is a physical event; pack the actual accepted values
        // into device width, not the hypothetical candidate or a language token.
        let flat=actual.flatten(0,-1).to_device(self.working.device()).to_kind(self.working.kind());
        let leading=2*(offset as usize%DEVICE_PAIRS);
        let prefix=Tensor::zeros([leading as i64],(self.working.kind(),self.working.device()));
        let tail=Tensor::zeros([(48-leading-flat.numel()) as i64],(self.working.kind(),self.working.device()));
        let frame=Tensor::cat(&[prefix,flat,tail],0).reshape([1,48]);
        let mut state_fault=None;
        match self.model.actuate(&self.working,&frame,elapsed) {
            Ok(next) if state_ok(&next)=>{
                let (persistent,write,lp)=self.model.commit(&next,&self.persistent,&frame,sample);
                if state_ok(&persistent){self.working=next;self.persistent=persistent;
                    let id=self.id()?;let persist_seq=self.record(EventKind::Persisted{decision:id,action,write});self.credit(id,persist_seq,lp);self.replay_ops.push(ReplayOp::ActualOutput{decision:id,frame:snapshot(&frame),elapsed,write,sampled:sample});self.actuals.get_mut(&action).unwrap().credit_end=self.credits.len();
                }else{state_fault=Some("invalid actual persistent state after acknowledgement".into());}
            }
            Ok(_)=>{state_fault=Some("invalid actual working state after acknowledgement".into());},
            Err(e)=>{state_fault=Some(e);}
        }
        if let Some(reason)=state_fault.clone(){self.record(EventKind::Fault{context:"actual physical acknowledgement".into(),reason});}
        let mut text=String::new();let mut valid=None;let mut stream_end=false;
        if complete {
            let c=self.committed.take().unwrap();stream_end=c.proposal.ended;
            let received=PhysicalBlock::new(Tensor::cat(&c.actual_fragments,0),c.proposal.block.format.clone(),c.proposal.block.nbits,c.proposal.block.pair_offset,c.proposal.block.version)?;
            let result=self.port.accept(&c.proposal.codec,&received);
            match result {Ok(v)=>{text=v;valid=Some(true)},Err(_)=>{valid=Some(false)}}
            if stream_end&&self.port.finish().is_err(){valid=Some(false);}
            self.record(EventKind::PortResult{action,valid:valid.unwrap_or(false),stream_end});
            self.actuals.get_mut(&action).unwrap().ended=stream_end;self.actuals.get_mut(&action).unwrap().complete=true;
            self.port_open=!stream_end&&valid==Some(true);
            if stream_end {self.choose_terminal(action,sample)?;}
            if stream_end||valid==Some(false) {self.port=Utf8Port::new();}
        }
        Ok(PortDelivery{action,accepted,complete,text,valid,stream_end,state_fault})
    }
    /// A device failure may leave an incomplete block in the true sent log.
    /// The unsent suffix was never executed. It is not silently decoded or
    /// assigned an action success; a pending proposal at the obsolete offset
    /// is discarded explicitly so that a fresh causal choice is needed.
    pub fn interrupt_output(&mut self,time:f64,reason:impl Into<String>)->R<()> {
        self.time(time)?;let reason=reason.into();let c=self.committed.take().ok_or("no output commitment")?;self.flight=None;
        if let Some(a)=self.actuals.get_mut(&c.proposal.action){a.interrupted=true;}
        self.record(EventKind::Interrupted{action:Some(c.proposal.action),reason});
        if let Some(old)=self.proposal.take(){self.record(EventKind::Revision{discarded:old.action});}
        self.port=Utf8Port::new();self.port_open=false;Ok(())
    }
    /// Actual result is provided by the real environment. This records actual
    /// supervision, not a fabricated observation of the source or a prediction.
    /// It deliberately does not force its contents into H; publish_available/
    /// arrive_feedback and a genuine observation perform that physical work.
    pub fn record_outcome(&mut self,action:Id,loss:f64,time:f64)->R<usize> {self.record_actual_outcome(action,loss,None,time)}
    pub fn record_actual_outcome(&mut self,action:Id,loss:f64,observed:Option<Tensor>,time:f64)->R<usize> {
        self.time(time)?;
        if !loss.is_finite()||observed.as_ref().is_some_and(|t|t.isfinite().all().int64_value(&[])==0){return Err("nonfinite external outcome".into());}
        let a=self.actuals.get(&action).ok_or("cannot score an unexecuted or merely predicted action")?;
        let first=a.first_seq;let last=a.last_seq;let end=a.credit_end;let matched=a.complete&&!a.interrupted;
        let pred=self.predictions.get(&action).ok_or("missing prior prediction for actual action")?;
        if pred.seq>=first{return Err("prediction is not pre-action".into());}
        let baseline=self.trial_start.and_then(|(_,b)|b);let trial_start=self.trial_start.map_or(0,|(seq,_)|seq);
        let seq=self.record(EventKind::Outcome{action,loss});
        if seq<=last{return Err("outcome cannot precede actual action".into());}
        // A result cannot train choices occurring after the action that caused
        // it. Include causal prior choices only in the current parameter epoch.
        // Historical earlier-epoch log probabilities require actual replay.
        let credit_receipts=self.credits.iter().zip(&self.credit_epoch).take(end).filter(|(c,e)|**e==self.epoch&&c.event_seq<seq&&c.event_seq>=trial_start).filter(|(c,_)|{
            // No uncommitted/replaced proposal receives outcome credit as an
            // actual expression. Other preceding observations/think decisions
            // remain causal state dependencies for this outcome.
            !self.predictions.contains_key(&c.decision_id)||self.actuals.contains_key(&c.decision_id)
        }).map(|(c,_)|OutcomeReceipt{decision_id:c.decision_id,event_seq:seq,actual_loss:loss}).collect();
        self.outcomes.push(ActualOutcome{action,event_seq:seq,loss,epoch:self.epoch,baseline,credit_receipts,prediction_receipt:OutcomeReceipt{decision_id:action,event_seq:seq,actual_loss:loss},observed:observed.map(|t|snapshot(&t)),matched_complete_prediction:matched});Ok(self.outcomes.len()-1)
    }
    /// Finish one already verified learning transaction. Only the optimizer's
    /// accepted mutation can advance epoch; restart graph leaves without
    /// resetting either continuous field. Physical committed codec snapshots
    /// and actual sent history remain independent of parameter changes.
    fn learning_committed(&mut self,accepted:bool,outcome_indices:&[usize])->R<()> {
        if (outcome_indices.is_empty()&&!self.has_unlearned_measurements())||outcome_indices.iter().any(|&i|i>=self.outcomes.len()||self.learned_outcomes.contains(&i)){return Err("fresh real outcome or acquired measurement required for learning transaction".into());}
        // Every parameter transaction uses in-place writes even when restored.
        // Snapshot the real numerical state without resetting its contents.
        self.working=self.working.detach();self.persistent=self.persistent.detach();
        for source in self.sources.values_mut(){source.packet.detach_for_epoch();}
        if let Some(l)=self.looking.as_mut(){l.control.phase=l.control.phase.detach();l.control.logp=l.control.logp.detach();l.prediction=l.prediction.detach();}
        if accepted {
            self.epoch=self.epoch.checked_add(1).ok_or("learning epoch overflow")?;
            for &i in outcome_indices {self.learned_outcomes.insert(i);}
            self.replay_ops.push(ReplayOp::EpochBoundary{working:snapshot(&self.working),persistent:snapshot(&self.persistent)});
            for c in &mut self.credits{c.log_prob=c.log_prob.detach();}
            for op in &mut self.replay_ops{if let ReplayOp::SensorComplete{presentation,..}=op{*presentation=None;}}
            for pred in self.predictions.values_mut(){
                pred.world=pred.world.detach();pred.goal=pred.goal.detach();pred.participant=pred.participant.detach();
                pred.natural_risk=pred.natural_risk.detach();pred.action_risk=pred.action_risk.detach();pred.external=pred.external.detach();
                pred.selected_external=pred.selected_external.detach();pred.forecast_state=pred.forecast_state.detach();pred.motor_intent=pred.motor_intent.detach();
            }
            for m in &mut self.measurements{m.predicted=m.predicted.detach();m.received=m.received.detach();m.post_prediction=m.post_prediction.detach();
                if let Some((_,_,t))=&mut m.originating_forecast{*t=t.detach();}
            }
            if let Some(old)=self.proposal.take(){self.record(EventKind::Revision{discarded:old.action});}
        }
        self.record(EventKind::Learning{accepted,epoch:self.epoch});Ok(())
    }
    /// The active optimizer is invoked only against real recorded outcomes.
    /// It performs the transactional finite replay and parameter/moment rollback;
    /// only verified accepted updates invalidate old uncommitted output graphs.
    pub fn commit_learning<F>(&mut self,optimizer:&mut OptimizerState,outcome_indices:&[usize],groups:&[LossGroup],replay:F)->R<UpdateReport>
    where F:FnMut(&BTreeMap<String,Tensor>)->R<Vec<VerifiedLoss>> {
        if outcome_indices.is_empty()||outcome_indices.iter().any(|&i|i>=self.outcomes.len()||self.learned_outcomes.contains(&i)){return Err("fresh actual outcome required for learning transaction".into());}
        let report=verified_step(&mut self.model.parameters,optimizer,groups,replay)?;
        self.learning_committed(report.accepted,outcome_indices)?;Ok(report)
    }
    /// Exact frozen event replay, not a claim that a candidate policy would
    /// choose the same physical trajectory. Actual sampled latents and durable
    /// choices are replayed, and each measured signal is exactly the actual one.
    pub fn fixed_replay(&self)->R<FixedReplay>{replay_history(&self.model,&self.replay_initial_working,&self.replay_initial_persistent,&self.replay_ops,false)}
    /// Accepted epochs consume their actual measurements once; an unsuccessful
    /// transaction leaves those real observations available for another attempt.
    pub fn has_unlearned_measurements(&self)->bool{self.measurements.iter().any(|m|m.epoch==self.epoch&&m.valid.any().int64_value(&[])!=0)}
    pub fn actual_objectives(&self,outcome_indices:&[usize])->R<Vec<LossGroup>> {
        let outcomes=self.select_outcomes(outcome_indices)?;
        let replay=replay_history(&self.model,&self.replay_initial_working,&self.replay_initial_persistent,&self.replay_ops,true)?;
        loss_groups(&replay,&outcomes,&self.credits,&self.measurements,self.epoch)
    }
    fn select_outcomes(&self,indices:&[usize])->R<Vec<&ActualOutcome>>{
        let unique:BTreeSet<_>=indices.iter().copied().collect();
        if unique.len()!=indices.len()||(indices.is_empty()&&!self.has_unlearned_measurements())||indices.iter().any(|i|*i>=self.outcomes.len()||self.learned_outcomes.contains(i)){return Err("fresh genuine actual outcome or physical acquisition required".into());}
        Ok(indices.iter().map(|&i|&self.outcomes[i]).collect())
    }
    /// Learn from actual selected control densities, actual physical evidence
    /// and actual externally observed consequences. Finite verification
    /// recomputes precisely these objective groups on the same recorded causal
    /// history; representation-dependent sensor readings are true re-presented
    /// source/control pairs, never hidden source labels. This is local learning
    /// verification, not a claim of improved autonomous behavior. The next
    /// genuinely different user/environment task provides prequential evidence.
    pub fn learn_actual(&mut self,optimizer:&mut OptimizerState,outcome_indices:&[usize])->R<UpdateReport>{
        let groups=self.actual_objectives(outcome_indices)?;
        let outcomes:Vec<_>=outcome_indices.iter().map(|&i|&self.outcomes[i]).collect();
        let ops=&self.replay_ops;let initial=&self.replay_initial_working;let persist=&self.replay_initial_persistent;
        let credits=&self.credits;let measured=&self.measurements;let epoch=self.epoch;let residual=self.model.residual_strength;
        let report=verified_step(&mut self.model.parameters,optimizer,&groups,|params|{
            let candidate=Model::new(params.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),residual)?;
            let replay=replay_history(&candidate,initial,persist,ops,true)?;
            let groups=loss_groups(&replay,&outcomes,credits,measured,epoch)?;
            groups.into_iter().map(|g|Ok(VerifiedLoss{name:g.name,value:scalar(&g.loss.reshape([]))?})).collect()
        })?;
        self.learning_committed(report.accepted,outcome_indices)?;Ok(report)
    }
    /// The actual external environment may report one final outcome for a
    /// whole sequence of real physical actions. Earlier blocks then share
    /// that trajectory's real causal receipt; never fabricate a distinct
    /// per-block result. Pending transmissions must have really ended or have
    /// been explicitly interrupted before checkpointing the task boundary.
    pub fn finish_task(&mut self,final_outcome_index:usize,actual_ids:&[Id],time:f64)->R<()> {
        self.time(time)?;
        let final_outcome=self.outcomes.get(final_outcome_index).ok_or("final genuine external outcome required")?;
        let final_action=final_outcome.action;let outcome_seq=final_outcome.event_seq;
        let unique:BTreeSet<_>=actual_ids.iter().copied().collect();
        if unique.len()!=actual_ids.len()||!unique.contains(&final_action)||unique.iter().any(|id|self.actuals.get(id).is_none_or(|a|a.last_seq>=outcome_seq)){return Err("task closure may only resolve actual causal actions preceding the final result".into());}
        if self.committed.is_some()||self.flight.is_some()||self.proposal.is_some()||self.port_open{return Err("task still has pending real output or unfinished physical stream".into());}
        self.closed_actual_ids.extend(unique.iter().copied());self.terminal=None;self.trial_start=None;self.record(EventKind::TaskResolved{final_action,actual_ids:unique.into_iter().collect()});Ok(())
    }
    /// Explicit external boundary for an unscored resource interruption.
    /// No actual outcome or autonomous terminal is invented.
    pub fn finish_unscored_task(&mut self,actual_ids:&[Id],time:f64)->R<()> {
        self.time(time)?;
        if self.wire_open()||self.proposal.is_some(){return Err("unscored task has pending real output".into());}
        if actual_ids.iter().any(|id|!self.actuals.contains_key(id)){return Err("unscored task contains unexecuted action".into());}
        for id in actual_ids { self.closed_actual_ids.insert(*id); }
        self.record(EventKind::Interrupted{action:None,reason:"external task boundary without scored outcome".into()});
        self.terminal=None;self.trial_start=None;Ok(())
    }
    /// External resource/transport interruption is not an autonomous stop or a
    /// successful task. Use when there is no complete actuation, or an open
    /// stream was actually cut off; preserves all already sent fragments.
    pub fn interrupt_stream(&mut self,time:f64,reason:impl Into<String>)->R<()> {
        self.time(time)?;let reason=reason.into();
        if self.committed.is_some(){self.interrupt_output(time,reason)?;return Ok(());}
        if let Some(p)=self.proposal.take(){self.record(EventKind::Revision{discarded:p.action});}
        self.record(EventKind::Interrupted{action:None,reason});self.port=Utf8Port::new();self.port_open=false;Ok(())
    }
    pub fn actual_action_ids(&self)->Vec<Id>{self.actuals.keys().copied().collect()}
    pub fn wire_open(&self)->bool{self.port_open||self.committed.is_some()||self.flight.is_some()}
    /// Only save a continuous runtime at an actual quiescent boundary: source
    /// withdrawal is explicit, no physical effect is pending, and every actual
    /// action is resolved or interrupted. Never discard a pending optical or
    /// wire operation merely to manufacture a restorable checkpoint.
    pub fn export_quiescent(&self)->R<RuntimeState>{
        if self.looking.is_some()||self.proposal.is_some()||self.committed.is_some()||self.flight.is_some()||self.port_open||self.port.finish().is_err()||!self.sources.is_empty(){return Err("runtime is not at a real quiescent physical boundary".into());}
        if self.actuals.iter().any(|(&id,a)|!self.closed_actual_ids.contains(&id)&&!a.interrupted){return Err("actual external outcome is still unresolved".into());}
        let ids:BTreeSet<_>=self.closed_actual_ids.iter().copied().chain(self.actuals.keys().copied()).collect();
        Ok(RuntimeState{working:snapshot(&self.working),persistent:snapshot(&self.persistent),clocks:RuntimeClocks{external:self.clocks.external,internal:self.clocks.internal,eye:self.clocks.eye,output_pairs:self.clocks.output_pairs,output_time:self.clocks.output_time},next_id:self.next_id,epoch:self.epoch,next_input_pair:self.next_input_pair,next_event_seq:self.event_base+self.events.len() as u64,history_sha256:self.history_sha256.clone(),sent:self.sent.iter().map(|s|SentState{action:s.action,offset:s.offset,version:s.version,carrier:snapshot(&s.carrier)}).collect(),closed_actual_ids:ids.into_iter().collect()})
    }
    pub fn restore(model:Model,state:RuntimeState)->R<Self>{
        let mut s=Self::new(model,state.working,Some(state.persistent))?;
        let c=state.clocks;
        if !finite_time(c.external)||!finite_time(c.internal)||!finite_time(c.eye)||!finite_time(c.output_time)||state.next_id==0||state.next_event_seq==0||state.history_sha256.len()!=64{return Err("invalid quiescent event clock/history".into());}
        let mut offset=0u64;let closed:BTreeSet<_>=state.closed_actual_ids.into_iter().collect();
        for v in state.sent {if v.offset!=offset||!closed.contains(&v.action)||v.carrier.size().len()!=2||v.carrier.size()[1]!=2||v.carrier.isfinite().all().int64_value(&[])==0{return Err("invalid actual sent history in restore".into());}offset=offset.checked_add(v.carrier.size()[0] as u64).ok_or("actual sent extent overflow")?;s.sent.push(Sent{action:v.action,offset:v.offset,version:v.version,carrier:snapshot(&v.carrier)});}
        if offset!=c.output_pairs||closed.iter().any(|i|*i==0||*i>=state.next_id){return Err("invalid restored physical causal boundary".into());}
        s.clocks=Clocks{external:c.external,internal:c.internal,eye:c.eye,output_pairs:c.output_pairs,output_time:c.output_time};s.next_id=state.next_id;s.epoch=state.epoch;s.next_input_pair=state.next_input_pair;s.event_base=state.next_event_seq;s.events.clear();s.history_sha256=state.history_sha256;s.closed_actual_ids=closed;Ok(s)
    }
    /// Autonomous task continuation is independent of silence or a mouth
    /// physical end boundary. Credit is a distinct actual brain decision.
    fn choose_terminal(&mut self,action:Id,sample:bool)->R<()> {
        if self.committed.is_some()||self.flight.is_some(){return Ok(());}
        let (done,lp)=self.model.terminal_control(&self.working,sample);
        let decision=self.id()?;
        let seq=if done{self.record(EventKind::AutonomousTerminal{action,decision})}else{self.record(EventKind::Wait{decision,source:None})};
        self.credit(decision,seq,lp);self.replay_ops.push(ReplayOp::Terminal{decision,sampled:sample,done});
        let a=self.actuals.get_mut(&action).ok_or("terminal must refer to genuinely local action")?;
        a.last_seq=seq;a.credit_end=self.credits.len();
        if done{
            self.terminal=Some(action);
            if let Some(old)=self.proposal.take(){self.record(EventKind::Revision{discarded:old.action});}
            if self.port_open{let valid=self.port.finish().is_ok();self.record(EventKind::PortClosed{valid});self.port=Utf8Port::new();self.port_open=false;}
        }
        Ok(())
    }

    /// Nonblocking resource dispatch. It can complete a due sensor request,
    /// or start one, perform independent native thinking if available, and form
    /// a physical proposal without awaiting global thought/observation finish.
    /// A device caller separately polls and acknowledges actual output.
    pub fn tick(&mut self,time:f64,compute_budget:f64,proposal_slots:usize,forecast_elapsed:f64,sample:bool)->R<()> {
        self.time(time)?;if self.terminal.is_some(){return Ok(());}if !finite_time(compute_budget){return Err("invalid native work resource".into());}
        if let Some(l)=self.looking.as_ref(){if l.ready<=time {let id=l.id;let _=self.complete_observation(id,time,sample)?;}}
        let before_internal=self.clocks.internal;
        if self.looking.is_none(){let _=self.choose_observation_budget(time,sample,compute_budget)?;}
        let remaining=(compute_budget-(self.clocks.internal-before_internal)).max(0.);
        // Model chooses independent internal work within the actual resource.
        self.choose_thought_budget(time,sample,remaining)?;
        let remaining=(compute_budget-(self.clocks.internal-before_internal)).max(0.);
        if proposal_slots>0 {
            let need=self.model.intent_duration(&self.working);
            if finite_time(need)&&need<=remaining {
                let next=self.stage_expression(time,proposal_slots,forecast_elapsed,sample)?;
                if next.is_none()&&self.committed.is_none()&&self.flight.is_none(){
                    let action=self.actuals.keys().next_back().copied().ok_or("missing actual silence")?;
                    self.choose_terminal(action,sample)?;
                }
            }
            else{self.record(EventKind::Interrupted{action:None,reason:"prelinguistic native work resource unavailable".into()});}
        }
        if self.committed.is_none()&&self.proposal.is_some(){self.commit_next(time)?;}
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tch::{Device,no_grad};
    use crate::checkpoint::load_checkpoint;
    fn prepare_test_backend()->R<()>{
        if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1")&&!crate::device::cuda_available()?{return Err("requested actual CUDA runtime not available".into())}
        Ok(())
    }
    fn real_session()->R<Session>{
        let p=std::env::var_os("UNDEFINED_29_IMPORT").map(PathBuf::from).unwrap_or_else(||PathBuf::from("private/native29_import"));
        let gpu=std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1");
        let device=if gpu{if !crate::device::cuda_available()?{return Err("requested actual CUDA runtime not available".into());}Device::Cuda(0)}else{Device::Cpu};
        let ck=load_checkpoint(&p,device).map_err(|e|e.to_string())?;
        let residual=ck.manifest.legacy_geometry.residual_transport_strength;
        Session::new(Model::new(ck.parameters,residual)?,ck.initial,None)
    }
    /// Controlled physical port mechanism fixture ONLY. This known external
    /// physical block checks framing, irreversible ACK and actual field updates.
    /// It does not teach language, choose an answer in deployment, or claim
    /// that the frozen model autonomously emits this known byte sequence.
    fn stage_fixture(s:&mut Session,raw:RawSource,ended:bool,time:f64)->R<Id>{
        s.time(time)?;let offset=s.future_pair_offset()?;let codec=s.model.codec()?;
        let block=codec.encode(&raw,offset)?;
        let before=s.working.shallow_clone();let intent=s.model.intent_at(&before,0.01)?;let duration=intent.duration;
        s.working=intent.state.shallow_clone();s.clocks.internal+=duration;
        let zero=Tensor::zeros([1,48],(s.working.kind(),s.working.device()));
        let (persist,write,lp)=s.model.commit(&s.working,&s.persistent,&zero,false);s.persistent=persist;
        let seq=s.record(EventKind::IntentComputed{duration});let id=s.id()?;s.credit(id,seq,lp);
        s.replay_ops.push(ReplayOp::Intent{decision:id,duration,write,sampled:false});
        let drive=Drive{wave:block.carrier.flatten(0,-1),length:block.pair_count()*2,ended,nbits:block.nbits,logp:zero_lp(&s.working),pair_offset:offset as usize,raw:None,slots:1};
        let forecast=s.model.forecast_action(&before,&intent,&drive,0.1)?;
        let action=s.id()?;let a=scalar(&forecast.natural_risk.reshape([]))?;let b=scalar(&forecast.action_risk.reshape([]))?;
        let seq=s.record(EventKind::Proposed{action,nbits:block.nbits,pairs:block.pair_count(),ended,natural_risk:a,action_risk:b});
        s.remember_prediction(action,seq,intent,forecast,true,&drive);s.credit(action,seq,zero_lp(&s.working));
        s.replay_ops.push(ReplayOp::Proposal{action,drive:drive.snapshot(),elapsed:0.1,intervenes:true,sampled:false});
        if let Some(old)=s.proposal.take(){s.record(EventKind::Revision{discarded:old.action});}
        s.proposal=Some(Proposed{action,block,codec:codec.snapshot(),ended});Ok(action)
    }
    #[test]
    #[ignore = "requires actual frozen private 09g migration, no training"]
    fn actual_model_interleaved_physical_commitment_and_replay()->R<()> {
        prepare_test_backend()?;
        if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){crate::device::cuda_available()?;}
        no_grad(||{
        tch::set_num_threads(1);
        let mut s=real_session()?;
        let start=snapshot(s.working());let start_persistent=snapshot(s.persistent());
        let source=s.publish_available(&RawSource::text("真实物理信息"),0.,None)?;
        assert!(s.working().equal(&start)&&s.persistent().equal(&start_persistent));
        let len=s.available()[0].pairs;
        let mut control=s.model.observation_control(s.working(),len,0.,0.,false)?;
        control.mode=0;control.center=1;control.radius=2;control.duration=0.2;control.precision=0.;control.latent=None;control.logp=zero_lp(s.working());
        let look=s.start_observation(source,control,0.,false)?;
        let first=stage_fixture(&mut s,RawSource::utf8_chunk(vec![0xe4]),false,0.01)?;
        assert!(s.arrive_feedback(first,&RawSource::text("尚未发生"),0.01).is_err());
        assert!(s.record_outcome(first,0.,0.01).is_err());
        s.commit_next(0.01)?;
        let packet=s.poll_output(1,0.02)?.ok_or("missing real first physical fragment")?;
        let before_ack=snapshot(s.working());let internal=s.clocks.internal;let requested=snapshot(&packet.carrier);
        assert!(s.working().equal(&before_ack));assert_eq!(s.clocks.output_pairs,0);
        let delivery=s.ack_output(packet.ticket,1,0.03,false)?;
        assert!(!delivery.complete&&delivery.valid.is_none()&&delivery.state_fault.is_none());
        assert_eq!(s.clocks.internal,internal);assert_eq!(s.clocks.output_pairs,1);
        assert!(s.sent()[0].carrier.equal(&requested));
        let prefeedback=snapshot(s.working());
        let feedback=s.arrive_feedback(first,&RawSource::text("真实反馈"),0.04)?;
        assert!(s.working().equal(&prefeedback));
        s.think_chosen(0.02,zero_lp(s.working()),0.05,false)?;
        assert!(s.clocks.internal>internal);assert_eq!(s.clocks.output_pairs,1);
        let measurement=s.complete_observation(look,0.21,false)?;
        assert_eq!(measurement.region,vec![0,1,2,3]);assert!((s.clocks.eye-0.2).abs()<1e-10);
        let n=s.available().iter().find(|x|x.id==feedback).unwrap().pairs;
        let mut control=s.model.observation_control(s.working(),n,0.,0.,false)?;control.mode=0;control.center=0;control.radius=1;control.duration=0.005;control.precision=0.;control.latent=None;control.logp=zero_lp(s.working());
        let future_look=s.start_observation(feedback,control,0.211,false)?;
        let _=s.complete_observation(future_look,0.217,false)?;
        assert!(s.measurements().last().unwrap().originating_forecast.is_none(),"a partial wire ACK cannot be scored by a complete-block forecast");
        let old=stage_fixture(&mut s,RawSource::utf8_chunk(vec![b'x']),false,0.22)?;
        let final_action=stage_fixture(&mut s,RawSource::utf8_chunk(vec![0xbd,0xa0]),true,0.23)?;
        assert!(s.record_outcome(old,0.,0.23).is_err());
        assert_eq!(s.committed_action(),Some(first));assert_eq!(s.pending_action(),Some(final_action));
        assert!(s.sent()[0].carrier.equal(&requested));
        let packet=s.poll_output(24,0.24)?.ok_or("missing actual first block suffix")?;
        let n=packet.carrier.size()[0] as usize;
        let delivery=s.ack_output(packet.ticket,n,0.25,false)?;
        assert!(delivery.complete&&delivery.valid==Some(true)&&delivery.text.is_empty()&&delivery.state_fault.is_none());
        // The first committed block is now complete, but the expression is
        // not complete: a new actual response can be acquired while the next
        // commitment is being sent. Its prior full-block prediction was made
        // before the originating ACK, not reconstructed from the response.
        let matched_feedback=s.arrive_feedback(first,&RawSource::text("实际回应"),0.251)?;
        let n=s.available().iter().find(|x|x.id==matched_feedback).unwrap().pairs;
        let mut control=s.model.observation_control(s.working(),n,0.,0.,false)?;control.mode=0;control.center=0;control.radius=1;control.duration=0.004;control.precision=0.;control.latent=None;control.logp=zero_lp(s.working());
        let future_look=s.start_observation(matched_feedback,control,0.252,false)?;
        assert_eq!(s.commit_next(0.253)?,final_action);
        let _=s.complete_observation(future_look,0.257,false)?;
        let origin=s.measurements().last().and_then(|m|m.originating_forecast.as_ref()).ok_or("missing actual prior causal forecast of complete-block feedback")?;assert_eq!(origin.0,first);
        let mut text=String::new();let mut time=0.26;
        while let Some(packet)=s.poll_output(24,time)?{
            time+=0.01;
            let delivery=s.ack_measured_output(packet.ticket,&packet.carrier,time,false)?;
            assert!(delivery.state_fault.is_none());text.push_str(&delivery.text);
            if delivery.complete {assert!(delivery.valid==Some(true)&&delivery.stream_end);break;}
        }
        assert_eq!(text,"你");assert!(s.sent()[0].carrier.equal(&requested));
        let outcome=s.record_outcome(final_action,0.,time+0.01)?;
        let demo=s.publish_demonstration(final_action,source,&RawSource::utf8_chunk(vec![0xbd,0xa0]),time+0.011)?;
        assert!(!s.actual_objectives(&[outcome])?.iter().any(|g|g.name=="actual_demonstrated_physical_drive"),"unread demonstration became hidden output target");
        let n=s.available().iter().find(|x|x.id==demo).unwrap().pairs;
        let mut control=s.model.observation_control(s.working(),n,0.,0.,false)?;control.mode=0;control.center=0;control.radius=0;control.duration=0.002;control.precision=0.05;control.latent=None;control.logp=zero_lp(s.working());
        let demo_look=s.start_observation(demo,control,time+0.012,false)?;
        let measured_demo=s.complete_observation(demo_look,time+0.015,false)?;assert_eq!(measured_demo.region,vec![0]);
        let replay=s.fixed_replay()?;
        let wd=(replay.working-s.working()).abs().max().double_value(&[]);
        let pd=(replay.persistent-s.persistent()).abs().max().double_value(&[]);
        assert!(wd<1e-5&&pd<1e-5,"frozen actual replay ({wd}, {pd})");
        let groups=s.actual_objectives(&[outcome])?;
        assert!(groups.iter().any(|g|g.name=="actual_prior_measurement"));
        assert!(groups.iter().any(|g|g.name=="actual_action_risk"));
        assert!(groups.iter().any(|g|g.name=="actual_future_physical_feedback"));
        assert!(groups.iter().any(|g|g.name=="actual_demonstrated_physical_drive"));
        assert!(groups.iter().all(|g|g.loss.isfinite().all().int64_value(&[])!=0));
        s.finish_task(outcome,&[first,final_action],time+0.02)?;
        assert!(s.export_quiescent().is_err());
        s.retire_source(source,time+0.03)?;s.retire_source(feedback,time+0.03)?;s.retire_source(matched_feedback,time+0.03)?;s.retire_source(demo,time+0.03)?;
        let q=s.export_quiescent()?;
        let seq=q.next_event_seq;let c=s.clocks;let w=snapshot(s.working());let p=snapshot(s.persistent());
        let model=Model::new(s.model.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),s.model.residual_strength)?;
        let mut restored=Session::restore(model,q)?;
        assert_eq!(restored.clocks,c);assert!(restored.working().equal(&w)&&restored.persistent().equal(&p));
        assert!(restored.sent()[0].carrier.equal(&requested));
        restored.arrive_feedback(final_action,&RawSource::text("新到达的真实信息"),time+0.04)?;
        assert_eq!(restored.events()[0].seq,seq);assert!(restored.working().equal(&w));
        println!("actual 09g runtime {:?}: physical output={text}, pairs={}, internal={}, eye={}, replay working={}, durable={}, genuine objectives={}, restored causal next={seq}",w.device(),c.output_pairs,c.internal,c.eye,wd,pd,groups.len());
        Ok(())
    })}
    #[test]
    #[ignore = "requires actual frozen private 09g migration, no parameter update"]
    fn actual_sampled_control_density_and_conditional_gradient()->R<()> {
        prepare_test_backend()?;
        if std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){crate::device::cuda_available()?;tch::Cuda::manual_seed(29057);}
        tch::set_num_threads(1);tch::manual_seed(29057);
        let mut s=real_session()?;
        let source=s.publish_available(&RawSource::text("真实新条件abc"),0.,None)?;
        let mut time=0.;let mut attempts=0usize;
        // Every draw is an actual native policy occurrence, including wait or
        // internal work. No resampling until a known location or target.
        while s.measurements().is_empty()&&attempts<16 {
            s.choose_observation(time,true)?;attempts+=1;
            if let Some(id)=s.look_pending(){time=s.look_ready_at().unwrap();s.complete_observation(id,time,true)?;}else{time+=0.01;}
        }
        if s.measurements().is_empty(){return Err("frozen actual sampled policy never acquired information in finite fixture".into());}
        // Check same actual random latents/durable choices (not another sample).
        let replay=s.fixed_replay()?;let mut max_lp=0f64;
        for c in s.current_credits(){if let Some(lp)=replay.credits.get(&c.decision_id){max_lp=max_lp.max((lp-&c.log_prob).abs().double_value(&[]));}}
        let error=(&replay.working-s.working()).abs().max().double_value(&[]);
        assert!(max_lp<2e-3&&error<1e-5,"actual latent log-density replay {max_lp}, field replay {error}");
        // One actual acquired condition, no optimizer or synthetic target.
        // Gradient measures only sensitivity of its true physical fit and
        // actual sampled control, not learned language or a course result.
        let m=s.measurements().last().unwrap();let post=physical_error(&m.post_prediction,&m.actual,&m.valid)?;
        let credit=s.current_credits().find(|c|c.decision_id==m.decision).ok_or("real acquired control log-density missing")?;
        let pre=physical_error(&m.predicted,&m.actual,&m.valid)?;
        let objective=post.shallow_clone()+credit.log_prob.shallow_clone()*(post.detach()-pre.detach());
        let gradients=Tensor::f_run_backward(&[objective],&[&s.model.parameters["observation_action.weight"],&s.model.parameters["tensor_eye_input"]],false,false).map_err(|e|e.to_string())?;
        let gn=gradients.iter().map(|g|if g.defined(){g.norm().double_value(&[])}else{0.}).collect::<Vec<_>>();
        assert!(gn.iter().all(|v|v.is_finite()));
        println!("actual sampled 09g fixture {:?}: attempts={attempts}, source={source}, actual region={:?}, latent replay error={max_lp}, field replay error={error}, real conditional gradient norms={:?}",s.working().device(),s.measurements().last().unwrap().valid.sum(Kind::Int64).int64_value(&[]),gn);
        Ok(())
    }

    #[test]
    #[ignore = "requires actual frozen private 09g migration, no training"]
    fn actual_silence_and_delayed_epoch_evidence()->R<()> {
        prepare_test_backend()?;
        no_grad(||{
            tch::set_num_threads(1);tch::manual_seed(30107);
            let mut s=real_session()?;
            let source=s.publish_available(&RawSource::text("real request"),0.,None)?;
            let n=s.available()[0].pairs;
            let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
            c.mode=0;c.center=0;c.radius=1;c.duration=0.2;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
            let look=s.start_observation(source,c,0.,false)?;
            let mut silence=None;
            for _ in 0..32 {
                if let Some(_)=s.stage_expression(0.01,1,0.1,true)?{s.discard_proposal(0.01)?;}
                else{silence=s.actual_action_ids().last().copied();break;}
            }
            let silence=silence.ok_or("fixture obtained no autonomous sampled silence")?;
            assert_eq!(s.terminal_action(),None);
            assert_eq!(s.look_pending(),Some(look));
            assert!(!s.actuals[&silence].ended);
            s.complete_observation(look,0.21,false)?;
            // Controlled physical fixture, not a claim of learned expression.
            let action=stage_fixture(&mut s,RawSource::text("A"),true,0.22)?;
            s.commit_next(0.22)?;
            let packet=s.poll_output(24,0.23)?.unwrap();
            let d=s.ack_output(packet.ticket,packet.carrier.size()[0] as usize,0.24,false)?;
            assert!(d.complete&&d.valid==Some(true));
            let first=s.record_outcome(action,0.4,0.25)?;
            let demo=s.publish_demonstration(action,source,&RawSource::text("abcdefghijklmnop"),0.26)?;
            assert!(!s.actual_objectives(&[first])?.iter().any(|g|g.name=="actual_demonstrated_boundary"));
            // Explicitly exercise the lifecycle transition without updating
            // any parameter or moment. No optimizer/training in this fixture.
            s.learning_committed(true,&[first])?;
            assert_eq!(s.epoch(),1);
            let n=s.available().iter().find(|x|x.id==demo).unwrap().pairs;
            let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
            c.mode=0;c.center=n-1;c.radius=0;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
            let l=s.start_observation(demo,c,0.27,false)?;
            let acquired=s.complete_observation(l,0.30,false)?;
            assert!(acquired.terminal_boundary.is_some());
            assert!(acquired.region[0]>=DEVICE_PAIRS,"actual acquired long demo must reach beyond original one-slot drive");
            let feedback=s.arrive_feedback(action,&RawSource::text("real reply"),0.31)?;
            let n=s.available().iter().find(|x|x.id==feedback).unwrap().pairs;
            let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
            c.mode=0;c.center=0;c.radius=0;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
            let l=s.start_observation(feedback,c,0.32,false)?;
            s.complete_observation(l,0.35,false)?;
            assert_eq!(s.measurements().last().unwrap().originating_forecast.as_ref().map(|x|x.0),Some(action));
            let second=stage_fixture(&mut s,RawSource::text("B"),true,0.36)?;
            s.commit_next(0.36)?;
            let d=s.poll_output(24,0.37)?.unwrap();
            s.ack_output(d.ticket,d.carrier.size()[0] as usize,0.38,false)?;
            let result=s.record_outcome(second,0.2,0.39)?;
            let groups=s.actual_objectives(&[result])?;
            let names=groups.iter().map(|g|g.name.as_str()).collect::<Vec<_>>();
            assert!(names.contains(&"actual_demonstrated_boundary")&&names.contains(&"actual_demonstrated_physical_drive")&&names.contains(&"actual_future_physical_feedback"));
            println!("actual 30 causal fixture: silence {silence} did not cancel sensor; delayed source {demo} after epoch 1; actual boundary {:?}; fresh objectives {:?}",acquired.terminal_boundary,names);
            Ok(())
        })
    }

    #[test]
    #[ignore = "requires actual frozen private 09g migration, no training"]
    fn actual_port_end_can_continue()->R<()> {
        prepare_test_backend()?;
        no_grad(||{
            tch::set_num_threads(1);tch::manual_seed(30115);
            let mut s=real_session()?;
            let mut time=0.;
            let source=s.publish_available(&RawSource::text("new available observation"),time,None)?;
            for _ in 0..32{
                time+=0.01;let action=stage_fixture(&mut s,RawSource::text("A"),true,time)?;
                s.commit_next(time)?;
                time+=0.01;let p=s.poll_output(24,time)?.unwrap();
                time+=0.01;let delivery=s.ack_output(p.ticket,p.carrier.size()[0] as usize,time,true)?;
                assert!(delivery.stream_end&&delivery.valid==Some(true));
                if s.terminal_action().is_none(){
                    assert!(!s.wire_open());
                    let n=s.available().iter().find(|x|x.id==source).unwrap().pairs;
                    let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
                    c.mode=0;c.center=0;c.radius=0;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
                    let l=s.start_observation(source,c,time,false)?;
                    s.complete_observation(l,time+0.03,false)?;
                    assert_eq!(s.terminal_action(),None);
                    let replay=s.fixed_replay()?;
                    assert!((&replay.working-s.working()).abs().max().double_value(&[])<1e-5);
                    println!("actual port end of action {action} retained native continuation and later physical observation");
                    return Ok(());
                }
                time+=0.01;let index=s.record_outcome(action,1.,time)?;
                s.finish_task(index,&[action],time)?;
            }
            Err("actual frozen native terminal control did not sample continuation in finite fixture".into())
        })
    }

    #[test]
    #[ignore = "requires actual frozen private 09g migration, no training"]
    fn actual_all_failure_history_has_no_false_task_credit()->R<()>{
        prepare_test_backend()?;
        no_grad(||{
            tch::set_num_threads(1);tch::manual_seed(30126);
            let mut s=real_session()?;
            let mut time=0.;
            for i in 0..2{
                s.begin_task(time)?;
                s.publish_available(&RawSource::text(if i==0{"actual task one"}else{"different physical task two"}),time,None)?;
                time+=0.01;let a=stage_fixture(&mut s,RawSource::text("bad"),true,time)?;
                s.commit_next(time)?;
                time+=0.01;let p=s.poll_output(24,time)?.unwrap();
                time+=0.01;s.ack_output(p.ticket,p.carrier.size()[0] as usize,time,true)?;
                time+=0.01;let o=s.record_outcome(a,1.,time)?;
                assert_eq!(s.outcomes()[o].baseline,if i==0{None}else{Some(1.)});
                let groups=s.actual_objectives(&[o])?;
                assert!(!groups.iter().any(|g|g.name=="actual_task_credit"));
                assert!(groups.iter().any(|g|g.name=="actual_action_risk"));
                s.finish_task(o,&[a],time)?;
            }
            println!("actual task history baseline first None, second 1; two actual losses 1, no task policy group; prediction remains learnable");
            Ok(())
        })
    }

    #[test]
    #[ignore = "actual frozen 09h parent, in-memory mechanism diagnostic only"]
    fn real_evidence_update_then_late_feedback_has_gradient()->R<()>{
        prepare_test_backend()?;
        tch::set_num_threads(1);tch::manual_seed(30901);
        let gpu=std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1");
        let dev=if gpu {if !crate::device::cuda_available()?{return Err("actual CUDA unavailable".into())}Device::Cuda(0)}else{Device::Cpu};
        let path=PathBuf::from("private/native29_course_09h");
        let before_manifest=std::fs::read(path.join("manifest.json")).map_err(|e|e.to_string())?;
        let before_payload=std::fs::read(path.join("tensors.bin")).map_err(|e|e.to_string())?;
        let mut cp=load_checkpoint(&path,dev).map_err(|e|e.to_string())?;
        crate::learn::migrate_native_v8(&mut cp.parameters,&mut cp.optimizer)?;
        let before_steps=cp.optimizer.steps;
        let model=Model::new(cp.parameters,cp.manifest.legacy_geometry.residual_transport_strength)?;
        let mut s=match cp.runtime.take(){Some(q)=>Session::restore(model,q)?,None=>Session::new(model,cp.initial,None)?};
        let t=s.clocks.external;
        assert!(!s.has_unlearned_measurements());
        assert!(s.actual_objectives(&[]).is_err());
        let source=s.publish_available(&RawSource::text("actual optical calibration sample"),t,None)?;
        let n=s.available().iter().find(|a|a.id==source).unwrap().pairs;
        let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
        c.mode=0;c.center=1;c.radius=1;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
        let l=s.start_observation(source,c,t,false)?;
        s.complete_observation(l,t+0.03,false)?;
        let action=stage_fixture(&mut s,RawSource::text("A"),true,t+0.04)?;
        s.commit_next(t+0.04)?;
        let p=s.poll_output(24,t+0.05)?.unwrap();
        s.ack_output(p.ticket,p.carrier.size()[0] as usize,t+0.06,false)?;
        // The exterior sends no score at this point. The actually acquired
        // optical evidence alone must support a finite parameter transaction.
        assert!(s.outcomes().is_empty()&&s.has_unlearned_measurements());
        let report=s.learn_actual(&mut cp.optimizer,&[])?;
        assert!(report.accepted,"real evidence-only finite transaction rejected: {}",report.reason);
        assert_eq!(cp.optimizer.steps,before_steps+1);
        assert!(report.accepted_update_norm>0.);
        assert!(!s.has_unlearned_measurements());
        assert!(s.actual_objectives(&[]).is_err());
        // An actual new exterior reply arrives only after the optimizer commit.
        let reply=s.arrive_feedback(action,&RawSource::text("measured reply after update"),t+0.07)?;
        let n=s.available().iter().find(|a|a.id==reply).unwrap().pairs;
        let mut c=s.model.observation_control(s.working(),n,0.,0.,false)?;
        c.mode=0;c.center=0;c.radius=0;c.duration=0.02;c.precision=0.;c.latent=None;c.logp=zero_lp(s.working());
        let l=s.start_observation(reply,c,t+0.08,false)?;
        s.complete_observation(l,t+0.11,false)?;
        let groups=s.actual_objectives(&[])?;
        let future=groups.iter().find(|g|g.name=="actual_future_physical_feedback").ok_or("delayed causal forecast objective missing")?;
        let g=Tensor::f_run_backward(&[&future.loss],&[&s.model.parameters["future_readout.weight"]],false,false).map_err(|e|e.to_string())?;
        let norm=g[0].norm().double_value(&[]);
        assert!(norm.is_finite()&&norm>0.);
        assert_eq!(before_manifest,std::fs::read(path.join("manifest.json")).map_err(|e|e.to_string())?);
        assert_eq!(before_payload,std::fs::read(path.join("tensors.bin")).map_err(|e|e.to_string())?);
        println!("actual {:?} 09h evidence-only update, steps {}→{}, net norm {}, delayed real target gradient {}, no external task score, disk bytes unchanged",dev,before_steps,cp.optimizer.steps,report.accepted_update_norm,norm);
        Ok(())
    }

}
