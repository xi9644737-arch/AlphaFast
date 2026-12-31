//! Prequential environment harness. One Session across mixed real tasks,
//! never a split language/math/code model. Teacher data stay outside H.
use std::{fs,io::{self,Write},path::Path};
use serde::Deserialize;use sha2::{Digest,Sha256};use tch::Tensor;
use serde_json::json;
use crate::{checkpoint::{Checkpoint},field::Model,physical::RawSource,runtime::{Session,EventKind,Id},education::{RustCase,run_arithmetic_task}};

#[derive(Deserialize,Clone)]
#[serde(deny_unknown_fields)]
pub struct RealTask{pub presentation:String,pub environment:Environment,#[serde(default)]pub demonstrated_expression:Option<String>,#[serde(default)]pub verified_explanation:Option<VerifiedExplanation>}
#[derive(Deserialize,Clone)]
#[serde(deny_unknown_fields)]
pub struct VerifiedExplanation{pub source:String,pub text:String,pub verification:String}
#[derive(Deserialize,Clone)]
#[serde(tag="kind",rename_all="snake_case")]
pub enum Environment{
    RustArithmetic{cases:Vec<[i64;3]>},
    Numerical{expected:f64,tolerance:f64},
    Imitation{expected:String},
    Listener,
}
pub struct ActualAttempt {pub task_source:u64,pub action:Option<u64>,pub text:String,pub valid:bool,pub interrupted:bool,pub output_pairs:u64,pub first_event:u64}
/// Window-local audit of same-H condition certificates. A real physical
/// source/local fact is not a new independent observation each time it
/// conditions a genuinely later response opportunity. Prior visible events
/// seed uniqueness only; they never inflate the current counts.
#[derive(Default)]
struct ProposalOwnerAudit {
    events:usize, actions:usize, pairs:usize, boundaries:usize, proof_decisions:usize,
    opportunities:usize, initial_opportunities:usize, correction_opportunities:usize,
    complete_events:usize, partial_events:usize, scratch_events:usize, proposal_events:usize,
    singleton_pairs:usize, ambiguous_pairs:usize, invalid_subset_metadata:usize, legacy_missing_opportunity:usize,
    nonintervention_events:usize, nonintervention_pairs:usize, nonintervention_boundaries:usize,
    no_ack_events:usize, no_ack_pairs:usize, no_ack_boundaries:usize, no_ack_nonintervention_events:usize, no_ack_intervention_events:usize, no_ack_scratch_events:usize,
    unique_factual_pairs:usize, unique_factual_boundaries:usize, unique_versioned_pairs:usize, unique_versioned_boundaries:usize,
    new_factual_pairs:usize, new_factual_boundaries:usize,
    reused_factual_pairs:usize, reused_factual_boundaries:usize,
    reused_from_history_pairs:usize, reused_from_history_boundaries:usize,
    duplicate_opportunity_events:usize, duplicate_opportunity_pairs:usize, duplicate_opportunity_boundaries:usize,
    duplicate_opportunity_history_pairs:usize, duplicate_opportunity_history_boundaries:usize,
}
impl ProposalOwnerAudit {
    fn from_events(prior:&[crate::runtime::Event],events:&[crate::runtime::Event])->Self {
        use std::collections::{BTreeMap,BTreeSet};
        let mut out=Self::default();
        let current_actions:BTreeSet<Id>=events.iter().filter_map(|e|match &e.kind{EventKind::ActualProposalCertificateOwner{action,scratch:false,..}=>Some(*action),_=>None}).collect();
        let current_sources:BTreeSet<Id>=events.iter().filter_map(|e|match &e.kind{EventKind::ActualProposalCertificateOwner{source,..}=>Some(*source),_=>None}).collect();
        if current_sources.is_empty(){return out;}
        let acked:BTreeSet<Id>=prior.iter().chain(events.iter()).filter_map(|e|match &e.kind{
            EventKind::AckPhysicalCaptured{action,pairs,..}|EventKind::Sent{action,pairs,..} if *pairs>0&&current_actions.contains(action)=>Some(*action),_=>None
        }).collect();
        let mut old_pairs=BTreeSet::new();let mut old_boundaries=BTreeSet::new();
        let mut old_opps=BTreeSet::new();let mut old_opp_pairs=BTreeSet::new();let mut old_opp_boundaries=BTreeSet::new();let mut old_known_pairs=BTreeSet::new();let mut old_known_boundaries=BTreeSet::new();
        let mut pair_opps:BTreeMap<(Id,usize),BTreeSet<Id>>=BTreeMap::new();
        let mut boundary_opps:BTreeMap<(Id,usize),BTreeSet<Id>>=BTreeMap::new();
        for e in prior {
            if let EventKind::ActualProposalCertificateOwner{source,opportunity,local_pairs,boundaries,..}=&e.kind {
                if !current_sources.contains(source){continue;}
                // Old archived events may lack the new opportunity/version
                // metadata: their real local support is still seen, but
                // they cannot establish a distinct declared opportunity.
                old_pairs.extend(local_pairs.iter().map(|&j|(*source,j)));
                old_boundaries.extend(boundaries.iter().map(|&b|(*source,b)));
                if *opportunity!=0{
                    old_opps.insert((*source,*opportunity));
                    for &j in local_pairs{let k=(*source,j);old_opp_pairs.insert((*source,*opportunity,j));old_known_pairs.insert(k);pair_opps.entry(k).or_default().insert(*opportunity);}
                    for &b in boundaries{let k=(*source,b);old_opp_boundaries.insert((*source,*opportunity,b));old_known_boundaries.insert(k);boundary_opps.entry(k).or_default().insert(*opportunity);}
                }
            }
        }
        let mut pairs=BTreeSet::new();let mut boundaries=BTreeSet::new();
        let mut versioned_pairs=BTreeSet::new();let mut versioned_boundaries=BTreeSet::new();
        let mut actions=BTreeSet::new();let mut proofs=BTreeSet::new();
        let mut opps=BTreeSet::new();let mut initial_opps=BTreeSet::new();let mut correction_opps=BTreeSet::new();
        let mut opp_pairs=BTreeSet::new();let mut opp_boundaries=BTreeSet::new();
        for e in events {
            if let EventKind::ActualProposalCertificateOwner{source,action,opportunity,correction,complete,scratch,version,nonintervention,local_pairs,boundaries:actual_boundaries,proof_decisions,subset_sizes,..}=&e.kind {
                out.events+=1;out.pairs+=local_pairs.len();out.boundaries+=actual_boundaries.len();
                if *scratch{out.scratch_events+=1;}else{out.proposal_events+=1;actions.insert(*action);}
                proofs.extend(proof_decisions.iter().map(|&d|(*source,d)));
                if *opportunity==0{
                    out.legacy_missing_opportunity+=1;
                }else{
                    let k=(*source,*opportunity);
                    if !opps.insert(k)||old_opps.contains(&k){out.duplicate_opportunity_events+=1;}
                    if *correction{correction_opps.insert(k);}else{initial_opps.insert(k);}
                    if *complete{out.complete_events+=1;}else{out.partial_events+=1;}
                    if subset_sizes.len()!=local_pairs.len()||subset_sizes.iter().any(|&k|k==0){out.invalid_subset_metadata+=1;}
                    else{out.singleton_pairs+=subset_sizes.iter().filter(|&&k|k==1).count();out.ambiguous_pairs+=subset_sizes.iter().filter(|&&k|k>1).count();}
                }
                if *nonintervention{out.nonintervention_events+=1;out.nonintervention_pairs+=local_pairs.len();out.nonintervention_boundaries+=actual_boundaries.len();}
                // Scratch has no external proposal or causal ACK. It is
                // explicitly reported, never called a failed intervention.
                if *scratch||!acked.contains(action){
                    out.no_ack_events+=1;out.no_ack_pairs+=local_pairs.len();out.no_ack_boundaries+=actual_boundaries.len();
                    if *scratch{out.no_ack_scratch_events+=1;}else if *nonintervention{out.no_ack_nonintervention_events+=1;}else{out.no_ack_intervention_events+=1;}
                }
                // Physical pair and boundary are different factual domains.
                // One location K is (source,local coordinate) within a real
                // context; the versioned counts also preserve codec identity.
                // Reusing K in a DIFFERENT declared omega is legitimate,
                // but assigning it twice in the SAME omega is an audit error.
                for &j in local_pairs{
                    let key=(*source,j);if pairs.insert(key)&&!old_pairs.contains(&key){out.new_factual_pairs+=1;}
                    if *opportunity!=0{versioned_pairs.insert((*source,*version,j));}
                    if *opportunity!=0{
                        let k=(*source,*opportunity,j);
                        if !opp_pairs.insert(k){out.duplicate_opportunity_pairs+=1;}
                        else if old_opp_pairs.contains(&k){out.duplicate_opportunity_history_pairs+=1;}
                        else{
                            let owners=pair_opps.entry(key).or_default();
                            if owners.iter().any(|&o|o!=*opportunity){out.reused_factual_pairs+=1;if old_known_pairs.contains(&key){out.reused_from_history_pairs+=1;}}
                            owners.insert(*opportunity);
                        }
                    }
                }
                for &b in actual_boundaries{
                    let key=(*source,b);if boundaries.insert(key)&&!old_boundaries.contains(&key){out.new_factual_boundaries+=1;}
                    if *opportunity!=0{versioned_boundaries.insert((*source,*version,b));}
                    if *opportunity!=0{
                        let k=(*source,*opportunity,b);
                        if !opp_boundaries.insert(k){out.duplicate_opportunity_boundaries+=1;}
                        else if old_opp_boundaries.contains(&k){out.duplicate_opportunity_history_boundaries+=1;}
                        else{
                            let owners=boundary_opps.entry(key).or_default();
                            if owners.iter().any(|&o|o!=*opportunity){out.reused_factual_boundaries+=1;if old_known_boundaries.contains(&key){out.reused_from_history_boundaries+=1;}}
                            owners.insert(*opportunity);
                        }
                    }
                }
            }
        }
        out.actions=actions.len();out.proof_decisions=proofs.len();out.opportunities=opps.len();
        out.initial_opportunities=initial_opps.len();out.correction_opportunities=correction_opps.len();
        out.unique_factual_pairs=pairs.len();out.unique_factual_boundaries=boundaries.len();
        out.unique_versioned_pairs=versioned_pairs.len();out.unique_versioned_boundaries=versioned_boundaries.len();
        out
    }
    fn add(&mut self,other:&Self){
        self.events+=other.events;self.actions+=other.actions;self.pairs+=other.pairs;self.boundaries+=other.boundaries;self.proof_decisions+=other.proof_decisions;
        self.opportunities+=other.opportunities;self.initial_opportunities+=other.initial_opportunities;self.correction_opportunities+=other.correction_opportunities;
        self.complete_events+=other.complete_events;self.partial_events+=other.partial_events;self.scratch_events+=other.scratch_events;self.proposal_events+=other.proposal_events;
        self.singleton_pairs+=other.singleton_pairs;self.ambiguous_pairs+=other.ambiguous_pairs;self.invalid_subset_metadata+=other.invalid_subset_metadata;self.legacy_missing_opportunity+=other.legacy_missing_opportunity;
        self.nonintervention_events+=other.nonintervention_events;self.nonintervention_pairs+=other.nonintervention_pairs;self.nonintervention_boundaries+=other.nonintervention_boundaries;
        self.no_ack_events+=other.no_ack_events;self.no_ack_pairs+=other.no_ack_pairs;self.no_ack_boundaries+=other.no_ack_boundaries;
        self.no_ack_nonintervention_events+=other.no_ack_nonintervention_events;self.no_ack_intervention_events+=other.no_ack_intervention_events;self.no_ack_scratch_events+=other.no_ack_scratch_events;
        self.unique_factual_pairs+=other.unique_factual_pairs;self.unique_factual_boundaries+=other.unique_factual_boundaries;
        self.unique_versioned_pairs+=other.unique_versioned_pairs;self.unique_versioned_boundaries+=other.unique_versioned_boundaries;
        self.new_factual_pairs+=other.new_factual_pairs;self.new_factual_boundaries+=other.new_factual_boundaries;
        self.reused_factual_pairs+=other.reused_factual_pairs;self.reused_factual_boundaries+=other.reused_factual_boundaries;
        self.reused_from_history_pairs+=other.reused_from_history_pairs;self.reused_from_history_boundaries+=other.reused_from_history_boundaries;
        self.duplicate_opportunity_events+=other.duplicate_opportunity_events;self.duplicate_opportunity_pairs+=other.duplicate_opportunity_pairs;self.duplicate_opportunity_boundaries+=other.duplicate_opportunity_boundaries;
        self.duplicate_opportunity_history_pairs+=other.duplicate_opportunity_history_pairs;self.duplicate_opportunity_history_boundaries+=other.duplicate_opportunity_history_boundaries;
    }
    fn json(&self)->serde_json::Value{
        json!({"owner_events":self.events,"owner_actions":self.actions,"pair_facts":self.pairs,"boundary_facts":self.boundaries,"proof_decisions":self.proof_decisions,
            "conditioned_opportunities":{"actual_opportunities":self.opportunities,"initial":self.initial_opportunities,"correction":self.correction_opportunities,
                "complete_owner_events":self.complete_events,"partial_owner_events":self.partial_events,"actual_proposal_owner_events":self.proposal_events,"scratch_owner_events":self.scratch_events,
                "pair_support_factors":self.pairs,"boundary_support_factors":self.boundaries,"singleton_pair_factors":self.singleton_pairs,"ambiguous_pair_factors":self.ambiguous_pairs,
                "invalid_subset_metadata_events":self.invalid_subset_metadata,"legacy_missing_opportunity_events":self.legacy_missing_opportunity},
            "unique_factual_support":{"source_local_pair_positions":self.unique_factual_pairs,"source_local_boundary_positions":self.unique_factual_boundaries,
                "source_version_local_pair_positions":self.unique_versioned_pairs,"source_version_local_boundary_positions":self.unique_versioned_boundaries,
                "new_vs_visible_history_pair_positions":self.new_factual_pairs,"new_vs_visible_history_boundary_positions":self.new_factual_boundaries},
            "factual_reuse_across_opportunities":{"pair_factors":self.reused_factual_pairs,"boundary_factors":self.reused_factual_boundaries,
                "from_previous_visible_history_pairs":self.reused_from_history_pairs,"from_previous_visible_history_boundaries":self.reused_from_history_boundaries},
            "nonintervention":{"owner_events":self.nonintervention_events,"pair_facts":self.nonintervention_pairs,"boundary_facts":self.nonintervention_boundaries},
            "no_physical_ack":{"owner_events":self.no_ack_events,"pair_facts":self.no_ack_pairs,"boundary_facts":self.no_ack_boundaries,
                "nonintervention_owner_events":self.no_ack_nonintervention_events,"intervention_owner_events":self.no_ack_intervention_events,"scratch_owner_events":self.no_ack_scratch_events},
            "duplicate_same_opportunity":{"owner_events":self.duplicate_opportunity_events,"pair_factors":self.duplicate_opportunity_pairs+self.duplicate_opportunity_history_pairs,
                "boundary_factors":self.duplicate_opportunity_boundaries+self.duplicate_opportunity_history_boundaries},
            "duplicate_k":{"key_domain":"source+declared_opportunity+local_fact","pair_facts":self.duplicate_opportunity_pairs+self.duplicate_opportunity_history_pairs,"boundary_facts":self.duplicate_opportunity_boundaries+self.duplicate_opportunity_history_boundaries,
                "current_window_pairs":self.duplicate_opportunity_pairs,"current_window_boundaries":self.duplicate_opportunity_boundaries,
                "previous_visible_history_pairs":self.duplicate_opportunity_history_pairs,"previous_visible_history_boundaries":self.duplicate_opportunity_history_boundaries}})
    }
}
/// Full-expression distance for an external echo listener; Unicode scalars
/// are used only to grade received text, never to drive model computation.
fn imitation_edit_distance(actual:&str,expected:&str)->usize {
    let target=expected.chars().collect::<Vec<_>>();
    let mut row=(0..=target.len()).collect::<Vec<_>>();
    for (i,c) in actual.chars().enumerate(){
        let mut prior=row[0]; row[0]=i+1;
        for (j,&d) in target.iter().enumerate(){
            let old=row[j+1];
            row[j+1]=(old+1).min(row[j]+1).min(prior+usize::from(c!=d));
            prior=old;
        }
    }
    row[target.len()]
}
#[cfg(test)]
#[test]
fn actual_imitation_listener_distance(){
    assert_eq!(imitation_edit_distance("你好","你好"),0);
    assert_eq!(imitation_edit_distance("你","你好"),1);
    assert_eq!(imitation_edit_distance("cat","cap"),1);
    assert_eq!(imitation_edit_distance("","a"),1);
}
impl RealTask {
    fn verified_demonstration(&self,workspace:&Path)->Option<String>{
        let text=self.demonstrated_expression.as_ref()?;
        // The environment has actually supplied this whole expression as
        // a demonstration; verify its actual effect independently before
        // offering it. In echo tasks the stimulus is the original text; the separately published demonstration is verified against it.
        let success=match &self.environment{
            Environment::Numerical{expected,tolerance}=>text.trim().parse::<f64>().ok().is_some_and(|x|x.is_finite()&&(x-expected).abs()<=*tolerance),
            Environment::RustArithmetic{cases}=>{let rows=cases.iter().map(|v|RustCase{x:v[0],y:v[1],expected:v[2]}).collect::<Vec<_>>();run_arithmetic_task(text,&rows,workspace).loss==Some(0.)},
            Environment::Imitation{expected}=>!expected.is_empty() && text==expected,
            Environment::Listener=>false, // requires genuine separate listener verification, never assume
        };
        if success{Some(text.clone())}else{None}
    }
    fn exact_echo_stimulus(&self,verified_example:Option<&str>)->bool{
        matches!(&self.environment,Environment::Imitation{expected} if expected==&self.presentation&&verified_example==Some(expected.as_str()))
    }
    fn redundant_echo_explanation(&self)->bool{
        self.verified_explanation.as_ref().is_some_and(|e|e.text==self.presentation||e.text==format!("原文：{}",self.presentation))
    }
    fn eligible_explanation(&self,verified_example:Option<&str>)->Option<&VerifiedExplanation>{
        verified_example?;
        self.verified_explanation.as_ref().filter(|e|!e.source.trim().is_empty()&&!e.text.trim().is_empty()&&!e.verification.trim().is_empty())
    }
    /// Publish an independently sourced teaching explanation after the actual
    /// result is durably recorded. It is not a predicted physical consequence,
    /// nor a demonstration target; the same eye must choose what to acquire.
    /// Verification text records external provenance, not a proof by this harness.
    fn publish_external_explanation(&self,session:&mut Session,verified_example:Option<&str>,time:f64,record:&mut impl Write,context:Option<&str>,task:Option<usize>)->Result<Option<u64>,String>{
        if let Some(e)=self.eligible_explanation(verified_example){
            let source=tch::no_grad(||session.publish_available(&RawSource::text(&e.text),time,None))?;
            writeln!(record,"{}",json!({"event":"actual_verified_explanation","context":context,"task":task,"source_id":source,"external_source":e.source,"external_verification":e.verification,"explanation":e.text,"independent_demonstration_verified":true,"kind":"actual_external_teaching_source_not_policy_target"})).map_err(|e|e.to_string())?;
            return Ok(Some(source));
        }else if self.verified_explanation.is_some(){
            writeln!(record,"{}",json!({"event":"actual_explanation_not_published","context":context,"task":task,"reason":"independent demonstration not verified or explanation provenance incomplete"})).map_err(|e|e.to_string())?;
        }
        Ok(None)
    }
    fn external_result(&self,attempt:&ActualAttempt,workspace:&Path)->Result<(Option<f64>,String),String>{
        if attempt.action.is_none() {return Ok((None,"实际资源中断；没有已执行行动可评分".into()))}
        if !attempt.valid{return Ok((Some(1.),"实际物理信号非法，未产生可理解表达".into()))}
        match &self.environment{
            Environment::RustArithmetic{cases}=>{
                let rows=cases.iter().map(|r|RustCase{x:r[0],y:r[1],expected:r[2]}).collect::<Vec<_>>();
                let outcome=run_arithmetic_task(&attempt.text,&rows,workspace);
                // Unsupported/arbitrary submitted code is truly refused by
                // the external device, not executed or silently altered.
                // If safe arithmetic task has a malformed non-solution,
                // execution's requested result was not achieved.
                let loss=outcome.loss.or_else(||if outcome.attempted{Some(1.)}else{None});
                let results=outcome.actual_results.iter().zip(&rows).map(|(r,c)|format!("x={}, y={}, 实际={:?}, 核验目标={}, {}",r.x,r.y,r.actual,c.expected,r.observation)).collect::<Vec<_>>().join("; ");
                let feedback=if results.is_empty(){outcome.feedback}else{format!("{}; {}",outcome.feedback,results)};
                Ok((loss,feedback))
            },
            Environment::Numerical{expected,tolerance}=>{
                if !expected.is_finite()||!tolerance.is_finite()||*tolerance<0.{return Err("invalid real numerical environment tolerance".into())}
                let actual=attempt.text.trim().parse::<f64>().ok().filter(|v|v.is_finite());
                let error=actual.map(|x|(x-expected).abs());
                let success=error.is_some_and(|e|e<=*tolerance);
                // Actual numerical deviation supplies graded consequences, not
                // a hidden desired route. Success remains the same tolerance.
                let loss=if success{0.}else{error.map(|e|if e.is_finite(){e/(1.+e)}else{1.}).unwrap_or(1.)};
                Ok((Some(loss),format!("实际回答 {:?}；实际核验目标 {expected}；实际绝对差 {:?}；符合目标: {success}",actual,error)))
            },
            Environment::Imitation{expected}=>{
                if expected.is_empty(){return Err("empty imitation target".into())}
                // A real echo listener checks the entire received string. No
                // character is chosen for the model, no answer enters H.
                let distance=imitation_edit_distance(&attempt.text,expected);
                let n=attempt.text.chars().count().max(expected.chars().count()).max(1);
                let loss=distance as f64/n as f64;
                Ok((Some(loss),format!("实际复述 {:?}；听者原文 {:?}；完整字符编辑差 {}；完全一致: {}",attempt.text,expected,distance,distance==0)))
            },
            Environment::Listener=>{
                println!("实际表达: {:?}",attempt.text);
                println!("实际听者反馈（JSON一行：loss 为0..1或null，reply为实际回应）:");
                let mut l=String::new();io::stdin().read_line(&mut l).map_err(|e|e.to_string())?;
                #[derive(Deserialize,Clone)]struct Reply{loss:Option<f64>,reply:String}
                let r:Reply=serde_json::from_str(&l).map_err(|e|e.to_string())?;
                if r.loss.is_some_and(|x|!x.is_finite()||!(0. ..=1.).contains(&x)){return Err("need actual listener score".into())}
                Ok((r.loss,r.reply))
            },
        }
    }
}
/// Attempt one newly arrived real task. Budget is external resource capacity,
/// never forced input coverage, prescribed word count, or labelled action.
pub fn attempt_task(session:&mut Session,presentation:&str,sample:bool,max_dispatch:usize)->Result<ActualAttempt,String>{
    session.bind_event_frontier()?;attempt_task_on_frontier(session,presentation,sample,max_dispatch)
}
fn attempt_task_on_frontier(session:&mut Session,presentation:&str,sample:bool,max_dispatch:usize)->Result<ActualAttempt,String>{
    let start=session.events().len();let offset=session.clocks.output_pairs;
    let mut time=session.clocks.external;
    session.begin_task(time)?;
    session.declare_risk_opportunities(max_dispatch)?;
    let task_source=session.publish_task_input(&RawSource::text(presentation),time)?;
    let mut text=String::new();let mut valid=true;let mut interrupted=false;let mut action=None;let mut ended=false;
    for _ in 0..max_dispatch{
        let (_,_,deliveries)=Session::event_tick_batch(std::slice::from_mut(session),std::slice::from_mut(&mut time),&[true],5.,2,0.,sample)?;
        for (_,r) in deliveries{action=Some(r.action);text.push_str(&r.text);if r.valid==Some(false){valid=false;}if r.state_fault.is_some(){interrupted=true;}}
        if let Some(id)=session.terminal_action(){action=Some(id);ended=true;break}
    }
    if !ended{
        interrupted=true;
        for r in session.close_event_frontier(time,"actual task resource exhausted",sample)?{action=Some(r.action);text.push_str(&r.text);if r.valid==Some(false){valid=false;}if r.state_fault.is_some(){interrupted=true;}}
    }
    let first_event=session.events().get(start).map(|e|e.seq).unwrap_or(0);
    Ok(ActualAttempt{task_source,action,text,valid,interrupted,output_pairs:session.clocks.output_pairs-offset,first_event})
}
/// Single real task pre-feedback transaction. The first performance is
/// physically written before the environment exposes any expected results.
pub fn receive_task_result(session:&mut Session,task:&RealTask,workspace:&Path,record:&mut fs::File,sample:bool,max_dispatch:usize)->Result<(ActualAttempt,Option<usize>),String>{
    if record.metadata().map_err(|e|e.to_string())?.len()==0{writeln!(record,"{}",json!({"event":"actual_causal_event_frontier","protocol":"actual_causal_event_frontier_v21","external_time":"actual environment supplied; constant for memory-only events","resource_unit":"actual_processed_pairs / physical_frame_width_24","forecast_elapsed":0.0,"independent_contexts":1})).map_err(|e|e.to_string())?;}
    let previous=session.actual_action_ids();let before_events=session.events().len();
    session.bind_event_frontier()?;
    let attempt=attempt_task_on_frontier(session,&task.presentation,sample,max_dispatch)?;
    let row=json!({"event":"actual_attempt_before_feedback","first_event":attempt.first_event,"action":attempt.action,"presentation":task.presentation,"text":attempt.text,"transport_valid":attempt.valid,"interrupted":attempt.interrupted,"output_pairs":attempt.output_pairs});
    writeln!(record,"{}",row).map_err(|e|e.to_string())?;
    for event in &session.events()[before_events..]{writeln!(record,"{}",json!({"event":"actual_runtime_event","record":event})).map_err(|e|e.to_string())?;}
    let after_attempt_events=session.events().len();
    record.flush().map_err(|e|e.to_string())?;record.sync_data().map_err(|e|e.to_string())?;
    let (loss,feedback)=task.external_result(&attempt,workspace)?;
    writeln!(record,"{}",json!({"event":"actual_feedback","action":attempt.action,"loss":loss,"actual_feedback":feedback})).map_err(|e|e.to_string())?;
    record.flush().map_err(|e|e.to_string())?;record.sync_data().map_err(|e|e.to_string())?;
    let offset=session.clocks.output_pairs-attempt.output_pairs;
    let mut encoder=crate::physical_cache::CachedEncoder::new(session.model.codec()?)?;
    let mut scored=tch::no_grad(||actual_echo_receipts(&[Some((&*session,task,&attempt,loss,offset))],&mut encoder))?;
    let actual_receipt=scored.pop().flatten();
    let policy=actual_receipt.as_ref().and_then(|r|r.policy.as_ref());
    if let Some((_,audit))=policy{writeln!(record,"{}",audit).map_err(|e|e.to_string())?;record.flush().map_err(|e|e.to_string())?;record.sync_data().map_err(|e|e.to_string())?;}
    let time=session.clocks.external;
    let outcome=if let (Some(action),Some(l))=(attempt.action,loss){
        let index=if let Some((g,_))=policy{session.record_task_outcome_graded(action,l,*g,time)?}else{session.record_task_outcome(action,l,time)?};
        if session.wire_open()||session.pending_action().is_some(){session.interrupt_stream(time,"actual external task ended; unsent proposal withdrawn")?;}
        let ids=session.actual_action_ids().into_iter().filter(|i|!previous.contains(i)).collect::<Vec<_>>();
        if let Some(e)=actual_receipt.as_ref().and_then(|r|r.extent.as_ref()){e.bind(session,index,time)?;}
        session.finish_task(index,&ids,time)?;
        if let Some(w)=actual_receipt.as_ref().and_then(|r|r.wire_feedback.as_ref()){w.bind(session,time)?;}
        Some(index)
    }else{
        if session.wire_open()||session.pending_action().is_some(){session.interrupt_stream(time,"unscored external task ended")?;}
        let ids=session.actual_action_ids().into_iter().filter(|i|!previous.contains(i)).collect::<Vec<_>>();
        session.finish_unscored_task(&ids,time)?;
        None
    };
    let correction_prior=if let (Some(index),Some(l),Some((g,_)))=(outcome,loss,policy){task.exact_echo_stimulus(task.demonstrated_expression.as_deref()).then_some((index,l,*g))}else{None};let mut physical_feedback=if let Some((g,_))=policy{format!("{feedback}；实际物理交付缺损 {g}")}else{feedback.clone()};if correction_prior.is_some(){physical_feedback.push_str(OPTIONAL_CORRECTION_TEXT);}let feedback_id=if let Some(action)=attempt.action {session.arrive_feedback(action,&RawSource::text(&physical_feedback),time)?}
    else{session.publish_available(&RawSource::text(&physical_feedback),time,None)?};
    let verified_example=task.verified_demonstration(workspace);
    let echo_bound=if outcome.is_some()&&task.exact_echo_stimulus(verified_example.as_deref()){
        session.bind_acquired_echo_teacher(attempt.task_source,attempt.action,session.clocks.output_pairs-attempt.output_pairs,time)?
    }else{false};
    if echo_bound{writeln!(record,"{}",json!({"event":"actual_echo_teacher_reused","source_id":attempt.task_source,"actual_verified_example":verified_example,"already_acquired_only":true})).map_err(|e|e.to_string())?;}
    else if !task.exact_echo_stimulus(verified_example.as_deref()){if let (Some(action),Some(example))=(attempt.action,verified_example.as_deref()){
        let result=session.publish_demonstration(action,attempt.task_source,&RawSource::text(&example),time);
        writeln!(record,"{}",json!({"event":"actual_demonstrated_expression","actual_verified_example":example,"source_id":result.as_ref().ok(),"unavailable_reason":result.as_ref().err()})).map_err(|e|e.to_string())?;
    }}
    if !(echo_bound&&task.redundant_echo_explanation()){task.publish_external_explanation(session,verified_example.as_deref(),time,record,None,None)?;}
    let mut written=after_attempt_events;
    if let Some((index,prior_exact,prior_g))=correction_prior{
        session.begin_echo_correction(attempt.task_source,feedback_id,index,time)?;
        let first=session.events().iter().rev().find(|e|matches!(&e.kind,EventKind::CorrectionOpportunity{source,..} if *source==attempt.task_source)).map(|e|e.seq).ok_or("actual correction opportunity event missing")?;
        writeln!(record,"{}",json!({"event":"actual_correction_opportunity","source":attempt.task_source,"feedback_source":feedback_id,"prior_outcome":index,"prior_exact":prior_exact,"prior_G":prior_g,"optional":true,"original_source_reused":true})).map_err(|e|e.to_string())?;
        record.flush().map_err(|e|e.to_string())?;record.sync_data().map_err(|e|e.to_string())?;
        let start=session.clocks.external;let offset=session.clocks.output_pairs;let mut time=start;
        let mut a=ActualAttempt{task_source:attempt.task_source,action:None,text:String::new(),valid:true,interrupted:false,output_pairs:0,first_event:first};
        let mut terminal=false;let mut used=0;
        for _ in 0..max_dispatch{
            used+=1;
            let (_,_,deliveries)=Session::event_tick_batch(std::slice::from_mut(session),std::slice::from_mut(&mut time),&[true],5.,2,0.,sample)?;
            for (_,r) in deliveries{a.action=Some(r.action);a.text.push_str(&r.text);if r.valid==Some(false){a.valid=false}if r.state_fault.is_some(){a.interrupted=true;}}
            if let Some(id)=session.terminal_action(){a.action=Some(id);terminal=true;break}
        }
        if !terminal{a.interrupted=true;for r in session.close_event_frontier(time,"actual correction response resource exhausted",sample)?{a.action=Some(r.action);a.text.push_str(&r.text);if r.valid==Some(false){a.valid=false;}}}
        a.output_pairs=session.clocks.output_pairs-offset;
        writeln!(record,"{}",json!({"event":"actual_correction_attempt","source":a.task_source,"prior_exact":prior_exact,"prior_G":prior_g,"first_event":a.first_event,"action":a.action,"text":a.text,"transport_valid":a.valid,"interrupted":a.interrupted,"output_pairs":a.output_pairs,"output_start":offset,"dispatch":used,"elapsed":session.clocks.external-start})).map_err(|e|e.to_string())?;
        for event in &session.events()[written..]{writeln!(record,"{}",json!({"event":"actual_runtime_event","record":event})).map_err(|e|e.to_string())?;}written=session.events().len();
        record.flush().map_err(|e|e.to_string())?;record.sync_data().map_err(|e|e.to_string())?;
        let retained=a.output_pairs==0;let mut geometry=None;let mut result=None;let mut correction_wire_feedback=None;let mut correction_extent_feedback=None;
        if a.action.is_some(){
            if retained&&terminal{result=Some((prior_exact,prior_g,true));}
            else if !retained{
                let (l,_)=task.external_result(&a,workspace)?;let l=l.ok_or("actual correction output lacks listener score")?;
                let mut received=tch::no_grad(||actual_echo_receipts(&[Some((&*session,task,&a,Some(l),offset))],&mut encoder))?;
                let r=received.pop().flatten().ok_or("actual correction physical comparator missing")?;
                let (g,audit)=r.policy.as_ref().ok_or("actual correction physical score missing")?;
                result=Some((l,*g,false));geometry=Some(audit.clone());correction_wire_feedback=r.wire_feedback;correction_extent_feedback=r.extent;
            }
        }
        writeln!(record,"{}",json!({"event":"actual_correction_feedback","source":a.task_source,"action":a.action,"prior_exact":prior_exact,"prior_G":prior_g,"new_exact":result.map(|r|r.0),"new_G":result.map(|r|r.1),"delta_G":result.map(|r|r.1-prior_g),"delta_exact":result.map(|r|r.0-prior_exact),"final_exact":result.map(|r|r.0).unwrap_or(prior_exact),"final_G":result.map(|r|r.1).unwrap_or(prior_g),"retained_prior":retained,"scored_actual_action":result.is_some(),"actual_autonomous_terminal":terminal,"output_pairs":a.output_pairs,"output_start":offset,"dispatch":used,"elapsed":session.clocks.external-start,"actual_geometry":geometry,"feedback_acquisition":correction_receipt_audit(session,&a,feedback_id)})).map_err(|e|e.to_string())?;
        record.flush().map_err(|e|e.to_string())?;record.sync_data().map_err(|e|e.to_string())?;
        let now=session.clocks.external;if session.wire_open()||session.pending_action().is_some(){session.interrupt_stream(now,"actual correction response ended")?;}
        let ids=session.open_actual_action_ids();
        if let (Some(action),Some((l,g,keep)))=(a.action,result){
            let index=session.record_task_outcome_graded(action,l,g,now)?;if !keep{if let Some(e)=correction_extent_feedback.as_ref(){e.bind(session,index,now)?;}}session.finish_task(index,&ids,now)?;
            if !keep{
                if let Some(w)=correction_wire_feedback.as_ref(){w.bind(session,now)?;}
                let bound=session.bind_acquired_echo_correction_teacher(a.task_source,action,offset,now)?;
                writeln!(record,"{}",json!({"event":"actual_echo_correction_teacher_reused","source":a.task_source,"action":action,"bound":bound,"original_source_reused":true,"old_certificate_not_replaced":true})).map_err(|e|e.to_string())?;
                let reply=format!("更正已收到；实际损失 {l}；实际物理交付缺损 {g}；完全一致: {}",l==0.);
                let id=session.arrive_feedback(action,&RawSource::text(&reply),now)?;
                writeln!(record,"{}",json!({"event":"actual_correction_feedback_published","source":id,"action":action,"no_repeated_target":true})).map_err(|e|e.to_string())?;
            }
        }else{session.finish_unscored_task(&ids,now)?;}
    }else{
        // Unscored or non-echo feedback retains its original observation-only
        // budget, with no invented correction permission.
        let mut feedback_time=session.clocks.external;
        for _ in 0..max_dispatch{
            let (_,_,deliveries)=Session::event_tick_batch(std::slice::from_mut(session),std::slice::from_mut(&mut feedback_time),&[true],5.,0,0.,sample)?;if !deliveries.is_empty(){return Err("feedback-only device produced unaccounted physical delivery".into())}
        }
    }
    if session.look_pending().is_some()||session.wire_open()||session.pending_action().is_some(){let now=session.clocks.external;let deliveries=session.close_event_frontier(now,"actual feedback resource exhausted",sample)?;if !deliveries.is_empty(){return Err("feedback-only frontier produced unaccounted physical delivery".into())}}
    for event in &session.events()[written..]{writeln!(record,"{}",json!({"event":"actual_runtime_event","record":event})).map_err(|e|e.to_string())?;}
    record.flush().map_err(|e|e.to_string())?;
    Ok((attempt,outcome))
}
/// One actual independent task per active physical context; every context's
/// state is retained. There is one parameter storage and one optimizer.
/// Compact, reversible listener receipt v2: same old extent; its tail is actual continuous policy consequence, not repeated MSE.
/// Original source was already published once; ACK was already genuinely
/// returned to the brain. Do not re-encode either complete waveform as
/// redundant verbose language. The exact signed comparator vector remains
/// an external audit and the original acquired teacher/ACK still supplies
/// the direct training gradient. Only this short real receipt is re-observed.
/// Typed externally assessed physical consequence, never reconstructed from audit JSON.
/// It is a signed actual target-minus-delivered-ACK residual on matched pairs only.
#[derive(serde::Serialize)]
struct ActualListenerWireFeedback{
    final_action:u64, output_start:u64, version:u64, matched_pairs:usize, residual:Vec<f64>,
}
impl ActualListenerWireFeedback{
    fn bind(&self,session:&mut Session,time:f64)->Result<(),String>{
        if session.model.operator_version<20{return Ok(())} // Explicit historic frozen-law execution has no new listener objective.
        if self.matched_pairs==0||self.residual.len()!=2*self.matched_pairs{return Err("invalid typed listener wire receipt extent".into())}
        session.bind_actual_listener_wire_feedback(self.final_action,self.output_start,self.version,&self.residual,time)?;
        Ok(())
    }
}
#[derive(Clone,Copy)]
struct ActualListenerExtentFeedback{output_start:u64,actual:u64,target:u64,target_nbits:usize,grouping:usize,version:u64}
impl ActualListenerExtentFeedback{
 fn bind(&self,session:&mut Session,index:usize,time:f64)->Result<(),String>{session.bind_actual_echo_extent(index,self.output_start,self.actual,self.target,self.target_nbits,self.grouping,self.version,time)}
}
struct EchoReceipt{raw:RawSource,audit:serde_json::Value,policy:Option<(f64,serde_json::Value)>,wire_feedback:Option<ActualListenerWireFeedback>,extent:Option<ActualListenerExtentFeedback>}
const OPTIONAL_CORRECTION_TEXT:&str="；听者可保留原答，或者在这次开放回应机会中更正；无新表达则保留原答。";
fn mark_optional_echo_correction(receipt:&mut EchoReceipt){
    // Same compact transport size; one actual listener-status bit, not a
    // prescribed action, candidate answer, or new source presentation.
    if receipt.raw.data.len()>=2{receipt.raw.data[1]|=1<<5;receipt.audit["bytes"]=json!(receipt.raw.data);}
    receipt.audit["optional_listener_correction"]=json!(true);
}
fn push_varint(out:&mut Vec<u8>,mut x:usize){while x>=128{out.push(((x&127) as u8)|128);x>>=7;}out.push(x as u8)}
fn actual_compact_echo_receipts(rows:&[Session],tasks:&[RealTask],assigned:&[Option<usize>],attempts:&[Option<ActualAttempt>],scores:&[Option<(Option<f64>,String)>],offsets:&[u64],encoder:&mut crate::physical_cache::CachedEncoder)->Result<Vec<Option<EchoReceipt>>,String>{
    let mut inputs=Vec::with_capacity(rows.len());
    for i in 0..rows.len(){if let Some(t)=assigned[i]{
        let attempt=attempts[i].as_ref().ok_or("missing real echo attempt")?;let loss=scores[i].as_ref().ok_or("echo comparator requires actual listener result")?.0;
        inputs.push(Some((&rows[i],&tasks[t],attempt,loss,offsets[i])));
    }else{inputs.push(None)}}
    actual_echo_receipts(&inputs,encoder)
}
/// Same external geometry comparator for ordinary and compact feedback.
/// The only inputs are the assessed actual attempt, actual sent physical
/// fragments, and the external receiver's correct same-phase waveform.
fn actual_echo_receipts(inputs:&[Option<(&Session,&RealTask,&ActualAttempt,Option<f64>,u64)>],encoder:&mut crate::physical_cache::CachedEncoder)->Result<Vec<Option<EchoReceipt>>,String>{
    let mut output:Vec<Option<EchoReceipt>>=(0..inputs.len()).map(|_|None).collect();
    struct Pending{context:usize,header:Vec<u8>,actual:usize,target:usize,target_nbits:usize,matched:usize,start:usize,extent:usize,output_start:u64,version:u64,edit:usize,action:Option<u64>,loss:Option<f64>,interrupted:bool,stream_end:Option<bool>}
    let mut pending=Vec::new();let mut tensors=Vec::new();let mut at=0usize;
    let grouping=encoder.codec.m;let version=encoder.codec.version;
    let radius=encoder.codec.amplitude().double_value(&[])/((1usize<<grouping)-1) as f64;
    if !radius.is_finite()||radius<=0.{return Err("invalid actual port decoding radius".into())}
    for (i,input) in inputs.iter().enumerate(){let Some((session,task,a,loss,offset))=*input else{continue};let Environment::Imitation{expected}=&task.environment else{continue};
        if expected!=&task.presentation||task.demonstrated_expression.as_deref()!=Some(expected.as_str())||expected.is_empty(){continue}
        let target_nbits=expected.len().checked_mul(8).ok_or("echo target length overflow")?;let target=crate::physical::physical_bit_length(target_nbits,grouping)?/2;
        let actual=usize::try_from(a.output_pairs).map_err(|_|"actual echo extent overflow")?;let matched=actual.min(target);let edit=imitation_edit_distance(&a.text,expected);
        let flags=(a.valid as u8)|((loss.is_some() as u8)<<1)|(((loss==Some(0.)) as u8)<<2)|((a.interrupted as u8)<<3)|((a.action.is_some() as u8)<<4);
        let mut header=vec![0xe1,flags];for x in [actual,target,matched,edit,a.text.len()]{push_varint(&mut header,x);}header.extend_from_slice(a.text.as_bytes());
        let extent=2*matched;let mut stream_end=None;
        if matched>0{
            let fragments=session.sent_since(offset);let mut expected_offset=offset;let mut waves=Vec::new();let mut last_action=None;
            for f in fragments{
                if f.offset!=expected_offset||f.version!=version{return Err("real comparator ACK physical offset/version mismatch".into())}
                expected_offset=expected_offset.checked_add(f.carrier.size()[0] as u64).ok_or("actual comparator extent overflow")?;last_action=Some(f.action);waves.push(f.carrier);
            }
            if expected_offset-offset!=a.output_pairs||waves.is_empty(){return Err("real comparator ACK extent does not match attempt".into())}
            // Invalid decoded content does not imply an absent physical END.
            stream_end=last_action.and_then(|last|session.events().iter().rev().find_map(|event|match &event.kind{EventKind::PortResult{action,stream_end,..} if *action==last=>Some(*stream_end),_=>None}));
            let actual_wave=Tensor::cat(&waves,0);let (target_wave,_)=encoder.encode(&RawSource::text(expected),offset)?;
            if target_wave.pair_count()!=target{return Err("actual external comparator target extent mismatch".into())}
            tensors.push((target_wave.carrier.narrow(0,0,matched as i64)-actual_wave.narrow(0,0,matched as i64)).detach().flatten(0,-1));
        }
        pending.push(Pending{context:i,header,actual,target,target_nbits,matched,start:at,extent,output_start:offset,version,edit,action:a.action,loss,interrupted:a.interrupted,stream_end});at+=extent;
    }
    // One actual GPU→host comparator result transfer for the whole frozen
    // listener batch, not a serial copy for each physical pair.
    let values=if tensors.is_empty(){vec![]}else{Vec::<f64>::try_from(&Tensor::cat(&tensors,0).to_kind(tch::Kind::Double).to_device(tch::Device::Cpu)).map_err(|e|e.to_string())?};
    if values.len()!=at||values.iter().any(|x|!x.is_finite()){return Err("nonfinite actual echo comparator".into())}
    for mut p in pending{
        let signed=values[p.start..p.start+p.extent].to_vec();let ms=if signed.is_empty(){None}else{Some((signed.iter().map(|x|x*x).sum::<f64>()/signed.len() as f64) as f32)};
        let wire_feedback=match (p.action,p.loss){
            (Some(final_action),Some(_)) if p.matched>0=>Some(ActualListenerWireFeedback{final_action,output_start:p.output_start,version:p.version,matched_pairs:p.matched,residual:signed.clone()}),
            _=>None,
        };
        let policy=if let (Some(action),Some(loss))=(p.action,p.loss){
            let matched_penalty=signed.chunks_exact(2).map(|v|{let d=v[0].hypot(v[1]);1.-radius/d.max(radius)}).sum::<f64>();
            let length_delta=p.actual.abs_diff(p.target);
            let mut boundary=p.actual!=p.target||p.stream_end!=Some(true)||p.interrupted;let mut reason=if p.actual==0{"actual_silence"}else if p.actual!=p.target{"actual_extent_mismatch"}else if p.interrupted{"actual_interruption"}else if p.stream_end!=Some(true){"no_actual_completed_stream_end"}else{"actual_completed_boundary"};
            let denominator=(p.actual.max(p.target)+1) as f64;
            let reference_g=(matched_penalty+length_delta as f64+(if boundary{1.}else{0.}))/denominator;let mut g=reference_g;
            if loss>0.&&g==0.{boundary=true;reason="external_rejection_despite_zero_comparator_penalty";g=1./denominator;}
            if loss==0.{g=0.;if reference_g!=0.{reason="external_exact_success_precedes_whole_block_physical_reference";}}
            if !g.is_finite()||!(0. ..=1.).contains(&g){return Err("invalid actual echo policy consequence".into())}
            Some((g,json!({"event":"actual_echo_policy_consequence","action":action,"G":g,"exact_loss":loss,"whole_block_physical_reference_G":reference_g,"whole_block_reference_not_arbitrary_legal_fragment_distance":true,"M":p.actual,"N":p.target,"matched_pairs":p.matched,"matched_penalty":matched_penalty,"length_delta":length_delta,"b":u8::from(boundary),"boundary_reason":reason,"actual_port_stream_end":p.stream_end,"interrupted":p.interrupted,"radius":radius,"denominator":denominator,"physical_codec_version":p.version,"actual_output_start":p.output_start,"actual_listener_wire_feedback":wire_feedback})))
        }else{None};
        // Optional finite actual consequence (legacy unscored MSE) uses its declared
        // f32 bytes. No repeated full signed vector on the external wire.
        let grade=policy.as_ref().map(|(g,_)|*g as f32);if grade.is_some(){p.header[0]=0xe2;}if p.matched>0{if let Some(v)=grade.or(ms){p.header.extend_from_slice(&v.to_le_bytes());}}
        let extent=policy.as_ref().map(|_|ActualListenerExtentFeedback{output_start:p.output_start,actual:p.actual as u64,target:p.target as u64,target_nbits:p.target_nbits,grouping,version:p.version});let raw=RawSource::bytes(p.header);let published_pairs=crate::physical::physical_bit_length(raw.nbits,grouping)?/2;
        output[p.context]=Some(EchoReceipt{audit:json!({"format":if grade.is_some(){"actual_echo_listener_compact_v2"}else{"actual_echo_listener_compact_v1"},"bytes":raw.data,"payload_nbits":raw.nbits,"published_pairs":published_pairs,"actual_output_start":p.output_start,"codec_version":p.version,"actual_sent_pairs":p.actual,"target_pairs":p.target,"matched_pairs":p.matched,"actual_edit_distance":p.edit,"signed_target_minus_actual":signed,"physical_mean_square_f32":ms,"physical_policy_loss_f32":grade,"score_tail_implicit_silence":grade.is_some()&&p.matched==0,"original_teacher_published_once":true,"signed_vector_not_reencoded":true}),raw,policy,wire_feedback,extent});
    }
    Ok(output)
}
// The logical learning window remains frozen at one shared parameter epoch.
// Actual event tiles only limit physically resident active work; no cross-row
// state, source, time, observation or outcome is combined.
/// Real correction dependency audit: only factual event receipts with
/// completed sensed values, not a future publication or an internal proposal.
fn correction_receipt_audit(session:&Session,attempt:&ActualAttempt,feedback:Id)->serde_json::Value{
    let ev=session.events();let start=attempt.first_event;
    let first=ev.iter().find(|e|e.seq>=start&&matches!(e.kind,EventKind::Proposed{..})).map(|e|e.seq);
    let final_proposal=ev.iter().find(|e|e.seq>=start&&matches!(&e.kind,EventKind::Proposed{action,..} if Some(*action)==attempt.action)).map(|e|e.seq);
    let mut all=std::collections::BTreeSet::new();let mut before_first=std::collections::BTreeSet::new();let mut before_final=std::collections::BTreeSet::new();
    let mut requests=0usize;let mut held=0usize;let mut measurements=0usize;let mut captured=std::collections::BTreeSet::new();let mut captured_first=std::collections::BTreeSet::new();let mut captured_final=std::collections::BTreeSet::new();
    for e in ev.iter().filter(|e|e.seq>=start){match &e.kind{
        EventKind::ObserveRequested{source,..} if *source==feedback=>requests+=1,
        EventKind::InternalProposal{pending_source,..} if *pending_source==feedback=>held+=1,
        EventKind::SensorPhysicalCaptured{source,pairs,..} if *source==feedback=>{captured.extend(pairs.iter().copied());if first.is_some_and(|p|e.seq<p){captured_first.extend(pairs.iter().copied());}if final_proposal.is_some_and(|p|e.seq<p){captured_final.extend(pairs.iter().copied());}},
        EventKind::SensorBrainReceived{source,pairs,state_fault:None,..} if *source==feedback=>{measurements+=1;all.extend(pairs.iter().copied());if first.is_some_and(|p|e.seq<p){before_first.extend(pairs.iter().copied());}if final_proposal.is_some_and(|p|e.seq<p){before_final.extend(pairs.iter().copied());}},
        _=>{}
    }}
    json!({"feedback_source":feedback,"actual_requests":requests,"internal_proposals_awaiting_selected_feedback":held,"completed_measurements":measurements,"actual_unique_measured_pairs":all.len(),"before_first_actual_proposal_pairs":before_first.len(),"before_final_actual_proposal_pairs":before_final.len(),"actual_physically_captured_pairs":captured.len(),"before_first_actual_proposal_captured_pairs":captured_first.len(),"before_final_actual_proposal_captured_pairs":captured_final.len(),"first_actual_proposal_seq":first,"final_actual_proposal_seq":final_proposal})
}
/// Logical width is not a CUDA microbatch. One frozen theta and one actual
/// joint transaction per width; full means the entire supplied task set.
fn requested_logical_width(task_count:usize,gpu:bool)->Result<usize,String>{
    if task_count==0{return Err("empty logical task set".into())}
    match std::env::var("UNDEFINED_BATCH_SIZE"){
        Ok(v) if v=="full"=>Ok(task_count),
        Ok(v)=>{let n=v.parse::<usize>().map_err(|_|"UNDEFINED_BATCH_SIZE must be a positive logical width or full")?;
            if n==0{return Err("logical width must be positive".into())}Ok(n.min(task_count))},
        Err(std::env::VarError::NotPresent)=>Ok((if gpu{16}else{1}).min(task_count)),
        Err(_)=>Err("invalid logical batch environment".into()),
    }
}
fn use_host_facts(device:tch::Device,logical:usize,planned:usize)->Result<bool,String>{
    if !device.is_cuda(){return Ok(false)}
    match std::env::var("UNDEFINED_HOST_FACTS").unwrap_or_else(|_|"auto".into()).as_str(){
        "1"=>Ok(true),"0"=>Ok(false),
        // Known ordinary resident windows retain their single shared GPU
        // graph. Full logical batches use host factual storage by default.
        "auto"=>Ok(logical>1024||planned>2048),
        _=>Err("UNDEFINED_HOST_FACTS must be auto/1/0".into())
    }
}
fn storage_for_parent(path:&Path,device:tch::Device,logical:usize)->Result<bool,String>{
    let m:serde_json::Value=serde_json::from_slice(&fs::read(path.join("manifest.json")).map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
    let count=m["contexts"].as_object().map_or(1,|v|v.len()+1);
    use_host_facts(device,logical,count.max(logical))
}
fn event_tile_width(logical:usize,rows:usize)->usize{
    std::env::var("UNDEFINED_EVENT_TILE").or_else(|_|std::env::var("UNDEFINED_GPU_TILE")).ok().and_then(|v|v.parse::<usize>().ok()).unwrap_or(logical.min(512)).clamp(1,rows.min(1024))
}
/// Host staging is storage only. Read actual Windows physical/commit
/// availability; no automatic swap-based claim of usable working memory.
#[cfg(windows)]
fn host_memory_available()->Option<(u64,u64,u64)>{
    #[repr(C)] struct MemoryStatus{length:u32,load:u32,total_phys:u64,avail_phys:u64,total_page:u64,avail_page:u64,total_virtual:u64,avail_virtual:u64,avail_extended_virtual:u64}
    #[link(name="kernel32")] unsafe extern "system"{fn GlobalMemoryStatusEx(status:*mut MemoryStatus)->i32;}
    let mut m=MemoryStatus{length:std::mem::size_of::<MemoryStatus>() as u32,load:0,total_phys:0,avail_phys:0,total_page:0,avail_page:0,total_virtual:0,avail_virtual:0,avail_extended_virtual:0};
    if unsafe{GlobalMemoryStatusEx(&mut m)}==0{return None}
    Some((m.total_phys,m.avail_phys,m.avail_page))
}
#[cfg(not(windows))]
fn host_memory_available()->Option<(u64,u64,u64)>{None}
fn check_host_facts_memory(stage:&str)->Result<(),String>{
    let Some((total,physical,commit))=host_memory_available() else{return Ok(())};
    let reserve=(total/16).max(1024*1024*1024);
    if physical.min(commit)<reserve{return Err(format!("actual host factual tape guard at {stage}: available physical {physical}, available commit {commit}, reserve {reserve}; no partial optimizer commit"))}
    Ok(())
}
/// Engineering planning envelope, not a guaranteed memory bound.
/// Device temporary work and archival host facts budgeted separately.
fn admit_logical_window(device:tch::Device,rows:usize,logical:usize,dispatch:usize,host_staged:bool)->Result<serde_json::Value,String>{
    let event=event_tile_width(logical,rows);
    let grad=std::env::var("UNDEFINED_GRAD_TILE").or_else(|_|std::env::var("UNDEFINED_GPU_TILE")).ok().and_then(|x|x.parse::<usize>().ok()).unwrap_or(64).clamp(1,1024).min(logical);
    let replay=std::env::var("UNDEFINED_REPLAY_TILE").ok().and_then(|x|x.parse::<usize>().ok()).unwrap_or(256).clamp(1,1024).min(logical);
    if !device.is_cuda(){return Ok(json!({"status":"CPU explicit device; no GPU admission","logical_width":logical,"resident_contexts":rows,"event_tile":event,"gradient_tile":grad,"replay_tile":replay}))}
    let Some(m)=crate::device::cuda_allocator_memory(device,0) else{
        if logical>512||rows>512{return Err("large logical window requires live CUDA allocator telemetry; no task exposed or hidden subdivision".into())}
        return Ok(json!({"status":"allocator telemetry unavailable (ordinary width only)","logical_width":logical,"resident_contexts":rows,"event_tile":event,"gradient_tile":grad,"replay_tile":replay}));
    };
    let mib=1024u64*1024;let headroom=m.free.saturating_add(m.reserved.saturating_sub(m.allocated));
    // Plan 4 MiB per live context at 32 resource dispatches, increase for
    // longer declared work. Cycle17's actual 512-row whole graph peaked
    // ~5.5 GB; plan another 12 MiB per temporary compute tile row.
    let tape_per_row=4*mib*((dispatch.max(32) as u64).saturating_add(31)/32);
    let tape=tape_per_row.saturating_mul(if host_staged{event.max(grad).max(replay) as u64}else{rows as u64});
    let transient=(12*mib).saturating_mul(event.max(grad).max(replay) as u64);
    let reserve=(m.total/8).max(1024*mib);
    let required=tape.saturating_add(transient).saturating_add(reserve);
    // This provisional host envelope is ~1 MiB per row at current 32
    // dispatches, independent of GPU tape/graph overhead. Check actual
    // remaining host memory on every factual tile; no claim of hard bound.
    let host_tape=(mib.saturating_mul((dispatch.max(32) as u64).saturating_add(31)/32)).saturating_mul(logical as u64).saturating_add((mib/8).saturating_mul(rows as u64));
    let host=if host_staged{host_memory_available()}else{None};
    if let Some((host_total,host_physical,host_commit))=host{
        let host_reserve=(host_total/16).max(1024*mib);
        if host_tape.saturating_add(host_reserve)>host_physical.min(host_commit){return Err(format!("host factual storage planning admission denied before task exposure: estimated {host_tape} bytes plus {host_reserve} reserve; actual available physical {host_physical}, commit {host_commit}"))}
    }else if host_staged&&logical>1024{return Err("large host staged logical window requires actual host memory telemetry".into())}
    if required>headroom&&(logical>512||rows>512){
        return Err(format!("logical window memory admission denied before task exposure: {logical} tasks, {rows} resident contexts, planned {required} bytes versus actual reusable+free {headroom}. Lower physical/replay tiles or choose smaller explicit logical width; host staging={host_staged}, no hidden parameter updates. Admission is an estimate, not a memory guarantee."));
    }
    Ok(json!({"status":if required<=headroom{"planning_envelope_admitted"}else{"ordinary_preexisting_width_legacy_budget; monitor actual memory"},"logical_width":logical,"resident_contexts":rows,"event_tile":event,"gradient_tile":grad,"replay_tile":replay,"gpu_allocated_bytes":m.allocated,"gpu_reserved_bytes":m.reserved,"gpu_free_bytes":m.free,"gpu_total_bytes":m.total,"gpu_reusable_plus_free_bytes":headroom,"estimated_retained_tape_bytes":tape,"estimated_temporary_tile_bytes":transient,"reserve_bytes":reserve,"planning_required_bytes":required,"host_staging":host_staged,"host_estimated_factual_bytes":if host_staged{Some(host_tape)}else{None},"host_actual_memory":host.map(|(total,physical,commit)|json!({"total":total,"available_physical":physical,"available_commit":commit})),"guaranteed_upper_bound":false}))
}
fn check_actual_large_window_memory(rows:&[Session],logical:usize,stage:&str)->Result<(),String>{
    if logical<=512{return Ok(())}
    let device=rows[0].model.parameters.values().next().ok_or("missing shared model parameters")?.device();if !device.is_cuda(){return Ok(())}
    let m=crate::device::cuda_allocator_memory(device,0).ok_or("large logical window lost CUDA allocator telemetry")?;
    let headroom=m.free.saturating_add(m.reserved.saturating_sub(m.allocated));
    let floor=(m.total/16).max(512*1024*1024);
    if headroom<floor{return Err(format!("logical window actual CUDA tape guard at {stage}: reusable+free {headroom}, required reserve {floor}; no partial optimizer commit"))}
    Ok(())
}
fn actual_tick_tiles(rows:&mut [Session],times:&mut [f64],active:&[bool],tile:usize,slots:usize,logical:usize)->Result<(usize,usize,Vec<(usize,crate::runtime::PortDelivery)>),String>{
    let mut thought=0;let mut intent=0;let mut deliveries=Vec::new();
    for start in (0..rows.len()).step_by(tile){let end=(start+tile).min(rows.len());if !active[start..end].iter().any(|&v|v){continue}check_actual_large_window_memory(rows,logical,"physical event tile")?;
        let (a,b,d)=Session::event_tick_batch(&mut rows[start..end],&mut times[start..end],&active[start..end],5.,slots,0.,true)?;
        thought+=a;intent+=b;deliveries.extend(d.into_iter().map(|(i,r)|(start+i,r)));
    }
    Ok((thought,intent,deliveries))
}
/// Execute only independent actual device contexts, with shared frozen
/// parameters. For a host-staged logical epoch each tile finishes its own
/// causal listener exchange before leaving CUDA. No other row's outcome,
/// learned update or hidden value enters this tile's decisions.
fn execute_factual_tile(mut rows:&mut [Session],names:&[String],assigned:&[Option<usize>],tasks:&[RealTask],workspace:&Path,mut file:&mut io::BufWriter<fs::File>,task_base:usize,revisit:bool,dispatch:usize,tile:usize,logical_width:usize,host_stage:bool,host_stage_start:usize)->Result<Vec<Vec<usize>>,String>{
    if rows.is_empty()||rows.len()!=names.len()||rows.len()!=assigned.len(){return Err("factual tile row/assignment alignment".into())}
    let presentation_start=std::time::Instant::now();let total=rows.len();let k=assigned.iter().filter(|t|t.is_some()).count();
    let cv_declared_echo=assigned.iter().map(|t|t.is_some_and(|t|tasks[t].exact_echo_stimulus(tasks[t].demonstrated_expression.as_deref()))).collect::<Vec<_>>();
    let cv_fixed_opportunities=k.checked_add(cv_declared_echo.iter().filter(|&&v|v).count()).ok_or("CV opportunity count overflow")?;
        let mut times=rows.iter().map(|r|r.clocks.external).collect::<Vec<_>>();
        let mut active=assigned.iter().map(Option::is_some).collect::<Vec<_>>();
        let mut attempts:Vec<Option<ActualAttempt>>=(0..total).map(|_|None).collect();
        let mut starts=vec![0usize;total];let mut offsets=vec![0u64;total];let mut previous=vec![Vec::<u64>::new();total];
        let mut dictionary_encoder=crate::physical_cache::CachedEncoder::new(rows[0].model.codec()?)?;
        for i in 0..total{if let Some(t)=assigned[i]{
            let s=&mut rows[i];starts[i]=s.events().len();offsets[i]=s.clocks.output_pairs;previous[i]=s.actual_action_ids();
            s.begin_task(times[i])?;
            s.declare_risk_opportunities(dispatch)?;
            if cv_declared_echo[i]{s.register_echo_motor_cv()?;}
            let source=tch::no_grad(||s.publish_task_input_cached(&RawSource::text(&tasks[t].presentation),times[i],&mut dictionary_encoder))?;
            attempts[i]=Some(ActualAttempt{task_source:source,action:None,text:String::new(),valid:true,interrupted:false,output_pairs:0,first_event:s.events().get(starts[i]).map(|e|e.seq).unwrap_or(0)});
        }}
        if let Some(signature)=dictionary_encoder.signature(){writeln!(file,"{}",json!({"event":"actual_external_physical_cache","lattice_signature":signature,"hits":dictionary_encoder.hits,"rebuilt":dictionary_encoder.rebuilds,"uncached":dictionary_encoder.misses})).map_err(|e|e.to_string())?;}
        let presentation_seconds=presentation_start.elapsed().as_secs_f64();let behavior_start=std::time::Instant::now();
        for _ in 0..dispatch{
            if !active.iter().any(|&v|v){break}
            let (thought,intent,deliveries)=tch::no_grad(||actual_tick_tiles(&mut rows,&mut times,&active,tile,2,logical_width))?;
            writeln!(file,"{}",json!({"event":"actual_shared_ready_batch","active_contexts":active.iter().filter(|&&v|v).count(),"native_thought_width":thought,"native_intent_width":intent,"device":format!("{:?}",rows[0].working().device()),"actual_deliveries":deliveries.len()})).map_err(|e|e.to_string())?;
            // Real physical completions are returned from the same event
            // frontiers; no runner-side forced jump to the eye or ACK.
            for (i,r) in deliveries{let a=attempts[i].as_mut().ok_or("device receipt for unassigned task")?;a.action=Some(r.action);a.text.push_str(&r.text);
                if r.valid==Some(false){a.valid=false}if r.state_fault.is_some(){a.interrupted=true;}}
            for i in 0..total{if active[i]{if let Some(id)=rows[i].terminal_action(){attempts[i].as_mut().unwrap().action=Some(id);active[i]=false;}}}
        }
        // First durably record every genuine attempt before revealing any
        // external feedback of this shared parameter window.
        let mut post=vec![0usize;total];
        for i in 0..total{if assigned[i].is_some(){let s=&mut rows[i];let a=attempts[i].as_mut().unwrap();if active[i]{a.interrupted=true;for r in s.close_event_frontier(times[i],"actual task resource exhausted",true)?{a.action=Some(r.action);a.text.push_str(&r.text);if r.valid==Some(false){a.valid=false;}}times[i]=s.clocks.external;active[i]=false;}a.output_pairs=s.clocks.output_pairs-offsets[i];}}
        Session::flush_deferred_events(&mut rows)?;
        for i in 0..total{if let Some(t)=assigned[i]{
            let s=&mut rows[i];let a=attempts[i].as_mut().unwrap();
            writeln!(file,"{}",json!({"event":"actual_attempt_before_feedback","context":names[i],"task":t+task_base,"first_event":a.first_event,"action":a.action,"presentation":tasks[t].presentation,"revisit_due_to_recovery":revisit,"text":a.text,"transport_valid":a.valid,"interrupted":a.interrupted,"output_pairs":a.output_pairs})).map_err(|e|e.to_string())?;
            for event in &s.events()[starts[i]..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","context":names[i],"record":event})).map_err(|e|e.to_string())?;}post[i]=s.events().len();
        }}
        file.flush().map_err(|e|e.to_string())?;file.get_ref().sync_data().map_err(|e|e.to_string())?;
        let behavior_seconds=behavior_start.elapsed().as_secs_f64();let feedback_start=std::time::Instant::now();
        // Every actual outcome of this frozen shared batch is produced and
        // persisted before any context acquires the resulting external signal.
        let mut scores:Vec<Option<(Option<f64>,String)>>=(0..total).map(|_|None).collect();
        for i in 0..total{if let Some(t)=assigned[i]{let a=attempts[i].as_ref().unwrap();let (loss,feedback)=tasks[t].external_result(a,workspace)?;writeln!(file,"{}",json!({"event":"actual_feedback","context":names[i],"task":t+task_base,"action":a.action,"loss":loss,"actual_feedback":feedback})).map_err(|e|e.to_string())?;scores[i]=Some((loss,feedback));}}
        file.flush().map_err(|e|e.to_string())?;file.get_ref().sync_data().map_err(|e|e.to_string())?;
        let mut compact=tch::no_grad(||actual_compact_echo_receipts(&rows,&tasks,&assigned,&attempts,&scores,&offsets,&mut dictionary_encoder))?;
        for i in 0..total{if let Some((_,audit))=compact[i].as_ref().and_then(|r|r.policy.as_ref()){
            let mut audit=audit.clone();audit["context"]=json!(names[i]);audit["task"]=json!(assigned[i].unwrap()+task_base);
            writeln!(file,"{}",audit).map_err(|e|e.to_string())?;
        }}
        file.flush().map_err(|e|e.to_string())?;file.get_ref().sync_data().map_err(|e|e.to_string())?;
        let compact_feedback=std::env::var("UNDEFINED_ECHO_FEEDBACK").ok().as_deref()!=Some("text");
        let mut receipts=vec![Vec::<usize>::new();total];let mut coverage_sources=vec![[None;4];total];let mut correction_prior=vec![None::<(usize,f64,f64)>;total];
        for i in 0..total{if let Some(t)=assigned[i]{
            let s=&mut rows[i];let a=attempts[i].as_ref().unwrap();let task=&tasks[t];
            let (loss,feedback)=scores[i].take().ok_or("actual external result must exist before feedback publication")?;let time=s.clocks.external;
            if s.wire_open()||s.pending_action().is_some(){s.interrupt_stream(time,"actual external task ended")?;}
            let ids=s.actual_action_ids().into_iter().filter(|id|!previous[i].contains(id)).collect::<Vec<_>>();
            if let (Some(action),Some(l))=(a.action,loss){let index=if let Some((g,_))=compact[i].as_ref().and_then(|r|r.policy.as_ref()){s.record_task_outcome_graded(action,l,*g,time)?}else{s.record_task_outcome(action,l,time)?};if let Some(e)=compact[i].as_ref().and_then(|r|r.extent.as_ref()){e.bind(s,index,time)?;}s.finish_task(index,&ids,time)?;if let Some(w)=compact[i].as_ref().and_then(|r|r.wire_feedback.as_ref()){w.bind(s,time)?;}receipts[i].push(index);}
            else{s.finish_unscored_task(&ids,time)?;}
            let mut actual_receipt=compact[i].take();
            let mut demo_id=None;let verified_example=task.verified_demonstration(workspace);
            // Attach actual first proof before announcing an optional new
            // listener opportunity. It cannot change the assessed first H.
            let exact_echo=task.exact_echo_stimulus(verified_example.as_deref());let echo_bound=if !receipts[i].is_empty()&&exact_echo{
                tch::no_grad(||s.bind_acquired_echo_teacher(a.task_source,a.action,offsets[i],time))?
            }else{false};
            if echo_bound{writeln!(file,"{}",json!({"event":"actual_echo_teacher_reused","context":names[i],"task":t+task_base,"source_id":a.task_source,"actual_verified_example":verified_example,"already_acquired_only":true})).map_err(|e|e.to_string())?;}
            else if exact_echo{writeln!(file,"{}",json!({"event":"actual_echo_original_retained_unbound","context":names[i],"task":t+task_base,"source_id":a.task_source,"reason":"no eligible actual echo receipt; original remains available without duplicate"})).map_err(|e|e.to_string())?;}else if let (Some(action),Some(example))=(a.action,verified_example.as_deref()){
                let r=tch::no_grad(||s.publish_demonstration(action,a.task_source,&RawSource::text(&example),time));demo_id=r.as_ref().ok().copied();
                writeln!(file,"{}",json!({"event":"actual_demonstrated_expression","context":names[i],"task":t+task_base,"actual_verified_example":example,"source_id":r.as_ref().ok(),"unavailable_reason":r.as_ref().err()})).map_err(|e|e.to_string())?;
            }
            if exact_echo{if let (Some(&idx),Some(l),Some(r))=(receipts[i].first(),loss,actual_receipt.as_mut()){
                if let Some((g,_))=r.policy.as_ref(){correction_prior[i]=Some((idx,l,*g));mark_optional_echo_correction(r);}
            }}
            let mut physical_feedback=if let Some((g,_))=actual_receipt.as_ref().and_then(|r|r.policy.as_ref()){format!("{feedback}；实际物理交付缺损 {g}")}else{feedback.clone()};
            if correction_prior[i].is_some(){physical_feedback.push_str(OPTIONAL_CORRECTION_TEXT);}
            let feedback_raw=if compact_feedback{actual_receipt.as_ref().map(|x|x.raw.clone()).unwrap_or_else(||RawSource::text(&physical_feedback))}else{RawSource::text(&physical_feedback)};
            let feedback_id=tch::no_grad(||if let Some(action)=a.action{s.arrive_feedback(action,&feedback_raw,time)}else{s.publish_available(&feedback_raw,time,None)})?;
            if let Some(r)=actual_receipt{writeln!(file,"{}",json!({"event":if compact_feedback{"actual_compact_echo_feedback"}else{"actual_external_echo_comparator"},"context":names[i],"task":t+task_base,"source":feedback_id,"actual_receipt":r.audit})).map_err(|e|e.to_string())?;}
            let explanation_id=if exact_echo&&task.redundant_echo_explanation(){None}else{task.publish_external_explanation(s,verified_example.as_deref(),time,&mut file,Some(names[i].as_str()),Some(t+task_base))?};
            if let Some((idx,l,g))=correction_prior[i]{
                // Any actual already-requested optical work may continue; acquired H/source are retained.
                s.begin_echo_correction(a.task_source,feedback_id,idx,time)?;
                writeln!(file,"{}",json!({"event":"actual_correction_opportunity","context":names[i],"task":t+task_base,"source":a.task_source,"feedback_source":feedback_id,"prior_outcome":idx,"prior_exact":l,"prior_G":g,"optional":true,"original_source_reused":true})).map_err(|e|e.to_string())?;
            }
            coverage_sources[i]=[Some(a.task_source),Some(feedback_id),demo_id,explanation_id];
        }}
        file.flush().map_err(|e|e.to_string())?;file.get_ref().sync_data().map_err(|e|e.to_string())?;
        // All genuine responses have already been durably recorded. Each
        // context now advances through the same autonomous post-feedback
        // observation budget independently; group only its actually due reads.
        let feedback_active=assigned.iter().enumerate().map(|(i,a)|a.is_some()&&correction_prior[i].is_none()).collect::<Vec<_>>();let mut feedback_yielded=0usize;let mut feedback_yield_events=0usize;let mut feedback_seen_yield=vec![false;total];let mut feedback_events=0usize;
        let mut feedback_times=rows.iter().map(|s|s.clocks.external).collect::<Vec<_>>();
        let feedback_publish_seconds=feedback_start.elapsed().as_secs_f64();let feedback_dispatch_start=std::time::Instant::now();let first_post=post.clone();let mut after=post;let mut observed_after=after.clone();
        // One genuine optional listener response opportunity, sharing the
        // original feedback dispatch budget (never an extra learning turn
        // or predetermined answer). Independent rows may finish early.
        let mut correction_attempts:Vec<Option<ActualAttempt>>=(0..total).map(|_|None).collect();
        let mut correction_offsets=vec![0u64;total];let mut correction_started=vec![0f64;total];let mut correction_dispatches=vec![0usize;total];let mut correction_terminal=vec![false;total];
        let mut correction_active=correction_prior.iter().map(Option::is_some).collect::<Vec<_>>();
        for i in 0..total{if correction_active[i]{let s=&rows[i];let prior=attempts[i].as_ref().unwrap();correction_offsets[i]=s.clocks.output_pairs;correction_started[i]=s.clocks.external;
            let first=s.events().iter().rev().find(|e|matches!(&e.kind,EventKind::CorrectionOpportunity{source,..} if *source==prior.task_source)).map(|e|e.seq).ok_or("actual correction opportunity event missing")?;
            correction_attempts[i]=Some(ActualAttempt{task_source:prior.task_source,action:None,text:String::new(),valid:true,interrupted:false,output_pairs:0,first_event:first});
        }}
        for _ in 0..dispatch{
            if !correction_active.iter().any(|&v|v){break}
            for i in 0..total{if correction_active[i]{correction_dispatches[i]+=1;}}
            let (thought,intent,deliveries)=tch::no_grad(||actual_tick_tiles(&mut rows,&mut feedback_times,&correction_active,tile,2,logical_width))?;
            writeln!(file,"{}",json!({"event":"actual_correction_ready_batch","active_contexts":correction_active.iter().filter(|&&v|v).count(),"native_thought_width":thought,"native_intent_width":intent,"actual_deliveries":deliveries.len()})).map_err(|e|e.to_string())?;
            for (i,r) in deliveries{let a=correction_attempts[i].as_mut().ok_or("device receipt for unassigned correction")?;a.action=Some(r.action);a.text.push_str(&r.text);
                if r.valid==Some(false){a.valid=false}if r.state_fault.is_some(){a.interrupted=true;}}
            for i in 0..total{if correction_active[i]{if let Some(id)=rows[i].terminal_action(){correction_attempts[i].as_mut().unwrap().action=Some(id);correction_terminal[i]=true;correction_active[i]=false;}}}
        }
        let mut correction_exhausted=0usize;
        for i in 0..total{if let Some(a)=correction_attempts[i].as_mut(){let s=&mut rows[i];if correction_active[i]{correction_exhausted+=1;a.interrupted=true;for r in s.close_event_frontier(feedback_times[i],"actual correction response resource exhausted",true)?{a.action=Some(r.action);a.text.push_str(&r.text);if r.valid==Some(false){a.valid=false;}}feedback_times[i]=s.clocks.external;correction_active[i]=false;}a.output_pairs=s.clocks.output_pairs-correction_offsets[i];}}
        // The complete actual correction attempt and ACK tape is immutable
        // before the external listener computes any new score.
        Session::flush_deferred_events(&mut rows)?;
        for i in 0..total{if let Some(a)=correction_attempts[i].as_ref(){
            let (_,pl,pg)=correction_prior[i].unwrap();let s=&rows[i];
            writeln!(file,"{}",json!({"event":"actual_correction_attempt","context":names[i],"task":assigned[i].unwrap()+task_base,"source":a.task_source,"prior_exact":pl,"prior_G":pg,"first_event":a.first_event,"action":a.action,"text":a.text,"transport_valid":a.valid,"interrupted":a.interrupted,"output_pairs":a.output_pairs,"output_start":correction_offsets[i],"dispatch":correction_dispatches[i],"elapsed":s.clocks.external-correction_started[i]})).map_err(|e|e.to_string())?;
            for event in &s.events()[after[i]..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","context":names[i],"record":event})).map_err(|e|e.to_string())?;}after[i]=s.events().len();observed_after[i]=after[i];
        }}
        file.flush().map_err(|e|e.to_string())?;file.get_ref().sync_data().map_err(|e|e.to_string())?;
        let mut correction_scores=vec![None::<(f64,String)>;total];
        for i in 0..total{if let Some(a)=correction_attempts[i].as_ref(){if a.action.is_some()&&a.output_pairs>0{
            let (l,reply)=tasks[assigned[i].unwrap()].external_result(a,workspace)?;
            correction_scores[i]=l.map(|l|(l,reply));
        }}}
        let mut assessed=tch::no_grad(||{
            let inputs=(0..total).map(|i|correction_scores[i].as_ref().map(|(l,_)|(&rows[i],&tasks[assigned[i].unwrap()],correction_attempts[i].as_ref().unwrap(),Some(*l),correction_offsets[i]))).collect::<Vec<_>>();
            actual_echo_receipts(&inputs,&mut dictionary_encoder)
        })?;
        let mut correction_results=vec![None::<(f64,f64,bool)>;total];
        for i in 0..total{if let Some(a)=correction_attempts[i].as_ref(){let (_,pl,pg)=correction_prior[i].unwrap();
            let retained=a.output_pairs==0;
            let actual=if a.action.is_none()||retained&&!correction_terminal[i]{None}else if retained{Some((pl,pg,true))}else{
                let (l,_)=correction_scores[i].as_ref().ok_or("actual correction output lacks external score")?;
                let g=assessed[i].as_ref().and_then(|r|r.policy.as_ref()).map(|(g,_)|*g).ok_or("actual correction output lacks physical comparator")?;
                Some((*l,g,false))
            };
            correction_results[i]=actual;
            let geometry=assessed[i].as_ref().and_then(|r|r.policy.as_ref()).map(|(_,audit)|audit);
            writeln!(file,"{}",json!({"event":"actual_correction_feedback","context":names[i],"task":assigned[i].unwrap()+task_base,"source":a.task_source,"action":a.action,"prior_exact":pl,"prior_G":pg,"new_exact":actual.map(|x|x.0),"new_G":actual.map(|x|x.1),"delta_G":actual.map(|x|x.1-pg),"delta_exact":actual.map(|x|x.0-pl),"retained_prior":retained,"scored_actual_action":actual.is_some(),"actual_autonomous_terminal":correction_terminal[i],"final_exact":actual.map(|x|x.0).unwrap_or(pl),"final_G":actual.map(|x|x.1).unwrap_or(pg),"output_pairs":a.output_pairs,"output_start":correction_offsets[i],"dispatch":correction_dispatches[i],"elapsed":rows[i].clocks.external-correction_started[i],"actual_geometry":geometry,"feedback_acquisition":correction_receipt_audit(&rows[i],a,coverage_sources[i][1].ok_or("missing real correction feedback source")?)})).map_err(|e|e.to_string())?;
        }}
        // Durable actual new outcomes before any external correction feedback
        // is published, or any further model state can see it.
        file.flush().map_err(|e|e.to_string())?;file.get_ref().sync_data().map_err(|e|e.to_string())?;
        let mut correction_count=vec![0usize;total];let first_receipts=receipts.iter().map(Vec::len).collect::<Vec<_>>();
        for i in 0..total{if let Some(a)=correction_attempts[i].as_ref(){let s=&mut rows[i];let time=s.clocks.external;
            if s.wire_open()||s.pending_action().is_some(){s.interrupt_stream(time,"actual external correction response ended")?;}
            let ids=s.open_actual_action_ids();
            if let (Some(action),Some((l,g,retained)))=(a.action,correction_results[i]){
                let index=s.record_task_outcome_graded(action,l,g,time)?;if !retained{if let Some(e)=assessed[i].as_ref().and_then(|r|r.extent.as_ref()){e.bind(s,index,time)?;}}s.finish_task(index,&ids,time)?;receipts[i].push(index);correction_count[i]=1;
                if !retained{
                    if let Some(w)=assessed[i].as_ref().and_then(|r|r.wire_feedback.as_ref()){w.bind(s,time)?;}
                    let bound=tch::no_grad(||s.bind_acquired_echo_correction_teacher(a.task_source,action,correction_offsets[i],time))?;
                    writeln!(file,"{}",json!({"event":"actual_echo_correction_teacher_reused","context":names[i],"task":assigned[i].unwrap()+task_base,"source":a.task_source,"action":action,"bound":bound,"original_source_reused":true,"old_certificate_not_replaced":true})).map_err(|e|e.to_string())?;
                    let reply=format!("更正已收到；实际损失 {l}；实际物理交付缺损 {g}；完全一致: {}",l==0.);
                    let raw=if compact_feedback{assessed[i].as_ref().map(|r|r.raw.clone()).unwrap_or_else(||RawSource::text(&reply))}else{RawSource::text(&reply)};
                    let id=tch::no_grad(||s.arrive_feedback(action,&raw,time))?;
                    writeln!(file,"{}",json!({"event":"actual_correction_feedback_published","context":names[i],"task":assigned[i].unwrap()+task_base,"source":id,"action":action,"no_repeated_target":true})).map_err(|e|e.to_string())?;
                }
            }else{s.finish_unscored_task(&ids,time)?;}
        }}
        feedback_events+=correction_dispatches.iter().sum::<usize>();
        let lookahead=1usize;
        let mut remaining=feedback_active.iter().map(|&a|if a{dispatch}else{0}).collect::<Vec<_>>();let mut feedback_frontiers=0usize;
        // Same actual causal event frontier even without an output budget.
        // No fixed artificial wait prefix: the external environment
        // provides no elapsed-time scale here; preserve actual opportunities, not a
        // forced yield or speculative observation.
        while remaining.iter().any(|&n|n>0){feedback_frontiers+=1;
            let active_feedback=remaining.iter().map(|&n|n>0).collect::<Vec<_>>();
            let (_,_,deliveries)=tch::no_grad(||actual_tick_tiles(&mut rows,&mut feedback_times,&active_feedback,tile,0,logical_width))?;
            if !deliveries.is_empty(){return Err("feedback-only service attempted an unaccounted physical delivery".into())}
            for i in 0..total{if !active_feedback[i]{continue}remaining[i]-=1;feedback_events+=1;
                let s=&rows[i];let count=s.feedback_yield_count_since(observed_after[i]);feedback_yield_events+=count;if count>0&&!feedback_seen_yield[i]{feedback_seen_yield[i]=true;feedback_yielded+=1;}observed_after[i]=s.event_count();}
        }
        // The declared external response/feedback resource boundary closes real incomplete device requests before parameter change.
        for i in 0..total{if assigned[i].is_some()&&(rows[i].look_pending().is_some()||rows[i].wire_open()||rows[i].pending_action().is_some()){let now=rows[i].clocks.external;let deliveries=rows[i].close_event_frontier(now,"external feedback resource boundary",true)?;if !deliveries.is_empty(){return Err("unexpected live response receipt at closed feedback boundary".into())}feedback_times[i]=rows[i].clocks.external;}}
        // Decisions depend on in-memory actual state and public clocks, not on
        // serialized numerical metadata. Materialize exactly the real prefix
        // tape once per actual feedback stage, before learning, and preserve
        // each context's causal event order/hash (independent rows have no
        // cross-row event dependence).
        Session::flush_deferred_events(&mut rows)?;
        for i in 0..total{let s=&rows[i];for event in &s.events()[after[i]..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","context":names[i],"record":event})).map_err(|e|e.to_string())?;}after[i]=s.events().len();}
        file.flush().map_err(|e|e.to_string())?;
        let feedback_dispatch_seconds=feedback_dispatch_start.elapsed().as_secs_f64();let feedback_resource_remaining=feedback_active.iter().filter(|&&v|v).count();writeln!(file,"{}",json!({"event":"actual_feedback_lifecycle","actual_autonomous_yield_count":feedback_yielded,"actual_yield_events":feedback_yield_events,"yield_mode":"actual_causal_event_frontier","yield_ends_opportunity":false,"actual_dispatch_count":feedback_events,"actual_frontier_count":feedback_frontiers,"lookahead_compute_group":lookahead,"external_resource_boundary_remaining":feedback_resource_remaining,"actual_contexts":k,"actual_correction_opportunities":correction_prior.iter().filter(|x|x.is_some()).count(),"actual_correction_resource_exhausted":correction_exhausted,"actual_correction_dispatch_count":correction_dispatches.iter().sum::<usize>(),"yield_is_not_outcome":true})).map_err(|e|e.to_string())?;let expression_credit_start=std::time::Instant::now();
        // Actual acquisition snapshots and certificates are already immutable;
        // settle their true condition-score differences under the one still
        // frozen shared parameter epoch, before any real learning update.
        tch::no_grad(||Session::settle_expression_credits(&mut rows,tile))?;Session::flush_deferred_events(&mut rows)?;
        for i in 0..total{let s=&rows[i];for event in &s.events()[after[i]..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","context":names[i],"record":event})).map_err(|e|e.to_string())?;}after[i]=s.events().len();}
        let expression_credit_seconds=expression_credit_start.elapsed().as_secs_f64();let accounting_start=std::time::Instant::now();
        // Coverage is evidence/accounting, never a policy reward: a real
        // published source may be unread, and an observed source may still
        // lack causal alignment to any earlier behavior.
        let mut service_completed_frames=0.;let mut service_canceled_frames=0.;let mut work_completed_pairs=0usize;let mut work_canceled_pairs=0usize;let mut service_cost_completed_count=0usize;let mut service_cost_canceled_count=0usize;let mut service_credit_count=0usize;let mut service_eta_sum=0.;let mut proposal_owner_window=ProposalOwnerAudit::default();
        for i in 0..total{if let Some(t)=assigned[i]{let s=&rows[i];let a=attempts[i].as_ref().unwrap();let ev=&s.events()[starts[i]..];
            for e in ev{match &e.kind{
                EventKind::ActualSensorWorkCost{completed:true,processed_pairs,frame_cost,..}=>{service_completed_frames+=frame_cost;work_completed_pairs+=*processed_pairs;service_cost_completed_count+=1;},
                EventKind::ActualSensorWorkCost{completed:false,processed_pairs,frame_cost,..}=>{service_canceled_frames+=frame_cost;work_canceled_pairs+=*processed_pairs;service_cost_canceled_count+=1;},
                EventKind::ActualObservationServiceCredit{eta,..}=>{service_eta_sum+=eta;service_credit_count+=1;},
                _=>{}
            }}
            let proposal_ownership=ProposalOwnerAudit::from_events(&s.events()[..starts[i]],ev);proposal_owner_window.add(&proposal_ownership);
            let first_ev=&s.events()[starts[i]..first_post[i]];let first_proposal=first_ev.iter().find(|e|matches!(&e.kind,EventKind::Proposed{..})).map(|e|e.seq);
            let final_proposal=first_ev.iter().find(|e|matches!(&e.kind,EventKind::Proposed{action,..} if Some(*action)==a.action)).map(|e|e.seq);
            let mut sources=Vec::new();for (label,id) in ["task","feedback","demonstration","explanation"].iter().zip(coverage_sources[i]){if let Some(id)=id{
                let pairs=ev.iter().find_map(|e|match &e.kind{EventKind::Available{source,pairs,..} if *source==id=>Some(*pairs),_=>None});
                let mut unique=std::collections::BTreeSet::new();let mut before_first=std::collections::BTreeSet::new();let mut before_final=std::collections::BTreeSet::new();let mut measured=0usize;
                let mut captured=std::collections::BTreeSet::new();let mut captured_first=std::collections::BTreeSet::new();let mut captured_final=std::collections::BTreeSet::new();
                for e in ev{match &e.kind{
                    EventKind::SensorPhysicalCaptured{source,pairs,..} if *source==id=>{captured.extend(pairs.iter().copied());if first_proposal.is_some_and(|p|e.seq<p){captured_first.extend(pairs.iter().copied());}if final_proposal.is_some_and(|p|e.seq<p){captured_final.extend(pairs.iter().copied());}},
                    EventKind::SensorBrainReceived{source,pairs,state_fault:None,..} if *source==id=>{measured+=1;unique.extend(pairs.iter().copied());if first_proposal.is_some_and(|p|e.seq<p){before_first.extend(pairs.iter().copied());}if final_proposal.is_some_and(|p|e.seq<p){before_final.extend(pairs.iter().copied());}},
                    _=>{}
                }}
                let legacy_aligned=ev.iter().any(|e|matches!(&e.kind,EventKind::DemonstrationAvailable{source,aligned_for_learning:true,..} if *source==id));
                let teacher_new=ev.iter().filter_map(|e|match &e.kind{EventKind::AcquiredTeacherMeasured{source,novel_pairs,..} if *source==id=>Some(*novel_pairs),_=>None}).sum::<usize>();
                let actual_wire_pairs=ev.iter().filter_map(|e|match &e.kind{EventKind::ActualWireDifference{source,global_pairs,..} if *source==id=>Some(global_pairs.len()),_=>None}).sum::<usize>();
                let trained_wire_pairs=ev.iter().filter_map(|e|match &e.kind{EventKind::ActualWireDifference{source,global_pairs,trainable:true,..} if *source==id=>Some(global_pairs.len()),_=>None}).sum::<usize>();
                sources.push(json!({"kind":label,"source":id,"published_pairs":pairs,"unique_observed_pairs":unique.len(),"actual_measurements":measured,"before_first_proposal_pairs":before_first.len(),"before_final_proposal_pairs":before_final.len(),"actual_physically_captured_pairs":captured.len(),"before_first_proposal_captured_pairs":captured_first.len(),"before_final_proposal_captured_pairs":captured_final.len(),"legacy_demo_behavior_aligned":legacy_aligned,"post_feedback_new_teacher_pairs":teacher_new,"actual_signed_wire_pairs":actual_wire_pairs,"trainable_signed_wire_pairs":trained_wire_pairs}));
            }}let actual_credit=receipts[i][..first_receipts[i]].iter().map(|ix|s.outcomes()[*ix].credit_receipts.len()).sum::<usize>();let correction_credit=receipts[i][first_receipts[i]..].iter().map(|ix|s.outcomes()[*ix].credit_receipts.len()).sum::<usize>();
            writeln!(file,"{}",json!({"event":"actual_feedback_coverage","context":names[i],"task":t+task_base,"sources":sources,"proposal_certificate_ownership":proposal_ownership.json(),"actual_outcome_receipts":first_receipts[i],"causal_credit_receipts":actual_credit,"actual_correction_outcome_receipts":correction_count[i],"actual_correction_credit_receipts":correction_credit,"independent_information_events":ev.iter().filter(|e|matches!(&e.kind,EventKind::IndependentInformationCredit{..})).count(),"expression_information_positive":ev.iter().filter(|e|matches!(&e.kind,EventKind::ObservationExpressionCredit{gain,..} if *gain>0.)).count(),"expression_information_negative":ev.iter().filter(|e|matches!(&e.kind,EventKind::ObservationExpressionCredit{gain,..} if *gain<0.)).count(),"expression_information_gain_sum":ev.iter().filter_map(|e|match &e.kind{EventKind::ObservationExpressionCredit{gain,..}=>Some(*gain),_=>None}).sum::<f64>(),"complete_certificate_before_action":ev.iter().filter(|e|matches!(&e.kind,EventKind::VerifiedExternalEcho{pre_action_evidence:true,..})).count(),"complete_certificate_after_action":ev.iter().filter(|e|matches!(&e.kind,EventKind::VerifiedExternalEcho{pre_action_evidence:false,..})).count()})).map_err(|e|e.to_string())?;
        }}
        file.flush().map_err(|e|e.to_string())?;
        writeln!(file,"{}",json!({"event":"actual_system_stage","actual_contexts":k,"logical_width":logical_width,"host_stage":host_stage,"host_stage_start_row":host_stage_start,"proposal_certificate_ownership":proposal_owner_window.json(),"actual_eye_work_completed_pairs":work_completed_pairs,"actual_eye_work_cancelled_or_failed_pairs":work_canceled_pairs,"actual_eye_work_completed_frame_cost":service_completed_frames,"actual_eye_work_cancelled_or_failed_frame_cost":service_canceled_frames,"actual_eye_work_completed_cost_receipts":service_cost_completed_count,"actual_eye_work_cancelled_or_failed_cost_receipts":service_cost_canceled_count,"actual_eye_work_information_credit_count":service_credit_count,"actual_eye_work_information_eta_mean":if service_credit_count>0{Some(service_eta_sum/service_credit_count as f64)}else{None},"cv_fixed_opportunities":cv_fixed_opportunities,"physical_event_tile":tile,"replay_tile":std::env::var("UNDEFINED_REPLAY_TILE").ok(),"gradient_tile":std::env::var("UNDEFINED_GRAD_TILE").ok(),"echo_feedback_mode":std::env::var("UNDEFINED_ECHO_FEEDBACK").unwrap_or_else(|_|"compact".into()),"presentation_seconds":presentation_seconds,"behavior_and_attempt_log_seconds":behavior_seconds,"actual_graded_feedback_publish_seconds":feedback_publish_seconds,"autonomous_feedback_dispatch_seconds":feedback_dispatch_seconds,"actual_expression_credit_seconds":expression_credit_seconds,"autonomous_feedback_yield_count":feedback_yielded,"actual_feedback_dispatch_count":feedback_events,"feedback_resource_boundary_remaining":feedback_resource_remaining,"accounting_seconds":accounting_start.elapsed().as_secs_f64(),"learning_mode":std::env::var("UNDEFINED_LEARNING_MODE").unwrap_or_else(|_|"joint".into())})).map_err(|e|e.to_string())?;file.flush().map_err(|e|e.to_string())?;
    Ok(receipts)
}
/// Checkpoint state tensors are archival facts, not a CPU model. Keeping
/// inherited inactive states in host memory avoids eager CUDA replication.
fn runtime_state_storage(mut state:crate::checkpoint::RuntimeState,device:tch::Device)->crate::checkpoint::RuntimeState{
    state.working=state.working.to_device(device);state.persistent=state.persistent.to_device(device);
    for x in &mut state.sent{x.carrier=x.carrier.to_device(device);}
    state
}
fn learning_geometry(parent:u64)->Result<u64,String>{
    if matches!(parent,20|21){Ok(21)}else if parent==19{Ok(20)}else{Err("live V21 injective eye receipt learning requires actual closed V20/V21 generation".into())}
}
fn operator_semantics(geometry:u64)->&'static str{
    match geometry{21=>"free_relation_full_native_injective_eye_receipt_v21",20=>"free_relation_full_native_weak_message_receipt_v20",19=>"free_relation_full_native_self_eye_command_v19",18=>"free_relation_full_native_physical_receipt_logscale_v18",17=>"free_relation_full_native_physical_receipt_v17",16=>"free_relation_full_native_state_read_receipt_v16",_=>"free_relation_local_transport_continuous_v14"}
}
pub fn execute_continuous_tasks(cp:Checkpoint,tasks:Vec<RealTask>,workspace:&Path,record_path:&Path,dispatch:usize)->Result<Checkpoint,String>{
    let target=learning_geometry(cp.optimizer.native_geometry_version)?;
    execute_continuous_tasks_at(cp,tasks,workspace,record_path,dispatch,0,false,target,false)
}
fn execute_continuous_tasks_at(mut cp:Checkpoint,tasks:Vec<RealTask>,workspace:&Path,record_path:&Path,dispatch:usize,task_base:usize,revisit:bool,target:u64,owned_verified_history:bool)->Result<Checkpoint,String>{
    let restore_start=std::time::Instant::now();
    if tasks.is_empty(){return Err("no new actual tasks".into())}
    // New binary opts into v14 only at a persisted closed task boundary.
    // No values are transformed: the dynamics are different, not conjugate.
    let from_geometry=cp.manifest.native_geometry_version;
    let transition=from_geometry!=target;
    let audit=match target{
        14=>crate::learn::migrate_native_v14(&mut cp.parameters,&mut cp.optimizer)?,
        16=>crate::learn::migrate_native_v16(&mut cp.parameters,&mut cp.optimizer)?,17=>crate::learn::migrate_native_v17(&mut cp.parameters,&mut cp.optimizer)?,18=>crate::learn::migrate_native_v18(&mut cp.parameters,&mut cp.optimizer)?,19=>crate::learn::migrate_native_v19(&mut cp.parameters,&mut cp.optimizer)?,20=>crate::learn::migrate_native_v20(&mut cp.parameters,&mut cp.optimizer)?,21=>crate::learn::migrate_native_v21(&mut cp.parameters,&mut cp.optimizer)?,
        _=>return Err("unsupported requested geometry".into()),
    };
    if transition{println!("native operator transition v{from_geometry} -> v{target}: preserved inherited coordinates/state/moments and actual history; expanded read chart and new receipt dynamics; {audit:?}");}
    let residual=cp.manifest.legacy_geometry.residual_transport_strength;
    let params=std::mem::take(&mut cp.parameters);
    let geometry=cp.optimizer.native_geometry_version;
    let validated_model=Model::new_at(params,residual,geometry)?;
    let codec_version=validated_model.codec()?.version;
    let shared=||validated_model.fork_validated_shared();
    let archive_count=cp.runtime.as_ref().map_or(0,|s|s.sent.len())+cp.contexts.values().map(|s|s.sent.len()).sum::<usize>();
    let device=validated_model.parameters.values().next().ok_or("missing shared model parameters")?.device();
    let gpu=device.is_cuda();let width=requested_logical_width(tasks.len(),gpu)?;
    let planned_rows=(cp.contexts.len()+1).max(width);
    let host_staged=use_host_facts(device,width,planned_rows)?;
    let admission=admit_logical_window(device,planned_rows,width,dispatch,host_staged)?;
    let storage=if host_staged{tch::Device::Cpu}else{device};
    let mut main=match cp.runtime.take(){Some(state)=>Session::restore_shared(shared(),runtime_state_storage(state,storage),Some(codec_version),owned_verified_history)?,None=>Session::new_independent_shared(shared(),cp.initial.to_device(storage),None,0,Some(codec_version))?};
    let base_h=main.working().detach().copy();let base_s=main.persistent().detach().copy();let epoch=main.epoch();
    if host_staged{main.stage_actual_facts_host()?;}
    let mut rows=vec![main];let mut names=vec!["main".to_string()];let mut used_names=std::collections::BTreeSet::from(["main".to_owned()]);
    for (id,state) in std::mem::take(&mut cp.contexts){
        let mut row=Session::restore_shared(shared(),runtime_state_storage(state,storage),Some(codec_version),owned_verified_history)?;
        if host_staged{row.stage_actual_facts_host()?;check_host_facts_memory("initial context archive")?;}
        if !used_names.insert(id.clone()){return Err("context id collision".into())}
        rows.push(row);names.push(id);
    }
    while rows.len()<width{
        let id=format!("independent-{:04}",rows.len());if !used_names.insert(id.clone()){return Err("context id collision".into())}
        let mut row=Session::new_independent_shared(shared(),base_h.copy(),Some(base_s.copy()),epoch,Some(codec_version))?;
        if host_staged{row.stage_actual_facts_host()?;check_host_facts_memory("initial context archive")?;}
        rows.push(row);names.push(id);
        if !host_staged&&rows.len()%128==0{check_actual_large_window_memory(&rows,width,"allocating independent context states")?;}
    }
    drop(validated_model);
    check_actual_large_window_memory(&rows,width,"independent context allocation")?;
    for row in &mut rows{row.bind_event_frontier()?;}
    let restore_seconds=restore_start.elapsed().as_secs_f64();
    Session::enable_deferred_events(&mut rows);let raw_file=fs::OpenOptions::new().create_new(true).write(true).open(record_path).map_err(|e|e.to_string())?;let mut file=io::BufWriter::with_capacity(4*1024*1024,raw_file);
    writeln!(file,"{}",json!({"event":"actual_causal_event_frontier","protocol":"actual_causal_event_frontier_v21","external_time":"actual environment supplied; constant for memory-only events","historic_external_anchor":"preserve numeric parent origin without attributing old units to new events","resource_unit":"actual_processed_pairs / physical_frame_width_24","forecast_elapsed":0.0,"independent_contexts":rows.len()})).map_err(|e|e.to_string())?;
    writeln!(file,"{}",json!({"event":"actual_logical_memory_admission","plan":admission})).map_err(|e|e.to_string())?;
    writeln!(file,"{}",json!({"event":"actual_shared_restore_profile","contexts":rows.len(),"immutable_old_ack_carriers":archive_count,"owned_verified_history":owned_verified_history,"shared_model_validations":1,"restore_seconds":restore_seconds})).map_err(|e|e.to_string())?;
    if transition{
        writeln!(file,"{}",json!({"event":"operator_transition","parent_manifest_sha256":cp.loaded_manifest_sha256,
            "from_geometry":from_geometry,"to_geometry":geometry,"operator_semantics_id":operator_semantics(geometry),
            "warm_start_retained_coordinates":true,"dynamics_equivalent":false,"optimizer_steps":cp.optimizer.steps})).map_err(|e|e.to_string())?;
        file.flush().map_err(|e|e.to_string())?;
    }
    let mut at=0usize;let mut round=0usize;
    while at<tasks.len(){
        // Use real independent tasks; a causal multi-turn task remains in its
        // own context. No duplicated question or averaged internal state.
        let k=width.min(tasks.len()-at);let total=rows.len();let tile=event_tile_width(width,total);
        let logical_steps_before=cp.optimizer.steps;
        writeln!(file,"{}",json!({"event":"actual_logical_window_open","task_start":task_base+at,"task_end":task_base+at+k,"logical_width":k,"resident_contexts":total,"physical_event_tile":tile,"optimizer_steps_before":logical_steps_before,"single_shared_parameter_epoch":true,"host_factual_storage":host_staged})).map_err(|e|e.to_string())?;
        let mut assigned=vec![None;total];
        for i in 0..k{assigned[(round*width+i)%total]=Some(at+i);}
        // The denominator is the actual protocol's predetermined number
        // of opportunities, not whether an action later happened to speak
        // or require correction. Each declared echo has one optional
        // correction opportunity. No outcome enters this calculation.
        let cv_declared_echo=assigned.iter().map(|t|t.is_some_and(|t|tasks[t].exact_echo_stimulus(tasks[t].demonstrated_expression.as_deref()))).collect::<Vec<_>>();
        let cv_fixed_opportunities=k.checked_add(cv_declared_echo.iter().filter(|&&v|v).count()).ok_or("CV opportunity count overflow")?;

        let mut receipts=vec![Vec::<usize>::new();total];
        if host_staged{
            // Device microbatches are storage scheduling only. Global row
            // identities and receipt list remain aligned across one epoch.
            for first in (0..total).step_by(tile){
                let last=(first+tile).min(total);
                if !assigned[first..last].iter().any(|t|t.is_some()){continue}
                Session::stage_actual_facts_tile(&mut rows[first..last],device)?;for row in &rows[first..last]{if row.working().device()!=device{return Err("factual tile activation did not reach shared model device".into())}}
                let returned=execute_factual_tile(&mut rows[first..last],&names[first..last],&assigned[first..last],&tasks,workspace,&mut file,task_base,revisit,dispatch,tile,k,true,first)?;
                for (dst,src) in receipts[first..last].iter_mut().zip(returned){*dst=src;}
                for row in &rows[first..last]{if row.look_pending().is_some()||row.wire_open()||row.pending_action().is_some(){return Err("cannot host-stage unresolved actual device operation".into())}}Session::stage_actual_facts_tile(&mut rows[first..last],tch::Device::Cpu)?;for row in &rows[first..last]{if row.working().device()!=tch::Device::Cpu{return Err("completed factual tile did not reach host storage".into())}}
                check_host_facts_memory("actual completed factual tile")?;
                writeln!(file,"{}",json!({"event":"actual_host_fact_tile_closed","start_row":first,"end_row":last,"logical_width":k,"optimizer_steps":cp.optimizer.steps,"host_storage_only":true})).map_err(|e|e.to_string())?;
                file.flush().map_err(|e|e.to_string())?;file.get_ref().sync_data().map_err(|e|e.to_string())?;
            }
        }else{
            receipts=execute_factual_tile(&mut rows,&names,&assigned,&tasks,workspace,&mut file,task_base,revisit,dispatch,tile,k,false,0)?;
        }
        if cp.optimizer.steps!=logical_steps_before{return Err("parameters changed during frozen logical behavioral epoch".into())}
        if host_staged{writeln!(file,"{}",json!({"event":"actual_host_staged_epoch","logical_width":k,"resident_contexts":total,"global_fixed_cv_opportunities":cv_fixed_opportunities,"physical_event_tile":tile,"optimizer_steps_before":logical_steps_before,"one_shared_parameter_epoch":true})).map_err(|e|e.to_string())?;}
        let update_starts=rows.iter().map(|s|s.events().len()).collect::<Vec<_>>();let transaction_start=std::time::Instant::now();
        check_actual_large_window_memory(&rows,k,"before actual joint parameter transaction")?;
        if receipts.iter().any(|v|!v.is_empty())||rows.iter().any(Session::has_unlearned_measurements){
            match Session::learn_contexts_with_motor_cv(&mut rows,&mut cp.optimizer,&receipts,cv_fixed_opportunities){
                Ok(r)=>{
                    let before=r.verified_before.iter().map(|v|json!({"name":v.name,"value":v.value})).collect::<Vec<_>>();
                    let after=r.verified_after.iter().map(|v|json!({"name":v.name,"value":v.value})).collect::<Vec<_>>();
                    writeln!(file,"{}",json!({"event":"actual_learning_transaction","cv_fixed_opportunities":cv_fixed_opportunities,"cv_declared_echo_tasks":cv_declared_echo.iter().filter(|&&v|v).count(),"bounded_score_reference":r.bounded_score_reference,"learning_mode":r.learning_mode,"covector_domains":r.covector_domains,"candidate_trials":r.candidate_trials,"candidate_early_rejections":r.candidate_early_rejections,"finite_direction_proposals":r.finite_direction_proposals,"finite_direction_hints":r.finite_direction_hints,"covector_trust_start":r.covector_trust_start,"motor_curvature":r.motor_curvature,"risk_conditional":r.risk_conditional,"risk_holdout":r.risk_holdout,"signed_curvature":r.signed_curvature,"physical_natural":r.physical_natural,"physical_two_plane":r.physical_two_plane,"physical_natural_fallback":r.physical_natural_fallback,"optimizer_coordinate_system":cp.optimizer.coordinate_system,"moment_risk_revision":cp.optimizer.moment_risk_revision,"effective_rank_trust":cp.optimizer.effective_rank_trust,"objective_risk_revision":if cp.optimizer.native_geometry_version>=18{crate::learn::CURRENT_V18_RISK_REVISION}else{1},"gradient_names":r.gradient_names,"joint_weights":r.joint_weights,"joint_score_before":r.joint_score_before,"joint_score_after":r.joint_score_after,"relative_before":r.relative_before,"relative_after":r.relative_after,"context_ids":names,"actual_outcomes":receipts,"accepted":r.accepted,"reason":r.reason,"optimizer_steps":cp.optimizer.steps,"slopes":r.slopes,"gradient_norms":r.gradient_norms,"scale":r.actual_scale,"accepted_update_norm":r.accepted_update_norm,"objective_names":r.objective_names,"objective_values":r.objective_values,"objectives_before":before,"objectives_after":after,"transaction_wall_seconds":transaction_start.elapsed().as_secs_f64(),"initial_replay_seconds":r.initial_replay_seconds,"backward_seconds":r.backward_seconds,"replay_graph_mode":r.replay_graph_mode,"replay_graph_fallback":r.replay_graph_fallback,"replay_graph_attempt_seconds":r.replay_graph_attempt_seconds,"replay_graph_peak_allocated_bytes":r.replay_graph_peak_allocated_bytes,"replay_graph_peak_reserved_bytes":r.replay_graph_peak_reserved_bytes,"replay_graph_budget_bytes":r.replay_graph_budget_bytes,"metric_seconds":r.metric_seconds,"baseline_seconds":r.baseline_seconds,"candidate_seconds":r.candidate_seconds,"candidate_replays":r.candidate_replays,"pruned_proposals":r.pruned_proposals,"pruned_origin_seeds":r.pruned_origin_seeds,"vjp_requested_width":r.vjp.requested_width,"vjp_batched_calls":r.vjp.batched_calls,"vjp_serial_calls":r.vjp.serial_calls,"vjp_fallback":r.vjp.fallback,"candidate_full_replays":r.candidate_full_replays,"candidate_screen_calls":r.candidate_screen_calls,"candidate_screen_rejects":r.candidate_screen_rejects,"candidate_screen_errors":r.candidate_screen_errors,"candidate_screen_seconds":r.candidate_screen_seconds})).map_err(|e|e.to_string())?;
                }
                Err(e) if e.contains("no matching real")||e.contains("no valid scalar real outcome groups")=>{writeln!(file,"{}",json!({"event":"actual_learning_skipped","reason":e})).map_err(|e|e.to_string())?;}
                Err(e)=>return Err(e),
            }
        }
        Session::flush_deferred_events(&mut rows)?;for i in 0..rows.len(){for event in &rows[i].events()[update_starts[i]..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","context":names[i],"record":event})).map_err(|e|e.to_string())?;}}
        let logical_steps_after=cp.optimizer.steps;
        if logical_steps_after<logical_steps_before||logical_steps_after-logical_steps_before>1{return Err("one true logical window must commit at most one accepted shared parameter step".into())}
        writeln!(file,"{}",json!({"event":"actual_logical_window_close","task_start":task_base+at,"task_end":task_base+at+k,"logical_width":k,"optimizer_steps_before":logical_steps_before,"optimizer_steps_after":logical_steps_after,"accepted_steps":logical_steps_after-logical_steps_before})).map_err(|e|e.to_string())?;
        file.flush().map_err(|e|e.to_string())?;at+=k;round+=1;
    }
    // Real external session boundary: separate causal transcripts, not a
    // concatenation or mean H. Shared parameters retained exactly once.
    let closure_wall_start=std::time::Instant::now();let closure_start=rows.iter().map(|s|s.events().len()).collect::<Vec<_>>();
    for s in rows.iter_mut(){let time=s.clocks.external;if s.look_pending().is_some()||s.wire_open()||s.pending_action().is_some(){if host_staged{return Err("host-staged context left an unresolved device operation before final archival".into())}let actual=s.close_event_frontier(time,"external context environment closed",true)?;if !actual.is_empty(){return Err("unexpected live response at closed environment".into())}}let now=s.clocks.external;for source in s.available(){s.retire_source(source.id,now)?;}}
    Session::flush_deferred_events(&mut rows)?;
    let mut retired=if owned_verified_history{Some(Session::retire_closed_ack_history(&mut rows)?.into_iter())}else{None};
    for (i,s) in rows.iter_mut().enumerate(){
        for event in &s.events()[closure_start[i]..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","context":names[i],"record":event})).map_err(|e|e.to_string())?;}
        if let Some(receipts)=retired.as_mut(){let receipt=receipts.next().ok_or("closed ACK external receipt mismatch")?;
            writeln!(file,"{}",json!({"event":"actual_closed_ack_archive","context":names[i],"receipt":receipt})).map_err(|e|e.to_string())?;
        }
        let state=s.export_quiescent_moving_history()?;let state=if host_staged{runtime_state_storage(state,tch::Device::Cpu)}else{state};
        if i==0{cp.runtime=Some(state)}else{cp.contexts.insert(names[i].clone(),state);}
        writeln!(file,"{}",json!({"event":"actual_environment_closed","context":names[i],"clocks":s.clocks,"optimizer_steps":cp.optimizer.steps})).map_err(|e|e.to_string())?;
    }
    writeln!(file,"{}",json!({"event":"actual_shared_close_profile","contexts":rows.len(),"closure_and_moving_export_seconds":closure_wall_start.elapsed().as_secs_f64()})).map_err(|e|e.to_string())?;
    file.flush().map_err(|e|e.to_string())?;file.get_ref().sync_data().map_err(|e|e.to_string())?;
    cp.parameters=std::mem::take(&mut rows[0].model.parameters);Ok(cp)
}
fn hash_bytes(bytes:&[u8])->String{format!("{:x}",Sha256::digest(bytes))}
fn stream_json(path:&Path)->Result<serde_json::Value,String>{serde_json::from_slice(&fs::read(path).map_err(|e|e.to_string())?).map_err(|e|e.to_string())}
fn commit_stream_json(path:&Path,value:&serde_json::Value)->Result<(),String>{
    let stamp=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_err(|e|e.to_string())?.as_nanos();
    let tmp=path.with_extension(format!("tmp-{}-{stamp}",std::process::id()));
    let mut f=fs::OpenOptions::new().create_new(true).write(true).open(&tmp).map_err(|e|e.to_string())?;
    serde_json::to_writer_pretty(&mut f,value).map_err(|e|e.to_string())?;f.write_all(b"\n").map_err(|e|e.to_string())?;f.sync_all().map_err(|e|e.to_string())?;drop(f);
    if path.exists(){return Err("immutable stream journal entry already exists".into())}fs::rename(tmp,path).map_err(|e|e.to_string())
}
pub(crate) fn real_window_closed(path:&Path,start:usize,end:usize)->Result<bool,String>{Ok(real_window_info(path,start,end)?.0)}
// A compact child is physically backed by the exact actual Sent events and
// raw closed ACK records in the immutable external window log. The log is
// not input to the model. Historical full-archive children remain readable.
fn verify_closed_ack_window(path:&Path,parent:&crate::checkpoint::Manifest,child:&crate::checkpoint::Manifest)->Result<(),String>{
    use std::{io::BufRead,collections::BTreeMap};
    let mut records=BTreeMap::<String,serde_json::Value>::new();let mut versions=BTreeMap::<(String,u64),u64>::new();let mut sent=BTreeMap::<String,Vec<(u64,u64,u64,u64)>>::new();
    let f=fs::File::open(path).map_err(|e|e.to_string())?;let mut reader=io::BufReader::with_capacity(1024*1024,f);let mut line=String::new();
    loop{line.clear();if reader.read_line(&mut line).map_err(|e|e.to_string())?==0{break}
        if !line.contains("\"actual_closed_ack_archive\"")&&!line.contains("\"Sent\":")&&!line.contains("\"Committed\":"){continue}
        let v:serde_json::Value=serde_json::from_str(&line).map_err(|e|e.to_string())?;let ctx=v["context"].as_str().ok_or("actual retired archive context missing")?.to_owned();
        let n=|q:&serde_json::Value,k:&str|q[k].as_u64().ok_or_else(||format!("invalid actual archive event {k}"));
        if v["event"]=="actual_closed_ack_archive"{if records.insert(ctx,v["receipt"].clone()).is_some(){return Err("duplicate external retired ACK receipt".into())}}
        else if let Some(c)=v["record"]["kind"].get("Committed"){let key=(ctx,n(c,"action")?);if versions.insert(key,n(c,"version")?).is_some(){return Err("duplicate actual committed physical version".into())}}
        else if let Some(x)=v["record"]["kind"].get("Sent"){let action=n(x,"action")?;let pairs=n(x,"pairs")?;let offset=n(&v["record"]["clock"],"output_pairs")?.checked_sub(pairs).ok_or("actual sent clock underflow")?;
            let version=*versions.get(&(ctx.clone(),action)).ok_or("actual ACK missing original committed codec version")?;
            sent.entry(ctx).or_default().push((action,offset,version,pairs));}
    }
    if records.is_empty(){
        if child.runtime.iter().chain(child.contexts.values()).any(|r|r.sent_base>0||r.retired_ack_sha256.is_some()){return Err("compact checkpoint lacks external actual ACK receipts".into());}
        return Ok(())
    }
    let mut expected=child.runtime.iter().map(|r|("main",r)).chain(child.contexts.iter().map(|(id,r)|(id.as_str(),r))).collect::<Vec<_>>();
    if expected.len()!=records.len(){return Err("external retired ACK context bank mismatch".into());}
    fn unhex(s:&str)->Result<Vec<u8>,String>{if s.len()%2!=0{return Err("invalid retired ACK byte hex".into())}s.as_bytes().chunks_exact(2).map(|c|{let a=(c[0] as char).to_digit(16).ok_or("invalid physical archive hex")?;let b=(c[1] as char).to_digit(16).ok_or("invalid physical archive hex")?;Ok((16*a+b) as u8)}).collect()}
    for (ctx,c) in expected.drain(..){
        let p=if ctx=="main"{parent.runtime.as_ref()}else{parent.contexts.get(ctx)};
        let prior=p.and_then(crate::checkpoint::retired_archive_chain);let base=p.map_or(0,|r|r.clocks.output_pairs);
        let rec=records.remove(ctx).ok_or("missing external retired ACK row")?;
        if rec["previous_retired_through"].as_u64()!=Some(base)||rec["previous_ack_sha256"].as_str()!=prior.as_deref()||!c.sent.is_empty(){return Err("closed ACK previous archive ancestry mismatch".into())}
        let rows=rec["actual_closed_ack_records"].as_array().ok_or("missing exact actual archived waveform bytes")?;
        let actual=sent.remove(ctx).unwrap_or_default();if rows.len()!=actual.len(){return Err("external ACK waveform count does not match actual Sent event".into())}
        let mut through=base;let mut chain=prior;
        for (r,(action,offset,version,pairs)) in rows.iter().zip(actual){
            if r["action"].as_u64()!=Some(action)||r["offset"].as_u64()!=Some(offset)||r["version"].as_u64()!=Some(version)||r["pairs"].as_u64()!=Some(pairs)||offset!=through||!c.closed_actual_ids.contains(&action){return Err("closed external waveform does not match physical Sent fact".into())}
            let dtype=match r["dtype"].as_str(){Some("f32")=>crate::checkpoint::DType::F32,Some("f64")=>crate::checkpoint::DType::F64,_=>return Err("invalid archived physical dtype".into())};
            let bytes=unhex(r["raw_little_endian_hex"].as_str().ok_or("missing retired waveform bits")?)?;
            let bp=match dtype{crate::checkpoint::DType::F32=>8,crate::checkpoint::DType::F64=>16,_=>unreachable!()};
            let valid=match dtype{crate::checkpoint::DType::F32=>bytes.chunks_exact(4).all(|b|f32::from_le_bytes(b.try_into().unwrap()).is_finite()),crate::checkpoint::DType::F64=>bytes.chunks_exact(8).all(|b|f64::from_le_bytes(b.try_into().unwrap()).is_finite()),_=>false};
            let hash=hash_bytes(&bytes);if !valid||u64::try_from(bytes.len()).ok()!=pairs.checked_mul(bp)||r["carrier_sha256"].as_str()!=Some(hash.as_str()){return Err("invalid retired actual waveform bits/hash".into())}
            chain=Some(crate::checkpoint::append_retired_ack_sha(chain.as_deref(),action,offset,version,dtype,pairs,&hash));through=through.checked_add(pairs).ok_or("closed ACK extent overflow")?;
        }
        if through!=c.sent_base||through!=c.clocks.output_pairs||rec["retired_through"].as_u64()!=Some(through)||c.retired_ack_sha256!=chain||rec["retired_ack_sha256"].as_str()!=chain.as_deref(){return Err("compact child external raw ACK ancestry mismatch".into())}
    }
    if !records.is_empty()||!sent.is_empty(){return Err("unaccounted actual retired ACK context".into())}Ok(())
}

/// Actual prior curvature is a line-search hint only. It is obtained from a
/// closed, real accepted v3 transaction, never from an unaccepted forecast.
struct ExpectedOperatorTransition{parent:String,from:u64,to:u64,semantics:String,steps:u64}
fn real_window_info(path:&Path,start:usize,end:usize)->Result<(bool,Option<crate::checkpoint::AcceptedCovectorTrust>),String>{
    real_window_info_with_transition(path,start,end,None)
}
fn real_window_info_with_transition(path:&Path,start:usize,end:usize,transition:Option<&ExpectedOperatorTransition>)->Result<(bool,Option<crate::checkpoint::AcceptedCovectorTrust>),String>{
    use std::io::BufRead;
    // Recoverability scans the actual event identity and task extent only;
    // serde validates every line but discards unrelated numeric arrays rather
    // than allocating an entire dynamic JSON tree for every real event.
    #[derive(Deserialize)] struct ClosureReceipt<'a>{#[serde(borrow)]event:&'a str,task:Option<usize>,accepted:Option<bool>,optimizer_steps:Option<u64>,#[serde(borrow)]optimizer_coordinate_system:Option<&'a str>,joint_score_before:Option<f64>,joint_score_after:Option<f64>,accepted_update_norm:Option<f64>,slopes:Option<Vec<f64>>,effective_rank_trust:Option<crate::checkpoint::AcceptedEffectiveRankTrust>,#[serde(default)] bounded_score_reference:bool,task_start:Option<usize>,task_end:Option<usize>,logical_width:Option<usize>,optimizer_steps_before:Option<u64>,optimizer_steps_after:Option<u64>,accepted_steps:Option<u64>,#[serde(borrow)]parent_manifest_sha256:Option<&'a str>,from_geometry:Option<u64>,to_geometry:Option<u64>,#[serde(borrow)]operator_semantics_id:Option<&'a str>,warm_start_retained_coordinates:Option<bool>,dynamics_equivalent:Option<bool>}
    let f=fs::File::open(path).map_err(|e|e.to_string())?;let mut attempts=std::collections::BTreeSet::new();let mut feedback=std::collections::BTreeSet::new();let mut closed=0usize;let mut trust=None;
    // Old immutable logs lack these markers; new logical windows must prove
    // exact adjacent coverage and at most one true joint optimizer transaction.
    let mut logical_seen=false;let mut logical_cursor=start;let mut logical_last_step=None;
    let mut logical_open:Option<(usize,usize,u64,usize,u64)>=None;
    let mut before_actual=true;let mut transition_seen=false;
    let mut reader=io::BufReader::with_capacity(1024*1024,f);let mut line=String::new();loop{line.clear();if reader.read_line(&mut line).map_err(|e|e.to_string())?==0{break}let v:ClosureReceipt<'_>=serde_json::from_str(&line).map_err(|e|e.to_string())?;
        // Strict pre-execution receipt: metadata headers are the only records
        // that can precede an operator transition. Scan the whole actual tape
        // once (together with closure) to reject duplicate or late receipts.
        if let Some(t)=transition{
            if v.event=="operator_transition"{
                if !before_actual||transition_seen||t.from==t.to||v.parent_manifest_sha256!=Some(t.parent.as_str())||v.from_geometry!=Some(t.from)||v.to_geometry!=Some(t.to)||v.operator_semantics_id!=Some(t.semantics.as_str())||v.optimizer_steps!=Some(t.steps)||v.warm_start_retained_coordinates!=Some(true)||v.dynamics_equivalent!=Some(false){return Err("stream invalid, duplicate or late actual operator transition receipt".into())}
                transition_seen=true;
            }else if !matches!(v.event,"actual_causal_event_frontier"|"actual_shared_restore_profile"|"actual_logical_memory_admission"){
                before_actual=false;
            }
        }
        match v.event{
        "actual_logical_window_open"=>{
            let (Some(a),Some(b),Some(k),Some(step))=(v.task_start,v.task_end,v.logical_width,v.optimizer_steps_before)else{return Ok((false,None))};
            if logical_open.is_some()||a!=logical_cursor||b<=a||b>end||k!=b-a||logical_last_step.is_some_and(|old|old!=step){return Ok((false,None))}
            logical_seen=true;logical_open=Some((a,b,step,0,0));
        },
        "actual_logical_window_close"=>{
            let Some((a,b,step,transactions,accepted))=logical_open.take()else{return Ok((false,None))};
            if v.task_start!=Some(a)||v.task_end!=Some(b)||v.logical_width!=Some(b-a)||v.optimizer_steps_before!=Some(step)||v.optimizer_steps_after!=step.checked_add(accepted)||v.accepted_steps!=Some(accepted)||transactions>1{return Ok((false,None))}
            logical_cursor=b;logical_last_step=v.optimizer_steps_after;
        },
        "actual_attempt_before_feedback"=>{if let Some(i)=v.task{if !attempts.insert(i){return Ok((false,None))}}},"actual_feedback"=>{if let Some(i)=v.task{if !feedback.insert(i){return Ok((false,None))}}},"actual_environment_closed"=>closed+=1,"actual_learning_transaction"=>{
            if let Some((_,_,step,transactions,accepted))=logical_open.as_mut(){
                *transactions+=1;if *transactions>1{return Ok((false,None))}
                if v.accepted==Some(true){*accepted+=1}
                if v.optimizer_steps!=step.checked_add(*accepted){return Ok((false,None))}
            }else if logical_seen{return Ok((false,None))}
            if v.accepted==Some(true)&&v.optimizer_coordinate_system==Some(crate::learn::NATIVE_COVECTOR_SYSTEM){
                if let Some(t)=v.effective_rank_trust{if Some(t.step)!=v.optimizer_steps||Some(t.before)!=v.joint_score_before||Some(t.after)!=v.joint_score_after||Some(t.delta_norm)!=v.accepted_update_norm||!t.hard_actual_guards_verified||t.effective_work>=0.||t.combined_work>=0.{return Err("invalid effective-rank actual transaction receipt".into())}trust=None;}else if let (Some(step),Some(before),Some(after),Some(delta_norm),Some(s))=(v.optimizer_steps,v.joint_score_before,v.joint_score_after,v.accepted_update_norm,v.slopes){
                    if s.len()==1&&before.is_finite()&&after.is_finite()&&after<before&&delta_norm.is_finite()&&delta_norm>0.&&s[0].is_finite()&&s[0]<0.{trust=Some(crate::checkpoint::AcceptedCovectorTrust{step,before,after,slope:s[0],delta_norm,bounded_score_reference:v.bounded_score_reference});}
                }
            }
        },_=>{}}
    }
    if transition.is_some_and(|t|t.from!=t.to&&!transition_seen){return Err("stream lost actual pre-event operator transition receipt".into())}let expected=(start..end).collect::<std::collections::BTreeSet<_>>();let good=closed>0&&attempts==expected&&feedback==expected&&(!logical_seen||(logical_open.is_none()&&logical_cursor==end));Ok((good,if good{trust}else{None}))
}
/// Across a genuinely completed stream/cycle, an older v3 checkpoint may
/// lack the new serialized hint. Its previous closed committed log may be
/// supplied explicitly; verify the exact manifest, payload and step first.
fn verified_prior_trust(cp:&Checkpoint,log:&Path)->Result<Option<crate::checkpoint::AcceptedCovectorTrust>,String>{
    let parent=log.parent().ok_or("actual trust receipt missing directory")?;let c=stream_json(&parent.join("commit.json"))?;
    if c["manifest_sha256"].as_str()!=Some(cp.loaded_manifest_sha256.as_str())||c["payload_sha256"].as_str()!=Some(cp.manifest.payload_sha256.as_str())||c["optimizer_steps"].as_u64()!=Some(cp.optimizer.steps){return Err("actual trust hint must belong to this exact verified checkpoint".into())}
    let (closed,trust)=real_window_info(log,c["start"].as_u64().ok_or("trust start")? as usize,c["end"].as_u64().ok_or("trust end")? as usize)?;
    if !closed{return Err("trust hint belongs to an unclosed actual window".into())}Ok(trust.filter(|t|t.step==cp.optimizer.steps))
}
/// A failed real full window may be revisited in a different declared logical
/// grouping. This validates original exposure, not a previous optimizer step.
/// No old outcome/tensor is supplied to H or treated as a new learning receipt.
fn verified_revisit_source(source:&Path,digest:&str,count:usize,parent_hash:&str,parent:&str)->Result<serde_json::Value,String>{
    use std::io::BufRead;
    let dir=source.canonicalize().map_err(|e|e.to_string())?;let cfg=stream_json(&dir.join("stream.json"))?;
    if cfg["task_sha256"].as_str()!=Some(digest)||cfg["task_count"].as_u64()!=Some(count as u64)||cfg["initial_manifest_sha256"].as_str()!=Some(parent_hash)||cfg["initial_parent"].as_str()!=Some(parent){return Err("revisit provenance must match exact failed source task set and immutable parent".into())}
    let attempt=dir.join("window-00000000").join("attempt-0001");let old=stream_json(&attempt.join("start.json"))?;
    if old["start"].as_u64()!=Some(0)||old["end"].as_u64()!=Some(count as u64)||old["parent_hash"].as_str()!=Some(parent_hash)||attempt.join("commit.json").exists(){return Err("revisit source is not the stated uncommitted full actual window".into())}
    let log=attempt.join("actual.jsonl");let mut reader=io::BufReader::with_capacity(1024*1024,fs::File::open(&log).map_err(|e|e.to_string())?);
    let mut h=Sha256::new();let mut line=Vec::new();let mut attempts=std::collections::BTreeSet::new();let mut feedback=std::collections::BTreeSet::new();
    loop{line.clear();if reader.read_until(b'\n',&mut line).map_err(|e|e.to_string())?==0{break}h.update(&line);let s=std::str::from_utf8(&line).map_err(|e|e.to_string())?;if !s.contains("\"actual_attempt_before_feedback\"")&&!s.contains("\"actual_feedback\""){continue}
        let v:serde_json::Value=serde_json::from_str(s).map_err(|e|e.to_string())?;let id=v["task"].as_u64().ok_or("revisit source actual row without task index")? as usize;
        match v["event"].as_str(){Some("actual_attempt_before_feedback")=>{if !attempts.insert(id){return Err("duplicate old exposure task".into())}},Some("actual_feedback")=>{if !feedback.insert(id){return Err("duplicate old feedback task".into())}},_=>{}}
    }
    let expected=(0..count).collect::<std::collections::BTreeSet<_>>();if attempts!=expected||feedback!=expected{return Err("revisit source has incomplete actual exposure/feedback".into())}
    Ok(json!({"source_stream":dir.to_string_lossy(),"source_actual_sha256":format!("{:x}",h.finalize()),"source_task_sha256":digest,"source_parent_manifest_sha256":parent_hash,"prior_exposed_tasks":count,"prior_actual_feedback_tasks":count,"prior_optimizer_commit":false,"original_task_index_identity":true}))
}
/// Explicit recoverable independent-exercise stream. Each real save window
/// is an external environment closure, with exactly the same existing runner
/// and unchanged model/optimizer; live sources are never silently serialized
/// away. Only a fully written immutable child advances the task cursor.
/// A repeated window after failure is durably named as a revisit, not unseen.
pub fn execute_learning_stream(root:&Path,initial_parent:&str,task_path:&Path,stem:&str,records:&Path,save_windows:usize,device:tch::Device)->Result<String,String>{
    use std::path::Component;
    let one=|s:&str|{let mut it=Path::new(s).components();matches!(it.next(),Some(Component::Normal(_)))&&it.next().is_none()};
    if !one(initial_parent)||!one(stem)||save_windows==0||save_windows>256{return Err("invalid stream parent, stem or save window count".into())}
    let root=root.canonicalize().map_err(|e|e.to_string())?;let initial=root.join(initial_parent).canonicalize().map_err(|e|e.to_string())?;
    if initial.parent()!=Some(root.as_path()){return Err("stream parent must remain in model root".into())}
    let raw=fs::read(task_path).map_err(|e|e.to_string())?;let digest=hash_bytes(&raw);let tasks:Vec<RealTask>=serde_json::from_slice(&raw).map_err(|e|e.to_string())?;if tasks.is_empty(){return Err("empty real task stream".into())}
    let width=requested_logical_width(tasks.len(),device.is_cuda())?;
    if width>1024&&save_windows!=1{return Err("large logical batch requires one immutable checkpoint per logical window; set checkpoint batches to 1".into())}
    let span=width.checked_mul(save_windows).ok_or("stream window overflow")?;
    fs::create_dir_all(records).map_err(|e|e.to_string())?;
    let initial_hash=hash_bytes(&fs::read(initial.join("manifest.json")).map_err(|e|e.to_string())?);
    let revisit_provenance=match std::env::var_os("UNDEFINED_REVISIT_SOURCE"){Some(p)=>Some(verified_revisit_source(Path::new(&p),&digest,tasks.len(),&initial_hash,initial_parent)?),None=>None};let mut config=json!({"schema":"undefined-real-learning-stream-1","task_sha256":digest,"task_count":tasks.len(),"initial_parent":initial_parent,"initial_manifest_sha256":initial_hash,"stem":stem,"batch_width":width,"checkpoint_batches":save_windows,"tasks_per_checkpoint":span});if let Some(p)=&revisit_provenance{config["revisit_provenance"]=p.clone();}
    let config_path=records.join("stream.json");if config_path.exists(){if stream_json(&config_path)?!=config{return Err("stream task/parent/window config changed; use a new stream directory".into())}}else{commit_stream_json(&config_path,&config)?;}
    let mut cursor=0usize;let mut parent=initial_parent.to_owned();let mut parent_hash=initial_hash;let mut cp:Option<Checkpoint>=None;let mut prior_actual_trust=None;
    while cursor<tasks.len(){
        let end=(cursor+span).min(tasks.len());let dir=records.join(format!("window-{cursor:08}"));fs::create_dir_all(&dir).map_err(|e|e.to_string())?;
        let mut attempts=fs::read_dir(&dir).map_err(|e|e.to_string())?.filter_map(|v|v.ok()).filter_map(|v|{let n=v.file_name().to_string_lossy().to_string();n.strip_prefix("attempt-").and_then(|x|x.parse::<usize>().ok()).map(|i|(i,v.path()))}).collect::<Vec<_>>();attempts.sort_by_key(|x|x.0);
        let mut found=None;
        for (_,attempt) in &attempts{
            let start_path=attempt.join("start.json");if !start_path.exists(){continue}let start=stream_json(&start_path)?;
            let generation=start["generation"].as_str().ok_or("stream start missing generation")?;
            if !one(generation)||start["parent_hash"].as_str()!=Some(parent_hash.as_str())||start["parent"].as_str()!=Some(parent.as_str())||start["start"].as_u64()!=Some(cursor as u64)||start["end"].as_u64()!=Some(end as u64){return Err("stream start does not match actual committed parent and task extent".into())}
            let dest=root.join(generation);if !dest.exists(){if attempt.join("commit.json").exists(){return Err("committed stream child missing immutable checkpoint".into())}continue}
            if found.is_some(){return Err("two immutable child checkpoints exist for the same stream window".into())}
            let manifest_raw=fs::read(dest.join("manifest.json")).map_err(|e|e.to_string())?;let mh=hash_bytes(&manifest_raw);let manifest:serde_json::Value=serde_json::from_slice(&manifest_raw).map_err(|e|e.to_string())?;
            // Validate against the immutable actual parent, never a guessed
            // historical step or the current executable's operator version.
            let prior_bytes=fs::read(root.join(&parent).join("manifest.json")).map_err(|e|e.to_string())?;
            if hash_bytes(&prior_bytes)!=parent_hash{return Err("stream actual parent manifest hash mismatch".into())}
            let prior:serde_json::Value=serde_json::from_slice(&prior_bytes).map_err(|e|e.to_string())?;
            let expected_transition=if let Some(to)=start["to_geometry"].as_u64(){
                let from=start["from_geometry"].as_u64().ok_or("stream operator source geometry missing")?;
                let semantics=start["operator_semantics_id"].as_str().ok_or("stream operator semantics missing")?;
                if prior["native_geometry_version"].as_u64()!=Some(from)||manifest["native_geometry_version"].as_u64()!=Some(to)||manifest["operator_semantics_id"].as_str()!=Some(semantics){return Err("stream operator version receipt mismatch".into())}
                Some(ExpectedOperatorTransition{parent:parent_hash.clone(),from,to,semantics:semantics.into(),steps:prior["optimizer"]["steps"].as_u64().ok_or("stream actual parent optimizer step missing")?})
            }else{None};
            let (closed,trust)=real_window_info_with_transition(&attempt.join("actual.jsonl"),cursor,end,expected_transition.as_ref())?;
            if manifest["checkpoint_parent_sha256"].as_str()!=Some(parent_hash.as_str())||!closed{return Err("stream durable child lacks matching actual closed window".into())}
            if manifest["runtime"]["retired_ack_sha256"].is_string()||manifest["contexts"].as_object().is_some_and(|m|m.values().any(|r|r["retired_ack_sha256"].is_string())){
                let previous:crate::checkpoint::Manifest=serde_json::from_slice(&prior_bytes).map_err(|e|e.to_string())?;
                let child:crate::checkpoint::Manifest=serde_json::from_slice(&manifest_raw).map_err(|e|e.to_string())?;
                verify_closed_ack_window(&attempt.join("actual.jsonl"),&previous,&child)?;
            }
            let commit=json!({"generation":generation,"manifest_sha256":mh,"start":cursor,"end":end,"optimizer_steps":manifest["optimizer"]["steps"],"payload_sha256":manifest["payload_sha256"]});
            let commit_path=attempt.join("commit.json");if commit_path.exists(){if stream_json(&commit_path)?!=commit{return Err("stream immutable commit does not match child".into())}}else{commit_stream_json(&commit_path,&commit)?;}
            found=Some((generation.to_owned(),mh,trust,manifest["optimizer"]["steps"].as_u64().ok_or("stream optimizer cursor missing")?));
        }
        if let Some((generation,mh,trust,steps))=found{if let Some(t)=trust.filter(|t|t.step==steps){prior_actual_trust=Some(t);}else if prior_actual_trust.is_some_and(|t:crate::checkpoint::AcceptedCovectorTrust|t.step!=steps){prior_actual_trust=None;}parent=generation;parent_hash=mh;cursor=end;cp=None;continue}
        if records.join("stop.request").exists(){println!("stream paused at committed boundary {cursor}/{} parent={parent}",tasks.len());return Ok(parent)}
        let mut current=match cp.take(){Some(v)=>v,None=>{let path=root.join(&parent);let host=storage_for_parent(&path,device,width)?;crate::checkpoint::load_checkpoint_closed_stream_host(&path,device,host).map_err(|e|e.to_string())?}};
        if current.loaded_manifest_sha256!=parent_hash||!matches!(current.optimizer.native_geometry_version,19|20|21){return Err("stream actual parent hash/geometry mismatch".into())}
        // Historical v3 parents predate serialized trust. A hint from their
        // already verified closed actual transaction is not a new moment or
        // weight. It may help select the first candidate, but is committed
        // only with a new accepted real step.
        let inherited_trust=current.optimizer.trust;let inherited_steps=current.optimizer.steps;
        if inherited_trust.is_none()&&current.optimizer.effective_rank_trust.is_none()&&current.optimizer.coordinate_system==crate::learn::NATIVE_COVECTOR_SYSTEM{current.optimizer.trust=prior_actual_trust.filter(|t|t.step==current.optimizer.steps);if current.optimizer.trust.is_none()&&cursor==0{if let Some(log)=std::env::var_os("UNDEFINED_TRUST_RECEIPT"){current.optimizer.trust=verified_prior_trust(&current,&std::path::PathBuf::from(log))?;prior_actual_trust=current.optimizer.trust;}}}
        let index=attempts.last().map_or(1,|(n,_)|n+1);let attempt=dir.join(format!("attempt-{index:04}"));fs::create_dir(&attempt).map_err(|e|e.to_string())?;
        let generation=format!("{stem}-w{end:08}-a{index:04}");let revisit=revisit_provenance.is_some()||attempts.iter().any(|(_,p)|p.join("actual.jsonl").exists());
        let target=learning_geometry(current.optimizer.native_geometry_version)?;let expected_transition=ExpectedOperatorTransition{parent:parent_hash.clone(),from:current.optimizer.native_geometry_version,to:target,semantics:operator_semantics(target).into(),steps:inherited_steps};
        let mut begin=json!({"generation":generation,"parent":parent,"parent_hash":parent_hash,"start":cursor,"end":end,"revisit_due_to_recovery":revisit,"from_geometry":current.optimizer.native_geometry_version,"to_geometry":target,"operator_semantics_id":operator_semantics(target)});if let Some(p)=&revisit_provenance{begin["revisit_provenance"]=p.clone();}
        commit_stream_json(&attempt.join("start.json"),&begin)?;
        current=execute_continuous_tasks_at(current,tasks[cursor..end].to_vec(),Path::new(env!("CARGO_MANIFEST_DIR")),&attempt.join("actual.jsonl"),32,cursor,revisit,target,true)?;
        let (closed,trust)=real_window_info_with_transition(&attempt.join("actual.jsonl"),cursor,end,Some(&expected_transition))?;if !closed{return Err("actual window log did not close before checkpoint".into())}
        if current.optimizer.steps==inherited_steps{current.optimizer.trust=inherited_trust;}else if current.optimizer.effective_rank_trust.is_some(){prior_actual_trust=None;}else if let Some(t)=trust.filter(|t|t.step==current.optimizer.steps){prior_actual_trust=Some(t);}
        let save_start=std::time::Instant::now();let dest=root.join(&generation);let manifest=crate::checkpoint::save_checkpoint(&current,&dest).map_err(|e|e.to_string())?;verify_closed_ack_window(&attempt.join("actual.jsonl"),&current.manifest,&manifest)?;let checkpoint_seconds=save_start.elapsed().as_secs_f64();
        let mh=hash_bytes(&fs::read(dest.join("manifest.json")).map_err(|e|e.to_string())?);
        let commit=json!({"generation":generation,"manifest_sha256":mh,"start":cursor,"end":end,"optimizer_steps":manifest.optimizer.steps,"payload_sha256":manifest.payload_sha256});commit_stream_json(&attempt.join("commit.json"),&commit)?;
        current.manifest=manifest;current.loaded_manifest_sha256=mh.clone();parent=generation;parent_hash=mh;cursor=end;cp=Some(current);
        println!("stream committed {cursor}/{} parent={parent} checkpoint_seconds={checkpoint_seconds:.6}",tasks.len());
    }
    // If resuming an already completed stream, validate the last child's
    // actual payload before reporting completion rather than just a journal.
    if cp.is_none(){let path=root.join(&parent);let host=storage_for_parent(&path,device,width)?;let last=crate::checkpoint::load_checkpoint_closed_stream_host(&path,device,host).map_err(|e|e.to_string())?;if last.loaded_manifest_sha256!=parent_hash{return Err("completed stream child hash mismatch".into())}}
    Ok(parent)
}
/// One disposable end-to-end GPU system smoke: genuine physical sources and
/// listener outcomes, no checkpoint or active pointer written. Tiles force
/// the new global-support joint backward rather than an all-graph shortcut.
/// The disposable mechanism check verifies actual outcome identity,
/// selected factual branch and soft policy target without inventing a
/// counterfactual branch score. This reads the existing true log only.
fn verify_actual_risk_receipts(path:&Path)->Result<((usize,usize,usize,usize),(usize,usize,usize,usize)),String>{
    use std::io::BufRead;use std::collections::{BTreeMap,BTreeSet};
    let mut exact=BTreeMap::<(String,u64),(u64,f64)>::new();let mut graded=BTreeMap::<(String,u64),(u64,f64)>::new();
    let mut proposals=BTreeMap::<(String,u64),u64>::new();let mut silence=BTreeSet::<(String,u64)>::new();let mut sent=BTreeSet::<(String,u64)>::new();
    let mut natural_seq=BTreeMap::<(String,u64),u64>::new();let mut sent_seq=BTreeMap::<(String,u64),u64>::new();let mut proposal_pairs=BTreeMap::<(String,u64),usize>::new();let mut sent_pairs=BTreeMap::<(String,u64),usize>::new();let mut sent_complete=BTreeSet::<(String,u64)>::new();
    let mut continuation_seen=BTreeSet::<(String,u64)>::new();
    let mut declared=BTreeMap::<String,(u64,usize)>::new();
    let mut terminal_seq=BTreeMap::<(String,u64),u64>::new();
    let mut last_actual=BTreeMap::<String,u64>::new();
    let mut wait_seq=BTreeSet::<((String,u64),u64)>::new();
    let mut episodes=BTreeMap::<(String,u64),(usize,usize)>::new();
    let(mut n,mut natural,mut grad,mut differs)=(0,0,0,0);
    let(mut cn,mut cnatural,mut cgrad,mut cdiffers)=(0,0,0,0);
    for l in io::BufReader::new(fs::File::open(path).map_err(|e|e.to_string())?).lines(){
        let l=l.map_err(|e|e.to_string())?;let v:serde_json::Value=serde_json::from_str(&l).map_err(|e|e.to_string())?;
        if v["event"]!="actual_runtime_event"{continue}let ctx=v["context"].as_str().ok_or("actual risk receipt context missing")?.to_owned();let event=&v["record"];let seq=event["seq"].as_u64().ok_or("actual event sequence missing")?;let k=&event["kind"];
        let key=|kind:&serde_json::Value,field:&str|->Result<(String,u64),String>{Ok((ctx.clone(),kind[field].as_u64().ok_or("actual risk receipt action missing")?))};
        if let Some(p)=k.get("Proposed"){let a=key(p,"action")?;proposals.insert(a.clone(),seq);let pairs=p["pairs"].as_u64().and_then(|v|usize::try_from(v).ok()).ok_or("actual proposal extent missing")?;proposal_pairs.insert(a,pairs);}
        if let Some(p)=k.get("NoIntervention"){let a=key(p,"action")?;last_actual.insert(ctx.clone(),a.1);silence.insert(a.clone());natural_seq.insert(a,seq);}
        if let Some(p)=k.get("Sent"){let a=key(p,"action")?;last_actual.insert(ctx.clone(),a.1);sent.insert(a.clone());sent_seq.insert(a.clone(),seq);let pairs=p["pairs"].as_u64().and_then(|v|usize::try_from(v).ok()).ok_or("actual ACK extent missing")?;*sent_pairs.entry(a.clone()).or_default()+=pairs;if p["complete"].as_bool()==Some(true){sent_complete.insert(a);}}
        if let Some(p)=k.get("AutonomousTerminal"){terminal_seq.insert(key(p,"action")?,seq);}
        if k.get("Wait").is_some_and(|p|p["source"].is_null()){if let Some(a)=last_actual.get(&ctx){wait_seq.insert(((ctx.clone(),*a),seq));}}
        if let Some(p)=k.get("RiskOpportunitiesDeclared"){
            let slots=p["slots"].as_u64().and_then(|v|usize::try_from(v).ok()).filter(|v|*v>0).ok_or("invalid declared opportunity bound")?;
            declared.insert(ctx.clone(),(seq,slots));
        }
        if let Some(p)=k.get("Outcome"){exact.insert(key(p,"action")?,(seq,p["loss"].as_f64().ok_or("missing exact outcome")?));}
        if let Some(p)=k.get("PhysicalPolicyOutcome"){graded.insert(key(p,"action")?,(seq,p["physical_policy_loss"].as_f64().ok_or("missing physical outcome")?));}
        if let Some(p)=k.get("TaskPredictionAligned"){
            let a=key(p,"final_action")?;let pr=key(p,"predicted_action")?;
            let (exact_seq,x)=exact.get(&a).copied().ok_or("risk calibration lacks actual exact outcome")?;
            let (result_seq,y,is_graded)=if let Some((s,g))=graded.get(&a).copied(){(s,g,true)}else{(exact_seq,x,false)};
            let is_natural=p["natural"].as_bool().ok_or("missing aligned factual branch")?;
            if !(0. ..=1.).contains(&y)||p["actual_policy_target"].as_f64()!=Some(y)||p["actual_exact_loss"].as_f64()!=Some(x)||p["graded"].as_bool()!=Some(is_graded)||result_seq>=seq||proposals.get(&pr).is_none_or(|s|*s>=result_seq)||if is_natural{!silence.contains(&pr)}else{!sent.contains(&pr)}{return Err("actual risk calibrated wrong event/branch or did not use actual policy target".into())}
            n+=1;natural+=usize::from(is_natural);grad+=usize::from(is_graded);differs+=usize::from(y!=x);
        }
        if let Some(p)=k.get("TaskContinuationRiskAligned"){
            let final_action=key(p,"final_action")?;let action=key(p,"action")?;
            let(actual_outcome,x)=exact.get(&final_action).copied().ok_or("continuation risk lacks real terminal exact outcome")?;
            let(result_seq,y,is_graded)=if let Some((s,g))=graded.get(&final_action).copied(){(s,g,true)}else{(actual_outcome,x,false)};
            let is_natural=p["natural"].as_bool().ok_or("missing continuation factual branch")?;
            let slots=p["slots"].as_u64().and_then(|v|usize::try_from(v).ok()).filter(|v|*v>0).ok_or("invalid continuation opportunity bound")?;
            let actual_seq=p["actual_seq"].as_u64().ok_or("missing actual branch receipt sequence")?;
            let witnessed=if is_natural{natural_seq.get(&action)}else{sent_seq.get(&action)};
            let true_boundary=witnessed.is_some_and(|s|*s<=actual_seq)
                &&(witnessed.copied()==Some(actual_seq)||terminal_seq.get(&action).copied()==Some(actual_seq)||wait_seq.contains(&(action.clone(),actual_seq)));
            let (declared_seq,declared_slots)=declared.get(&ctx).copied().ok_or("continuation risk missing pre-action opportunity declaration")?;

            if !continuation_seen.insert(action.clone())||!(0. ..=1.).contains(&y)
                ||p["target"].as_f64()!=Some(y)||p["exact_loss"].as_f64()!=Some(x)
                ||!true_boundary||(!is_natural&&(!sent_complete.contains(&action)||sent_pairs.get(&action)!=proposal_pairs.get(&action)))||declared_slots!=slots||proposals.get(&action).is_none_or(|s|*s>=actual_seq||*s<=declared_seq)
                ||actual_seq>=result_seq||result_seq>=seq{
                return Err("continuation risk used duplicate/counterfactual branch or wrong actual terminal target".into())
            }
            let (count,declared)=episodes.entry(final_action).or_insert((0,slots));
            *count+=1;if *declared!=slots||*count>slots{return Err("continuation risk changed or exceeded fixed episode bound".into())}
            cn+=1;cnatural+=usize::from(is_natural);cgrad+=usize::from(is_graded);cdiffers+=usize::from(y!=x);
        }

    }
    if cn==0||cgrad==0||cdiffers==0{return Err("actual continuation risk verification did not exercise a real continuous target distinct from exact".into())}
    Ok(((n,natural,grad,differs),(cn,cnatural,cgrad,cdiffers)))
}
/// Actual paired terminal preference is a distinct factual receipt.
/// No pair is not evidence of a passed preference-learning witness.
fn verify_actual_terminal_preferences(path:&Path)->Result<(usize,usize,usize,f64),String>{
    use std::io::BufRead;use std::collections::{BTreeMap,BTreeSet};
    #[derive(Clone,Copy)]struct Ready{decision_seq:u64,trial_start:u64,baseline:f64,slots:usize,phase:u8}
    let mut declarations=BTreeMap::<String,(u64,usize,u64)>::new();
    let mut corrections=BTreeMap::<String,(u64,f64,u64)>::new();
    let mut graded=BTreeMap::<(String,u64),(u64,f64)>::new();
    let mut waited=BTreeMap::<(String,u64),(u64,u64)>::new();
    let mut density=BTreeMap::<(String,u64),u64>::new();
    let mut branches=BTreeSet::<(String,u64)>::new();
    let mut prepared=BTreeMap::<(String,u64),Ready>::new();
    let mut paired=BTreeSet::<(String,u64)>::new();
    let mut episode_counts=BTreeMap::<(String,u64),usize>::new();
    let(mut first,mut correction,mut delta_sum)=(0usize,0usize,0f64);
    for line in io::BufReader::new(fs::File::open(path).map_err(|e|e.to_string())?).lines(){
        let v:serde_json::Value=serde_json::from_str(&line.map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        if v["event"]!="actual_runtime_event"{continue}
        let ctx=v["context"].as_str().ok_or("terminal receipt context missing")?.to_owned();
        let e=&v["record"];let seq=e["seq"].as_u64().ok_or("terminal event sequence missing")?;
        let clock=e["clock"]["output_pairs"].as_u64().ok_or("terminal event physical output cursor missing")?;
        let k=&e["kind"];
        let id=|p:&serde_json::Value,f:&str|p[f].as_u64().ok_or_else(||format!("terminal receipt missing {f}"));
        let action_key=|p:&serde_json::Value,f:&str|->Result<(String,u64),String>{Ok((ctx.clone(),id(p,f)?))};
        if let Some(p)=k.get("RiskOpportunitiesDeclared"){
            let slots=usize::try_from(id(p,"slots")?).map_err(|_|"terminal opportunity overflow")?;
            if slots==0{return Err("terminal declared zero opportunities".into())}
            declarations.insert(ctx.clone(),(seq,slots,clock));corrections.remove(&ctx);
        }
        if let Some(p)=k.get("PhysicalPolicyOutcome"){
            let g=p["physical_policy_loss"].as_f64().ok_or("terminal missing actual G")?;
            graded.insert(action_key(p,"action")?,(seq,g));
        }
        if let Some(p)=k.get("CorrectionOpportunity"){
            let prior=action_key(p,"prior_action")?;
            let (actual_seq,g0)=graded.get(&prior).copied().ok_or("terminal correction lacks actual prior G0")?;
            if actual_seq>=seq||p["prior_physical_policy_loss"].as_f64()!=Some(g0)||!(0. ..=1.).contains(&g0){
                return Err("terminal correction prior was not its actual previous G0".into())
            }
            // Retain the external G0 only as diagnostic and factual pair reference.
            corrections.insert(ctx.clone(),(seq,g0,clock));
        }
        if let Some(p)=k.get("NoIntervention"){branches.insert(action_key(p,"action")?);}
        if let Some(p)=k.get("Sent"){branches.insert(action_key(p,"action")?);}
        if let Some(p)=k.get("Wait"){if p["source"].is_null(){waited.insert(action_key(p,"decision")?,(seq,clock));}}
        if let Some(p)=k.get("BehaviorDensity"){density.insert(action_key(p,"decision")?,seq);}
        if let Some(p)=k.get("TerminalPreferencePrepared"){
            let decision=action_key(p,"decision")?;let action=action_key(p,"action")?;
            let decision_seq=id(p,"decision_seq")?;let trial_start=id(p,"trial_start")?;
            let slots=usize::try_from(id(p,"slots")?).map_err(|_|"terminal opportunity overflow")?;
            let phase=u8::try_from(id(p,"phase")?).map_err(|_|"terminal phase overflow")?;
            let origin=id(p,"output_origin")?;
            let baseline=p["baseline"].as_f64().ok_or("terminal baseline missing")?;
            let (declared_seq,d,first_origin)=declarations.get(&ctx).copied().ok_or("terminal missing fixed declared D")?;
            let (response_start,expected,expected_origin)=if phase==0{(declared_seq,1.,first_origin)}
                else if matches!(phase,1|2){corrections.get(&ctx).copied().ok_or("terminal correction lacks factual G0")?}
                else{return Err("unknown terminal physical response phase".into())};
            if slots!=d||trial_start!=response_start||baseline!=expected||origin!=expected_origin
                ||waited.get(&decision).copied()!=Some((decision_seq,origin))||clock!=origin
                ||decision_seq<trial_start||decision_seq>=seq||density.get(&decision).is_none_or(|s|*s<=decision_seq||*s>=seq)
                ||!branches.contains(&action)||prepared.insert(decision,Ready{decision_seq,trial_start,baseline,slots,phase}).is_some(){
                return Err("terminal preference prepared without unique actual sampled continue/no new ACK or matching baseline".into())
            }
        }
        if let Some(p)=k.get("TerminalPreferencePaired"){
            let decision=action_key(p,"decision")?;let final_action=action_key(p,"final_action")?;
            let a=prepared.get(&decision).copied().ok_or("terminal pair lacks actual prepared continue")?;
            let (outcome_seq,g)=graded.get(&final_action).copied().ok_or("terminal pair lacks actual same-response G")?;
            let response_start=if a.phase==0{declarations.get(&ctx).map(|x|x.0)}else{corrections.get(&ctx).map(|x|x.0)};
            let delta=p["delta"].as_f64().ok_or("terminal pair delta missing")?;
            if !paired.insert(decision)||response_start!=Some(a.trial_start)||id(p,"decision_seq")?!=a.decision_seq
                ||id(p,"outcome_seq")?!=outcome_seq||id(p,"slots")?!=a.slots as u64||id(p,"phase")?!=a.phase as u64
                ||p["baseline"].as_f64()!=Some(a.baseline)||p["target"].as_f64()!=Some(g)||!(0. ..=1.).contains(&g)
                ||(delta-(g-a.baseline)).abs()>1e-12||a.decision_seq>=outcome_seq||outcome_seq>=seq{
                return Err("terminal pair used another response, non-factual loss or wrong opportunity".into())
            }
            let count=episode_counts.entry(final_action).or_default();*count+=1;
            if *count>a.slots{return Err("terminal paired count exceeds declared D".into())}
            if a.phase==0{first+=1}else{correction+=1}
            delta_sum+=delta;
        }
    }
    Ok((prepared.len(),first,correction,delta_sum))
}
/// Audit actual self-issued physical command lifecycle without consulting source
/// content or treating a control receipt as an optical measurement.
fn verify_actual_sensor_commands(path:&Path)->Result<(usize,usize,usize,usize),String>{
    use std::collections::{BTreeMap,BTreeSet};
    use std::io::{BufRead,BufReader};
    let mut requests=BTreeMap::<(String,u64),(u64,u64)>::new();
    let mut opened=BTreeSet::<(String,u64)>::new();
    let mut endings=BTreeMap::<(String,u64),(u64,bool)>::new();
    let mut measured=BTreeSet::<(String,u64)>::new();
    let mut canceled=0usize;let mut autonomous=0usize;
    for line in BufReader::new(fs::File::open(path).map_err(|e|e.to_string())?).lines(){
        let v:serde_json::Value=serde_json::from_str(&line.map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        if v["event"].as_str()!=Some("actual_runtime_event"){continue}
        let context=v["context"].as_str().ok_or("missing actual command context")?.to_owned();let e=&v["record"];
        let seq=e["seq"].as_u64().ok_or("missing physical command event sequence")?;
        let Some(k)=e["kind"].as_object()else{continue};
        if let Some(r)=k.get("ObserveRequested"){
            let id=r["decision"].as_u64().ok_or("missing actual requested sensor id")?;let source=r["source"].as_u64().ok_or("missing actual sensor source")?;
            if requests.insert((context,id),(seq,source)).is_some(){return Err("duplicate actual sensor request".into())}
        }else if let Some(r)=k.get("SensorCommand"){
            let id=r["decision"].as_u64().ok_or("missing actual sensor command decision")?;let source=r["source"].as_u64().ok_or("missing actual sensor command source")?;
            let key=(context,id);let &(request,actual_source)=requests.get(&key).ok_or("control receipt without actual request")?;
            if request>=seq||source!=actual_source{return Err("control receipt causal origin mismatch".into())}
            if r["open"].as_bool()==Some(true){
                if !opened.insert(key.clone())||endings.contains_key(&key){return Err("duplicate physical command open".into())}
            }else{
                let reason=r["reason"].as_str().ok_or("missing physical command close reason")?;let complete=reason=="completed";
                if !opened.contains(&key)||endings.insert(key,(seq,complete)).is_some(){return Err("command close without unique open".into())}
                if !complete{canceled+=1;if reason=="actual autonomous terminal"{autonomous+=1;}}
            }
        }else if let Some(r)=k.get("Measured"){
            let id=r["decision"].as_u64().ok_or("missing actual measurement decision")?;
            let key=(context,id);if !endings.get(&key).is_some_and(|&(end,complete)|complete&&end<seq)||!measured.insert(key){return Err("measurement without completed real sensor command".into())}
        }
    }
    if requests.len()!=opened.len()||opened.len()!=endings.len()||endings.values().filter(|x|x.1).count()!=measured.len(){return Err(format!("actual optical command closure mismatch: requested={} open={} closed={} measured={}",requests.len(),opened.len(),endings.len(),measured.len()))}
    Ok((opened.len(),measured.len(),canceled,autonomous))
}
/// Independent actual event DAG audit. A memory-only task has no real
/// external elapsed-time source; equal clock values are valid, and actual
/// strict sequence numbers/tickets establish causality.
fn verify_actual_event_frontier(path:&Path)->Result<serde_json::Value,String>{
    use std::collections::{BTreeMap,BTreeSet,VecDeque};
    use std::io::{BufRead,BufReader};
    type Key=(String,u64);
    #[derive(Clone,Copy,PartialEq,Eq)]enum Receipt{Eye(u64),Mouth(u64)}
    let mut frontier_seen=false;
    let mut clocks=BTreeMap::<String,(u64,f64,f64)>::new();let mut open_work=BTreeMap::<String,(String,u64)>::new();
    let mut available=BTreeMap::<Key,(u64,usize)>::new();
    let mut requests=BTreeMap::<Key,(u64,u64,usize,usize,f64)>::new();let mut eye_request=BTreeMap::<Key,(u64,usize,Option<u64>)>::new();
    let mut eye_capture=BTreeMap::<Key,(u64,f64,Vec<u64>)>::new();let mut eye_receipt=BTreeMap::<Key,(u64,u64,bool)>::new();let mut eye_canceled=BTreeSet::<Key>::new();
    let mut versions=BTreeMap::<(String,u64,u64),u64>::new();
    let mut proposed=BTreeMap::<Key,u64>::new();let mut committed=BTreeMap::<Key,u64>::new();let mut polls=BTreeMap::<Key,(u64,u64,usize)>::new();
    let mut ack_capture=BTreeMap::<Key,(u64,u64,usize,f64)>::new();let mut ack_receipt=BTreeSet::<Key>::new();let mut sent=BTreeSet::<Key>::new();
    let mut receipts=BTreeMap::<String,VecDeque<Receipt>>::new();
    let mut works=0usize;let mut physical_during_brain=0usize;let mut eye_h_fault=0usize;let mut ack_h_fault=0usize;let mut same_time_events=0usize;let mut certificate_owners=0usize;
    let mut opportunity_owners=BTreeSet::<(String,u64,u64)>::new();
    let equal=|a:f64,b:f64|a.is_finite()&&b.is_finite()&&(a-b).abs()<=1e-9*(1.+a.abs().max(b.abs()));
    let integer=|x:&serde_json::Value,k:&str|x[k].as_u64().ok_or_else(||format!("actual causal receipt missing {k}"));
    let number=|x:&serde_json::Value,k:&str|x[k].as_f64().filter(|v|v.is_finite()).ok_or_else(||format!("actual causal receipt missing/nonfinite {k}"));
    let pairs=|x:&serde_json::Value,k:&str|x[k].as_array().ok_or_else(||format!("actual causal receipt missing {k}"))?.iter().map(|v|v.as_u64().ok_or("invalid actual physical coordinate".to_owned())).collect::<Result<Vec<_>,String>>();
    for line in BufReader::new(fs::File::open(path).map_err(|e|e.to_string())?).lines(){
        let v:serde_json::Value=serde_json::from_str(&line.map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        if v["event"].as_str()==Some("actual_causal_event_frontier"){
            if frontier_seen||v["forecast_elapsed"].as_f64()!=Some(0.){return Err("invalid actual in-memory causal-frontier declaration".into())}frontier_seen=true;continue
        }
        if v["event"].as_str()==Some("actual_device_service_profile"){return Err("retired artificial hardware-service profile entered actual frontier".into())}
        if v["event"].as_str()!=Some("actual_runtime_event"){continue}
        if !frontier_seen{return Err("real event appeared before its actual causal-frontier declaration".into())}
        let ctx=v["context"].as_str().ok_or("missing actual causal context")?.to_owned();let e=&v["record"];let seq=integer(e,"seq")?;let t=number(&e["clock"],"external")?;let tau=number(&e["clock"],"internal")?;
        if let Some(&(old_seq,old_t,old_tau))=clocks.get(&ctx){
            if seq<=old_seq||t<old_t&&!equal(t,old_t)||tau<old_tau&&!equal(tau,old_tau){return Err(format!("actual context {ctx} reversed causal sequence or time"))}
            if t!=old_t{return Err("in-memory task fabricated elapsed external time".into())}same_time_events+=1;
        }
        clocks.insert(ctx.clone(),(seq,t,tau));
        let Some(k)=e["kind"].as_object()else{continue};
        if ["NativeServiceStarted","NativeServiceCompleted","SensorServiceScheduled","OutputServiceScheduled","ActualSensorDeviceCost"].iter().any(|name|k.contains_key(*name)){return Err("retired artificial scheduled service appeared in actual causal event tape".into())}
        if let Some(z)=k.get("NativeEventStarted"){
            let op=z["operation"].as_str().ok_or("missing native actual operation")?.to_owned();
            if !matches!(op.as_str(),"observation_receipt"|"ack_receipt"|"sensor_command")&&receipts.get(&ctx).is_some_and(|q|!q.is_empty()){return Err("new native calculation began before already arrived actual receipts were applied".into())}
            if open_work.insert(ctx.clone(),(op,seq)).is_some(){return Err("overlapping native atomic operations in one actual H".into())}
        }
        if let Some(z)=k.get("NativeEventCompleted"){
            let op=z["operation"].as_str().ok_or("missing native actual completion")?;let start=integer(z,"started_seq")?;
            let (prior,actual_start)=open_work.remove(&ctx).ok_or("native atom completed without actual start")?;
            if prior.as_str()!=op||start!=actual_start||start>=seq{return Err("native atom completion not aligned to its actual start".into())}works+=1;
        }
        if let Some(z)=k.get("Available"){
            let source=integer(z,"source")?;let extent=integer(z,"pairs")? as usize;
            if available.insert((ctx.clone(),source),(seq,extent)).is_some(){return Err("duplicate actual available source".into())}
        }
        if let Some(z)=k.get("ObserveRequested"){
            let id=integer(z,"decision")?;let source=integer(z,"source")?;let center=integer(z,"center")? as usize;let radius=integer(z,"radius")? as usize;let duration=number(z,"duration")?;
            let &(arrived,_)=available.get(&(ctx.clone(),source)).ok_or("sensor request lacks earlier actual source availability")?;
            if arrived>=seq||duration<=0.||requests.insert((ctx.clone(),id),(source,seq,center,radius,duration)).is_some(){return Err("invalid actual observation request".into())}
        }
        if let Some(z)=k.get("SensorWorkRequested"){
            let id=integer(z,"decision")?;let source=integer(z,"source")?;let extent=integer(z,"request_pairs")? as usize;let edge=z["request_end"].as_u64();
            let &(rs,start,center,_,_)=requests.get(&(ctx.clone(),id)).ok_or("physical work declaration lacks actual request")?;
            if rs!=source||start>=seq||extent==0||center>=extent||eye_request.insert((ctx.clone(),id),(seq,extent,edge)).is_some(){return Err("invalid actual request-time physical support".into())}
        }
        if let Some(z)=k.get("SensorPhysicalCaptured"){
            let id=integer(z,"decision")?;let source=integer(z,"source")?;let ready=number(z,"physical_ready")?;let q=integer(z,"request_pairs")? as usize;let edge=z["request_end"].as_u64();let readout=number(z,"readout_service")?;let exposure=number(z,"exposure")?;
            let pp=pairs(z,"pairs")?;let vv=pairs(z,"versions")?;let key=(ctx.clone(),id);
            let &(rs,_,center,radius,requested_exposure)=requests.get(&key).ok_or("physical capture lacked actual issued request")?;
            let &(request_seq,extent,boundary)=eye_request.get(&key).ok_or("physical capture lacked request-time support")?;
            let length=center.saturating_add(radius).min(extent-1)-center.saturating_sub(radius)+1;
            if source!=rs||request_seq>=seq||q!=extent||edge!=boundary||!equal(exposure,requested_exposure)||!equal(ready,t)||!equal(readout,0.)||pp.len()!=length||vv.len()!=pp.len()||pp.windows(2).any(|w|w[0].checked_add(1)!=Some(w[1]))||eye_canceled.contains(&key){return Err("physical capture changed actual request-time extent or was fabricated".into())}
            for (&g,&version) in pp.iter().zip(&vv){if versions.insert((ctx.clone(),source,g),version).is_some_and(|old|old!=version){return Err("actual previously arrived physical pair version changed".into())}}
            if eye_capture.insert(key,(seq,ready,pp)).is_some(){return Err("duplicate physical capture".into())}
            receipts.entry(ctx.clone()).or_default().push_back(Receipt::Eye(id));if open_work.contains_key(&ctx){physical_during_brain+=1;}
        }
        if let Some(z)=k.get("SensorCommand"){
            if z["open"].as_bool()==Some(false)&&z["reason"].as_str()!=Some("completed"){
                let id=integer(z,"decision")?;let key=(ctx.clone(),id);
                if eye_capture.contains_key(&key)||!eye_canceled.insert(key){return Err("actual captured eye receipt was canceled or closed twice".into())}
            }
        }
        if let Some(z)=k.get("SensorBrainReceived"){
            let id=integer(z,"decision")?;let source=integer(z,"source")?;let ready=number(z,"physical_ready")?;let pp=pairs(z,"pairs")?;let key=(ctx.clone(),id);
            let (captured,when,actual)=eye_capture.get(&key).ok_or("native eye input without actual physical capture")?;
            let success=z["state_fault"].is_null();
            if *captured>=seq||!equal(ready,*when)||t<ready&&!equal(t,ready)||pp!=*actual||requests.get(&key).is_none_or(|x|x.0!=source)||receipts.entry(ctx.clone()).or_default().pop_front()!=Some(Receipt::Eye(id))||eye_receipt.insert(key,(seq,source,success)).is_some(){return Err("native eye receipt differs from actual capture or causal receipt order".into())}
            if !success{eye_h_fault+=1;}
        }
        if let Some(z)=k.get("Proposed"){let a=integer(z,"action")?;if proposed.insert((ctx.clone(),a),seq).is_some(){return Err("duplicate actual proposal id".into())}}
        if let Some(z)=k.get("Committed"){
            let action=integer(z,"action")?;let key=(ctx.clone(),action);
            if proposed.get(&key).is_none_or(|&p|p>=seq)||committed.insert(key,seq).is_some(){return Err("mouth commitment lacks earlier actual proposal".into())}
        }
        if let Some(z)=k.get("OutputPolled"){
            let id=integer(z,"ticket")?;let action=integer(z,"action")?;let count=integer(z,"pairs")? as usize;
            if count==0||committed.get(&(ctx.clone(),action)).is_none_or(|&p|p>=seq)||polls.insert((ctx.clone(),id),(action,seq,count)).is_some(){return Err("invalid actual committed output poll".into())}
        }
        if let Some(z)=k.get("AckPhysicalCaptured"){
            let id=integer(z,"ticket")?;let action=integer(z,"action")?;let count=integer(z,"pairs")? as usize;let ready=number(z,"physical_ready")?;let key=(ctx.clone(),id);
            let &(a,p,n)=polls.get(&key).ok_or("physical ACK lacks actual committed poll")?;
            if a!=action||p>=seq||count!=n||!equal(t,ready)||ack_capture.insert(key,(seq,action,count,ready)).is_some(){return Err("invalid/early/duplicate actual physical ACK".into())}
            receipts.entry(ctx.clone()).or_default().push_back(Receipt::Mouth(id));if open_work.contains_key(&ctx){physical_during_brain+=1;}
        }
        if let Some(z)=k.get("Sent"){
            let id=integer(z,"ticket")?;if !polls.contains_key(&(ctx.clone(),id))||!sent.insert((ctx.clone(),id)){return Err("duplicate or unpolled actual sent ACK".into())}
        }
        if let Some(z)=k.get("AckBrainReceived"){
            let id=integer(z,"ticket")?;let action=integer(z,"action")?;let count=integer(z,"accepted")? as usize;let ready=number(z,"physical_ready")?;let key=(ctx.clone(),id);
            let &(captured,a,n,when)=ack_capture.get(&key).ok_or("brain ACK receipt lacks actual physical ticket")?;
            if captured>=seq||a!=action||n!=count||!equal(ready,when)||t<ready&&!equal(t,ready)||receipts.entry(ctx.clone()).or_default().pop_front()!=Some(Receipt::Mouth(id))||!ack_receipt.insert(key){return Err("brain ACK receipt not causally aligned to actual physical ACK ticket".into())}
            if !z["state_fault"].is_null(){ack_h_fault+=1;}
        }
        if let Some(z)=k.get("ActualProposalCertificateOwner"){
            let source=integer(z,"source")?;let action=integer(z,"action")?;let opportunity=integer(z,"opportunity")?;let pseq=integer(z,"proposal_seq")?;let scratch=z["scratch"].as_bool().ok_or("missing actual certificate support kind")?;
            if opportunity==0||pseq>=seq||!opportunity_owners.insert((ctx.clone(),source,opportunity)){return Err("invalid or repeated same-opportunity actual certificate owner".into())}
            if scratch{if eye_receipt.get(&(ctx.clone(),action)).is_none_or(|&(r,s,ok)|r!=pseq||s!=source||!ok){return Err("scratch owner did not use the actual received same H".into())}}
            else if proposed.get(&(ctx.clone(),action)).copied()!=Some(pseq){return Err("certificate owner lacks actual original proposal".into())}
            for id in pairs(z,"proof_decisions")?{
                let &(r,s,ok)=eye_receipt.get(&(ctx.clone(),id)).ok_or("certificate condition accessed receipt never acquired in H")?;
                if !ok||s!=source||r>pseq||(!scratch&&r==pseq){return Err("certificate condition used future/unreceived physical evidence".into())}
            }
            certificate_owners+=1;
        }
    }
    if !frontier_seen||!open_work.is_empty()||receipts.values().any(|q|!q.is_empty())||requests.len()!=eye_request.len()||eye_capture.len()!=eye_receipt.len()||eye_capture.len()+eye_canceled.len()!=requests.len()||polls.len()!=ack_capture.len()||ack_capture.len()!=ack_receipt.len()||sent.len()!=ack_capture.len()||ack_capture.keys().any(|k|!ack_receipt.contains(k)||!sent.contains(k))||works==0{return Err("actual causal frontier did not close all true atom/request/receipt identities".into())}
    Ok(json!({"native_atomic_completions":works,"equal_external_time_events_with_strict_sequence":same_time_events,"eye_requests":requests.len(),"eye_physically_captured":eye_capture.len(),"actual_eye_canceled":eye_canceled.len(),"eye_brain_applied":eye_receipt.len()-eye_h_fault,"eye_brain_fault":eye_h_fault,"mouth_polled":polls.len(),"mouth_actual_ack":ack_capture.len(),"mouth_brain_applied":ack_receipt.len()-ack_h_fault,"mouth_brain_fault":ack_h_fault,"physical_captures_during_native_work":physical_during_brain,"same_H_certificate_causal_owners":certificate_owners,"causal_receipt_order_verified":true,"no_artificial_elapsed_time":true}))
}
/// Real optical work ledger: one actual charge per issued acquisition,
/// resources M/24 and eta=information/M. No hardware-service rates.
fn verify_actual_acquisition_work_credit(path:&Path)->Result<serde_json::Value,String>{
    use std::collections::{BTreeMap,BTreeSet};
    use std::io::{BufRead,BufReader};
    type Key=(String,u64);
    let mut frontier_seen=false;
    let mut requests=BTreeMap::<Key,(u64,f64,f64)>::new();let mut declared=BTreeSet::<Key>::new();
    let mut costs=BTreeMap::<Key,(u64,bool,usize,f64,Option<f64>)>::new();
    let mut accumulated=BTreeMap::<Key,f64>::new();let mut captures=BTreeMap::<Key,usize>::new();let mut successful=BTreeSet::<Key>::new();let mut credits=BTreeSet::<Key>::new();
    let mut novelty=BTreeMap::<Key,(u64,f64)>::new();let mut prior_eta=BTreeMap::<Key,(f64,usize)>::new();
    let mut full_cost=0.;let mut canceled_cost=0.;let mut full_pairs=0usize;let mut canceled_pairs=0usize;let mut eta_sum=0.;let mut actual_source_choices=0usize;let mut objective_seen=false;
    let within=|a:f64,b:f64|a.is_finite()&&b.is_finite()&&(a-b).abs()<=1e-9*(1.+a.abs().max(b.abs()));
    let int=|v:&serde_json::Value,key:&str|v[key].as_u64().ok_or_else(||format!("actual optical work receipt missing {key}"));
    let num=|v:&serde_json::Value,key:&str|v[key].as_f64().filter(|x|x.is_finite()).ok_or_else(||format!("actual optical work receipt nonfinite/missing {key}"));
    for line in BufReader::new(fs::File::open(path).map_err(|e|e.to_string())?).lines(){
        let v:serde_json::Value=serde_json::from_str(&line.map_err(|e|e.to_string())?).map_err(|e|e.to_string())?;
        if v["event"].as_str()==Some("actual_causal_event_frontier"){if frontier_seen{return Err("duplicate actual causal frontier".into())}frontier_seen=true;continue}
        if v["event"].as_str()==Some("actual_device_service_profile"){return Err("retired hardware-service profile used in actual work ledger".into())}
        if v["event"].as_str()==Some("actual_learning_transaction"){
            let old=v["joint_weights"].get("actual_observation_acquisition_credit");let new=v["joint_weights"].get("actual_observation_service_credit");
            if old.is_some(){return Err("historic modeled-cost acquisition group entered actual work objective".into())}
            if let Some(w)=new{if !w.as_f64().is_some_and(|x|x.is_finite()&&x>0.){return Err("actual work objective weight is not active".into())}objective_seen=true;}
            continue
        }
        if v["event"].as_str()!=Some("actual_runtime_event"){continue}
        if !frontier_seen{return Err("actual work event preceded declaration".into())}
        let ctx=v["context"].as_str().ok_or("actual optical work event lacks context")?.to_owned();let e=&v["record"];
        let Some(k)=e["kind"].as_object()else{continue};
        if let Some(z)=k.get("ObservationChoice"){
            let source=int(z,"source")?;let actual=num(z,"source_cost")?;let expected=accumulated.get(&(ctx.clone(),source)).copied().unwrap_or(0.);
            if !within(actual,expected){return Err(format!("real source cost differs from actual work ledger: actual={actual} expected={expected}"))}actual_source_choices+=1;
        }
        if let Some(z)=k.get("ObserveRequested"){let id=int(z,"decision")?;let source=int(z,"source")?;let dt=num(z,"duration")?;let q=num(z,"precision")?;
            if dt<=0.||q<0.||requests.insert((ctx.clone(),id),(source,dt,q)).is_some(){return Err("invalid real optical request".into())}}
        if let Some(z)=k.get("SensorWorkRequested"){let id=int(z,"decision")?;let key=(ctx.clone(),id);if !requests.contains_key(&key)||!declared.insert(key){return Err("duplicate or unissued actual optical work".into())}}
        if k.get("ActualSensorDeviceCost").is_some(){return Err("obsolete fixed service cost entered real work ledger".into())}
        if let Some(z)=k.get("ActualSensorWorkCost"){
            let id=int(z,"decision")?;let source=int(z,"source")?;let key=(ctx.clone(),id);let &(s,_,_)=requests.get(&key).ok_or("optical work charge lacks actual request")?;
            let complete=z["completed"].as_bool().ok_or("actual work missing completed/canceled distinction")?;
            let n=int(z,"processed_pairs")? as usize;let fc=num(z,"frame_cost")?;let old=z["legacy_sample_cost"].as_f64();
            if source!=s||!declared.contains(&key)||!within(fc,n as f64/24.)||(complete&&(n==0||old.is_none_or(|x|!x.is_finite()||x<=0.)))||(!complete&&old.is_some()){return Err("invalid actual processed pairs or actual frame-work unit".into())}
            if complete{full_cost+=fc;full_pairs+=n;}else{canceled_cost+=fc;canceled_pairs+=n;}
            if costs.insert(key,(source,complete,n,fc,old)).is_some(){return Err("duplicate actual work charge".into())}
            *accumulated.entry((ctx.clone(),source)).or_insert(0.)+=fc;
        }
        if let Some(z)=k.get("SensorPhysicalCaptured"){
            let id=int(z,"decision")?;let n=z["pairs"].as_array().ok_or("missing actual captured support")?.len();if n==0||captures.insert((ctx.clone(),id),n).is_some(){return Err("invalid actual optical work support".into())}
        }
        if let Some(z)=k.get("PhysicalConstraintNovelty"){
            let id=int(z,"decision")?;let source=int(z,"source")?;let weight=num(z,"total_weight")?;if weight<0.||novelty.insert((ctx.clone(),id),(source,weight)).is_some(){return Err("duplicate/nonfinite real constraint information".into())}
        }
        if let Some(z)=k.get("SensorBrainReceived"){if z["state_fault"].is_null(){let id=int(z,"decision")?;if !successful.insert((ctx.clone(),id)){return Err("duplicate actual brain acquisition receipt".into())}}}
        if k.get("ActualObservationAcquisitionCredit").is_some(){return Err("old artificial acquisition cost used in current real resource credit".into())}
        if let Some(z)=k.get("ActualObservationServiceCredit"){
            let id=int(z,"decision")?;let source=int(z,"source")?;let key=(ctx.clone(),id);let &(s,complete,m,fc,_)=costs.get(&key).ok_or("actual acquisition credit lacks genuine charged work")?;
            let &(rs,weight)=novelty.get(&key).ok_or("actual acquisition credit lacks real constraint shrinkage")?;
            let n=*captures.get(&key).ok_or("actual acquisition credit lacks actually captured pairs")?;
            let (sum,count)=prior_eta.get(&(ctx.clone(),source)).copied().unwrap_or((0.,0));let baseline=if count>0{sum/count as f64}else{0.};
            let eta=num(z,"eta")?;let coefficient=num(z,"coefficient")?;
            if source!=s||source!=rs||!complete||m==0||m!=n||weight>n as f64+1e-9||!(0. ..=1.+1e-9).contains(&eta)||!within(num(z,"novelty_weight")?,weight)||!within(num(z,"frame_cost")?,fc)||!within(num(z,"pair_capacity_cost")?,m as f64)||!within(eta,weight/m as f64)||int(z,"baseline_count")? as usize!=count||!within(num(z,"baseline")?,baseline)||!within(coefficient,eta-baseline)||!credits.insert(key){return Err("actual work credit differs from true information/M and causal historical baseline".into())}
            prior_eta.insert((ctx.clone(),source),(sum+eta,count+1));eta_sum+=eta;
        }
    }
    if !frontier_seen||costs.len()!=requests.len()||costs.len()!=declared.len()||credits.iter().any(|k|!successful.contains(k))||!credits.is_empty()&&!objective_seen{return Err("actual optical work/constraint objective receipts incomplete".into())}
    let mut completed=0usize;let mut canceled=0usize;
    for(k,&(_,complete,m,_,old))in &costs{
        if complete{let n=*captures.get(k).ok_or("completed work without true physical capture")?;let &(_,_,q)=requests.get(k).unwrap();if n!=m||!within(old.unwrap(),n as f64/(1.+4.*q)){return Err("real processed pairs or legacy diagnostic differ from actual measurement".into())}completed+=1;}
        else{if captures.contains_key(k)||credits.contains(k){return Err("canceled/failed physical work fabricated actual information or credit".into())}canceled+=1;}
    }
    if completed!=captures.len(){return Err("actual physical capture not charged exactly once".into())}
    Ok(json!({"true_completed_cost_receipts":completed,"true_cancelled_or_failed_cost_receipts":canceled,"completed_actual_processed_pairs":full_pairs,"cancelled_or_failed_actual_processed_pairs":canceled_pairs,
        "completed_frame_cost":full_cost,"cancelled_or_failed_frame_cost":canceled_cost,"actual_source_choices_with_reconstructed_true_cost":actual_source_choices,
        "actual_successful_information_credits":credits.len(),"mean_eta_per_actual_processed_pair":if credits.is_empty(){None}else{Some(eta_sum/credits.len() as f64)},"active_work_objective_present":objective_seen,"no_old_cost_objective":true}))
}
pub fn verify_system_runtime(checkpoint:&Path,record:&Path,device:tch::Device)->Result<(),String>{
    if !device.is_cuda(){return Err("system smoke requires real CUDA".into())}
    let task_file=std::env::var_os("UNDEFINED_VERIFY_SYSTEM_TASKS").map(std::path::PathBuf::from);
    let actual_tasks=if let Some(file)=task_file{let t=load_tasks(&file)?;if t.len()!=128{return Err("expanded frozen system input must contain exactly 128 real tasks".into())}Some(t)}else{None};
    let count=actual_tasks.as_ref().map_or(16,Vec::len);let tile=if count==128{32}else{2};
    std::env::set_var("UNDEFINED_BATCH_SIZE",count.to_string());std::env::set_var("UNDEFINED_GPU_TILE",tile.to_string());std::env::set_var("UNDEFINED_LEARNING_MODE","joint");std::env::set_var("UNDEFINED_VERIFY_SYSTEM_GRAPH","1");
    let host=storage_for_parent(checkpoint,device,count)?;let mut cp=crate::checkpoint::load_checkpoint_closed_stream_host(checkpoint,device,host).map_err(|e|e.to_string())?;let parent_steps=cp.optimizer.steps;
    let source_geometry=cp.optimizer.native_geometry_version;if !matches!(source_geometry,19|20|21){return Err("system verification requires true closed V19/V20 parent".into())}
    if cp.optimizer.trust.is_none()&&cp.optimizer.coordinate_system==crate::learn::NATIVE_COVECTOR_SYSTEM{if let Some(log)=std::env::var_os("UNDEFINED_TRUST_RECEIPT"){cp.optimizer.trust=verified_prior_trust(&cp,&std::path::PathBuf::from(log))?;}}
    // Allocate sixteen actual trials but keep one additional inherited
    // context idle (where available): reproduces the production partial
    // assignment without inventing an outcome or an acquisition.
    // No incoming checkpoint is modified or saved.
    let excess=cp.contexts.keys().skip(count).cloned().collect::<Vec<_>>();for name in excess{cp.contexts.remove(&name);}
    // One actual frozen parent, one native read/receipt mechanism check,
    // then the same disposable actual v16 system window. No v15 execution.
    let target=learning_geometry(source_geometry)?;let audit=if target==21{crate::learn::migrate_native_v21(&mut cp.parameters,&mut cp.optimizer)?}else{crate::learn::migrate_native_v20(&mut cp.parameters,&mut cp.optimizer)?};
    println!("frozen native actual receipt with inherited self-eye command and phase coordinates: {audit:?}");
    // One physical-device identity witness, separate from the model's real
    // autonomous choices. Given an actually obtained ray, its identical
    // repeat must not reduce the possible set; an actual orthogonal ray
    // may strictly refine it. The known phase is only a physical coordinate.
    {
        let model=crate::field::Model::new_at(cp.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),cp.manifest.legacy_geometry.residual_transport_strength,target)?;
        // Only a numerical fixture: actual-parent native state, an explicitly
        // self-issued physical command, no external carrier read. Actual
        // autonomous request and termination order is verified below.
        {
            use tch::{Kind,Tensor};
            let h=cp.runtime.as_ref().map(|r|r.working.shallow_clone()).unwrap_or_else(||cp.initial.shallow_clone());
            if target==20{let _weak_receipt_report=model.verify_v20_weak_receipt(&h)?;}
            let phase=Tensor::arange(24,(Kind::Float,device))*0.03125;
            let control=crate::field::Control{mode:0,center:1,radius:1,precision:0.05,duration:0.2,phase:phase.reshape([1,24]),logp:Tensor::zeros([],(Kind::Float,device)),mode_logits:Tensor::zeros([3],(Kind::Float,device)),latent:None};
            let opened=model.sensor_command_coordinates(&h,&control,6,true)?;
            let closed=model.sensor_command_coordinates(&h,&control,6,false)?;
            let next=model.sensor_command_batch(&h,&opened)?;
            let command_zero=model.parameters["tensor_eye_command"].abs().max().double_value(&[])==0.;
            if !closed.equal(&(-&opened))||!next.narrow(1,120,360).equal(&h.narrow(1,120,360))||command_zero&&!next.equal(&h){return Err("native self-command exact zero migration/unchanged W failed".into())}
            let cg=Tensor::f_run_backward(&[next.narrow(1,480,6).sum(Kind::Float)],&[&model.parameters["tensor_eye_command"]],false,false).map_err(|e|e.to_string())?;
            let command_grad=cg[0].norm().double_value(&[]);
            let precision=Tensor::from_slice(&[0.05f32,0.2]).to_device(device).reshape([2,1]);let f=Tensor::ones([2,19],(Kind::Float,device));
            let sigma=model.optical_phase_scale(&precision,&f)?;let phase_zero=model.parameters["observation_phase_dispersion.weight"].abs().max().double_value(&[])==0.&&model.parameters["observation_phase_dispersion.bias"].abs().max().double_value(&[])==0.;
            if phase_zero&&!sigma.equal(&(&precision+0.001)){return Err("native optical phase scale zero-coordinate migration failed".into())}
            let sg=Tensor::f_run_backward(&[sigma.sum(Kind::Float)],&[&model.parameters["observation_phase_dispersion.weight"],&model.parameters["observation_phase_dispersion.bias"]],false,false).map_err(|e|e.to_string())?;
            let phase_grad=sg[1].abs().min().double_value(&[]);
            if !command_grad.is_finite()||command_grad<=0.||!phase_grad.is_finite()||phase_grad<=0.{return Err("native self-control/phase numerical derivative is absent".into())}
            println!("actual CUDA native self-command numerical witness: zero_command={command_zero}, zero_phase_chart={phase_zero}, command_gradient_norm={command_grad:.8e}, phase_row_gradient_min={phase_grad:.8e}; W preserved, no added external data");
        }
        let codec=model.codec()?;let offset=7u64;let packet=crate::physical::PhysicalPacket::new_ended(codec.encode(&RawSource::text("晨"),offset)?)?;
        let phi=codec.angles(1,offset)?.double_value(&[0]);let axis=tch::Tensor::full([24],phi,(tch::Kind::Float,device));let other=&axis+std::f64::consts::FRAC_PI_2;
        let a=packet.acquire(0,0,0.05,Some(&axis),0.1)?;let b=packet.acquire(0,0,0.05,Some(&axis),0.1)?;let c=packet.acquire(0,0,0.05,Some(&other),0.1)?;
        let sets=codec.actual_constraint_support_batch(&[&a,&b,&c])?;let get=|i:usize|sets[i][0].as_ref().map(|s|s.iter().copied().collect::<std::collections::BTreeSet<_>>()).ok_or("actual witness must have known physical support");
        let s=get(0)?;let t=s.intersection(&get(1)?).copied().collect::<std::collections::BTreeSet<_>>();let u=t.intersection(&get(2)?).count();
        if s.len()<2||t.len()!=s.len()||u!=1{return Err("actual equal/complementary physical constraint witness failed".into())}
        println!("actual CUDA selected physical device witness, no model training: feasible {} -> {} identical -> {} complementary",s.len(),t.len(),u);
    }
    // Once with the actual frozen parent scale: stable, continuous physical
    // interval risk has opposite noise signs inside/outside. This is a
    // numerical operator witness, not an extra taught task or model action.
    {
        use tch::{Tensor,Kind};
        let eta=cp.parameters["motor_logscale"].detach().to_kind(Kind::Double).set_requires_grad(true);
        let anchor=cp.parameters["motor_scale_anchor"].to_kind(Kind::Double);let sigma=&anchor*eta.exp();let s=sigma.double_value(&[]);
        let lo=Tensor::full([4],-0.2,(Kind::Double,device));let hi=Tensor::full([4],0.2,(Kind::Double,device));
        let mu=Tensor::from_slice(&[0.2-s,0.2+s,0.25,-0.25]).to_device(device).set_requires_grad(true);
        let(ell,psi)=crate::field::interval_log_surprisal(&mu,&lo,&hi,&sigma);
        let(g,m,ge,me)=crate::field::interval_risk_differentials(&mu,&lo,&hi,&sigma,&eta,true);
        let total=psi.sum(Kind::Double);let actual=Tensor::f_run_backward(&[&total],&[&mu,&eta],false,false).map_err(|e|e.to_string())?;
        let err_mu=(&actual[0]-&g).abs().max().double_value(&[])/(g.abs().max().double_value(&[]).max(1.));
        let err_eta=(&actual[1]-ge.sum(Kind::Double)).abs().double_value(&[])/(ge.abs().sum(Kind::Double).double_value(&[]).max(1.));
        let v=|x:&Tensor|Vec::<f64>::try_from(x.detach().to_device(tch::Device::Cpu)).map_err(|e|e.to_string());
        if g.double_value(&[1])<=0.||g.double_value(&[2])<=0.||g.double_value(&[3])>=0.||ge.double_value(&[0])<=0.||ge.double_value(&[1])>=0.||ge.double_value(&[2])>=0.||ge.double_value(&[3])>=0.||m.min().double_value(&[])<0.||me.min().double_value(&[])<0.||!err_mu.is_finite()||!err_eta.is_finite()||err_mu>1e-3||err_eta>1e-3{return Err("actual frozen physical log-surprisal differential witness failed".into())}
        println!("actual CUDA physical certified interval at frozen parent sigma={s}: ell={:?}, psi={:?}, mu gradient={:?}, eta gradient={:?}, positive mu metric={:?}, positive eta metric={:?}, oracle relative errors {err_mu:.5e}/{err_eta:.5e}",v(&ell)?,v(&psi)?,v(&g)?,v(&ge)?,v(&m)?,v(&me)?);
    }
    let tasks=actual_tasks.unwrap_or_else(||["春","秋","星","雨","雪","山","川","木","石","林","海","云","河","田","禾","竹"].into_iter().map(|x|RealTask{presentation:x.into(),environment:Environment::Imitation{expected:x.into()},demonstrated_expression:Some(x.into()),verified_explanation:None}).collect::<Vec<_>>());
    let start=std::time::Instant::now();let original=cp.loaded_manifest_sha256.clone();
    let next=execute_continuous_tasks_at(cp,tasks,Path::new(env!("CARGO_MANIFEST_DIR")),record,8,0,false,target,true)?;
    if !real_window_closed(record,0,count)?{return Err("disposable actual system window did not close".into())}let ((n,natural,graded,distinct),(cn,cnatural,cgraded,cdistinct))=verify_actual_risk_receipts(record)?;if next.optimizer.steps>parent_steps&&next.optimizer.moment_risk_revision!=if target==21{crate::learn::CURRENT_V18_RISK_REVISION}else{13}{return Err("accepted risk objective moment revision did not advance".into())}println!("historical risk calibration receipt witness: aligned={n}, natural={natural}, intervention={}, graded={graded}, distinct={distinct}; factual continuation: aligned={cn}, natural={cnatural}, intervention={}, graded={cgraded}, distinct={cdistinct}, accepted moment revision={}",n-natural,cn-cnatural,next.optimizer.moment_risk_revision);
    let (prepared,first,correction,delta_sum)=verify_actual_terminal_preferences(record)?;
    if first+correction==0{println!("terminal paired preference: no actual pair acquired (prepared={prepared}); preference mechanism NOT validated");}
    else{println!("actual terminal paired preference receipts: prepared={prepared}, first={first}, correction={correction}, signed_delta_sum={delta_sum}");}

    let service_audit=verify_actual_event_frontier(record)?;println!("actual causal event frontier witness: {service_audit}");
    let cost_audit=verify_actual_acquisition_work_credit(record)?;println!("actual acquisition work/constraint credit witness: {cost_audit}");
    let (opened,measured,canceled,autonomous)=verify_actual_sensor_commands(record)?;println!("actual CUDA self-command causal witness: {opened} actual opened, {measured} measured, {canceled} actually canceled, {autonomous} autonomously terminated; no self receipt counted as acquired source");
    println!("actual CUDA system smoke: {count} real independent attempts+feedback, {tile}-row physical tiles, parent_steps={parent_steps}, disposable_steps={}, parent_sha={original}, wall_seconds={:.6}; no saved weight/checkpoint",next.optimizer.steps,start.elapsed().as_secs_f64());Ok(())
}
pub fn load_tasks(path:&Path)->Result<Vec<RealTask>,String>{
    serde_json::from_str::<Vec<RealTask>>(&fs::read_to_string(path).map_err(|e|e.to_string())?).map_err(|e|e.to_string())
}

#[cfg(test)]mod explanation_tests {
    use super::*;
    #[test]fn external_explanation_requires_verified_example_and_provenance(){
        let root=Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut task:RealTask=serde_json::from_value(json!({"presentation":"Calculate 2 + 3.","environment":{"kind":"numerical","expected":5.,"tolerance":0.},"demonstrated_expression":"5","verified_explanation":{"source":"mechanism test external fixture","text":"2 + 3 = 5.","verification":"fixture arithmetic independently checked"}})).unwrap();
        assert!(!task.presentation.contains("= 5"));
        let example=task.verified_demonstration(root);assert_eq!(example.as_deref(),Some("5"));
        assert!(task.eligible_explanation(example.as_deref()).is_some());assert!(task.eligible_explanation(None).is_none());
        task.demonstrated_expression=Some("6".into());let wrong=task.verified_demonstration(root);assert!(wrong.is_none());assert!(task.eligible_explanation(wrong.as_deref()).is_none());
        task.demonstrated_expression=Some("5".into());task.verified_explanation.as_mut().unwrap().verification.clear();assert!(task.eligible_explanation(task.verified_demonstration(root).as_deref()).is_none());
        let old:RealTask=serde_json::from_value(json!({"presentation":"old task","environment":{"kind":"numerical","expected":0.,"tolerance":0.}})).unwrap();assert!(old.verified_explanation.is_none());
    }
}
