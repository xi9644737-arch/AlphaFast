//! Prequential environment harness. One Session across mixed real tasks,
//! never a split language/math/code model. Teacher data stay outside H.
use std::{fs,io::{self,Write},path::Path};
use serde::Deserialize;
use serde_json::json;
use crate::{checkpoint::{Checkpoint},field::Model,physical::RawSource,runtime::{Session,EventKind},education::{RustCase,run_arithmetic_task}};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RealTask{pub presentation:String,pub environment:Environment,#[serde(default)]pub demonstrated_expression:Option<String>,#[serde(default)]pub verified_explanation:Option<VerifiedExplanation>}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerifiedExplanation{pub source:String,pub text:String,pub verification:String}
#[derive(Deserialize)]
#[serde(tag="kind",rename_all="snake_case")]
pub enum Environment{
    RustArithmetic{cases:Vec<[i64;3]>},
    Numerical{expected:f64,tolerance:f64},
    Listener,
}
pub struct ActualAttempt {pub task_source:u64,pub action:Option<u64>,pub text:String,pub valid:bool,pub interrupted:bool,pub output_pairs:u64,pub first_event:u64}
impl RealTask {
    fn verified_demonstration(&self,workspace:&Path)->Option<String>{
        let text=self.demonstrated_expression.as_ref()?;
        // The environment has actually supplied this whole expression as
        // a demonstration; verify its actual effect independently before
        // offering it. It was never presented with the original task.
        let success=match &self.environment{
            Environment::Numerical{expected,tolerance}=>text.trim().parse::<f64>().ok().is_some_and(|x|x.is_finite()&&(x-expected).abs()<=*tolerance),
            Environment::RustArithmetic{cases}=>{let rows=cases.iter().map(|v|RustCase{x:v[0],y:v[1],expected:v[2]}).collect::<Vec<_>>();run_arithmetic_task(text,&rows,workspace).loss==Some(0.)},
            Environment::Listener=>false, // requires genuine separate listener verification, never assume
        };
        if success{Some(text.clone())}else{None}
    }
    fn eligible_explanation(&self,verified_example:Option<&str>)->Option<&VerifiedExplanation>{
        verified_example?;
        self.verified_explanation.as_ref().filter(|e|!e.source.trim().is_empty()&&!e.text.trim().is_empty()&&!e.verification.trim().is_empty())
    }
    /// Publish an independently sourced teaching explanation after the actual
    /// result is durably recorded. It is not a predicted physical consequence,
    /// nor a demonstration target; the same eye must choose what to acquire.
    /// Verification text records external provenance, not a proof by this harness.
    fn publish_external_explanation(&self,session:&mut Session,verified_example:Option<&str>,time:f64,record:&mut fs::File,context:Option<&str>,task:Option<usize>)->Result<Option<u64>,String>{
        if let Some(e)=self.eligible_explanation(verified_example){
            let source=session.publish_available(&RawSource::text(&e.text),time,None)?;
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
            Environment::Listener=>{
                println!("实际表达: {:?}",attempt.text);
                println!("实际听者反馈（JSON一行：loss 为0..1或null，reply为实际回应）:");
                let mut l=String::new();io::stdin().read_line(&mut l).map_err(|e|e.to_string())?;
                #[derive(Deserialize)]struct Reply{loss:Option<f64>,reply:String}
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
    let start=session.events().len();let offset=session.clocks.output_pairs;
    let mut time=session.clocks.external;
    session.begin_task(time)?;
    let task_source=session.publish_available(&RawSource::text(presentation),time,None)?;
    let mut text=String::new();let mut valid=true;let mut interrupted=false;let mut action=None;let mut ended=false;
    for _ in 0..max_dispatch{
        session.tick(time,5.,2,0.1,sample)?;
        if let Some(id)=session.terminal_action(){action=Some(id);ended=true;break}
        if let Some(packet)=session.poll_output(24,time)?{
            let n=packet.carrier.size()[0] as usize;time+=n as f64/24.;
            if let (Some(id),Some(ready))=(session.look_pending(),session.look_ready_at()){if ready<=time {session.complete_observation(id,ready.max(session.clocks.external),sample)?;}}
            let r=session.ack_output(packet.ticket,n,time,sample)?;
            action=Some(r.action);text.push_str(&r.text);
            if r.valid==Some(false){valid=false;}
            if r.state_fault.is_some(){interrupted=true}
            if let Some(id)=session.terminal_action(){action=Some(id);ended=true;break}
        }else{
            // Temporary silence is an actual event, never a task completion.
            // Let the next available external event occur; the brain may have
            // outstanding perceiving or independent internal work.
            if let Some(t)=session.look_ready_at(){time=time.max(t)}
            else{time+=0.05;}
        }
    }
    if !ended{
        interrupted=true;
        session.interrupt_stream(time,"actual task resource exhausted")?;
    }
    let first_event=session.events().get(start).map(|e|e.seq).unwrap_or(0);
    Ok(ActualAttempt{task_source,action,text,valid,interrupted,output_pairs:session.clocks.output_pairs-offset,first_event})
}
/// Single real task pre-feedback transaction. The first performance is
/// physically written before the environment exposes any expected results.
pub fn receive_task_result(session:&mut Session,task:&RealTask,workspace:&Path,record:&mut fs::File,sample:bool,max_dispatch:usize)->Result<(ActualAttempt,Option<usize>),String>{
    let previous=session.actual_action_ids();let before_events=session.events().len();
    let attempt=attempt_task(session,&task.presentation,sample,max_dispatch)?;
    let row=json!({"event":"actual_attempt_before_feedback","first_event":attempt.first_event,"action":attempt.action,"presentation":task.presentation,"text":attempt.text,"transport_valid":attempt.valid,"interrupted":attempt.interrupted,"output_pairs":attempt.output_pairs});
    writeln!(record,"{}",row).map_err(|e|e.to_string())?;
    for event in &session.events()[before_events..]{writeln!(record,"{}",json!({"event":"actual_runtime_event","record":event})).map_err(|e|e.to_string())?;}
    let after_attempt_events=session.events().len();
    record.flush().map_err(|e|e.to_string())?;record.sync_data().map_err(|e|e.to_string())?;
    let (loss,feedback)=task.external_result(&attempt,workspace)?;
    let time=session.clocks.external;
    let outcome=if let (Some(action),Some(l))=(attempt.action,loss){
        let index=session.record_task_outcome(action,l,time)?;
        if session.wire_open()||session.pending_action().is_some(){session.interrupt_stream(time,"actual external task ended; unsent proposal withdrawn")?;}
        let ids=session.actual_action_ids().into_iter().filter(|i|!previous.contains(i)).collect::<Vec<_>>();
        session.finish_task(index,&ids,time)?;
        Some(index)
    }else{
        if session.wire_open()||session.pending_action().is_some(){session.interrupt_stream(time,"unscored external task ended")?;}
        let ids=session.actual_action_ids().into_iter().filter(|i|!previous.contains(i)).collect::<Vec<_>>();
        session.finish_unscored_task(&ids,time)?;
        None
    };
    if let Some(action)=attempt.action {session.arrive_feedback(action,&RawSource::text(&feedback),time)?;}
    else{session.publish_available(&RawSource::text(&feedback),time,None)?;}
    let verified_example=task.verified_demonstration(workspace);
    if let (Some(action),Some(example))=(attempt.action,verified_example.as_deref()){
        let result=session.publish_demonstration(action,attempt.task_source,&RawSource::text(&example),time);
        writeln!(record,"{}",json!({"event":"actual_demonstrated_expression","actual_verified_example":example,"source_id":result.as_ref().ok(),"unavailable_reason":result.as_ref().err()})).map_err(|e|e.to_string())?;
    }
    writeln!(record,"{}",json!({"event":"actual_feedback","action":attempt.action,"loss":loss,"actual_feedback":feedback})).map_err(|e|e.to_string())?;
    record.flush().map_err(|e|e.to_string())?;
    record.sync_data().map_err(|e|e.to_string())?;
    task.publish_external_explanation(session,verified_example.as_deref(),time,record,None,None)?;
    // New real feedback remains available. During the external inter-task
    // interval the same eye can acquire, re-read, think, or defer. The device
    // capacity is only a resource limit; a chosen wait yields to external input.
    for _ in 0..max_dispatch{
        if let (Some(id),Some(t))=(session.look_pending(),session.look_ready_at()){
            let _=session.complete_observation(id,t.max(session.clocks.external),sample)?;
        }else if session.choose_observation(session.clocks.external,sample)?.is_none(){break}
    }
    for event in &session.events()[after_attempt_events..]{writeln!(record,"{}",json!({"event":"actual_runtime_event","record":event})).map_err(|e|e.to_string())?;}
    record.flush().map_err(|e|e.to_string())?;
    Ok((attempt,outcome))
}
/// One actual independent task per active physical context; every context's
/// state is retained. There is one parameter storage and one optimizer.
pub fn execute_continuous_tasks(mut cp:Checkpoint,tasks:Vec<RealTask>,workspace:&Path,record_path:&Path,dispatch:usize)->Result<Checkpoint,String>{
    if tasks.is_empty(){return Err("no new actual tasks".into())}
    let residual=cp.manifest.legacy_geometry.residual_transport_strength;
    let params=std::mem::take(&mut cp.parameters);
    let geometry=cp.optimizer.native_geometry_version;
    let shared=||Model::new_at(params.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),residual,geometry);
    let main=match cp.runtime.take(){Some(state)=>Session::restore(shared()?,state)?,None=>Session::new(shared()?,cp.initial.shallow_clone(),None)?};
    let base_h=main.working().detach().copy();let base_s=main.persistent().detach().copy();let epoch=main.epoch();
    let gpu=matches!(base_h.device(),tch::Device::Cuda(_));
    let width=std::env::var("UNDEFINED_BATCH_SIZE").ok().and_then(|x|x.parse::<usize>().ok()).unwrap_or(if gpu{16}else{1}).clamp(1,128).min(tasks.len());
    let mut rows=vec![main];let mut names=vec!["main".to_string()];
    for (id,state) in std::mem::take(&mut cp.contexts){rows.push(Session::restore(shared()?,state)?);names.push(id);}
    while rows.len()<width{
        let id=format!("independent-{:04}",rows.len());if names.contains(&id){return Err("context id collision".into())}
        rows.push(Session::new_independent(shared()?,base_h.copy(),Some(base_s.copy()),epoch)?);names.push(id);
    }
    let mut file=fs::OpenOptions::new().create_new(true).write(true).open(record_path).map_err(|e|e.to_string())?;
    let mut at=0usize;let mut round=0usize;
    while at<tasks.len(){
        // Use real independent tasks; a causal multi-turn task remains in its
        // own context. No duplicated question or averaged internal state.
        let k=width.min(tasks.len()-at);let total=rows.len();
        let mut assigned=vec![None;total];
        for i in 0..k{assigned[(round*width+i)%total]=Some(at+i);}
        let mut times=rows.iter().map(|r|r.clocks.external).collect::<Vec<_>>();
        let mut active=assigned.iter().map(Option::is_some).collect::<Vec<_>>();
        let mut attempts:Vec<Option<ActualAttempt>>=(0..total).map(|_|None).collect();
        let mut starts=vec![0usize;total];let mut offsets=vec![0u64;total];let mut previous=vec![Vec::<u64>::new();total];
        for i in 0..total{if let Some(t)=assigned[i]{
            let s=&mut rows[i];starts[i]=s.events().len();offsets[i]=s.clocks.output_pairs;previous[i]=s.actual_action_ids();
            s.begin_task(times[i])?;let source=s.publish_available(&RawSource::text(&tasks[t].presentation),times[i],None)?;
            attempts[i]=Some(ActualAttempt{task_source:source,action:None,text:String::new(),valid:true,interrupted:false,output_pairs:0,first_event:s.events().get(starts[i]).map(|e|e.seq).unwrap_or(0)});
        }}
        for _ in 0..dispatch{
            if !active.iter().any(|&v|v){break}
            let (thought,intent)=Session::tick_batch_active(&mut rows,&times,&active,5.,2,0.1,true)?;
            writeln!(file,"{}",json!({"event":"actual_shared_ready_batch","active_contexts":active.iter().filter(|&&v|v).count(),"native_thought_width":thought,"native_intent_width":intent,"device":format!("{:?}",base_h.device())})).map_err(|e|e.to_string())?;
            // Physically ready eye events across independent contexts share
            // GPU work before each context's own later ACK. No clocks or
            // outcomes are averaged, and the wire remains immutable in flight.
            let mut due=Vec::new();let mut acks=Vec::new();
            for i in 0..total{if !active[i]{continue}let s=&mut rows[i];let a=attempts[i].as_mut().unwrap();
                if let Some(id)=s.terminal_action(){a.action=Some(id);active[i]=false;continue}
                if let Some(packet)=s.poll_output(24,times[i])?{
                    let n=packet.carrier.size()[0] as usize;times[i]+=n as f64/24.;
                    if let (Some(id),Some(ready))=(s.look_pending(),s.look_ready_at()){if ready<=times[i]{due.push((i,id,ready.max(s.clocks.external)));}}
                    acks.push((i,packet.ticket,n));
                }else if let Some(t)=s.look_ready_at(){times[i]=times[i].max(t)}else{times[i]+=0.05;}
            }
            if !due.is_empty(){Session::complete_observations_batch(&mut rows,&due,true)?;}
            for (i,ticket,n) in acks{let s=&mut rows[i];let a=attempts[i].as_mut().unwrap();
                let r=s.ack_output(ticket,n,times[i],true)?;a.action=Some(r.action);a.text.push_str(&r.text);
                if r.valid==Some(false){a.valid=false}if r.state_fault.is_some(){a.interrupted=true;}
                if let Some(id)=s.terminal_action(){a.action=Some(id);active[i]=false;}
            }
        }
        // First durably record every genuine attempt before revealing any
        // external feedback of this shared parameter window.
        let mut post=vec![0usize;total];
        for i in 0..total{if let Some(t)=assigned[i]{
            let s=&mut rows[i];let a=attempts[i].as_mut().unwrap();
            if active[i]{a.interrupted=true;s.interrupt_stream(times[i],"actual task resource exhausted")?;active[i]=false;}
            a.output_pairs=s.clocks.output_pairs-offsets[i];
            writeln!(file,"{}",json!({"event":"actual_attempt_before_feedback","context":names[i],"task":t,"first_event":a.first_event,"action":a.action,"presentation":tasks[t].presentation,"text":a.text,"transport_valid":a.valid,"interrupted":a.interrupted,"output_pairs":a.output_pairs})).map_err(|e|e.to_string())?;
            for event in &s.events()[starts[i]..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","context":names[i],"record":event})).map_err(|e|e.to_string())?;}post[i]=s.events().len();
        }}
        file.flush().map_err(|e|e.to_string())?;file.sync_data().map_err(|e|e.to_string())?;
        let mut receipts=vec![Vec::<usize>::new();total];let mut coverage_sources=vec![[None;4];total];
        for i in 0..total{if let Some(t)=assigned[i]{
            let s=&mut rows[i];let a=attempts[i].as_ref().unwrap();let task=&tasks[t];
            let (loss,feedback)=task.external_result(a,workspace)?;let time=s.clocks.external;
            if s.wire_open()||s.pending_action().is_some(){s.interrupt_stream(time,"actual external task ended")?;}
            let ids=s.actual_action_ids().into_iter().filter(|id|!previous[i].contains(id)).collect::<Vec<_>>();
            if let (Some(action),Some(l))=(a.action,loss){let index=s.record_task_outcome(action,l,time)?;s.finish_task(index,&ids,time)?;receipts[i].push(index);}
            else{s.finish_unscored_task(&ids,time)?;}
            let feedback_id=if let Some(action)=a.action{s.arrive_feedback(action,&RawSource::text(&feedback),time)?}else{s.publish_available(&RawSource::text(&feedback),time,None)?};
            let mut demo_id=None;
            let verified_example=task.verified_demonstration(workspace);
            if let (Some(action),Some(example))=(a.action,verified_example.as_deref()){
                let r=s.publish_demonstration(action,a.task_source,&RawSource::text(&example),time);demo_id=r.as_ref().ok().copied();
                writeln!(file,"{}",json!({"event":"actual_demonstrated_expression","context":names[i],"task":t,"actual_verified_example":example,"source_id":r.as_ref().ok(),"unavailable_reason":r.as_ref().err()})).map_err(|e|e.to_string())?;
            }
            writeln!(file,"{}",json!({"event":"actual_feedback","context":names[i],"task":t,"action":a.action,"loss":loss,"actual_feedback":feedback})).map_err(|e|e.to_string())?;
            file.flush().map_err(|e|e.to_string())?;file.sync_data().map_err(|e|e.to_string())?;
            let explanation_id=task.publish_external_explanation(s,verified_example.as_deref(),time,&mut file,Some(names[i].as_str()),Some(t))?;
            coverage_sources[i]=[Some(a.task_source),Some(feedback_id),demo_id,explanation_id];
        }}
        // All genuine responses have already been durably recorded. Each
        // context now advances through the same autonomous post-feedback
        // observation budget independently; group only its actually due reads.
        let mut feedback_active=assigned.iter().map(Option::is_some).collect::<Vec<_>>();
        let mut after=post;
        for _ in 0..dispatch{
            if !feedback_active.iter().any(|&x|x){break}
            let mut due=Vec::new();let mut failure=None;
            for i in 0..total{if !feedback_active[i]{continue}let s=&mut rows[i];
                if let (Some(id),Some(t))=(s.look_pending(),s.look_ready_at()){due.push((i,id,t.max(s.clocks.external)));}
                else{match s.choose_observation(s.clocks.external,true){Ok(Some(_))=>{},Ok(None)=>feedback_active[i]=false,Err(e)=>{failure=Some(e);break}}}
            }
            if failure.is_none()&&!due.is_empty(){if let Err(e)=Session::complete_observations_batch(&mut rows,&due,true){failure=Some(e);}}
            for i in 0..total{if assigned[i].is_none(){continue}let s=&rows[i];for event in &s.events()[after[i]..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","context":names[i],"record":event})).map_err(|e|e.to_string())?;}after[i]=s.events().len();}
            file.flush().map_err(|e|e.to_string())?;
            if let Some(e)=failure{file.sync_data().map_err(|e|e.to_string())?;return Err(e)}
        }
        file.flush().map_err(|e|e.to_string())?;
        // Coverage is evidence/accounting, never a policy reward: a real
        // published source may be unread, and an observed source may still
        // lack causal alignment to any earlier behavior.
        for i in 0..total{if let Some(t)=assigned[i]{let s=&rows[i];let a=attempts[i].as_ref().unwrap();let ev=&s.events()[starts[i]..];
            let first_proposal=ev.iter().find(|e|matches!(&e.kind,EventKind::Proposed{..})).map(|e|e.seq);
            let final_proposal=ev.iter().find(|e|matches!(&e.kind,EventKind::Proposed{action,..} if Some(*action)==a.action)).map(|e|e.seq);
            let mut sources=Vec::new();for (label,id) in ["task","feedback","demonstration","explanation"].iter().zip(coverage_sources[i]){if let Some(id)=id{
                let pairs=ev.iter().find_map(|e|match &e.kind{EventKind::Available{source,pairs,..} if *source==id=>Some(*pairs),_=>None});
                let mut unique=std::collections::BTreeSet::new();let mut before_first=std::collections::BTreeSet::new();let mut before_final=std::collections::BTreeSet::new();let mut measured=0usize;
                for e in ev{if let EventKind::Measured{source,global_pairs,..}=&e.kind{if *source==id{measured+=1;unique.extend(global_pairs.iter().copied());if first_proposal.is_some_and(|p|e.seq<p){before_first.extend(global_pairs.iter().copied());}if final_proposal.is_some_and(|p|e.seq<p){before_final.extend(global_pairs.iter().copied());}}}}
                let legacy_aligned=ev.iter().any(|e|matches!(&e.kind,EventKind::DemonstrationAvailable{source,aligned_for_learning:true,..} if *source==id));
                let teacher_new=ev.iter().filter_map(|e|match &e.kind{EventKind::AcquiredTeacherMeasured{source,novel_pairs,..} if *source==id=>Some(*novel_pairs),_=>None}).sum::<usize>();
                sources.push(json!({"kind":label,"source":id,"published_pairs":pairs,"unique_observed_pairs":unique.len(),"actual_measurements":measured,"before_first_proposal_pairs":before_first.len(),"before_final_proposal_pairs":before_final.len(),"legacy_demo_behavior_aligned":legacy_aligned,"post_feedback_new_teacher_pairs":teacher_new}));
            }}let actual_credit=receipts[i].iter().map(|ix|s.outcomes()[*ix].credit_receipts.len()).sum::<usize>();
            writeln!(file,"{}",json!({"event":"actual_feedback_coverage","context":names[i],"task":t,"sources":sources,"actual_outcome_receipts":receipts[i].len(),"causal_credit_receipts":actual_credit,"independent_information_events":ev.iter().filter(|e|matches!(&e.kind,EventKind::IndependentInformationCredit{..})).count()})).map_err(|e|e.to_string())?;
        }}
        file.flush().map_err(|e|e.to_string())?;
        let update_starts=rows.iter().map(|s|s.events().len()).collect::<Vec<_>>();
        if receipts.iter().any(|v|!v.is_empty())||rows.iter().any(Session::has_unlearned_measurements){
            match Session::learn_contexts(&mut rows,&mut cp.optimizer,&receipts){
                Ok(r)=>{
                    let before=r.verified_before.iter().map(|v|json!({"name":v.name,"value":v.value})).collect::<Vec<_>>();
                    let after=r.verified_after.iter().map(|v|json!({"name":v.name,"value":v.value})).collect::<Vec<_>>();
                    writeln!(file,"{}",json!({"event":"actual_learning_transaction","context_ids":names,"actual_outcomes":receipts,"accepted":r.accepted,"reason":r.reason,"optimizer_steps":cp.optimizer.steps,"slopes":r.slopes,"gradient_norms":r.gradient_norms,"scale":r.actual_scale,"accepted_update_norm":r.accepted_update_norm,"objective_names":r.objective_names,"objective_values":r.objective_values,"objectives_before":before,"objectives_after":after})).map_err(|e|e.to_string())?;
                }
                Err(e) if e.contains("no matching real")||e.contains("no valid scalar real outcome groups")=>{writeln!(file,"{}",json!({"event":"actual_learning_skipped","reason":e})).map_err(|e|e.to_string())?;}
                Err(e)=>return Err(e),
            }
        }
        for i in 0..rows.len(){for event in &rows[i].events()[update_starts[i]..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","context":names[i],"record":event})).map_err(|e|e.to_string())?;}}
        file.flush().map_err(|e|e.to_string())?;at+=k;round+=1;
    }
    // Real external session boundary: separate causal transcripts, not a
    // concatenation or mean H. Shared parameters retained exactly once.
    for (i,s) in rows.iter_mut().enumerate(){
        let time=s.clocks.external;let start=s.events().len();
        if s.look_pending().is_some(){s.cancel_observation(time,"external context environment closed")?;}
        if s.wire_open()||s.pending_action().is_some(){s.interrupt_stream(time,"external context environment closed")?;}
        for source in s.available(){s.retire_source(source.id,time)?;}
        for event in &s.events()[start..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","context":names[i],"record":event})).map_err(|e|e.to_string())?;}
        let state=s.export_quiescent()?;
        if i==0{cp.runtime=Some(state)}else{cp.contexts.insert(names[i].clone(),state);}
        writeln!(file,"{}",json!({"event":"actual_environment_closed","context":names[i],"clocks":s.clocks,"optimizer_steps":cp.optimizer.steps})).map_err(|e|e.to_string())?;
    }
    file.flush().map_err(|e|e.to_string())?;file.sync_data().map_err(|e|e.to_string())?;
    cp.parameters=std::mem::take(&mut rows[0].model.parameters);Ok(cp)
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