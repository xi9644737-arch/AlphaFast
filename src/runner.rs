//! Prequential environment harness. One Session across mixed real tasks,
//! never a split language/math/code model. Teacher data stay outside H.
use std::{fs,io::{self,Write},path::Path};
use serde::Deserialize;
use serde_json::json;
use crate::{checkpoint::{Checkpoint},field::Model,physical::RawSource,runtime::{Session,EventKind},education::{RustCase,run_arithmetic_task}};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RealTask{pub presentation:String,pub environment:Environment,#[serde(default)]pub demonstrated_expression:Option<String>}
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
                Ok((loss,outcome.feedback))
            },
            Environment::Numerical{expected,tolerance}=>{
                if !expected.is_finite()||!tolerance.is_finite()||*tolerance<0.{return Err("invalid real numerical environment tolerance".into())}
                let actual=attempt.text.trim().parse::<f64>().ok().filter(|v|v.is_finite());
                let success=actual.map(|x|(x-expected).abs()<=*tolerance).unwrap_or(false);
                Ok((Some(if success{0.}else{1.}),format!("实际回答 {:?}；实际核验目标 {expected}；符合目标: {success}",actual)))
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
    let task_source=session.publish_available(&RawSource::text(presentation),time,None)?;
    let mut text=String::new();let mut valid=true;let mut interrupted=false;let mut action=None;let mut ended=false;
    for _ in 0..max_dispatch{
        session.tick(time,5.,2,0.1,sample)?;
        if let Some(packet)=session.poll_output(24,time)?{
            let n=packet.carrier.size()[0] as usize;time+=n as f64/24.;
            let r=session.ack_output(packet.ticket,n,time,sample)?;
            action=Some(r.action);text.push_str(&r.text);
            if r.valid==Some(false){valid=false;}
            if r.state_fault.is_some(){interrupted=true}
            if r.stream_end{ended=true;break}
        }else{
            if let Some(t)=session.look_ready_at(){time=time.max(t)}
            else{time+=0.05;}
            if let Some(id)=session.events()[start..].iter().rev().find_map(|e|if let EventKind::NoIntervention{action}=e.kind{Some(action)}else{None}){
                if session.committed_action().is_none()&&session.pending_action().is_none(){action=Some(id);ended=true;break}
            }
        }
    }
    if !ended{
        interrupted=true;
        if session.wire_open()||session.pending_action().is_some(){session.interrupt_stream(time,"actual task resource exhausted")?;}
    }
    let first_event=session.events().get(start).map(|e|e.seq).unwrap_or(0);
    Ok(ActualAttempt{task_source,action,text,valid,interrupted,output_pairs:session.clocks.output_pairs-offset,first_event})
}
/// Single real task pre-feedback transaction. The first performance is
/// physically written before the environment exposes any expected results.
pub fn receive_task_result(session:&mut Session,task:&RealTask,workspace:&Path,record:&mut fs::File,sample:bool,max_dispatch:usize)->Result<(ActualAttempt,Option<usize>),String>{
    let previous=session.actual_action_ids();
    let attempt=attempt_task(session,&task.presentation,sample,max_dispatch)?;
    let row=json!({"event":"actual_attempt_before_feedback","first_event":attempt.first_event,"action":attempt.action,"presentation":task.presentation,"text":attempt.text,"transport_valid":attempt.valid,"interrupted":attempt.interrupted,"output_pairs":attempt.output_pairs});
    writeln!(record,"{}",row).map_err(|e|e.to_string())?;record.flush().map_err(|e|e.to_string())?;record.sync_data().map_err(|e|e.to_string())?;
    let (loss,feedback)=task.external_result(&attempt,workspace)?;
    let time=session.clocks.external;
    let outcome=if let (Some(action),Some(l))=(attempt.action,loss){
        let index=session.record_outcome(action,l,time)?;
        if session.wire_open()||session.pending_action().is_some(){session.interrupt_stream(time,"actual external task ended; unsent proposal withdrawn")?;}
        let ids=session.actual_action_ids().into_iter().filter(|i|!previous.contains(i)).collect::<Vec<_>>();
        session.finish_task(index,&ids,time)?;
        Some(index)
    }else{None};
    if let Some(action)=attempt.action {session.arrive_feedback(action,&RawSource::text(&feedback),time)?;}
    else{session.publish_available(&RawSource::text(&feedback),time,None)?;}
    if let (Some(action),Some(example))=(attempt.action,task.verified_demonstration(workspace)){
        let result=session.publish_demonstration(action,attempt.task_source,&RawSource::text(&example),time);
        writeln!(record,"{}",json!({"event":"actual_demonstrated_expression","actual_verified_example":example,"source_id":result.as_ref().ok(),"unavailable_reason":result.as_ref().err()})).map_err(|e|e.to_string())?;
    }
    writeln!(record,"{}",json!({"event":"actual_feedback","action":attempt.action,"loss":loss,"actual_feedback":feedback})).map_err(|e|e.to_string())?;
    record.flush().map_err(|e|e.to_string())?;
    // Actual feedback arrival supplies a fresh physical opportunity, not a
    // teacher-specified address. Finish a genuinely outstanding sensor
    // operation at its due real time, then let the same active eye choose
    // whether/where/how to obtain actual information before credit commit.
    if let (Some(id),Some(t))=(session.look_pending(),session.look_ready_at()){
        let _=session.complete_observation(id,t.max(session.clocks.external),sample)?;
    }
    let _=session.choose_observation(session.clocks.external,sample)?;
    if let (Some(id),Some(t))=(session.look_pending(),session.look_ready_at()){
        let _=session.complete_observation(id,t.max(session.clocks.external),sample)?;
    }
    Ok((attempt,outcome))
}
/// Explicit continuous mixed-task invocation. Never run during mechanism
/// acceptance. Only one real Session and optimizer are used throughout;
/// feedback sources remain available to subsequent actual observation.
pub fn execute_continuous_tasks(mut cp:Checkpoint,tasks:Vec<RealTask>,workspace:&Path,record_path:&Path,dispatch:usize)->Result<Checkpoint,String>{
    if tasks.is_empty(){return Err("no new actual tasks".into())}
    let residual=cp.manifest.legacy_geometry.residual_transport_strength;
    let parameters=std::mem::take(&mut cp.parameters);
    let model=Model::new(parameters,residual)?;
    let mut session=match cp.runtime.take(){Some(state)=>Session::restore(model,state)?,None=>Session::new(model,cp.initial.shallow_clone(),None)?};
    let mut file=fs::OpenOptions::new().create_new(true).write(true).open(record_path).map_err(|e|e.to_string())?;
    for task in &tasks{
        let (_attempt,outcome)=receive_task_result(&mut session,task,workspace,&mut file,true,dispatch)?;
        if let Some(i)=outcome{
            let learned=session.learn_actual(&mut cp.optimizer,&[i])?;
            writeln!(file,"{}",json!({"event":"actual_learning_transaction","accepted":learned.accepted,"reason":learned.reason,"optimizer_steps":cp.optimizer.steps,"slopes":learned.slopes})).map_err(|e|e.to_string())?;
            file.flush().map_err(|e|e.to_string())?;
        }
    }
    // The finite external task session explicitly closes its device sources,
    // not a model rule: while a real source is available above, it is retained
    // and can be revisited at any time. Do not invent completion/score.
    let time=session.clocks.external;
    if session.look_pending().is_some(){session.cancel_observation(time,"external task environment closed")?;}
    if session.wire_open()||session.pending_action().is_some(){session.interrupt_stream(time,"external task environment closed")?;}
    for source in session.available(){session.retire_source(source.id,time)?;}
    cp.runtime=Some(session.export_quiescent()?);
    cp.parameters=std::mem::take(&mut session.model.parameters);
    Ok(cp)
}
pub fn load_tasks(path:&Path)->Result<Vec<RealTask>,String>{
    serde_json::from_str::<Vec<RealTask>>(&fs::read_to_string(path).map_err(|e|e.to_string())?).map_err(|e|e.to_string())
}
