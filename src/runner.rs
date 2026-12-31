//! Prequential environment harness. One Session across mixed real tasks,
//! never a split language/math/code model. Teacher data stay outside H.
use std::{fs,io::{self,Write},path::Path};
use serde::Deserialize;
use serde_json::json;
use crate::{checkpoint::{Checkpoint},field::Model,physical::RawSource,runtime::Session,education::{RustCase,run_arithmetic_task}};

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
        let index=session.record_outcome(action,l,time)?;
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
    if let (Some(action),Some(example))=(attempt.action,task.verified_demonstration(workspace)){
        let result=session.publish_demonstration(action,attempt.task_source,&RawSource::text(&example),time);
        writeln!(record,"{}",json!({"event":"actual_demonstrated_expression","actual_verified_example":example,"source_id":result.as_ref().ok(),"unavailable_reason":result.as_ref().err()})).map_err(|e|e.to_string())?;
    }
    writeln!(record,"{}",json!({"event":"actual_feedback","action":attempt.action,"loss":loss,"actual_feedback":feedback})).map_err(|e|e.to_string())?;
    record.flush().map_err(|e|e.to_string())?;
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
    // Several genuinely different prequential experiences can share one
    // finite optimizer transaction. Every attempt is recorded before its own
    // evidence; no separate exam phase or replayed answer determines scores.
    let mut pending=Vec::new();
    for (position,task) in tasks.iter().enumerate(){
        let (_attempt,outcome)=receive_task_result(&mut session,task,workspace,&mut file,true,dispatch)?;
        if let Some(i)=outcome{pending.push(i);}
        // This is a resource group for actual receipts, not a teaching stage.
        if ((position+1)%4==0||position+1==tasks.len())&&(!pending.is_empty()||session.has_unlearned_measurements()){
            let start=session.events().len();let learned=match session.learn_actual(&mut cp.optimizer,&pending){
                Ok(report)=>report,
                Err(e) if e=="no matching real current-epoch prediction/decision/measurement objectives"=>{
                    // An actual interruption or unknown consequence need not
                    // imply a learning signal. Do not invent an outcome.
                    writeln!(file,"{}",json!({"event":"actual_learning_skipped","actual_outcomes":pending,"reason":e})).map_err(|e|e.to_string())?;
                    file.flush().map_err(|e|e.to_string())?;pending.clear();continue
                }
                Err(e)=>return Err(e),
            };
            let before=learned.verified_before.iter().map(|x|json!({"name":x.name,"value":x.value})).collect::<Vec<_>>();
            let after=learned.verified_after.iter().map(|x|json!({"name":x.name,"value":x.value})).collect::<Vec<_>>();
            writeln!(file,"{}",json!({"event":"actual_learning_transaction","actual_outcomes":pending,"accepted":learned.accepted,"reason":learned.reason,"optimizer_steps":cp.optimizer.steps,"slopes":learned.slopes,"gradient_norms":learned.gradient_norms,"scale":learned.actual_scale,"accepted_update_norm":learned.accepted_update_norm,"objective_names":learned.objective_names,"objective_values":learned.objective_values,"objectives_before":before,"objectives_after":after})).map_err(|e|e.to_string())?;
            for event in &session.events()[start..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","record":event})).map_err(|e|e.to_string())?;}
            file.flush().map_err(|e|e.to_string())?;pending.clear();
        }
    }
    // The finite external task session explicitly closes its device sources,
    // not a model rule: while a real source is available above, it is retained
    // and can be revisited at any time. Do not invent completion/score.
    let time=session.clocks.external;let closing_events=session.events().len();
    if session.look_pending().is_some(){session.cancel_observation(time,"external task environment closed")?;}
    if session.wire_open()||session.pending_action().is_some(){session.interrupt_stream(time,"external task environment closed")?;}
    for source in session.available(){session.retire_source(source.id,time)?;}
    for event in &session.events()[closing_events..]{writeln!(file,"{}",json!({"event":"actual_runtime_event","record":event})).map_err(|e|e.to_string())?;}
    writeln!(file,"{}",json!({"event":"actual_environment_closed","clocks":session.clocks,"optimizer_steps":cp.optimizer.steps})).map_err(|e|e.to_string())?;
    file.flush().map_err(|e|e.to_string())?;file.sync_data().map_err(|e|e.to_string())?;
    cp.runtime=Some(session.export_quiescent()?);
    cp.parameters=std::mem::take(&mut session.model.parameters);
    Ok(cp)
}
pub fn load_tasks(path:&Path)->Result<Vec<RealTask>,String>{
    serde_json::from_str::<Vec<RealTask>>(&fs::read_to_string(path).map_err(|e|e.to_string())?).map_err(|e|e.to_string())
}
