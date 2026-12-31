#![recursion_limit = "256"]
//! Sole current Undefined runtime. No Python process executes the model.
mod checkpoint;
mod physical;
mod physical_cache;
mod field;
mod learn;
mod motor_cv;
mod runtime;
mod service;
mod education;
mod runner;
mod device;
use std::path::Path;
use tch::Device;
use device::selected_device;
use checkpoint::{load_checkpoint,load_active_checkpoint};
use field::Model;
use physical::RawSource;
use runtime::Session;

/// One explicit geometry migration for the current learning path. The old
/// 480 tensor positions and actual event history stay intact; only h0 is
/// appended from archived prior relation coefficients. No filesystem write.
fn migrate_query_history(cp:&mut checkpoint::Checkpoint)->Result<String,String>{
    let old=cp.optimizer.native_geometry_version;
    let calibration=if old<10{Some(learn::migrate_native_v10(&mut cp.parameters,&mut cp.optimizer)?)}else{None};
    let audit=if old<=11{Some(learn::migrate_native_v11(&mut cp.parameters,&mut cp.optimizer)?)}else{None};
    if old<11{
        let model=Model::new_at(cp.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),cp.manifest.legacy_geometry.residual_transport_strength,11)?;
        cp.initial=model.extend_state(&cp.initial)?.detach();
        if let Some(q)=cp.runtime.as_mut(){q.working=model.extend_state(&q.working)?.detach();q.persistent=model.extend_state(&q.persistent)?.detach();}
        for q in cp.contexts.values_mut(){q.working=model.extend_state(&q.working)?.detach();q.persistent=model.extend_state(&q.persistent)?.detach();}
    }
    Ok(format!("v11 migration calibration={calibration:?} query={audit:?}"))
}
fn migrate_information(cp:&mut checkpoint::Checkpoint)->Result<String,String>{
    let history=if cp.optimizer.native_geometry_version<12{Some(migrate_query_history(cp)?)}else{None};
    let info=learn::migrate_native_v12(&mut cp.parameters,&mut cp.optimizer)?;Ok(format!("v12 {history:?} information={info:?}"))
}
fn migrate_current(cp:&mut checkpoint::Checkpoint)->Result<String,String>{
    let old=cp.optimizer.native_geometry_version;
    if old<12{return Err("select explicit saved v12 information parent before wide migration".into())}
    let audit=learn::migrate_native_v13(&mut cp.parameters,&mut cp.optimizer)?;
    if old==12{
        let model=Model::new_at(cp.parameters.iter().map(|(k,v)|(k.clone(),v.shallow_clone())).collect(),cp.manifest.legacy_geometry.residual_transport_strength,13)?;
        cp.initial=model.extend_state(&cp.initial)?.detach();
        if let Some(q)=cp.runtime.as_mut(){q.working=model.extend_state(&q.working)?.detach();q.persistent=model.extend_state(&q.persistent)?.detach();}
        for q in cp.contexts.values_mut(){q.working=model.extend_state(&q.working)?.detach();q.persistent=model.extend_state(&q.persistent)?.detach();}
    }
    Ok(format!("v13 explicit capacity migration {audit:?}"))
}
fn load(path:&Path,explicit:bool)->Result<Session,String>{
    let device=selected_device()?;
    let mut ck=if explicit{load_checkpoint(path,device)}else{load_active_checkpoint(path,device)}.map_err(|e|e.to_string())?;
    if !explicit&&!matches!(ck.optimizer.native_geometry_version,18|19){return Err("active runtime requires actual closed V18/V19 generation".into())}
    let migration=if ck.optimizer.native_geometry_version==19||(!explicit&&ck.optimizer.native_geometry_version==18){format!("{:?}",learn::migrate_native_v19(&mut ck.parameters,&mut ck.optimizer)?)}else if ck.optimizer.native_geometry_version==18{format!("{:?}",learn::migrate_native_v18(&mut ck.parameters,&mut ck.optimizer)?)}else if ck.optimizer.native_geometry_version==17||(!explicit&&ck.optimizer.native_geometry_version==16){format!("{:?}",learn::migrate_native_v17(&mut ck.parameters,&mut ck.optimizer)?)}else if ck.optimizer.native_geometry_version==16{
        format!("{:?}",learn::migrate_native_v16(&mut ck.parameters,&mut ck.optimizer)?)
    }else if ck.optimizer.native_geometry_version==15{
        return Err("archived v15 candidate is not an active or frozen runtime entry".into())
    }else if ck.optimizer.native_geometry_version==14{format!("{:?}",learn::migrate_native_v14(&mut ck.parameters,&mut ck.optimizer)?)}else if ck.optimizer.native_geometry_version==13{format!("{:?}",learn::migrate_native_v13(&mut ck.parameters,&mut ck.optimizer)?)}else if ck.optimizer.native_geometry_version==12{format!("{:?}",learn::migrate_native_v12(&mut ck.parameters,&mut ck.optimizer)?)}else if ck.optimizer.native_geometry_version==11{format!("{:?}",learn::migrate_native_v11(&mut ck.parameters,&mut ck.optimizer)?)}else if ck.optimizer.native_geometry_version==10{format!("{:?}",learn::migrate_native_v10(&mut ck.parameters,&mut ck.optimizer)?)}else{format!("{:?}",learn::migrate_native_v9(&mut ck.parameters,&mut ck.optimizer)?)};
    println!("native device={device:?} migration={migration:?}");
    let residual=ck.manifest.legacy_geometry.residual_transport_strength;
    let model=Model::new_at(ck.parameters,residual,ck.optimizer.native_geometry_version)?;
    match ck.runtime{Some(st)=>Session::restore(model,st),None=>Session::new(model,ck.initial,None)}
}
fn main_result()->Result<(),String>{
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    if let [op,checkpoint,source,dest]=args.as_slice(){if op=="precode-dictionary"{return physical_cache::build_identity_book(Path::new(checkpoint),Path::new(source),Path::new(dest));}}
    // Register CUDA kernels before *any* tensor/thread runtime initialization.
    // Explicit requests must never silently enter the CPU-only numeric hooks.
    let _=selected_device()?;
    tch::set_num_threads(1);
    match args.as_slice(){
        [op,checkpoint,record] if op=="verify-system"=>runner::verify_system_runtime(Path::new(checkpoint),Path::new(record),selected_device()?),
        [op,checkpoint,source] if op=="verify-physical-cache"=>physical_cache::verify_book(Path::new(checkpoint),Path::new(source),selected_device()?),
        [op,path] if op=="inspect"=>{
            let c=load_checkpoint(Path::new(path),Device::Cpu).map_err(|x|x.to_string())?;
            println!("schema={} tensors={} field={:?} steps={} moment_blocks={} parent_sha={}",c.manifest.schema_id,c.parameters.len(),c.initial.size(),c.optimizer.steps,c.optimizer.moments.len(),c.loaded_manifest_sha256);
            Ok(())
        },
        [op,path,source] if op=="run"||op=="frozen-run"=>{
            let mut s=load(Path::new(path),op=="frozen-run")?;
            // Real I/O dispatch, no learning transaction. Resource limit is
            // not a statement of completion. Events permit new input while
            // a physical fragment is in flight.
            let profile=if s.model.operator_version>=19{let p=service::load_or_calibrate(&s.model,s.working(),s.persistent())?;s.bind_device_service(&p)?;Some(p)}else{None};
            let mut time=s.clocks.external;
            s.begin_task(time)?;
            s.publish_task_input(&RawSource::text(source),time)?;let mut committed=0;let mut valid_count=0;let mut attempted=0;
            let start=std::time::Instant::now();
            if let Some(profile)=profile{
                println!("physical device service profile={}",profile.sha256());
                for _ in 0..16{
                    let (_,_,deliveries)=Session::service_tick_batch(std::slice::from_mut(&mut s),std::slice::from_mut(&mut time),&[true],5.,2,0.1,false,&profile)?;
                    for (_,r) in deliveries{attempted+=r.accepted;if r.complete{committed+=1;if r.valid==Some(true){valid_count+=1;}if !r.text.is_empty(){print!("{}",r.text)}}}
                    if s.terminal_action().is_some(){break}
                }
                if s.terminal_action().is_none(){for r in s.close_device_service(time,"actual task resource exhausted",false,&profile)?{attempted+=r.accepted;if r.complete{committed+=1;if r.valid==Some(true){valid_count+=1;}if !r.text.is_empty(){print!("{}",r.text)}}}}
            }else{
            // Explicit historical frozen-run only. Current geometry uses the
            // same physical-service runtime as actual learning above.
            for _ in 0..16{
                // Independently chosen thought, physical acquisition and
                // proposal. No token loop or forced target read.
                s.tick(time,5.,2,0.1,false)?;
                if s.terminal_action().is_some(){break}
                if let Some(packet)=s.poll_output(24,time)?{
                    let n=packet.carrier.size()[0] as usize;
                    time+=n as f64/24.;
                    let r=s.ack_output(packet.ticket,n,time,false)?;
                    attempted+=n;
                    if r.complete{committed+=1;if r.valid==Some(true){valid_count+=1;}if !r.text.is_empty(){print!("{}",r.text)}if s.terminal_action().is_some(){break}}
                }else if let Some(t)=s.look_ready_at(){time=time.max(t)}else{time+=0.05;}
                if s.terminal_action().is_some(){break}
            }
            }
            println!("\nphysical_blocks={committed} valid_blocks={valid_count} actual_pairs={attempted} clocks={:?} elapsed_wall={:.6}s",s.clocks,start.elapsed().as_secs_f64());
            for e in s.events(){println!("{:?}",e)}
            Ok(())
        },
        [op,import,destination] if op=="migrate-info"=>{
            let mut cp=load_checkpoint(Path::new(import),selected_device()?).map_err(|e|e.to_string())?;
            let audit=learn::migrate_native_v12(&mut cp.parameters,&mut cp.optimizer)?;
            checkpoint::save_checkpoint(&cp,Path::new(destination)).map_err(|e|e.to_string())?;
            println!("v12 info migration {audit:?}; original parent untouched, no pointer changed");Ok(())
        },
        [op,import,destination] if op=="migrate"=>{
            let mut cp=load_checkpoint(Path::new(import),selected_device()?).map_err(|e|e.to_string())?;
            let audit=migrate_current(&mut cp)?;
            checkpoint::save_checkpoint(&cp,Path::new(destination)).map_err(|e|e.to_string())?;
            println!("v13 migration {audit}; original raw checkpoint untouched; no pointer changed");Ok(())
        },
        [op,root,generation] if op=="activate"=>{
            checkpoint::commit_active_v16(Path::new(root),generation).map_err(|e|e.to_string())?;
            println!("Selected one native Rust checkpoint: {generation}");Ok(())
        },
        [op,root,parent_generation,task_file,stem,records,windows] if op=="learn-stream"=>{
            let n=windows.parse::<usize>().map_err(|_|"invalid checkpoint batch count".to_string())?;
            let generation=runner::execute_learning_stream(Path::new(root),parent_generation,Path::new(task_file),stem,Path::new(records),n,selected_device()?)?;
            println!("Stream committed parent: {generation}; no active pointer changed.");Ok(())
        },
        [op,root,parent_generation,task_file,next_generation,record] if op=="learn-from"=>{
            let r=Path::new(root).canonicalize().map_err(|e|e.to_string())?;
            let parent=r.join(parent_generation).canonicalize().map_err(|e|e.to_string())?;
            if parent.parent()!=Some(r.as_path())||Path::new(next_generation).components().count()!=1{return Err("explicit candidate parent/generation must remain in model root".into())}
            let cp=load_checkpoint(&parent,selected_device()?).map_err(|e|e.to_string())?;
            if !matches!(cp.optimizer.native_geometry_version,18|19){return Err("explicit course parent must be closed V18/V19 generation".into())}
            let tasks=runner::load_tasks(Path::new(task_file))?;
            let next=runner::execute_continuous_tasks(cp,tasks,Path::new(env!("CARGO_MANIFEST_DIR")),Path::new(record),32)?;
            let dest=r.join(next_generation);checkpoint::save_checkpoint(&next,&dest).map_err(|e|e.to_string())?;
            println!("Explicit parent candidate saved: {}; no active pointer changed.",dest.display());Ok(())
        },
        [op,root,task_file,next_generation,record] if op=="learn"=>{
            // Explicit active checkpoint; no automatic migration/fallback
            // and no learning before this command is requested.
            let r=Path::new(root);
            let cp=load_active_checkpoint(r,selected_device()?).map_err(|e|e.to_string())?;
            if !matches!(cp.optimizer.native_geometry_version,18|19){return Err("select an explicitly migrated V18/V19 checkpoint before learning".into())}
            let tasks=runner::load_tasks(Path::new(task_file))?;
            let next=runner::execute_continuous_tasks(cp,tasks,Path::new(env!("CARGO_MANIFEST_DIR")),Path::new(record),32)?;
            let dest=r.join(next_generation);
            checkpoint::save_checkpoint(&next,&dest).map_err(|e|e.to_string())?;
            // Candidate generation saved, explicit selection is separate
            // and only allowed along verified causal checkpoint lineage.
            println!("Candidate generation saved: {}; no active pointer changed.",dest.display());
            Ok(())
        },
        _=>Err("Usage: undefined precode-dictionary CHECKPOINT_DIR TASK_JSON CACHE_JSON | inspect CHECKPOINT_DIR | run PRIVATE_ROOT SOURCE | frozen-run CHECKPOINT_DIR SOURCE (explicit frozen audit) | migrate-info IMPORT_DIR NEW_DIR | migrate IMPORT_DIR NEW_DIR | learn-from PRIVATE_ROOT PARENT_GENERATION TASK_JSON NEW_GENERATION RECORD_JSONL | learn-stream PRIVATE_ROOT INITIAL_PARENT TASK_JSON GENERATION_STEM RECORD_DIR CHECKPOINT_BATCH_COUNT | activate PRIVATE_ROOT GENERATION | learn PRIVATE_ROOT TASK_JSON NEW_GENERATION RECORD_JSONL".into())
    }
}
#[cfg(test)]
#[test]
fn aa00_register_requested_gpu_before_all_tensor_tests(){
    if std::env::var("UNDEFINED_TEST_CUDA").ok().as_deref()==Some("1")||std::env::var("UNDEFINED_RUNTIME_GPU").ok().as_deref()==Some("1"){
        assert!(crate::device::cuda_available().unwrap(),"actual requested CUDA backend must register before tensor initialization");
    }
}
fn main()->std::process::ExitCode{
    match main_result(){Ok(())=>std::process::ExitCode::SUCCESS,Err(e)=>{eprintln!("{e}");std::process::ExitCode::FAILURE}}
}
