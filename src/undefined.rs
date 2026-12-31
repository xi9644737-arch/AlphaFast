//! Sole current Undefined runtime. Historical AlphaLang binary is explicit
//! and cannot be reached as fallback. No Python process executes the model.
mod checkpoint;
mod physical;
mod field;
mod learn;
mod runtime;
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

fn load(path:&Path,explicit:bool)->Result<Session,String>{
    let device=selected_device()?;
    let mut ck=if explicit{load_checkpoint(path,device)}else{load_active_checkpoint(path,device)}.map_err(|e|e.to_string())?;
    let migration=learn::migrate_native_v8(&mut ck.parameters,&mut ck.optimizer)?;
    println!("native device={device:?} migration={migration:?}");
    let residual=ck.manifest.legacy_geometry.residual_transport_strength;
    let model=Model::new(ck.parameters,residual)?;
    match ck.runtime{Some(st)=>Session::restore(model,st),None=>Session::new(model,ck.initial,None)}
}
fn main_result()->Result<(),String>{
    // Register CUDA kernels before *any* tensor/thread runtime initialization.
    // Explicit requests must never silently enter the CPU-only numeric hooks.
    let _=selected_device()?;
    tch::set_num_threads(1);
    let args=std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice(){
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
            let mut time=s.clocks.external;
            s.begin_task(time)?;
            s.publish_available(&RawSource::text(source),time,None)?;let mut committed=0;let mut valid_count=0;let mut attempted=0;
            let start=std::time::Instant::now();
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
            println!("\nphysical_blocks={committed} valid_blocks={valid_count} actual_pairs={attempted} clocks={:?} elapsed_wall={:.6}s",s.clocks,start.elapsed().as_secs_f64());
            for e in s.events(){println!("{:?}",e)}
            Ok(())
        },
        [op,import,destination] if op=="migrate"=>{
            let mut cp=load_checkpoint(Path::new(import),Device::Cpu).map_err(|e|e.to_string())?;
            let audit=learn::migrate_native_v8(&mut cp.parameters,&mut cp.optimizer)?;
            checkpoint::save_checkpoint(&cp,Path::new(destination)).map_err(|e|e.to_string())?;
            println!("v8 migration {audit:?}; original raw checkpoint untouched; no pointer changed");Ok(())
        },
        [op,root,generation] if op=="activate"=>{
            checkpoint::commit_active(Path::new(root),generation).map_err(|e|e.to_string())?;
            println!("Selected one native Rust checkpoint: {generation}");Ok(())
        },
        [op,root,task_file,next_generation,record] if op=="learn"=>{
            // Explicit active checkpoint; no automatic migration/fallback
            // and no learning before this command is requested.
            let r=Path::new(root);
            let mut cp=load_active_checkpoint(r,selected_device()?).map_err(|e|e.to_string())?;
            let audit=learn::migrate_native_v8(&mut cp.parameters,&mut cp.optimizer)?;println!("native migration: {audit:?}");
            let tasks=runner::load_tasks(Path::new(task_file))?;
            let next=runner::execute_continuous_tasks(cp,tasks,Path::new(env!("CARGO_MANIFEST_DIR")),Path::new(record),32)?;
            let dest=r.join(next_generation);
            checkpoint::save_checkpoint(&next,&dest).map_err(|e|e.to_string())?;
            // Candidate generation saved, explicit selection is separate
            // and only allowed along verified causal checkpoint lineage.
            println!("Candidate generation saved: {}; no active pointer changed.",dest.display());
            Ok(())
        },
        _=>Err("Usage: undefined inspect CHECKPOINT_DIR | run PRIVATE_ROOT SOURCE | frozen-run CHECKPOINT_DIR SOURCE (explicit frozen audit) | migrate IMPORT_DIR NEW_DIR | activate PRIVATE_ROOT GENERATION | learn PRIVATE_ROOT TASK_JSON NEW_GENERATION RECORD_JSONL; history: alpha".into())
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
