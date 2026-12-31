//! Device selection for the same Rust tensor mathematics. On Windows MSVC
//! can omit a CUDA DLL from the import table when no symbol is referenced,
//! preventing its kernel registrations. Load only the CUDA sibling of the
//! actual loaded torch_cpu.dll, never an arbitrary library or Python code.
use std::sync::OnceLock;
use tch::{Cuda,Device};
static CUDA_READY:OnceLock<Result<bool,String>>=OnceLock::new();
#[cfg(windows)]
fn register_cuda()->Result<bool,String>{
    use std::{os::windows::ffi::{OsStrExt,OsStringExt},ffi::{c_void,OsString},path::PathBuf};
    #[link(name="kernel32")]
    unsafe extern "system"{
        fn GetModuleHandleW(name:*const u16)->*mut c_void;
        fn GetModuleFileNameW(module:*mut c_void,path:*mut u16,size:u32)->u32;
        fn LoadLibraryW(name:*const u16)->*mut c_void;
        fn GetLastError()->u32;
    }
    let name="torch_cpu.dll".encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
    let module=unsafe{GetModuleHandleW(name.as_ptr())};
    if module.is_null(){return Err("numeric backend torch_cpu.dll is not loaded".into())}
    let mut buf=vec![0u16;32768];let n=unsafe{GetModuleFileNameW(module,buf.as_mut_ptr(),buf.len() as u32)};
    if n==0||n as usize>=buf.len(){return Err("cannot resolve actual numeric backend library".into())}
    let cpu=PathBuf::from(OsString::from_wide(&buf[..n as usize]));
    let cuda=cpu.with_file_name("torch_cuda.dll");
    if !cuda.is_file(){return Ok(false)}
    let path=cuda.as_os_str().encode_wide().chain(Some(0)).collect::<Vec<_>>();
    let h=unsafe{LoadLibraryW(path.as_ptr())};
    if h.is_null(){return Err(format!("CUDA sibling failed to load: Windows error {}",unsafe{GetLastError()}))}
    // CUDA kernels and device hooks are registered by the loaded library.
    // Keep it resident for the lifetime of all shared native field tensors.
    Ok(Cuda::is_available())
}
#[cfg(not(windows))]
fn register_cuda()->Result<bool,String>{Ok(Cuda::is_available())}
pub fn cuda_available()->Result<bool,String>{CUDA_READY.get_or_init(register_cuda).clone()}
pub fn selected_device()->Result<Device,String>{
    let requested=std::env::var("UNDEFINED_DEVICE").unwrap_or_else(|_|"auto".into());
    match requested.as_str(){
        "cpu"=>Ok(Device::Cpu),
        "cuda"=>if cuda_available()?{Ok(Device::Cuda(0))}else{Err("requested CUDA but linked backend has no registered CUDA device; no silent CPU fallback".into())},
        "auto"=>if cuda_available()?{Ok(Device::Cuda(0))}else{Ok(Device::Cpu)},
        _=>Err("UNDEFINED_DEVICE must be cpu/cuda/auto".into())
    }
}

// Native CUDA allocator telemetry. This is optional on SDKs without the
// numeric bridge: the learner then uses its already exact low-memory path.
#[derive(Clone,Copy,Debug)]
pub struct AllocatorMemory {pub allocated:u64,pub peak_allocated:u64,pub reserved:u64,pub peak_reserved:u64,pub free:u64,pub total:u64}
#[cfg(undefined_batched_vjp)]
extern "C" {fn undefined_cuda_allocator(index:i32,op:i32,out:*mut u64)->i32;}
pub fn cuda_allocator_memory(device:Device,op:i32)->Option<AllocatorMemory>{
    #[cfg(undefined_batched_vjp)]{
        let Device::Cuda(index)=device else{return None};let mut v=[0u64;6];
        if unsafe{undefined_cuda_allocator(index as i32,op,v.as_mut_ptr())}!=0{return None;}
        if v[5]==0{return None}
        Some(AllocatorMemory{allocated:v[0],peak_allocated:v[1],reserved:v[2],peak_reserved:v[3],free:v[4],total:v[5]})
    }
    #[cfg(not(undefined_batched_vjp))]{let _=(device,op);None}
}
