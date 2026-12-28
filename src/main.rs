use std::{env,fs,process::ExitCode};
fn main()->ExitCode{
    let args:Vec<String>=env::args().collect();
    match args.as_slice(){
        [_,cmd] if cmd=="--version"=>{println!("alpha {}",env!("CARGO_PKG_VERSION"));ExitCode::SUCCESS},
        [_,cmd] if cmd=="--help"||cmd=="help"=>{println!("AlphaLang: alpha run <file> | alpha check <file>");ExitCode::SUCCESS},
        [_,cmd,path] if cmd=="run"||cmd=="check"=>{
            match fs::read_to_string(path).map_err(|e|e.to_string()).and_then(|s|alphalang::execute(s.trim_start_matches('\u{feff}'),cmd=="run").map_err(|e|e.to_string())){
                Ok(lines)=>{if cmd=="check"{println!("OK");}else{for l in lines{println!("{l}");}}ExitCode::SUCCESS},
                Err(e)=>{eprintln!("{path}: {e}");ExitCode::from(1)}
            }
        },
        _=>{eprintln!("Usage: alpha run <file> | alpha check <file>");ExitCode::from(2)}
    }
}
