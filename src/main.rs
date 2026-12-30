use std::{env,fs,process::ExitCode};
fn main()->ExitCode{
    let args:Vec<String>=env::args().collect();
    match args.as_slice(){
        [_,cmd] if cmd=="--version"=>{println!("alpha {}",env!("CARGO_PKG_VERSION"));ExitCode::SUCCESS},
        [_,cmd] if cmd=="--help"||cmd=="help"=>{println!("AlphaLang: alpha run <file> | alpha check <file> | alpha compile-c16|compile-c16-recompute-b|compile-pair|compile-pair-auto|compile-butterfly|compile-butterfly-warp <relations> <output.cu>");ExitCode::SUCCESS},
        [_,cmd,input,output] if cmd=="compile-c16"||cmd=="compile-c16-recompute-b"||cmd=="compile-pair"||cmd=="compile-pair-auto"||cmd=="compile-butterfly"||cmd=="compile-butterfly-warp"=>{
            match fs::read_to_string(input).map_err(|e|e.to_string()).and_then(|s|(if cmd=="compile-c16"{alphalang::compile_c16(s.trim_start_matches('\u{feff}'))}else if cmd=="compile-c16-recompute-b"{alphalang::compile_c16_recompute_b(s.trim_start_matches('\u{feff}'))}else if cmd=="compile-butterfly"{alphalang::compile_butterfly(s.trim_start_matches('\u{feff}'))}else if cmd=="compile-butterfly-warp"{alphalang::compile_butterfly_warp(s.trim_start_matches('\u{feff}'))}else if cmd=="compile-pair-auto"{alphalang::compile_pair_auto(s.trim_start_matches('\u{feff}'))}else{alphalang::compile_pair(s.trim_start_matches('\u{feff}'))}).map_err(|e|e.to_string())).and_then(|s|fs::write(output,s).map_err(|e|e.to_string())){
                Ok(())=>{println!("generated {output}");ExitCode::SUCCESS},Err(e)=>{eprintln!("{input}: {e}");ExitCode::from(1)}
            }
        },
        [_,cmd,path] if cmd=="run"||cmd=="check"=>{
            match fs::read_to_string(path).map_err(|e|e.to_string()).and_then(|s|alphalang::execute(s.trim_start_matches('\u{feff}'),cmd=="run").map_err(|e|e.to_string())){
                Ok(lines)=>{if cmd=="check"{println!("OK");}else{for l in lines{println!("{l}");}}ExitCode::SUCCESS},
                Err(e)=>{eprintln!("{path}: {e}");ExitCode::from(1)}
            }
        },
        _=>{eprintln!("Usage: alpha run <file> | alpha check <file>");ExitCode::from(2)}
    }
}

