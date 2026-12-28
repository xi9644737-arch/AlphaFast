use std::process::Command;
fn invoke(command:&str,file:&str)->std::process::Output{
    Command::new(env!("CARGO_BIN_EXE_alpha"))
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .args([command,file]).output().expect("launch alpha CLI")
}
#[test] fn cli_run_actual_example(){
    let o=invoke("run","examples/recurrence.alpha");
    assert!(o.status.success());
    let s=String::from_utf8(o.stdout).unwrap();assert_eq!(s.lines().count(),2);
    assert!(s.contains("1.4071145989"));
}
#[test] fn cli_check_actual_example(){
    let o=invoke("check","examples/recurrence.alpha");assert!(o.status.success());assert_eq!(String::from_utf8(o.stdout).unwrap().trim(),"OK");
}
#[test] fn cli_reject_shape_error(){
    let o=invoke("run","examples/invalid_shape.alpha");assert_eq!(o.status.code(),Some(1));assert!(String::from_utf8(o.stderr).unwrap().contains("vector shape mismatch"));
}
