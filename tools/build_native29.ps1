param(
    [ValidateSet('build','test','check','run','frozen-run','inspect','learn','learn-from','learn-stream','activate','migrate-info','migrate')]
    [string]$Action='build',
    [ValidateSet('cpu','gpu-installed')][string]$Backend='gpu-installed',
    [string[]]$Arguments=@()
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$root=(Get-Location).Path
$private=Join-Path $root 'private'
$backendRoot=Join-Path $private 'rust_backend'
New-Item -ItemType Directory -Force -Path $backendRoot | Out-Null
if($Backend -eq 'cpu'){
    $zip=Join-Path $backendRoot 'libtorch-win-2.13.0-cpu.zip'
    $expected='E1CD3950ADC30C54C364EAAF44C2B0CAF1EAFEE29A6E811C805E6FE1CE912759'
    if (!(Test-Path -LiteralPath $zip)) {
        Invoke-WebRequest -Uri 'https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.13.0%2Bcpu.zip' -OutFile $zip -TimeoutSec 600
    }
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'Official numeric backend archive hash mismatch' }
    $env:LIBTORCH=Join-Path $backendRoot 'libtorch'
    if (!(Test-Path -LiteralPath (Join-Path $env:LIBTORCH 'lib\torch_cpu.lib'))) {
        Expand-Archive -LiteralPath $zip -DestinationPath $backendRoot -Force
    }
    Remove-Item Env:LIBTORCH_BYPASS_VERSION_CHECK -ErrorAction SilentlyContinue
    Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
    $localName='torch-sys'
    $env:UNDEFINED_DEVICE='cpu'
    Remove-Item Env:UNDEFINED_RUNTIME_GPU -ErrorAction SilentlyContinue
    Remove-Item Env:UNDEFINED_TEST_CUDA -ErrorAction SilentlyContinue
}else{
    # Verified local standalone C++ numeric libraries from the installed
    # CUDA 13 nightly (the runtime neither imports nor executes Python).
    # Explicit version shim below replaces two deprecated C++ API names
    # by their exact linalg equivalents. A CUDA request cannot fall back
    # silently to CPU; Rust loads the CUDA sibling and verifies hardware.
    $env:LIBTORCH=if($env:UNDEFINED_GPU_LIBTORCH){$env:UNDEFINED_GPU_LIBTORCH}else{Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\Lib\site-packages\torch'}
    $ver=Join-Path $env:LIBTORCH 'include\torch\headeronly\version.h'
    if(!(Test-Path -LiteralPath (Join-Path $env:LIBTORCH 'lib\torch_cuda.dll')) -or !(Test-Path -LiteralPath $ver)){throw 'GPU C++ backend unavailable'}
    $v=Get-Content -LiteralPath $ver -Raw
    if($v -notmatch 'TORCH_VERSION_MAJOR\s+2' -or $v -notmatch 'TORCH_VERSION_MINOR\s+14'){throw 'Installed GPU compatibility shim only audited for 2.14 headers'}
    $env:LIBTORCH_BYPASS_VERSION_CHECK='1'
    $env:CARGO_TARGET_DIR=Join-Path $root 'target\gpu_nightly'
    $localName='torch-sys-nightly'
    $env:UNDEFINED_DEVICE='cuda'
    $env:UNDEFINED_TEST_CUDA='1'
    $env:UNDEFINED_RUNTIME_GPU='1'
}
$env:PATH="$env:USERPROFILE\.cargo\bin;$env:LIBTORCH\lib;$env:PATH"
$env:CXXFLAGS='/std:c++20'
Remove-Item Env:LIBTORCH_USE_PYTORCH -ErrorAction SilentlyContinue
$vswhere='C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
$vs=if(Test-Path -LiteralPath $vswhere){& $vswhere -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1}else{''}
if (!$vs){throw 'No trusted MSVC C++ build tools discovered'}
Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
# tch 0.26 crate C++ bridge uses the identifier "module", reserved by
# MSVC C++20 required by the matching official LibTorch2.13 headers.
# Patch only this bridge identifier in an isolated ignored local cache;
# no math, ABI or global Cargo registry source is changed.
$local=Join-Path $backendRoot $localName
if (!(Test-Path -LiteralPath (Join-Path $local 'Cargo.toml'))) {
    & cargo fetch
    if($LASTEXITCODE){throw 'Dependency retrieval failed'}
    $cargoRoot=if($env:CARGO_HOME){$env:CARGO_HOME}else{Join-Path $env:USERPROFILE '.cargo'}
    $source=Get-ChildItem -LiteralPath (Join-Path $cargoRoot 'registry\src') -Directory | ForEach-Object { Join-Path $_.FullName 'torch-sys-0.26.0' } | Where-Object {Test-Path -LiteralPath $_} | Select-Object -First 1
    if(!$source){throw 'Exact torch-sys 0.26.0 unavailable'}
    Copy-Item -LiteralPath $source -Destination $local -Recurse
}
foreach($name in ('torch_api.h','torch_api.cpp')){
    $f=Join-Path $local "libtch\$name"
    $old=[IO.File]::ReadAllText($f)
    $s=[regex]::Replace($old,'\bmodule\b','tch_module_handle')
    if($s -cne $old){[IO.File]::WriteAllText($f,$s,[Text.UTF8Encoding]::new($false))}
}
if($Backend -eq 'gpu-installed'){
    $f=Join-Path $local 'libtch\torch_api_generated.cpp'
    $old=[IO.File]::ReadAllText($f)
    $s=$old.Replace('torch::cholesky(*self, (bool)upper)','torch::linalg_cholesky(*self, (bool)upper)').Replace('torch::cholesky_out(*out, *self, (bool)upper)','torch::linalg_cholesky_out(*out, *self, (bool)upper)')
    if($s -cne $old){[IO.File]::WriteAllText($f,$s,[Text.UTF8Encoding]::new($false))}
}
# Use an actual ignored TOML file to preserve quotes in Windows PowerShell 5
# and pwsh 7 alike. The absolute directory avoids Cargo config-relative path ambiguity.
$config=Join-Path $backendRoot ($localName+'-config.toml')
$tomlPath=$local.Replace('\','/')
[IO.File]::WriteAllText($config,"[patch.crates-io]`ntorch-sys = { path = `"$tomlPath`" }`n",[Text.UTF8Encoding]::new($false))
$env:UNDEFINED_29_IMPORT=Join-Path $private 'native29_import'
$env:UNDEFINED_29_REFERENCE=Join-Path $private 'native29_reference\legacy_f64.json'
$numericLib=Join-Path $env:LIBTORCH 'lib'
# DevShell and Cargo can prepend another DLL directory. Launch the exact
# artifact directly, with the requested physical backend first in PATH.
$env:PATH="$numericLib;$env:PATH"
function Restore-NumericPath { $env:PATH="$numericLib;$env:PATH" }
switch($Action){
    build { & cargo --config $config build --release --bin undefined @Arguments }
    test {
        $report=& cargo --config $config test --release --bin undefined --no-run --message-format=json
        if($LASTEXITCODE){exit $LASTEXITCODE}
        $artifact=$report | ForEach-Object {
            try{$_|ConvertFrom-Json -ErrorAction Stop}catch{}
        } | Where-Object {$_.reason -eq 'compiler-artifact' -and $_.target.name -eq 'undefined' -and $_.profile.test -and $_.executable} | Select-Object -Last 1
        if(!$artifact -or !(Test-Path -LiteralPath $artifact.executable)){throw 'Actual Rust test artifact not found'}
        Restore-NumericPath
        if($Backend -eq 'cpu'){
            & $artifact.executable --include-ignored --nocapture --test-threads=1 --skip cuda_actual --skip cuda_batch_parallel_audit @Arguments
        }else{
            & $artifact.executable --include-ignored --nocapture --test-threads=1 @Arguments
        }
    }
    check { & cargo --config $config check --bin undefined @Arguments }
    default {
        $report=& cargo --config $config build --release --bin undefined --message-format=json
        if($LASTEXITCODE){exit $LASTEXITCODE}
        $artifact=$report | ForEach-Object {
            try{$_|ConvertFrom-Json -ErrorAction Stop}catch{}
        } | Where-Object {$_.reason -eq 'compiler-artifact' -and $_.target.name -eq 'undefined' -and $_.executable} | Select-Object -Last 1
        if(!$artifact -or !(Test-Path -LiteralPath $artifact.executable)){throw 'Actual Rust application artifact not found'}
        Restore-NumericPath
        & $artifact.executable $Action @Arguments
    }
}
if($LASTEXITCODE){exit $LASTEXITCODE}
