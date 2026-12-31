# Undefined — current Rust runtime

The only executable in the current source tree is `undefined`. Earlier
Python models, experimental alternative Rust models and the separate
AlphaLang compiler were retired from the working tree. Their sources remain
recoverable from Git history, including commit `07b93cd341582b646af77892ca55293e6a2f9266`.
Private checkpoints and experiment records are not distributed or removed.

## Build on Windows (CUDA)

```powershell
./tools/build_native29.ps1 -Backend gpu-installed -Action build
```

This builds the native Rust executable against a compatible local
LibTorch CUDA C++ distribution. An explicit CUDA request does not fall back
to CPU. The build script also supports the independent CPU reference backend
when explicitly selected.

## Runtime

Run the release executable with the matching numeric libraries on PATH.
The CLI supports `inspect`, `run`, `frozen-run`, `learn-from`, `learn`,
`migrate-info`, `migrate`, and `activate`. Explicit continuation uses:

```text
undefined learn-from PRIVATE_ROOT PARENT_GENERATION TASK_JSON NEW_GENERATION RECORD_JSONL
```

Use an existing, validated v13 candidate as the explicit parent. A saved
candidate does not change the active pointer automatically. Historical
geometry migration and private data integrity checks remain in the native
Rust checkpoint loader; old model executables are not runtime fallbacks.

The current mathematical model is documented in
[v13 native mathematics and causal efficiency](v13_native_math_causal_efficiency.md).
The numbered derivations remain as research records, not additional executables.
