# Alpha model / stable Rust source snapshot

This is the actual stable modern Alpha source used by the Alpha Fast comparisons, not the earlier scalar A4 implementation or a new architecture. The 80 original source and required GPU kernel artifacts are byte-for-byte copies (see SOURCE_MANIFEST.json). The Windows build scripts are portable adaptations of the original commands. No model checkpoints, training data, logs, generated model output or third-party library binaries are included. The 32 SM120 cubins are fixed GPU code resources required by `src/kernels.rs`; corresponding PTX is included. `native/new.cpp` is the fused native bridge used by the stable runtime; `native/torch_ops.cpp` is the earlier reference bridge source, not the current build target.

Build using an x64 Visual Studio Developer Command Prompt with `TORCH_ROOT` pointing to an installed compatible PyTorch/libtorch distribution and `CUDA_PATH` to the compatible NVIDIA CUDA toolkit. Run from this directory:

```bat
native\build_bridge.cmd
native\build_graph.cmd
cargo build --release --offline --features aten --bin torch_train
```

Add the local native and Torch library directories to PATH before running. `torch_train.exe --help` shows inference, generation, evaluation and training contracts; actual runs require the user's separately held checkpoint and data. The standard-library CPU reference is `cargo build --release --offline --bin modern_alpha_rust`. The repository includes no weights and does not replace the local production runtime. Alpha Fast's experimental compiler integration remains separate.
