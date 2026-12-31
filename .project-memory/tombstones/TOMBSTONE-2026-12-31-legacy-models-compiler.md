---
id: TOMBSTONE-2026-12-31-legacy-models-compiler
status: verified
target_release: current
created: 2026-12-31
verified: 2026-12-31
tags: [runtime, historical-source, compiler]
---

# Retired legacy models and compiler

- Retired: two historical model trees, AlphaLang compiler/library, its examples,
  headers, build/profiling tools, independent tests and outdated associated docs.
- Scope explicitly approved by the repository owner; previous sources are recoverable
  from Git commit 07b93cd341582b646af77892ca55293e6a2f9266.
- Replacement: the sole Cargo binary `undefined`, nine Rust source files, and
  the CUDA build script. Earlier numbered mathematical derivations remain records.
- No model or optimizer weights, active pointer, private checkpoints, or experimental
  results were removed or modified. Rust geometry/checkpoint migration remains.
- Runtime/consumer proof: the sole `undefined` entry declares its own modules;
  the old model references belonged to historical tools removed in the same change.
  Cargo metadata reports exactly one binary target; removed paths are not runtime fallbacks.
- Verified: CUDA Release build succeeded; actual 229-step checkpoint loaded and
  completed a frozen GPU interaction (exit 0). Candidate manifest, payload and
  active pointer hashes were unchanged. This is a runtime smoke test, not a
  claim of learned task capability.
- Rollback: check out the prior Git commit or revert the retirement commit.
- Guard: the manifest explicitly disables autobins and declares only `undefined`.
  Do not resurrect retired independent model/ compiler paths in the current source tree.
