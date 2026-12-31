"""One-time, lossless legacy 09g tensor extraction. Never a model runtime.

The original torch files and result are read-only. The target generation
must not exist. Each tensor is serialized in canonical little-endian,
contiguous row-major order and has its own checksum, including optimizer
blocks, initial state, nontrainable parameters and buffers.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import torch

SCHEMA = "undefined-native-checkpoint-v29"
GEOMETRY_VERSION = 6  # exact imported geometry, not a claim migration v29 is complete
NONTRAINABLE = {
    "state_scale", "eye_basis", "tensor_unit", "physical_codec.geometry",
    "physical_codec.version_counter", "physical_codec.eta_d", "physical_codec.eta_cross"
}
DTYPES = {
    torch.float32: ("f32", "<f4"),
    torch.float64: ("f64", "<f8"),
    torch.int64: ("i64", "<i8"),
}
MODEL_NAME = "curriculum_state.pt"
INITIAL_NAME = "curriculum_initial.pt"
OPT_NAME = "curriculum_optimizer.pt"
RESULT_NAME = "result.json"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def original_files(source, formal):
    paths = {
        "09g/model": source / MODEL_NAME,
        "09g/initial": source / INITIAL_NAME,
        "09g/optimizer": source / OPT_NAME,
        "09g/result": source / RESULT_NAME,
        "formal/model": formal / "model.pt",
        "formal/optimizer": formal / "optimizer.pt",
        "formal/current": formal / "current.json",
        "conditional/current": formal / "conditional_01" / "current.json",
    }
    return paths

def record_files(paths):
    return {k: {"sha256": digest(p), "nbytes": p.stat().st_size}
            for k, p in sorted(paths.items())}

def export(source, formal, output):
    source, formal, output = map(Path, (source, formal, output))
    if output.exists():
        raise FileExistsError(output)
    # Prevent accidental write on the source tree or generation path.
    source, formal, output = source.resolve(strict=True), formal.resolve(strict=True), output.resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("destination may not be inside original 09g checkpoint")
    paths = original_files(source, formal)
    before = record_files(paths)
    state = torch.load(paths["09g/model"], map_location="cpu", weights_only=True)
    initial = torch.load(paths["09g/initial"], map_location="cpu", weights_only=True)
    optimizer = torch.load(paths["09g/optimizer"], map_location="cpu", weights_only=True)
    if len(state) != 68 or len(optimizer["moments"]) != 52 or optimizer["steps"] != 189:
        raise ValueError("expected actual 09g checkpoint: 68 model tensors, 52 moment blocks, 189 steps")
    if list(initial.shape) != [1, 480, 2, 2, 2] or initial.dtype != torch.float32:
        raise ValueError("unexpected actual 09g initial shape/dtype")
    if optimizer["native_geometry_version"] != GEOMETRY_VERSION:
        raise ValueError("unexpected native geometry version")
    if set(optimizer) != {"coordinate_system", "native_geometry_version", "lr", "beta1", "beta2", "steps", "moments"}:
        raise ValueError("optimizer fields would be lost")
    old = json.loads(paths["conditional/current"].read_text(encoding="utf-8-sig"))
    geometry = {k: old[k] for k in (
        "rel_m", "normalization_reference_m", "condition_rank", "eye_mix",
        "residual_transport_strength", "endpoint_transport_mix",
        "endpoint_innovation_mix", "curvature_transport_mix", "closed_exposure_mix")}
    # Stream all tensor bytes into one store, each tensor independent and checksummed.
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=output.name + ".tmp-", dir=output.parent))
    try:
        with (tmp/"tensors.bin").open("xb") as stream:
            def tensor(t, requires_grad=False):
                if not isinstance(t, torch.Tensor) or t.dtype not in DTYPES:
                    raise TypeError(f"unsupported tensor {type(t)} {getattr(t,'dtype',None)}")
                dtype, npdtype = DTYPES[t.dtype]
                x = t.detach().cpu().contiguous().numpy().astype(npdtype, copy=False)
                data = x.tobytes(order="C")
                offset = stream.tell()
                stream.write(data)
                return {"offset":offset, "nbytes":len(data), "shape":list(t.shape),
                        "dtype":dtype, "sha256": hashlib.sha256(data).hexdigest(),
                        "requires_grad": requires_grad}
            parameters = {name: tensor(t, name not in NONTRAINABLE)
                          for name,t in sorted(state.items())}
            initial_record = tensor(initial)
            moments = {}
            for name, m in sorted(optimizer["moments"].items()):
                if set(m) not in ({"m", "v", "t"}, {"m", "v", "C", "t"}):
                    raise ValueError(f"unknown optimizer fields in {name}")
                if name not in state or list(m["m"].shape) != list(state[name].shape):
                    raise ValueError(f"optimizer coordinate mismatch {name}")
                if not isinstance(m["t"], int) or not 0 <= m["t"] <= optimizer["steps"]:
                    raise ValueError(f"invalid step count {name}")
                moments[name] = {
                    "m":tensor(m["m"]), "v":tensor(m["v"]),
                    "covariance":[tensor(c) for c in m.get("C", [])], "t":m["t"]}
            stream.flush()
            os.fsync(stream.fileno())
        payload = tmp/"tensors.bin"
        manifest = {
            "schema_id":SCHEMA, "native_geometry_version":GEOMETRY_VERSION,
            "checkpoint_parent_sha256":None,
            "source_originals":before,
            "legacy_geometry":geometry,
            "payload_sha256":digest(payload), "payload_nbytes":payload.stat().st_size,
            "parameters":parameters, "initial":initial_record,
            "optimizer":{
                **{k:optimizer[k] for k in ("coordinate_system","native_geometry_version","lr","beta1","beta2","steps")},
                "moments":moments}
        }
        with (tmp/"manifest.json").open("x", encoding="utf-8", newline="\n") as f:
            json.dump(manifest, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n"); f.flush(); os.fsync(f.fileno())
        # Independent check from the exported byte stream against original tensors.
        raw = payload.read_bytes()
        def verify(entry, expected):
            data = raw[entry["offset"]:entry["offset"] + entry["nbytes"]]
            assert hashlib.sha256(data).hexdigest() == entry["sha256"]
            assert data == expected.detach().cpu().contiguous().numpy().astype(DTYPES[expected.dtype][1],copy=False).tobytes(order="C")
        for k,t in state.items(): verify(parameters[k],t)
        verify(initial_record, initial)
        for k,m in optimizer["moments"].items():
            e = moments[k]; verify(e["m"],m["m"]); verify(e["v"],m["v"])
            for a,b in zip(e["covariance"],m.get("C",[]),strict=True): verify(a,b)
        assert record_files(paths) == before, "original checkpoint unexpectedly changed"
        tmp.rename(output)
    except Exception:
        # Only our newly created temporary sibling directory can be removed.
        # No source, formal, previous generation, or active pointer is modified.
        if tmp.exists() and tmp.parent.resolve() == output.parent and tmp.name.startswith(output.name + ".tmp-"):
            shutil.rmtree(tmp)
        raise
    print(json.dumps({"destination":str(output), "model_tensors":len(state),
        "moment_blocks":len(moments),"steps":optimizer["steps"],
        "payload_nbytes":manifest["payload_nbytes"],
        "payload_sha256":manifest["payload_sha256"],
        "manifest_sha256":digest(output/"manifest.json"),
        "original_files_unchanged":before == record_files(paths)}, ensure_ascii=False))

if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,required=True)
    ap.add_argument("--formal",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args()
    export(a.source,a.formal,a.output)
