"""Materialize privately runnable C16+pair candidate from the stable source snapshot.
No checkpoint/data is copied; destination must not exist. Git applies only the
reviewed local patch to a verified copy, never edits the stable snapshot.
"""
import argparse, hashlib, json, pathlib, shutil, subprocess, os
ROOT=pathlib.Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
textsha=lambda p:hashlib.sha256(p.read_text(encoding='utf8').encode()).hexdigest()
EXPECTED={
 'src/bin/torch_train.rs':('c48bb4ea1441fa175e339f9207524e6c4195a3a18eb8cfc0ea93edeefb0d27b0','35c4d2612af1ed5bd316c5f3985a069f3a1046121d8cf2babacd374a16b97bf5'),
 'src/aten.rs':('4533add147cfc4ba5d891e3e957aaeb09cecbaf8a54f34adf421bd66c26333b0','e78eb081d8354dad70fb472772c56b79bd2218d7b8b04392675ea821766f31ce'),
 'fused.cpp':('ff11f85e3b8b2205c58e831ddf4d51799e4b34f0cd6cc0f8b47d4ea0f9887f3e','c65365ad94d00c5f5c83dc00ce0f770a499d8b4736ec3d4960b8ef44fe54dcb1'),
 'native/new.cpp':('69a1a02eae9a534aa9ff04e14b836927b41d49f5654e2a5774953e7ad1d40a02','b444b8cd502ef16c050c7d3c26922ddeb33feaa04cca8ac1774b8d6c60db8bc1')}
TASK_STREAM_EXPECTED={
 'src/bin/torch_train.rs':'621858fafd0a4b2a87483891df2ca3ab7f4a68e6387e844340adadd1894d00eb',
 'src/aten.rs':'a0a34e8402dd3bb6f74b976e9d569ca849882f18fe6be94a542c4b531b9e088e',
 'native/new.cpp':'9ddbef1b97230e1ca99e25b6c57e8c8fde5427c9b9c4af99a42e556406b3978d'}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=pathlib.Path);ap.add_argument('--build',action='store_true');ap.add_argument('--task-streams',action='store_true',help='build opt-in task stream candidate, default unchanged');a=ap.parse_args(); src=ROOT/'model/alpha-modern-rust';dest=a.out.resolve();patch=ROOT/'tools/dense_c16_pair.patch';manifest=json.loads((src/'SOURCE_MANIFEST.json').read_text());
 if dest.exists() or src==dest or src in dest.parents:raise RuntimeError('candidate destination must be new and outside stable source')
 for f in manifest['files']:
  p=src/f['file'];assert p.is_file() and sha(p)==f['sha256'],f['file']
 for path,(h0,_) in EXPECTED.items():assert textsha(src/path)==h0,path
 shutil.copytree(src,dest,ignore=shutil.ignore_patterns('target','.git','*.pt','*.pth','*.dll','*.obj','*.lib','*.exp'))
 # Patch context is normalized LF; verify resulting text, not checkout line endings.
 for path in EXPECTED:
  p=dest/path;p.write_text(p.read_text(encoding='utf8'),encoding='utf8',newline='\n')
 subprocess.run(['git','apply','--check',str(patch)],cwd=dest,check=True)
 subprocess.run(['git','apply',str(patch)],cwd=dest,check=True)
 for path,(_,h1) in EXPECTED.items():assert textsha(dest/path)==h1,path
 receipt={'schema':'alpha_fast_dense_backend_candidate_v1','original_snapshot_manifest_sha256':sha(src/'SOURCE_MANIFEST.json'),'reviewed_patch_sha256':sha(patch),'changed_source_normalized_sha256':{p:h[1]for p,h in EXPECTED.items()},'built':False}
 receipt['task_streams']=False
 if a.task_streams:
  task_patch=ROOT/'tools/dense_task_stream.patch';subprocess.run(['git','apply','--check',str(task_patch)],cwd=dest,check=True);subprocess.run(['git','apply',str(task_patch)],cwd=dest,check=True)
  for path,h in TASK_STREAM_EXPECTED.items():assert textsha(dest/path)==h,path
  receipt['task_streams']=True;receipt['task_stream_patch_sha256']=sha(task_patch);receipt['task_stream_changed_source_normalized_sha256']=TASK_STREAM_EXPECTED
 if a.build:
  if os.name!='nt' or not shutil.which('cl') or not os.environ.get('TORCH_ROOT') or not os.environ.get('CUDA_PATH'):raise RuntimeError('build requires x64 native tools, TORCH_ROOT and CUDA_PATH')
  for f in ('native/build_bridge.cmd','native/build_graph.cmd'):subprocess.run(['cmd','/c',f.replace('/','\\')],cwd=dest,check=True)
  subprocess.run(['cargo','build','--release','--offline','--features','aten','--bin','torch_train'],cwd=dest,check=True)
  receipt['built']=True;receipt['runtime_artifact_sha256']={p:sha(dest/p)for p in ('target/release/torch_train.exe','native/alpha_torch_bridge.dll','native/graph.dll')}
 (dest/'BACKEND_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8');print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
