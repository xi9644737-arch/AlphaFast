"""Launch an explicit dense candidate without modifying the model checkpoint.
Compiled mode activates only the two verified training relations: the original
incremental generation remains default. The stage receipt and build artifact
hashes are validated before execution. This wrapper does not train by itself.
"""
import argparse, pathlib, json, hashlib, os, subprocess, sys
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
TRAIN_MODES={'train','train-stream','train-text','bench'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--runtime',type=pathlib.Path,required=True);p.add_argument('--backend',choices=['original','compiled'],required=True);p.add_argument('--c16',type=pathlib.Path);p.add_argument('--pair',type=pathlib.Path);p.add_argument('--task-streams',action='store_true',help='explicit faster-but-more-memory train-stream candidate');p.add_argument('--torch-root',type=pathlib.Path,required=True);p.add_argument('--cuda-root',type=pathlib.Path,required=True);p.add_argument('arguments',nargs=argparse.REMAINDER);a=p.parse_args();args=a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments
 if len(args)<4:raise ValueError('runtime needs checkpoint, mode, input, new output path')
 ckpt,mode,source,out,*rest=args;ckpt=pathlib.Path(ckpt).resolve();source=pathlib.Path(source).resolve();out=pathlib.Path(out).resolve();stage=a.runtime.resolve();exe=stage/'target/release/torch_train.exe';r=json.loads((stage/'BACKEND_RECEIPT.json').read_text());assert r['built']
 for f,h in r['runtime_artifact_sha256'].items():assert sha(stage/f)==h,f
 if out.exists() or not ckpt.is_file() or not source.is_file():raise ValueError('need existing checkpoint/input and new output')
 env=dict(os.environ);env['ALPHA_DEVICE']='cuda';env['PATH']=os.pathsep.join([str(stage/'native'),str(a.torch_root.resolve()/'lib'),str(a.cuda_root.resolve()/'bin'),env.get('PATH','')]);
 for x in ('ALPHALANG_C16_CUBIN','ALPHALANG_PAIR_CUBIN','ALPHALANG_INFERENCE','ALPHALANG_C16_RECOMPUTE_B_CUBIN','ALPHA_HISTORY_RECOMPUTE','ALPHA_TASK_STREAMS','ALPHALANG_BUTTERFLY_CUBIN','ALPHALANG_BUTTERFLY_WARP_CUBIN'):env.pop(x,None)
 if a.backend=='compiled' and mode in TRAIN_MODES:
  for var,path,target,symbol in [('ALPHALANG_C16_CUBIN',a.c16,'c16','alphalang_c16'),('ALPHALANG_PAIR_CUBIN',a.pair,'pair','alphalang_pair')]:
   if path is None:raise ValueError('compiled training requires both verified generated cubins')
   path=path.resolve();receipt=json.loads((path.parent/'build_receipt.json').read_text());assert receipt['schema']==f'alphalang_{target}_build_v1' and receipt['abi']==[symbol+'_fwd',symbol+'_bwd'] and receipt['cubin_sha256']==sha(path);env[var]=str(path)
 if a.task_streams:
  if a.backend!='compiled' or mode!='train-stream' or not r.get('task_streams') or env.get('ALPHA_CUDA_GRAPH')=='0' or not rest or int(rest[0])<3:raise ValueError('task streams require prepared opt-in runtime, compiled CUDA Graph train-stream >=3 steps')
  env['ALPHA_TASK_STREAMS']='1'
 # Generation/inference intentionally bypass generated targets: prior ABBA measured no benefit.
 before=sha(ckpt);result=subprocess.run([str(exe),str(ckpt),mode,str(source),str(out),*rest],cwd=stage,env=env);assert sha(ckpt)==before,'input checkpoint changed';return result.returncode
if __name__=='__main__':sys.exit(main())
