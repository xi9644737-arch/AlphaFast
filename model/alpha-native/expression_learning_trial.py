"""Actual communication feedback and demonstration in the same brain field.
No additional mouth parameters. Existing user teacher examples are re-used
as known teaching, not described as new independent data.
"""
import argparse,json,time,hashlib
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from native_runtime import PRIVATE,load,respond
from evidence_relation import migrate_multimode
from action_coordinate_correction import MultimodeGradientOptimizer

SEED=48036025

def same_meaning(answer,teacher):
    # These short teacher-confirmed outputs have literal reference meaning.
    # Ignore harmless terminal punctuation, but do not accept made-up answers.
    return answer.strip().rstrip('。！？.!?')==teacher.strip().rstrip('。！？.!?')
def observe(m,h,rows):
    enc=[torch.tensor(m.encode(r['input']),device=h.device) for r in rows]
    lens=torch.tensor([len(g) for g in enc],device=h.device)
    ids=pad_sequence(enc,batch_first=True)
    return m.adaptive_observe(h.expand(len(enc),*h.shape[1:]),m.direction(ids),lens),lens
def assessment(m,h,rows):
    with torch.inference_mode():
        ans=respond(m,h,[r['input'] for r in rows],limit=5)
    return [dict(**r,actual=a,semantic=bool(same_meaning(a['answer'],r['correct'])),completed=bool(a['stopped'] and same_meaning(a['answer'],r['correct']))) for r,a in zip(rows,ans)]
def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1);device='cuda' if torch.cuda.is_available() else 'cpu'
    parent,s=load(a.parent,device=device);m,h=migrate_multimode(parent,s)
    rows=json.loads(a.teacher.read_text(encoding='utf8'))
    teaching=[rows[i] for i in (0,1,2,3,4,5,6,7)]
    fresh=[dict(input=q,correct=y) for q,y in [
        ('黄瓶在左边，绿瓶在右边。黄瓶在哪里？','左边'),
        ('黄瓶在右边，绿瓶在左边。黄瓶在哪里？','右边'),
        ('白笔在右边，黑笔在左边。左边是什么？','黑笔'),
        ('白笔在右边，黑笔在左边。右边是什么？','白笔')]]
    assert not set(r['input'] for r in fresh)&set(r['input'] for r in rows)
    before=assessment(m,h,fresh);hist=[];opt=MultimodeGradientOptimizer(lr=.001);start=time.perf_counter()
    for i in range(0,len(teaching),2):
        batch=teaching[i:i+2];actual=assessment(m,h,batch);capture={}
        def objective():
            ep,lens=observe(m,h,batch);state=ep['state'];losses=[];feedback=[]
            for j,(row,observed) in enumerate(zip(batch,actual)):
                out=observed['actual']
                loss,metrics=m.learn_expression_loss(state[j:j+1],m.encode(row['correct']),out['ids'],
                    semantic_success=observed['semantic'],actual_stopped=out['stopped'])
                losses.append(loss);feedback.append(metrics)
            # External teacher has actually addressed the brain and requested
            # an answer. If it remains silent, the correction is to consider
            # expression now from its attained state, not to fake a read or EOS.
            missing=~ep['finished'];coverage=(ep['visits']>0).sum(-1).to(h.dtype)/lens
            meta=torch.stack((coverage,torch.ones_like(coverage),lens.to(h.dtype).log1p()/8),-1)
            mode=m.observation_action(torch.cat((m.observation_features(state),meta),1))[:,:3]
            timing=torch.nn.functional.cross_entropy(mode,torch.full_like(lens,2),reduction='none')
            timing=(timing*missing).sum()/missing.sum().clamp_min(1)
            capture.update(feedback=feedback,timing=float(timing.detach()),actual=actual)
            return torch.stack(losses).mean()+.5*timing
        result=opt.step(m,objective);result.update(capture);hist.append(result);print(i,{k:v for k,v in result.items() if k not in ('actual','feedback')},flush=True)
    after=assessment(m,h,fresh)
    a.out.mkdir(parents=True,exist_ok=False)
    result=dict(seed=SEED,teacher_known=len(teaching),before=before,after=after,updates=hist,seconds=time.perf_counter()-start,parent_sha=hashlib.sha256((a.parent/'model.pt').read_bytes()).hexdigest(),mouth_parameters=0)
    (a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('expression_learning_trial.py','evidence_relation.py','native_runtime.py'):(a.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    print('after',after,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--teacher',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
