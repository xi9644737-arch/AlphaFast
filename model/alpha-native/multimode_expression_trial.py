"""Integrated true tensor relation + brain expression-consequence learning.
Teacher response is revealed only after free expression. Shared alpha, one
active observation path, one eye/brain field, deterministic external codec.
"""
import argparse,copy,hashlib,json,time
from pathlib import Path
import torch
from legacy_runtime import PRIVATE,load
from evidence_relation import migrate_coupled_eye_brain,migrate_multimode
from action_coordinate_correction import MultimodeGradientOptimizer
from coupling_small_sample import GROUPS,question_states
from native_tensor_optimization_trial import actual_merit,inspect
from eye_brain_trial import actual

SEED=480223


def fresh():
    return [dict(input=q,correct=y) for q,y in [
      ('小程站在左边，小唐站在右边。小唐在哪边？','右边'),
      ('盒中只有黑色石头。盒中有蓝球吗？','没有'),
      ('有两个杯子，再添一个。现在有几个杯子？','三个'),
      ('小纪有蓝球，小宁有红球。小纪把蓝球送给小宁。红球是谁的？','小宁'),
      ('白球位于右，黑球位于左。白球在黑球左侧吗？','不是'),
      ('14比19小吗？','是'),('七加六等于多少？','十三'),
      ('大盒在右边，小盒在左边。将大盒放到左边。小盒在哪里？','左边')]]


def expression_feedback(model,h,rows,observed):
    state,_=question_states(model,h,rows);terms=[];real=[]
    for s,row,answer in zip(state,rows,observed):
        # First predict the effect of the actual emitted events, including
        # the actual stop decision if it occurred. Then reveal teacher truth.
        ids=answer['ids']+([0] if answer['stopped'] else [])
        event=torch.tensor([ids],device=h.device,dtype=torch.long)
        predicted=model.predict_expression_effect(s[None],event)
        success=answer['answer'].strip().rstrip('。！？.!?')==row['correct'].strip().rstrip('。！？.!?')
        y=predicted.new_tensor([[float(success),float(answer['stopped'])]])
        terms.append(torch.nn.functional.binary_cross_entropy_with_logits(predicted,y))
        real.append(dict(predicted=predicted.detach().sigmoid().cpu().tolist()[0],actual=y.cpu().tolist()[0]))
        # Independently verified teacher example is a demonstration of a
        # correct complete expression, not credit for the actual wrong output.
        wanted=torch.tensor([model.encode(row['correct'])+[0]],device=h.device)
        effect=model.predict_expression_effect(s[None],wanted)
        terms.append(torch.nn.functional.binary_cross_entropy_with_logits(effect,torch.ones_like(effect)))
    return torch.stack(terms).mean(),real


def check_tensor(model,h):
    with torch.no_grad():
        o=model.direction(torch.tensor([65],device=h.device))
        e=model.receive_eye(h,o)
        assert h.shape==(1,480,2,2,2)
        torch.testing.assert_close(e[:,120:],h[:,120:],atol=0.,rtol=0.)
        a=model.advance(h,o)
        changed=h.clone();changed[:,200,1,1,0]+=.001
        b=model.advance(changed,o)
        delta=(a-b).abs();cross=delta[...,0,0,0].max()
        return dict(state_shape=list(h.shape),eye_change=float((e[:,:120]-h[:,:120]).norm()),brain_change=float((a[:,120:]-h[:,120:]).norm()),cross_mode_effect=float(cross),other_components_energy=float(a[...,1,1,0].norm()))


def main(args):
    torch.manual_seed(SEED);torch.set_num_threads(1);device='cuda' if torch.cuda.is_available() else 'cpu'
    parent,h=load(args.parent,device=device);plain,s=migrate_coupled_eye_brain(parent,h,coupling_rank=16,gaze=True);s=plain.tensorize(s,perturb=.001,seed=SEED)
    torch.manual_seed(SEED);multi,t=migrate_multimode(parent,h)
    rows=json.loads(args.teacher.read_text(encoding='utf8'));test=fresh();assert not set(x['input'] for x in test)&set(x['input'] for x in rows)
    result=dict(seed=SEED,parent_sha=hashlib.sha256((args.parent/'model.pt').read_bytes()).hexdigest(),check=check_tensor(multi,t),systems={})
    for name,m,state in [('independent_fibers',plain,s),('multimode',multi,t)]:
        opt=(torch.optim.Adam(m.parameters(),lr=3e-4) if name=='independent_fibers' else MultimodeGradientOptimizer())
        before=actual(m,state,test,limit=12);records=[];start=time.perf_counter()
        for group in GROUPS:
            teach=[rows[i] for i in group];observed=actual(m,state,teach,limit=12)
            if name=='multimode':
                # Both consequences are gathered from real actions and teacher
                # feedback. The gradient includes actual tensor contractions.
                capture={}
                def objective():
                    q,margin=actual_merit(m,state,teach);future,effects=expression_feedback(m,state,teach,observed)
                    capture.update(actual_effects=effects,expression_loss=float(future.detach()),margin=float(margin.detach().mean()))
                    return q+0.25*future
                d=opt.step(m,objective);d.update(capture)
            else:
                opt.zero_grad(set_to_none=True);q,margin=actual_merit(m,state,teach);q.backward();opt.step();d=dict(loss=float(q.detach()),margin=float(margin.detach().mean()))
            records.append(dict(observed=observed,update=d));print(name,list(group),'update',{k:v for k,v in d.items() if k!='actual_effects'},flush=True)
        if device=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-start;after=actual(m,state,test,limit=16)
        result['systems'][name]=dict(before=before,after=after,parameters=sum(p.numel() for p in m.parameters()),seconds=elapsed,records=records)
        print(name,'before',[(x['answer'],x['stopped']) for x in before],'after',[(x['answer'],x['stopped']) for x in after], 'seconds',elapsed,flush=True)
    args.out.mkdir(parents=True,exist_ok=False);(args.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for n in ('multimode_expression_trial.py','evidence_relation.py','native_runtime.py','action_coordinate_correction.py','native_tensor_optimization_trial.py','coupling_small_sample.py'):(args.out/n).write_bytes(Path(__file__).with_name(n).read_bytes())
    print('saved',args.out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--teacher',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
