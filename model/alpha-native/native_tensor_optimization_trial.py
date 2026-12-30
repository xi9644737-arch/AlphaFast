"""Unified active observation and Astra-style effective optimizer on the
same tensorized native body. Only actual teacher consequences are contrasted.
"""
import argparse, copy, hashlib, json, time
from pathlib import Path
import torch
from torch.nn.utils.rnn import pad_sequence
from native_runtime import PRIVATE,load
from evidence_relation import migrate_coupled_eye_brain
from action_coordinate_correction import NativeDecisionOptimizer
from actual_decision import actual_decision_margins
from coupling_small_sample import GROUPS,question_states,score,true_group_loss
from eye_brain_trial import actual

SEED=480222


def actual_merit(model,h,rows):
    state,gate=question_states(model,h,rows)
    true=[x['correct'] for x in rows];wrong=[x['error'].split('：',1)[0] for x in rows]
    ys=[torch.tensor(model.encode(x)+[0],device=h.device) for x in true]
    lengths=torch.tensor([len(y)-1 for y in ys],device=h.device)
    targets=pad_sequence(ys,batch_first=True,padding_value=-100)
    feed=targets[:,:-1].clamp_min(0)
    _,_,trace=model.advance_generated_directions(model.direction(feed)+model.action_delta,lengths,state,read=False)
    logits=torch.cat((model.read(state)[:,None],model.read(trace)),1)
    valid=targets!=-100
    a=(logits.log_softmax(-1).gather(-1,targets.clamp_min(0).unsqueeze(-1)).squeeze(-1)*valid).sum(-1)/valid.sum(-1)
    d=a-score(model,state,wrong)
    pairs=[];same=[]
    for i in range(len(rows)):
        for j in range(i):
            if true[i]==wrong[j] and true[j]==wrong[i]:pairs.append(torch.nn.functional.softplus(.2-torch.minimum(d[i],d[j])))
            if rows[i]['meaning']==rows[j]['meaning']:same.append(torch.relu((d[i]-d[j]).abs()-1).square())
    objective=-a.mean()+.025*gate
    if pairs:objective=objective+.12*torch.stack(pairs).mean()
    if same:objective=objective+.02*torch.stack(same).mean()
    margins=torch.stack([actual_decision_margins(model,l[:len(y)],y)[0].min() for l,y in zip(logits,ys)])
    return objective,margins


def fresh_cases():
    return [dict(input=q,correct=y) for q,y in [
      ('小周在左边，小沈在右边。小沈在哪？','右边'),
      ('箱子里有白球。把白球取出。箱子里还有白球吗？','没有'),
      ('有三个梨，取出一个。剩几个梨？','两个'),
      ('小林有红球，小夏有蓝球。小林把红球给小夏。蓝球是谁的？','小夏'),
      ('小柏在左边，小羽在右边。小柏在小羽右边吗？','不是'),
      ('8比17小吗？','是'),('十二加三等于多少？','十五'),
      ('绿球在右边，紫球在左边。把绿球放到左边。紫球在哪里？','左边')]]


@torch.no_grad()
def inspect(model,h,rows):
    obj,ma=actual_merit(model,h,rows)
    return dict(objective=float(obj),complete_decisions=int((ma>0).sum()),worst=float(ma.min()),mean=float(ma.mean()),margins=ma.tolist())


def main(args):
    torch.manual_seed(SEED);torch.set_num_threads(1);device='cuda' if torch.cuda.is_available() else 'cpu'
    parent,h=load(args.parent,device=device);m,h=migrate_coupled_eye_brain(parent,h,coupling_rank=16,gaze=True);h=m.tensorize(h,perturb=.001,seed=SEED)
    train=json.loads(args.teacher.read_text(encoding='utf8'));fresh=fresh_cases()
    assert not set(x['input'] for x in train)&set(x['input'] for x in fresh)
    result={'seed':SEED,'state_shape':list(h.shape),'parent_sha':hashlib.sha256((args.parent/'model.pt').read_bytes()).hexdigest(),'parameters':sum(x.numel() for x in m.parameters()),'updates_each':len(GROUPS),'systems':{}}
    for mode in ('adam','physical'):
        model=copy.deepcopy(m)
        opt=torch.optim.Adam(model.parameters(),lr=3e-4) if mode=='adam' else NativeDecisionOptimizer()
        before=actual(model,h,fresh,limit=20);before_training=inspect(model,h,train);records=[];start=time.perf_counter()
        for group in GROUPS:
            rows=[train[i] for i in group];observed=actual(model,h,rows,limit=16)
            if mode=='adam':
                old=inspect(model,h,rows);opt.zero_grad(set_to_none=True);value,_=actual_merit(model,h,rows);value.backward();opt.step();new=inspect(model,h,rows);d=dict(before=old,after=new)
            else:d=opt.step(model,lambda:actual_merit(model,h,rows))
            records.append(dict(observed=observed,decision=d));print(mode,'group',list(group),d,flush=True)
        if device=='cuda':torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        after=actual(model,h,fresh,limit=20);after_training=inspect(model,h,train)
        result['systems'][mode]=dict(before=before,after=after,before_teaching=before_training,after_teaching=after_training,records=records,seconds=elapsed)
        print(mode,'fresh actual',[(x['truth'],x['answer'],x['stopped']) for x in after], 'teacher decisions',before_training['complete_decisions'],after_training['complete_decisions'],'time',elapsed,flush=True)
    args.out.mkdir(parents=True,exist_ok=False);(args.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('native_tensor_optimization_trial.py','action_coordinate_correction.py','evidence_relation.py','native_runtime.py','coupling_small_sample.py'):(args.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--teacher',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
