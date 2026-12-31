"""Joint course after Astra's 22nd native-field correction.
The physical words are taught after free attempts, not inference constraints.
Every batch couples imitation and meaning with real listener consequences.
The new physical input and whole-utterance credit are used without altering
the native operator. No replacement of the formal checkpoint."""
import argparse,json,time,math
from pathlib import Path
import torch
from native_runtime import PRIVATE
from developmental_curriculum import restore_course,lesson,run,assess
from native_joint_language_lesson import measured,public

SEED=214805
I=[
('木头','木头'),('山石','山石'),('稻','稻'),('麦','麦'),('鹅','鹅'),('鸭','鸭'),('柳','柳'),('松','松'),
('跟我念：海鸥。','海鸥'),('跟我念：天鹅。','天鹅'),('试着说：黑。','黑'),('试着说：黄。','黄'),
('复述：白纸。','白纸'),('复述：黑板。','黑板'),('请照读：早餐。','早餐'),('请照读：午餐。','午餐')]
S=[
('我想要一杯果汁，想喝什么？','果汁',('果汁','喝果汁')),
('我想喝豆浆。你知道我要喝什么吗？','豆浆',('豆浆','喝豆浆')),
('我看见一只鹅，它是什么动物？','鹅',('鹅','一只鹅')),
('我看到了一只鸭子，你知道是什么吗？','鸭子',('鸭','鸭子')),
('我只想安静一会儿，暂时别说话。','',('',)),
('我们见面了，向我打招呼。','你好',('你好','您好','嗨')),
('我说谢谢，你怎么回应？谢谢你。','不客气',('不客气','不用谢','没关系')),
('先别回复，我正读书。','',('',)),
('我早上想吃包子，后来改吃面包。我想吃什么？','面包',('面包','吃面包')),
('我不想吃面包，改吃包子。','包子',('包子','吃包子')),
('书桌上有一张白纸。有什么？','白纸',('白纸','纸','有白纸')),
('书桌空了，还有白纸吗？','没有',('没有','无','没纸','不')),
('早晨见到同学，你该说什么？','早安',('早安','早上好','你好')),
('我今晚先睡了，明天聊。','晚安',('晚安','再见','好梦')),
('我想要黄色的伞。伞要什么颜色？','黄色',('黄','黄色')),
('我要出门了，回来再见。','再见',('再见','拜拜'))]
IT=[
('芦','芦'),('苇','苇'),('桃','桃'),('梅','梅'),('星河','星河'),('山泉','山泉'),
('照读：红日。','红日'),('照读：白月。','白月'),
('我说“长江”，你模仿。','长江'),('我说“黄河”，你模仿。','黄河'),('请念“黑板”。','黑板'),('请念“白纸”。','白纸')]
ST=[
('我想吃早餐，给我什么？','早餐',('早餐','早饭')),
('我以前要橙色，改变主意要紫色。要什么颜色？','紫色',('紫','紫色')),
('请不要发声，我先看资料。','',('',)),
('树林里看到一只白鹭。看到了什么？','白鹭',('白鹭','鸟')),
('我想喝的不是茶，是豆浆。','豆浆',('豆浆','喝豆浆')),
('我谢谢你替我拿书。','不客气',('不客气','不用谢','没关系')),
('小碗里没有粥，还有粥吗？','没有',('没有','无','没粥')),
('先要白色的衣服，改红色。衣服要什么颜色？','红色',('红','红色')),
('午饭后还想休息，不用回我。','',('',)),
('我们就聊到这里了。','再见',('再见','拜拜')),
('我发现桌上有纸，桌上有什么？','纸',('纸','有纸')),
('晚上困了，我去睡了。','晚安',('晚安','好梦'))]

def paired(i,s):
    return [x for a,b in zip(i,s) for x in [('imit',(a[0],a[1],(a[1],))),('intent',b)]]
TRAIN=paired(I,S);TEST=paired(IT,ST)
def exp(m,h,row,sample,learn,prior=0.,gprior=0.):
    kind,item=row;question,teacher,_=item
    ep=m.observe_text(h,[question],sample=sample,budget=16)
    plan=m.plan_expression(ep['state'],max_actions=12,compute_limit=12,sample=sample)
    ok,reply,loss=measured(item,plan,kind)
    fb=m.receive_actual_feedback(plan,reply,sample=sample,budget=16)
    state=plan['_decision'];c=m.expression_candidate(state,12)
    intent=c['intent'];sig=m.motor_signal(intent,len(teacher)+1)[0]
    want=m.motor_target(teacher,sig).bool()
    errors=int(((sig[:-1,1:]>0)!=want).sum()) if teacher else 0
    r=dict(kind=kind,question=question,teacher=teacher,actual=public(plan),success=ok,feedback=reply,
           feedback_received=bool(fb['finished'][0]),loss=loss,motor_raw=c['text'],motor_complete=c['ended'],
           motor_valid=c['valid'],motor_rate=float(c['rate'].detach()),intent_risk=float(c['intent_risk'].detach()),
           natural_intent_risk=float(c['intent_natural'].detach()),bit_errors=errors,bit_count=21*len(teacher),
           observed=int((ep['visits']>0).sum()))
    if not learn:return r,None,None,None,None
    actual=m.learn_actual_expression(plan,loss,prior_loss=prior)
    listener=m.real_listener_loss(plan,fb,understood=ok,complete=ok)
    demo=m.expression_demonstration_loss(state,teacher,intent=intent)
    packet=torch.cat([torch.cat([torch.ones(len(teacher),1,device=sig.device,dtype=torch.bool),want],1),
                      torch.zeros(1,22,device=sig.device,dtype=torch.bool)])
    text,ended,valid,_=m.transduce_motor(packet)
    d_ok,_,d_loss=measured(item,dict(text=text,stopped=ended,transport_valid=valid,interrupted=False),kind)
    acted,natural=m.motor_branch(state,intent,packet,len(text),ended)
    calib=m.measured_expression_loss(state,acted,observed_loss=d_loss)
    silent=m.transduce_motor(torch.zeros(1,22,device=sig.device,dtype=torch.bool))
    _,_,nloss=measured(item,dict(text=silent[0],stopped=silent[1],transport_valid=silent[2],interrupted=False),kind)
    calib=calib+m.measured_expression_loss(state,natural,observed_loss=nloss)
    potential=m.intent_potential_loss(state,intent,verified_demonstration_loss=d_loss)
    packet0,lens0=m.physical_text_packet([question],h)
    acquisition=m.verified_acquisition_loss(h,ep,packet0,lens0)
    packet1,lens1=m.physical_text_packet([reply],plan["_state"])
    receipt=m.verified_acquisition_loss(plan["_state"],fb,packet1,lens1)
    r.update(acquisition_prior=float(acquisition["prior"].detach().mean()),acquisition_terminal=float(acquisition["terminal"].detach().mean()),feedback_acquisition_prior=float(receipt["prior"].detach().mean()),feedback_acquisition_terminal=float(receipt["terminal"].detach().mean()))
    r.update(demonstrated=text,demonstration_listener_correct=d_ok,natural_listener_loss=nloss,
             demo_loss=float(demo.detach()),shared_credit_prior=gprior,action_prior=prior)
    coords=m.whole_demonstration_coordinates(state,teacher,intent=intent)
    return r,actual+listener+demo+calib+potential,ep,coords,(acquisition,receipt)
@torch.no_grad()
def exam(m,h,data):
    rows=[exp(m,h,x,False,False)[0] for x in data];d={}
    for g in ('imit','intent','all'):
        a=[r for r in rows if g=='all' or r['kind']==g]
        d[g]=dict(n=len(a),correct=sum(r['success'] for r in a),spoken=sum(bool(r['actual']['text']) for r in a),
                  valid=sum(r['actual']['transport_valid'] for r in a),stopped=sum(r['actual']['stopped'] for r in a),
                  raw_exact=sum(r['motor_raw']==r['teacher'] and r['motor_complete'] and r['motor_valid'] for r in a),
                  bit_errors=sum(r['bit_errors'] for r in a),bit_count=sum(r['bit_count'] for r in a),
                  loss=sum(r['loss'] for r in a)/len(a),
                  rate=sum(r['motor_rate'] for r in a)/len(a),
                  listener_brier=sum((float(r['actual']['understood_forecast'] or 0.)-r['success'])**2 for r in a)/len(a))
    return dict(groups=d,actual=rows)
def main(a):
    torch.manual_seed(SEED);torch.set_num_threads(1);m,h,opt=restore_course(a);start=time.perf_counter()
    before=exam(m,h,TEST);physical=lesson(SEED+1,len(TRAIN),(1,2,4),h.device,h.dtype)
    pnew=lesson(SEED+2,20,(1,2,4,5),h.device,h.dtype);pb=assess(m,h,pnew)
    hist=[];previous=[]
    for i in range(0,len(TRAIN),4):
        batch=TRAIN[i:i+4];phys=tuple(x[i:i+4] for x in physical);rec=[]
        # Action-independent empirical baselines from earlier actual lessons,
        # not the counterfactual cost of not speaking on this question.
        prior=sum(x['loss'] for x in previous)/len(previous) if previous else .5
        gprior=sum(x['loss']+x['demo_loss'] for x in previous)/len(previous) if previous else 0.
        def objective():
            losses=[];episodes=[];coordinates=[];acquisitions=[];returns=[];physical_rows=[]
            for row in batch:
                a,la,ea,ca,(aq,re)=exp(m,h,row,True,True,prior,gprior)
                rec.append(a);losses.append(la);episodes.append(ea);coordinates.append(ca)
                acquisitions.append(aq['loss']+aq['credit']);returns.append(re['loss']+re['credit']);physical_rows.append(aq)
            dl,credit=m.joint_distinction_loss(coordinates)
            score=[]
            for ep,v in zip(episodes,credit):
                score.append(v.detach()*torch.stack(ep['logp']).sum() if ep['logp'] else v*0)
            _,p,t=run(m,h,phys,False)
            observation=torch.stack(acquisitions).mean()+torch.stack(returns).mean()+m.physical_distinction_loss(physical_rows)+(p-t).square().mean()
            language=torch.stack(losses).mean()+dl+torch.stack(score).mean()
            return {'acquisition':observation,'language':language}
        step=opt.step(m,objective);step['actual']=rec;hist.append(step);previous.extend(rec)
        print('joint real feedback',i,'student correct',sum(r['success'] for r in rec),'spoken',sum(bool(r['actual']['text']) for r in rec),'avg demonstration',sum(r['demo_loss'] for r in rec)/len(rec),'accepted',step.get('accepted'),'group slopes',step.get('group_slopes'),flush=True)
    after=exam(m,h,TEST);pa=assess(m,h,pnew)
    result=dict(stage='09 native intent language 05 verified physical acquisition and common descent',seed=SEED,independent_train=len(TRAIN),actual_teacher_interactions=len(TRAIN),independent_new=len(TEST),before=before,after=after,observation_before=pb,observation_after=pa,history=hist,seconds=time.perf_counter()-start,passed=after['groups']['all']['correct']>=22)
    a.out.mkdir(parents=True,exist_ok=False);(a.out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    for name in ('native_verified_acquisition_lesson.py','native_distinction_language_lesson.py','native_joint_language_repaired_lesson.py','native_joint_language_lesson.py','native_intent_language_lesson.py','evidence_relation.py','developmental_curriculum.py','action_coordinate_correction.py','alpha.py','native_runtime.py','check_intent_native.py'):(a.out/name).write_bytes(Path(__file__).with_name(name).read_bytes())
    torch.save(m.state_dict(),a.out/'curriculum_state.pt');torch.save(h,a.out/'curriculum_initial.pt');torch.save(opt.state_dict(),a.out/'curriculum_optimizer.pt')
    print('before',before['groups'],'after',after['groups'],'observation',pb['complete'],pa['complete'],'seconds',result['seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
