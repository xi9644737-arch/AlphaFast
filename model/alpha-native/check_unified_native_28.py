"""Frozen mechanism/information-boundary audit, not a course or training."""
import argparse,hashlib,json,math,time
from pathlib import Path
from types import SimpleNamespace
import torch
from native_runtime import NativeSession,PRIVATE,respond,load_active,digest
from developmental_curriculum import restore_course
from physical_relation_codec import PhysicalRelationCodec,RawBits,physical_length,HARDWARE
from evidence_relation import PackedPhysicalObservationPacket
from alpha import rank_one_j_endpoint,rational_open_flow,endpoint_boost_coordinate,bounded_relation_endpoint,matrix_ball_margin,mv,innovation_residual
def main(a):
    torch.set_num_threads(1);torch.manual_seed(2801);start=time.perf_counter()
    files=[PRIVATE/'model.pt',PRIVATE/'optimizer.pt']+[a.resume/n for n in ('curriculum_state.pt','curriculum_initial.pt','curriculum_optimizer.pt')]
    hashes=[digest(f) for f in files]
    model,h,opt=restore_course(SimpleNamespace(parent=a.parent,resume=a.resume))
    c=model.physical_codec
    results={'shape':list(h.shape),'params':sum(x.numel() for x in model.parameters()),'migration':model.physical_migration,
             'retained_optimizer_moments':list(opt.moments),'optimizer_steps':opt.steps,'codec_geometry':[c.m,c.N]}
    checks={}
    def check(k,x):
        checks[k]=bool(x)
        if not checks[k]:raise AssertionError(k)
    # Different physical group widths and cross-group supports, including odd N,
    # actual nonzero cross coefficients and arbitrary finite modality payload.
    sources=['你好世界🙂\0 Rust fn main() {}',bytes(range(256)),RawBits(bytes([160]),3),RawBits(bytes([207,128]),9),
             torch.arange(24,dtype=torch.uint8).reshape(2,3,4),torch.tensor([1.5,-1.25],dtype=torch.float32),
             torch.tensor([-32768,0,32767],dtype=torch.int16),'',b'']
    cases=0;noisy=0;margin={}
    for m in (1,2,3,4):
        for N in (3,7,48,97):
            codec=PhysicalRelationCodec(m,N).to(h.device)
            with torch.no_grad():
                codec.eta_d.copy_(torch.randn_like(codec.eta_d)*1.1)
                codec.eta_cross.copy_(torch.randn_like(codec.eta_cross)*2.7)
                codec.eta_c.copy_(codec.eta_c.new_tensor([.29,-.45,.7,.12]))
                for source in sources:
                    wave=codec.packet(source);rest=codec.transduce(wave)
                    check('cross_width_roundtrip_%d_%d_%d'%(m,N,cases),rest[2] and (torch.equal(source,rest[0]) if torch.is_tensor(source) else source==rest[0]))
                    if wave['length']:
                        x=wave['values'].reshape(-1,2)
                        eps=torch.randn_like(x);eps=eps/eps.norm(dim=-1,keepdim=True).clamp_min(1e-9)*codec.amplitude(x)/(codec.q-1)*.25
                        # True bounded carrier perturbation, not clamped decode.
                        factor=torch.minimum(torch.ones_like(x),(1-x.abs()).clamp_min(0)/eps.abs().clamp_min(1e-9)).min()
                        xx=x+eps*factor*.99
                        rest=codec.decode(xx,wave['length'],wave['meta'])
                        check('noise_%d'%noisy,torch.equal(source,rest) if torch.is_tensor(source) else source==rest);noisy+=1
                    cases+=1
                margin[str(m)]=float(codec.amplitude(codec.eta_c)/(codec.q-1))
    results.update(roundtrips=cases,bounded_noise_roundtrips=noisy,physical_margin=margin)
    # All valid Unicode scalar values, no semantics or Unicode ID embeddings.
    count=0
    with torch.no_grad():
        for first in range(0,0x110000,32768):
            source=''.join(chr(i) for i in range(first,min(0x110000,first+32768)) if not 0xD800<=i<=0xDFFF)
            wave=c.packet(source);check('scalar_block_%d'%first,c.decode(wave['values'],wave['length'],wave['meta'])==source);count+=len(source)
    results['all_valid_unicode_scalars']=count
    # Independent explicit actual storage budget and cross-frame pair access.
    raw=bytes((i%251 for i in range(10474)));packet=model.physical_source_packet([raw],h)
    results['logical_pairs']=int(packet.lengths[0]);results['packed_frames']=packet._values.shape[1]
    results['packed_scalars']=packet._values.numel();results['old_sparse_scalars']=int(packet.lengths[0])*HARDWARE
    check('compact_storage',packet._values.shape==(1,873,48) and int(packet.lengths[0])==20948)
    src=model.physical_source_packet([bytes(range(40))],h)
    center=torch.tensor([24],device=h.device);radius=torch.tensor([0],device=h.device)
    precision=torch.tensor([2],device=h.device);active=torch.tensor([True],device=h.device)
    phi=h.new_full((1,24),.381)
    q1=src.acquire(center,radius,precision,active,phi);q2=src.acquire(center,radius,precision,active,phi+math.pi/2)
    expected=h.new_zeros(1,48);expected[0,:2]=src._values[0,1,:2]
    results['phase_pair_error']=float((q1.mean+q2.mean-expected).abs().max().detach())
    check('phase_exact_pair',results['phase_pair_error']<2e-6)
    modified=src._values.detach().clone();modified[0,0,:]+=20;modified[0,1,2:]+=20
    altered=PackedPhysicalObservationPacket(modified,src.lengths,src.channel_valid)
    check('unselected_values_invisible',torch.equal(q1.mean,altered.acquire(center,radius,precision,active,phi).mean))
    check('single_pair_cost',float(q1.sample_cost)==1 and int(q1.channel_valid.sum())==2)
    # Coarse observation can cross frame boundaries; local addresses may
    # repeat, and region cost counts actual positions not device padding.
    cross=src.acquire(center,torch.tensor([2],device=h.device),precision,active,phi)
    check('cross_frame_selection',int(cross.region.sum())==5 and float(cross.sample_cost)==5 and int(cross.channel_valid.sum())==10)
    wave=c.packet('你好');frames,mask=c.pack_pairs(wave['values'])
    check('identical_efference',torch.equal(model.motor_efference(wave),frames))
    check('packet_tail_rejected',not c.transduce(dict(wave,length=wave['length']-1))[2])
    check('source_length_rejected',not c.transduce(dict(wave,meta=dict(wave['meta'],nbits=8)))[2])
    check('resource_interruption_rejected',not c.transduce(dict(wave,ended=False))[2])
    # Current old brain loaded intact; only physics and incompatible moments
    # change, no hidden learned capability from a new manual initialization.
    original=torch.load(a.resume/'curriculum_state.pt',map_location=h.device,weights_only=True)
    current=model.state_dict()
    for key in ('tensor_target','tensor_feedback','tensor_phase','tensor_brain_read','tensor_eye_input','tensor_eye_output','tensor_world_intent'):
        check('preserve_'+key,torch.equal(original[key],current[key]))
    check('initial_working_preserved',torch.equal(torch.load(a.resume/'curriculum_initial.pt',map_location=h.device,weights_only=True),h))
    check('new_optimizer_geometry',opt.state_dict()['native_geometry_version']==6)
    # Known same actual chosen observation, repeated location, explicit
    # counterpart phase and actual measured feedback; no parameter updates.
    s=NativeSession(model,h);s.offer('观察本身是物理信号。')
    demo=[dict(mode=0,center=0,width=0,precision=2,stay=0),dict(mode=0,center=0,width=0,precision=2,stay=0),dict(mode=2)]
    ep=s.observe(budget=3,demonstration=demo)
    check('revisit_allowed',int(ep['visits'][0,0])==2)
    replay=model.replay_actual_episode(ep)
    results['working_replay_error']=float((replay['state']-ep['state']).abs().max().detach());results['persistent_replay_error']=float((replay['persistent_state']-ep['persistent_state']).abs().max().detach())
    check('frozen_replay',max(results['working_replay_error'],results['persistent_replay_error'])<1e-6)
    independent=NativeSession(model,h);independent.offer('观察本身是物理信号。');other=independent.observe(budget=3,demonstration=demo)
    check('same_event_state',torch.equal(ep['state'],other['state']) and torch.equal(ep['persistent_state'],other['persistent_state']))
    s.propose(max_actions=3,compute_limit=3);independent.propose(max_actions=3,compute_limit=3)
    plan,actual=s.execute_actual(lambda x:dict(received=x['text']));other_plan,_=independent.execute_actual()
    check('same_event_output',plan['text']==other_plan['text'] and torch.equal(s.working,independent.working) and torch.equal(s.persistent,independent.persistent))
    if plan.get('_proposal_wave'):
        w=plan['_proposal_wave'];check('physical_boundary',physical_length(w['meta']['nbits']//8,c.m)==w['length'])
    old_work=s.working;old_persist=s.persistent
    f=s.deliver_feedback('真实反馈。',budget=3)
    check('same_feedback_working',torch.equal(f['initial_working'],old_work));check('same_feedback_persistent',torch.equal(f['initial_persistent'],old_persist))
    results['events']=[e.kind for e in s.events]
    results['actual_plan']={k:plan.get(k) for k in ('text','intervened','stopped','transport_valid','physical_length','interrupted')}
    check('state_and_wave_retained',any(e.kind=='COMMIT' and e.persistent is old_persist for e in s.events))
    # Distinct phase and amplitude derivatives on actual acquired physical
    # values; do not step the optimizer or claim that this is learning.
    vals,lens=model.physical_text_packet(['观察本身是物理信号。'],h)
    aq=model.verified_acquisition_loss(h,ep,vals,lens)
    g=torch.autograd.grad(aq['loss'],(c.eta_c,c.eta_amplitude,model.tensor_eye_input),allow_unused=True)
    results['actual_signal_gradient_norms']=[float(x.norm()) if x is not None else 0 for x in g]
    check('actual_continuous_carrier_gradient',min(results['actual_signal_gradient_norms'])>0)
    check('no_fake_discrete_gradient',not c.eta_d.requires_grad and not c.eta_cross.requires_grad)
    X=torch.randn(1,5,4,device=h.device,dtype=torch.float64)*.08
    d=torch.randn(1,4,device=h.device,dtype=torch.float64);d=d/d.norm(dim=-1,keepdim=True)
    target=torch.randn(1,5,device=h.device,dtype=torch.float64)*.25;rate=X.new_tensor([[.3]])
    q=mv(X,d);r=innovation_residual(q,target-q,.5);y=bounded_relation_endpoint(q,-torch.expm1(-rate.abs())*r)
    new=rank_one_j_endpoint(X,target,d,rate,.5);ref=rational_open_flow(X,endpoint_boost_coordinate(q,y),d)
    results['native_endpoint_error']=float((new-ref).abs().max())
    check('native_endpoint_unchanged',results['native_endpoint_error']<1e-8)
    check('zero_time_unchanged',torch.equal(model.think(h,0.),h))
    with torch.no_grad():
        actual=respond(model,h,['你叫什么？','请复述树。','不必回答。','想喝水。'],limit=3)
    results['frozen_autonomous_actual']=[{k:r.get(k) for k in ('answer','stopped','transport_valid','interrupted','acquisition_finished')}|{'observed':int((r['_session'].acquisition['visits']>0).sum())} for r in actual]
    manifest=a.out/'runtime_current.example.json';a.out.mkdir(parents=True,exist_ok=True)
    manifest.write_text(json.dumps({'runtime':'native-event-v28','selection':'continuous_research','resume':str(a.resume.resolve()),'historical_migration_parent':str(a.parent.resolve()),'sha256':{p.name:digest(p) for p in files[2:]}},ensure_ascii=False,indent=2),encoding='utf8')
    # Explicit manifest restart only; never automatically load older formal model.
    torch.manual_seed(887711);m2,h2,o2=load_active(manifest)
    check('manifest_restore',torch.equal(h,h2) and all(torch.equal(v,m2.state_dict()[k]) for k,v in model.state_dict().items()) and o2.steps==opt.steps)
    check('checkpoint_bytes_unchanged',[digest(f) for f in files]==hashes)
    results.update(check_count=len(checks),mechanism_pass=all(checks.values()),checks=checks,seconds=time.perf_counter()-start,hashes=hashes)
    (a.out/'mechanism.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in results.items() if k!='checks'},ensure_ascii=False,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=PRIVATE/'conditional_01');p.add_argument('--resume',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
