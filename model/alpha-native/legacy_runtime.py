"""ARCHIVE: explicit historical scalar/character runtime, not the current engine."""
"""Load a native checkpoint and decode independent observations from one saved state."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from actual_decision import prefix_legal
from evidence_relation import EvidenceRelationAlpha

PRIVATE = Path(__file__).resolve().parents[2] / "private"
MIX = (
    "eye_mix",
    "residual_transport_strength",
    "endpoint_transport_mix",
    "endpoint_innovation_mix",
    "curvature_transport_mix",
    "closed_exposure_mix",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root=PRIVATE, device="cpu", reference=None):
    cfg = read_json(root / "current.json")
    if cfg["model"] != "EvidenceRelationAlpha":
        raise ValueError("unexpected model")
    for key in ("model", "symbols", "context"):
        path = root / cfg[key + "_file"]
        expected = cfg.get(key + "_sha256")
        if expected and digest(path) != expected.lower():
            raise ValueError(f"{key} checksum mismatch")
    model = EvidenceRelationAlpha(
        read_json(root / cfg["symbols_file"]),
        cfg["rel_m"],
        reference if reference is not None else cfg["normalization_reference_m"],
        condition_rank=cfg.get("condition_rank", 0),
        active_io=cfg.get("active_io", False),
    )
    model.load_state_dict(
        torch.load(root / cfg["model_file"], map_location="cpu", weights_only=True)
    )
    for name in MIX:
        setattr(model, name, cfg[name])
    state = torch.tensor(read_json(root / cfg["context_file"])["state"], dtype=model.code.dtype)
    if (
        state.shape != (1, cfg["state_dim"])
        or model.d != cfg["state_dim"]
        or not state.isfinite().all()
    ):
        raise ValueError("invalid context")
    if any(not p.isfinite().all() for p in model.state_dict().values()):
        raise ValueError("non-finite checkpoint")
    return model.to(device).eval(), state.to(device)


def migrate_active_interface(parent, *, condition_rank=None):
    """One candidate of the same native field. Parent tensors remain intact."""
    rank = parent.condition_rank if condition_rank is None else condition_rank
    model = EvidenceRelationAlpha(parent.symbols, parent.rel_m, parent.normalization_reference_m,
                                  condition_rank=rank,active_io=True).to(parent.code)
    source=parent.state_dict()
    target=model.state_dict()
    with torch.no_grad():
        for key,tensor in source.items():
            if key not in target or target[key].shape != tensor.shape:
                raise ValueError(f"incompatible parent coordinate: {key}")
            target[key].copy_(tensor)
        model.load_state_dict(target)
    for name in MIX:
        setattr(model, name, getattr(parent, name))
    return model


def _select(logits, legal, sample):
    if not any(legal):
        raise ValueError('no available physical actions')
    mask=torch.tensor(legal,device=logits.device, dtype=torch.bool)
    dist=torch.distributions.Categorical(logits=logits.masked_fill(~mask, -torch.inf))
    chosen=dist.sample() if sample else dist.logits.argmax(-1)
    return int(chosen.item()), dist.log_prob(chosen)


def autonomous_episode(model, state, packet, *, sample=False, offer_text=False, safety_limit=128):
    """Single native field. The physical action readout, not the outer loop,
    chooses when/where/how to look, write, think, speak, finish.

    The safety_limit is a hardware bound, not an answer length or a prescribed
    compute depth. The controller cannot access the external future result.
    """
    if hasattr(model,'form_expression_intent'):
        if isinstance(packet,str):
            evidence=model.observe_text(state,[packet],sample=sample,budget=safety_limit)
        else:
            lengths=torch.full((len(packet),),packet.shape[1],device=state.device,dtype=torch.long)
            evidence=model.adaptive_observe(state,packet,lengths,sample=sample,budget=safety_limit)
        if not bool(evidence['finished'][0]):
            return dict(answer='',finished=False,ids=[],trace=evidence['actions'],state=evidence['state'],interrupted=True)
        plan=model.plan_expression(evidence['state'],max_actions=safety_limit,compute_limit=safety_limit,sample=sample,persistent=evidence.get('persistent_state')) if offer_text else None
        return dict(answer=plan['text'] if plan else '',finished=plan['stopped'] if plan else True,ids=plan['ids'] if plan else [],
                    trace=evidence['actions'],state=plan['_state'] if plan else evidence['state'],interrupted=plan['interrupted'] if plan else False)
    if packet.shape[0]!=1 or state.shape[0]!=1 or packet.ndim!=3:
        raise ValueError('one independently observed environment per episode')
    n=packet.shape[1];eyes={};committed={};pending=set();observed=set();eye=None
    output=[];trace=[];logp=[];prediction_losses=[];finished=False
    for _ in range(safety_limit):
        logits, address, amp=model.physical_control(state,eye,packet_length=n,pending=bool(pending))
        novel=[i for i in range(n) if i not in observed]
        legal=[bool(novel),bool(novel),bool(pending),True,offer_text,True]
        if offer_text:
            legal_ids,complete=prefix_legal(model,output)
            legal[5]=complete
        action,lp=_select(logits[0],legal,sample)
        logp.append(lp); row={'mode':action}
        if action in (0,1,2):
            allowed=novel if action in (0,1) else sorted(pending)
            locations=torch.tensor(allowed,device=state.device,dtype=state.dtype)/max(n-1,1)
            # Continuous physical coordinate produces a differentiable location
            # distribution over available addresses (never over semantic slots).
            scores=-8*(locations-address[0]).square()
            pick,lp=_select(scores,[True]*len(allowed),sample)
            i=allowed[pick];logp.append(lp);row['address']=i
            if action in (0,1):
                if i not in eyes:
                    eyes[i]=model.begin_observation(state,i,prior=eye)
                eye=eyes[i]
                eye,evidence=(model.observe_direction(state,packet,eye) if action==0
                              else model.observe_full(state,packet,eye))
                eyes[i]=eye;pending.add(i)
                prediction_losses.append(model.prediction_loss(evidence))
                if action==1 or eye.count>=model.m+model.k:
                    observed.add(i)
                row['measurement_error']=float(evidence.innovation.detach().square().mean())
            else:
                eye=eyes[i];previous=committed.get(i,torch.zeros_like(eye.known))
                content=eye.known-previous
                addressed=model.addressed_observation(content,i,n)
                state=model.write_observation(state,addressed,amp)
                committed[i]=eye.known;pending.remove(i);row['amplitude']=float(amp.detach())
        elif action==3:
            state=model.think(state,amp);row['amplitude']=float(amp.detach())
        elif action==4:
            z=model.read(state)[0]
            valid=[int(i) in legal_ids and int(i)!=0 for i in range(model.vocab_size)]
            k,lp=_select(z,valid,sample);logp.append(lp);output.append(k);row['emitted']=k
            # Self-generated information becomes *available* to the eye at
            # a new physical address. Only a later selected write uses it.
            token=torch.tensor([[k]],device=state.device)
            own=model.direction(token)+model.action_delta
            packet=torch.cat((packet,own),1);n=packet.shape[1]
            row['self_observation_address']=n-1
        else:
            finished=True;trace.append(row);break
        trace.append(row)
    forecast=model.predict_observation(state)
    return {'state':state,'prediction':forecast,'trace':trace,'logp':logp,
            'prediction_losses':prediction_losses,'finished':finished,'ids':output,
            'answer':model.decode_bytes(output).decode('utf8','replace') if offer_text else None}


def true_outcome_loss(episode, actual, *, verified_reward=None):
    """Only called after the external outcome is independently revealed.

    Supervised real predicted-state error and policy learning use separate
    values. The policy gains from good actual outcomes, never from surprise.
    """
    prediction=episode['prediction']
    if prediction.shape != actual.shape:
        raise ValueError('actual consequence and prediction do not match')
    future=(prediction-actual.detach()).square().mean()
    local=(torch.stack(episode['prediction_losses']).mean() if episode['prediction_losses'] else future.new_zeros(()))
    reward=-future.detach() if verified_reward is None else torch.as_tensor(verified_reward,dtype=future.dtype,device=future.device)
    if not episode['finished']:
        reward=reward-1
    policy=-reward*torch.stack(episode['logp']).mean() if episode['logp'] else future.new_zeros(())
    return future+local+policy, dict(future=float(future.detach()),observation=float(local.detach()),reward=float(reward.detach()))


def receive_ordered(model, ids):
    """Capture a full input; no brain step is taken by this interface."""
    return model.receive(ids)


def evolve_observation(model, state, packet, decisions):
    """Execute a variable-length sequence chosen by a caller or learned policy.

    Decisions are physical observation addresses, directed probes, writes or
    internal ticks. Observation and emission never implicitly advance state.
    """
    eye = None
    evidence = None
    for command in decisions:
        action = command['action']
        if action == 'look':
            position = command['position']
            if eye is None or eye.index != position:
                eye = model.begin_observation(state, position, prior=eye)
            if command.get('full', False):
                eye, evidence = model.observe_full(state, packet, eye)
            else:
                eye, evidence = model.observe_direction(state, packet, eye, command.get('direction'))
        elif action == 'write':
            if evidence is None:
                raise ValueError('write requires real observed evidence')
            amount = command.get('amplitude')
            if amount is None:
                amount = model.proposed_amplitude(state, eye, evidence)
            state = model.write_observation(state, evidence.effective, amount)
            evidence = None  # a repeated read is not a repeated write
        elif action == 'think':
            state = model.think(state, command.get('amplitude', 1.))
        elif action == 'stop':
            break
        else:
            raise ValueError('unknown native action')
    return state, eye, model.read(state)


@torch.inference_mode()
def express_from_state(model,h,ready,*,limit=40,return_state=False,persistent=None):
    """Actual brain expression from attained state; no semantic input to mouth."""
    if hasattr(model,'plan_expression'):
        result=[];attained=[]
        for i,available in enumerate(ready):
            if not available:
                result.append(dict(answer='',stopped=False,ids=[],acquisition_finished=False,interrupted=True))
                attained.append(h[i:i+1]);continue
            plan=model.plan_expression(h[i:i+1],max_actions=limit,persistent=None if persistent is None else persistent[i:i+1])
            acted=plan.pop('_state');plan={k:v for k,v in plan.items() if not k.startswith('_')}
            answer=plan.pop('text')
            result.append(dict(**plan,answer=answer,acquisition_finished=True))
            attained.append(acted)
        return (result,torch.cat(attained,0)) if return_state else result
    # Historical non-multimode implementations remain readable.
    # Resource exhaustion is not a brain decision to start speaking.
    # Only a brain-selected transition out of observation offers speech.
    outputs=[[] for _ in range(h.shape[0])];stopped=[False]*h.shape[0]
    for _ in range(limit):
        z=model.read(h)
        events=[0]*len(outputs);active=[];options=[]
        for i,prefix in enumerate(outputs):
            if stopped[i] or not ready[i]:continue
            legal,complete=prefix_legal(model,prefix)
            # All physically legal outgoing events compete, grouped only
            # for actual parallel evaluation of independent previews.
            active.append(i)
            options.append(list(dict.fromkeys([int(k) for k in legal if k!=0]+([0] if complete else []))))
        if active:
            indices=torch.tensor(active,device=h.device)
            chosen=model.choose_expression_batch(h.index_select(0,indices),options,z.index_select(0,indices).log_softmax(-1))
            for i,k in zip(active,chosen):
                events[i]=k
                if k==0:stopped[i]=True
                else:outputs[i].append(k)
        if all(done or not avail for done,avail in zip(stopped,ready)):break
        t=torch.tensor(events,device=h.device);nxt=model.observe_single(h,model.direction(t)+model.action_delta)
        h=torch.where((t!=0).reshape(h.shape[0], *([1]*(h.ndim-1))),nxt,h)
    return [dict(answer=model.decode_bytes(x).decode('utf8','replace'),stopped=done,ids=x,acquisition_finished=avail) for x,done,avail in zip(outputs,stopped,ready)]


@torch.inference_mode()
def respond(model, state, questions, limit=40):
    if not questions or limit < 1:
        raise ValueError("need questions and positive generation limit")
    if model.active_io and not hasattr(model,'form_expression_intent'):
        result=[]
        for text in questions:
            ids=torch.tensor([model.encode(text)],device=state.device,dtype=torch.long)
            packet=model.receive(ids)
            episode=autonomous_episode(model,state,packet,offer_text=True,safety_limit=limit*8)
            result.append(dict(answer=episode['answer'],stopped=episode['finished'],ids=episode['ids'],actions=len(episode['trace'])))
        return result

    if hasattr(model,'form_expression_intent'):
        h=state.expand(len(questions),*state.shape[1:])
        acquisition=model.observe_text(h,questions)
        return express_from_state(model,acquisition['state'],acquisition['finished'].tolist(),limit=limit,persistent=acquisition.get('persistent_state'))
    seq = [torch.tensor(model.encode(q), dtype=torch.long) for q in questions]
    lengths = torch.tensor(list(map(len, seq)), device=state.device)
    ids = pad_sequence(seq, batch_first=True).to(state.device)
    h = state.expand(len(seq), *state.shape[1:])
    _,h,_=model.advance_directions(model.direction(ids),lengths,h,read=False)
    outputs = [[] for _ in seq]
    stopped = [False] * len(seq)
    full, _ = prefix_legal(model, [])
    for _ in range(limit):
        z = model.read(h).cpu()
        if not z.isfinite().all():
            raise FloatingPointError("non-finite output")
        stop = (z.softmax(-1)[:, 0] >= 0.5).tolist()
        best = z[:, full].argmax(-1).tolist()
        events = []
        for i, prefix in enumerate(outputs):
            k = 0
            if not stopped[i]:
                legal, complete = (
                    (full, True)
                    if not prefix or prefix[-1] < 128 or prefix[-1] >= 256
                    else prefix_legal(model, prefix)
                )
                stopped[i] = complete and stop[i]
                if not stopped[i]:
                    k = full[best[i]] if complete else legal[int(z[i, legal].argmax())]
                    prefix.append(k)
            events.append(k)
        if all(stopped):
            break
        t = torch.tensor(events, device=h.device)
        event = model.direction(t) + model.action_delta
        nxt = model.observe_single(h,event) if hasattr(model,"observe_single") else model.advance(h,event)
        h = torch.where((t != 0).reshape(h.shape[0], *([1]*(h.ndim-1))), nxt, h)
    return [
        dict(answer=model.decode_bytes(s).decode("utf8", "replace"), stopped=b, ids=s)
        for s, b in zip(outputs, stopped)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    parser.add_argument(
        "--reference", type=int, help="explicit normalization override for historical replay"
    )
    parser.add_argument("--root", type=Path, default=PRIVATE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for row in respond(*load(args.root, reference=args.reference), args.questions):
        print(json.dumps(row, ensure_ascii=False))
