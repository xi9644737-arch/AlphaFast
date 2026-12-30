"""One mathematical forge round, after the architectural changes are complete.

Compare the same frozen parent, the same independent mathematical histories,
and the same optimization budget. No language target or answer lookup. The
controlled external world is a deterministic continuous affine rotation;
its transition is used ONLY by the external generator and verifier.
"""
import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from evidence_relation import EvidenceRelationAlpha, scaled_boost
from native_runtime import load, PRIVATE, evolve_observation

SEED = 20261231


def world(seed, n, steps, device, dtype):
    g = torch.Generator().manual_seed(seed)
    # Fixed external representation: 48 simultaneous observable coordinates,
    # not a hidden target, category label, or hand-installed learner rule.
    basis = torch.linalg.qr(torch.randn(48, 4, generator=torch.Generator().manual_seed(SEED), dtype=torch.float64)).Q
    t = .31
    R = torch.tensor([[math.cos(t), -math.sin(t), 0, 0], [math.sin(t), math.cos(t), 0, 0],
                      [0, 0, .88, .12], [0, 0, -.12, .88]], dtype=torch.float64)
    x = torch.randn(n, 4, generator=g, dtype=torch.float64) * (.4 if seed == SEED else .6)
    rows = []
    for k in range(steps):
        rows.append(x @ basis.T)
        x = x @ R.T + torch.tensor([.025, -.015, .02, .01], dtype=x.dtype)
    return torch.stack(rows, 1).to(device=device, dtype=dtype)


def check_algebra(model, h):
    m = copy.deepcopy(model).double().cpu()
    h = h.double().cpu()
    h0 = h.clone()
    g = torch.Generator().manual_seed(SEED)
    packet = torch.randn(1, 3, m.m + m.k, dtype=torch.float64, generator=g) * .1
    eye = m.begin_observation(h, 1)
    # The complete input is held fixed while the eye measures multiple
    # independent directions. Its forecast is calculated before the reveal.
    for _ in range(m.m + m.k):
        eye, evidence = m.observe_direction(h, packet, eye)
    torch.testing.assert_close(h, h0, atol=0., rtol=0.)
    torch.testing.assert_close(eye.known, packet[:, 1], atol=2e-9, rtol=0.)
    full_eye, full = m.observe_full(h, packet, m.begin_observation(h, 1))
    torch.testing.assert_close(full.actual, packet[:,1])
    torch.testing.assert_close(full.predicted, m.predict_observation(h))
    torch.testing.assert_close(m.write_observation(h, full.actual, 0.), h, atol=0., rtol=0.)
    torch.testing.assert_close(m.write_observation(h, full.actual, 1.), m.advance(h, full.actual), atol=1e-10, rtol=1e-9)
    # Direction unchanged when amplitude changes; identical evidence and eye
    # prediction remain independent of the selected write magnitude.
    d = torch.randn(1, 2, m.rel_m, generator=g, dtype=h.dtype)*.01
    z = scaled_boost(d, .3)
    torch.testing.assert_close(z/z.norm(dim=-1,keepdim=True), d/d.norm(dim=-1,keepdim=True))
    # Receive and look do not consume a brain tick. Reorder real actions and
    # see whether the *actual native result* can distinguish the order.
    def run(order):
        cmds = [dict(action=k, position=j, full=True, amplitude=1.) for j in order for k in ('look','write')]
        return evolve_observation(m, h, packet, cmds)[0]
    order_delta = (run([0,1,2]) - run([2,1,0])).norm().item()
    forecast_h, forecast_o = m.forecast_future(h, 2)
    assert torch.isfinite(forecast_h).all() and torch.isfinite(forecast_o).all()
    print('algebra: independent observation, full reconstruction, zero/unit exposure, ordered events', flush=True)
    return dict(reconstruction_error=(eye.known - packet[:,1]).abs().max().item(),
                order_delta=order_delta, internal_delta=(forecast_h-h).norm().item())


def transition(model, h, packet, j, controlled, eye):
    if not controlled:
        return model.advance(h, packet[:,j]), None
    eye = model.begin_observation(h, j, prior=eye)
    # Full resolution is deliberately matched to the baseline.
    # Observe/write are independent calls; amplitude is selected from old-state
    # knowledge + eye direction, not from the forecast error magnitude.
    h, eye, _, _ = model.observe_and_write(h, packet, eye)
    return h, eye


def loss(model, initial, packet, controlled):
    h = initial.expand(packet.shape[0], -1)
    eye = None
    losses = []
    for j in range(packet.shape[1]-1):
        h, eye = transition(model, h, packet, j, controlled, eye)
        prediction = model.predict_observation(h)
        # No future observation is read before this prediction.
        losses.append((prediction - packet[:,j+1]).square().mean())
    return torch.stack(losses).mean()


@torch.no_grad()
def evaluation(model, initial, packet, controlled):
    h = initial.expand(packet.shape[0], -1)
    eye = None
    pred = []
    for j in range(3):
        h, eye = transition(model, h, packet, j, controlled, eye)
        pred.append(model.predict_observation(h))
    errors = {}
    # Open-loop actual future: both models are blind after 3 real observations.
    for horizon in (1,2,4,8):
        state, y = model.forecast_future(h, horizon-1)
        truth = packet[:, 2+horizon]
        errors[str(horizon)] = float((y-truth).square().mean().sqrt())
    # Real long-run mathematical stability, no answer labels or state-shape reward.
    for _ in range(64):
        h = model.think(h)
    X = h.reshape(-1, model.n_relations, model.rel_m, model.k)
    errors['finite_64'] = bool(h.isfinite().all())
    errors['largest_singular_64'] = torch.linalg.matrix_norm(X,ord=2).max().item()
    return errors


def run(args):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    parent, h = load(args.parent, device=device)
    parent.train()
    initial = h.detach()
    algebra = check_algebra(parent,initial)
    train = world(SEED,32,7,device,parent.code.dtype)
    independent = world(SEED+1,16,11,device,parent.code.dtype)
    results = {'seed':SEED,'parent':str(args.parent.name),'parent_sha256':hashlib.sha256((args.parent/'model.pt').read_bytes()).hexdigest(),'updates_each':args.steps,'learn_rate':3e-4,'algebra':algebra,'systems':{}}
    for controlled in (False,True):
        name = 'staged' if controlled else 'baseline'
        model = copy.deepcopy(parent)
        opt = torch.optim.Adam(model.parameters(), lr=3e-4)
        before = evaluation(model,initial,independent,controlled)
        hist=[]; start=time.perf_counter()
        for i in range(args.steps):
            opt.zero_grad(set_to_none=True)
            batch = train[(torch.arange(8, device=device)+i*8)%len(train)]
            value = loss(model,initial,batch,controlled)
            value.backward()
            if not torch.isfinite(value) or any(p.grad is not None and not p.grad.isfinite().all() for p in model.parameters()):
                raise FloatingPointError('nonfinite mathematical learning')
            opt.step(); hist.append(float(value.detach()))
        if device=='cuda': torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        after=evaluation(model,initial,independent,controlled)
        results['systems'][name] = {'before':before,'after':after,'seconds':elapsed,'training':hist}
        print(name, before, after, 'seconds',elapsed,flush=True)
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    for src in ('forge_math.py','evidence_relation.py','native_runtime.py'):
        raw=Path(__file__).with_name(src).read_bytes()
        (args.out/src).write_bytes(raw)
    print('saved',args.out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parent',type=Path,default=PRIVATE)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--steps',type=int,default=24)
    run(p.parse_args())
